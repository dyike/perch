//go:build hip && linux && amd64

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

func runQwen4(command string, args []string) error {
	if len(args) == 0 || args[0] != modelName {
		return fmt.Errorf("usage: perch %s %s [flags]", command, modelName)
	}
	flags := flag.NewFlagSet(command+" "+modelName, flag.ContinueOnError)
	path := os.Getenv("PERCH_QWEN4_DIR")
	if path == "" {
		path = filepath.Join(os.Getenv("HOME"), "gufo/models", modelName, "UD-Q4_K_XL")
	}
	dir := flags.String("dir", path, "directory containing both GGUF shards")
	warmup := flags.Bool("warmup", true, "warm interactive and server inference before reporting readiness")
	whole := flags.Bool("decode-graph", false, "replay the full ordinary decode step as a HIP graph")
	mtp := flags.Bool("mtp", true, "adaptive MTP on ordinary device decode")
	profile := flags.String("profile", "mixed", "GPU inference profile: mixed or legacy")
	policy := flags.String("mtp-policy", "default", "MTP policy: default (gufo on mixed, auto on legacy), auto or gufo")
	depth := flags.Int("mtp-depth", 0, "MTP candidate limit (0 automatic, 1-3 manual)")
	device := flags.Bool("device-decode", true, "keep decode residuals and KV on GPU")
	reuse := flags.Bool("reuse", true, "reuse exact token prefixes")
	limit := flags.Int("tokens", 256, "maximum generated tokens (server default)")
	var addr, prompt string
	if command == "serve" {
		flags.StringVar(&addr, "addr", "127.0.0.1:8080", "HTTP listen address")
	} else {
		flags.StringVar(&prompt, "prompt", "", "answer once and exit")
	}
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	if flags.NArg() != 0 || *limit < 1 || *limit > qwen4.MaxContext {
		return fmt.Errorf("expected flags after model name and 1..%d tokens", qwen4.MaxContext)
	}
	// 旧的整步图和主机解码命令继续可用，显式要求冲突选项时才报错。
	if *whole || !*device {
		explicit := false
		flags.Visit(func(f *flag.Flag) {
			if f.Name == "mtp" {
				explicit = true
			}
		})
		if !explicit {
			*mtp = false
		}
	}
	mixed, gufo, err := inferenceOptions(*profile, *policy, *device, *whole, *mtp, *depth)
	if err != nil {
		return err
	}
	if *depth < 0 || *depth > 3 || !*mtp && *depth != 0 {
		return fmt.Errorf("-mtp-depth requires MTP and a value from 0 to 3")
	}
	if *whole && (*mtp || !*device) {
		return fmt.Errorf("-decode-graph requires -device-decode and cannot be combined with -mtp")
	}
	if *mtp && !*device {
		return fmt.Errorf("-mtp requires -device-decode")
	}
	start := time.Now()
	fmt.Fprintln(os.Stderr, "正在加载", modelName, "· HIP")
	m, err := qwen4.Open(*dir)
	if err != nil {
		return err
	}
	defer m.Close()
	m.MTP, m.MTPDepth, m.GufoMTP = *mtp, *depth, gufo
	if m.MTP {
		if m.GufoMTP {
			fmt.Fprintln(os.Stderr, "MTP Gufo · 每轮最多 7 个候选")
		} else if m.MTPDepth == 0 {
			fmt.Fprintln(os.Stderr, "MTP 自动 · 每轮最多 3 个候选")
		} else {
			fmt.Fprintf(os.Stderr, "MTP · 每轮最多 %d 个候选\n", m.MTPDepth)
		}
	}
	m.DeviceDecode, m.ReusePrefix = *device, *reuse
	p, err := hip.OpenPacked("build/quant.hsaco")
	if err != nil {
		return err
	}
	defer p.Close()
	p.WMMA, p.DotExperts, p.MMQ = true, true, true
	p.PairExperts, p.HalfDown = true, true
	if err = m.Prepare(p); err != nil {
		return err
	}
	if mixed {
		if err = m.PrepareMixed(); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "混合精度预填充 · FP16 / INT8 · 分块复用输入与权重")
		if m.MTP {
			fmt.Fprintln(os.Stderr, "Q4_K 草稿 · 32768 词元前缀 + 汉字补查")
		}
	} else {
		fmt.Fprintln(os.Stderr, "传统精度配置 · legacy")
	}
	if _, err = p.PrepareTiles(m.DenseQ8()); err != nil {
		return err
	}
	// 预载前开启映射，内存不足以同时缓存源文件时允许分段上传。
	if err = p.SetMapped(true); err != nil {
		return err
	}
	prepare := p.PrepareExperts
	if *whole {
		fmt.Fprintln(os.Stderr, "整步 HIP Graph · 额外加载约 11 GiB 的 IQ4 嵌入表")
		prepare = p.PrepareDecodeExperts
	}
	_, eager, err := prepare(m.RoutedMatrices(), qwen4.RoutedExpertCount)
	if err != nil {
		return err
	}
	if !eager {
		return fmt.Errorf("expert preload needs more GPU memory, close other model processes and retry")
	}
	if *whole {
		if err = m.EnableDecodeGraph(); err != nil {
			return err
		}
	}
	if *warmup && prompt == "" {
		fmt.Fprintf(os.Stderr, "权重加载完成 · %.2fs · 正在预热推理\n", time.Since(start).Seconds())
		warmStart := time.Now()
		ids, err := m.ChatIDs([]qwen4.Message{{Role: "user", Content: "请用两句话介绍杭州。"}})
		if err != nil {
			return err
		}
		_, err = m.RunIDs(ids, 5)
		m.ClearPrefix()
		if err != nil {
			return fmt.Errorf("warm up inference: %w", err)
		}
		fmt.Fprintf(os.Stderr, "预热完成 · %.2fs\n", time.Since(warmStart).Seconds())
	}
	fmt.Fprintf(os.Stderr, "模型已就绪 · %.2fs\n", time.Since(start).Seconds())
	if command == "serve" {
		return serve(addr, m, *limit)
	}
	return interact(os.Stdin, os.Stdout, os.Stderr, m, prompt, *limit)
}

// 整步图和主机解码保持原来的精度。手动深度继续使用支持 1–3 个候选的策略。
func inferenceOptions(profile, policy string, device, whole, mtp bool, depth int) (mixed, gufo bool, err error) {
	if profile != "mixed" && profile != "legacy" {
		return false, false, fmt.Errorf("-profile must be mixed or legacy")
	}
	mixed = profile == "mixed" && device && !whole
	switch policy {
	case "default":
		gufo = mixed && mtp && depth == 0
	case "gufo":
		if !mtp || depth != 0 {
			return false, false, fmt.Errorf("-mtp-policy gufo requires -mtp and -mtp-depth 0")
		}
		gufo = true
	case "auto":
	default:
		return false, false, fmt.Errorf("-mtp-policy must be default, auto or gufo")
	}
	return mixed, gufo, nil
}

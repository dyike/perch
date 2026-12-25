//go:build hip && linux && amd64

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

func runQwen4(command string, args []string) error {
	if len(args) > 0 && args[0] == flashModelName {
		return runFlashNext(command, args[1:])
	}
	if len(args) == 0 || args[0] != modelName {
		return fmt.Errorf("usage: perch %s %s|%s [flags]", command, flashModelName, modelName)
	}
	flags := flag.NewFlagSet(command+" "+modelName, flag.ContinueOnError)
	config := flags.String("config", os.Getenv("PERCH_CONFIG"), "TOML settings file (default perch.toml, none disables)")
	show := flags.Bool("print-config", false, "print resolved settings and exit before loading weights")
	path := os.Getenv("PERCH_QWEN4_DIR")
	if path == "" {
		path = filepath.Join(os.Getenv("HOME"), "gufo/models", modelName, "UD-Q4_K_XL")
	}
	mmproj := flags.String("mmproj", "", "path to matching BF16 vision projector")
	dir := flags.String("dir", path, "directory containing both GGUF shards")
	warmup := flags.Bool("warmup", true, "warm interactive and server inference before reporting readiness")
	halfKV := flags.Bool("kv-f16", false, "store attention keys and values in FP16 (may change generated tokens)")
	verifyGraph := flags.Bool("verify-graph", false, "replay fixed MTP mix and routing kernels as HIP graphs")
	whole := flags.Bool("decode-graph", false, "replay the full ordinary decode step as a HIP graph")
	flash := flags.String("dflash-model", "", "optional Qwen4 DFlash2 Q4_K_M GGUF for mixed GPU decode")
	mtp := flags.Bool("mtp", true, "MTP on ordinary device decode")
	gdnFMA := flags.Bool("gdn-fma", false, "use FP32 fused multiply-add for GDN prefill batches of 512 or more (default on with 128 expert slots, may change generated tokens)")
	narrow := flags.Bool("narrow-projections", false, "use FP16 routing and BF16 index and PLE projections during prefill (default on with 128 expert slots, may change generated tokens)")
	halfOutput := flags.Bool("half-output", false, "use FP16 expert output with 64 expert slots (may change generated tokens)")
	profile := flags.String("profile", "", "compatibility preset for older commands")
	precision := flags.Bool("mixed-precision", true, "enable FP16 / INT8 device prefill")
	chunk := flags.Int("prefill-batch", 4096, "maximum input tokens per prefill batch (1..4096)")
	slots := flags.Int("expert-slots", 128, "expert tile size: 64 or 128 (wide FP16 output, requires mixed precision)")
	policy := flags.String("mtp-policy", "default", "MTP policy: default (greedy with mixed precision and automatic depth), auto or greedy")
	depth := flags.Int("mtp-depth", 0, "MTP candidate limit (0 automatic, 1-3 manual)")
	device := flags.Bool("device-decode", true, "keep decode residuals and KV on GPU")
	ssdTokens := flags.Int("ssd-prefix-tokens", 0, "pin one prefix length instead of automatic checkpoints")
	ssdSize := flags.String("ssd-cache-size", "100GiB", "disk cache capacity including shared blocks and private state")
	ssd := flags.String("ssd-cache", "", "private directory for persistent prefix chunks")
	reuse := flags.Bool("reuse", true, "reuse exact token prefixes")
	window := flags.Int("context", qwen4.MaxContext, "context window including history, prompt and output")
	flags.IntVar(window, "c", qwen4.MaxContext, "alias for -context")
	limit := flags.Int("tokens", qwen4.MaxContext, "maximum generated tokens (default: stop at EOS or context boundary)")
	flags.IntVar(limit, "max-tokens", qwen4.MaxContext, "alias for -tokens")
	flags.IntVar(limit, "n", qwen4.MaxContext, "alias for -tokens")
	batch := 1
	var addr, prompt string
	server := flag.NewFlagSet("serve", flag.ContinueOnError)
	if command == "run" {
		flags.StringVar(&prompt, "prompt", "", "answer once and exit")
	}
	server.IntVar(&batch, "batch-size", 1, "continuous greedy decode slots (2..8), 1 keeps single-request mode")
	server.StringVar(&addr, "addr", "127.0.0.1:8080", "HTTP listen address")
	if command == "serve" {
		server.VisitAll(func(f *flag.Flag) { flags.Var(f.Value, f.Name, f.Usage) })
	}
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	if err := applyConfig(flags, server, command, *config); err != nil {
		return err
	}
	supported := qwen4.MaxContext
	if *whole || !*device {
		supported = compute.QwenDenseContext
	} else if *flash != "" {
		supported = compute.QwenDFlashContext
	}
	supplied := map[string]bool{}
	flags.Visit(func(f *flag.Flag) { supplied[configKey(f.Name)] = true })
	if !supplied["context"] {
		*window = supported
	}
	if *window < 1 || *window > supported {
		return fmt.Errorf("context must be between 1 and %d tokens for this mode", supported)
	}
	if flags.NArg() != 0 || *limit < 1 || *limit > qwen4.MaxContext {
		return fmt.Errorf("expected flags after model name and 1..%d tokens", qwen4.MaxContext)
	}
	// 旧的整步图和主机解码命令继续可用，显式要求冲突选项时才报错。
	if batch < 1 || batch > 8 || batch > 1 && (*whole || !*device) {
		return fmt.Errorf("-batch-size requires 1..8 and batched mode needs device decode without graphs")
	}
	if (*whole || !*device || batch > 1) && !supplied["mtp"] {
		*mtp = false
	}
	ssdBytes, err := parseSSDSize(*ssdSize)
	if err != nil {
		return err
	}
	if *ssdTokens != 0 && *ssd == "" {
		return fmt.Errorf("-ssd-prefix-tokens requires -ssd-cache")
	}
	if *ssd != "" && batch > 1 {
		return fmt.Errorf("-ssd-cache requires a single session")
	}
	if batch > 1 && *mtp {
		return fmt.Errorf("continuous batching cannot be combined with -mtp")
	}
	if *policy == "gufo" {
		*policy = "greedy"
	}
	// Legacy presets supply defaults only. New configurations set each option directly.
	if *profile != "" && *profile != "gufo" && *profile != "mixed" && *profile != "legacy" {
		return fmt.Errorf("unknown compatibility preset %q", *profile)
	}
	if *profile == "legacy" && !supplied["mixed-precision"] {
		*precision = false
	}
	mixed, greedy, err := inferenceOptions(*precision, *policy, *device, *whole, *mtp, *depth)
	if err != nil {
		return err
	}
	*precision = mixed
	if *chunk < 1 || *chunk > compute.MaxPrefillBatch {
		return fmt.Errorf("-prefill-batch must be between 1 and %d", compute.MaxPrefillBatch)
	}
	if *slots != 64 && *slots != 128 {
		return fmt.Errorf("-expert-slots must be 64 or 128")
	}
	if !mixed || *profile == "mixed" || *profile == "legacy" {
		if !supplied["prefill-batch"] {
			*chunk = 1024
		}
		if !supplied["expert-slots"] || !mixed {
			*slots = 64
		}
	}
	wide := *slots == 128
	if *depth < 0 || *depth > 3 || !*mtp && *depth != 0 {
		return fmt.Errorf("-mtp-depth requires MTP and a value from 0 to 3")
	}
	if *whole && (*mtp || !*device) {
		return fmt.Errorf("-decode-graph requires -device-decode and cannot be combined with -mtp")
	}
	if *mtp && !*device {
		return fmt.Errorf("-mtp requires -device-decode")
	}
	if *flash != "" && (!mixed || !greedy) {
		return fmt.Errorf("-dflash-model requires mixed device decode, automatic depth and default or greedy MTP policy")
	}
	if *verifyGraph && (!*mtp || *depth == 1) {
		return fmt.Errorf("-verify-graph requires multi-row MTP verification")
	}
	if *halfKV && (batch != 1 || *whole || !*device) {
		return fmt.Errorf("-kv-f16 requires single-session device decode without -decode-graph")
	}
	if wide {
		*halfOutput = true
		if !supplied["narrow-projections"] {
			*narrow = true
		}
		if !supplied["gdn-fma"] {
			*gdnFMA = true
		}
	}
	if *show {
		if greedy {
			*policy = "greedy"
		}
		return printConfig(os.Stdout, flags, command)
	}
	start := time.Now()
	fmt.Fprintln(os.Stderr, "Loading", modelName, "· HIP")
	m, err := qwen4.Open(*dir)
	if err != nil {
		return err
	}
	defer m.Close()
	m.MTP, m.MTPDepth, m.GufoMTP = *mtp, *depth, greedy
	if m.MTP {
		if *flash != "" {
			fmt.Fprintln(os.Stderr, "DFlash2 · up to 7 draft tokens per step · Q6_K full vocabulary")
		} else if m.GufoMTP {
			fmt.Fprintln(os.Stderr, "MTP · up to 7 draft tokens per step")
		} else if m.MTPDepth == 0 {
			fmt.Fprintln(os.Stderr, "MTP Auto · up to 3 draft tokens per step")
		} else {
			fmt.Fprintf(os.Stderr, "MTP · up to %d draft tokens per step\n", m.MTPDepth)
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
	p.HalfOutput = *halfOutput
	p.VerifyGraphs = *verifyGraph
	if *verifyGraph {
		fmt.Fprintln(os.Stderr, "MTP verification · HIP mix and routing graphs")
	}
	if *halfKV {
		fmt.Fprintln(os.Stderr, "KV cache · FP16")
		if err := p.EnableHalfKV(); err != nil {
			return err
		}
	}
	if *gdnFMA {
		if err := p.EnableGDNFMA(); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "Prefill · GDN FP32 fused multiply-add")
	}
	if *narrow {
		if err := p.EnableNarrowProjections(); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "Prefill · FP16 router · BF16 index and PLE")
	}
	m.PrefillBatch = *chunk
	m.Gufo043 = mixed && *profile != "mixed" && *profile != "legacy"
	if wide {
		if err := p.EnableGufoPrefill(); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "Prefill · batch %d · %d expert slots", *chunk, *slots)
	if wide {
		fmt.Fprint(os.Stderr, " · FP16 Down · BF16 residuals")
	}
	fmt.Fprintln(os.Stderr)
	if err = m.Prepare(p); err != nil {
		return err
	}
	if mixed {
		if err = m.PrepareMixed(); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "Mixed-Precision Prefill · FP16 / INT8 · Tiled Input and Weight Reuse")
		if *flash == "" && m.MTP {
			if m.Gufo043 && m.GufoMTP {
				fmt.Fprintln(os.Stderr, "Q4_K Draft Head · 98304-token prefix + multilingual request vocabulary")
			} else {
				fmt.Fprintln(os.Stderr, "Q4_K Draft Head · 32768-token vocabulary prefix + Han character lookup")
			}
		}
	} else {
		fmt.Fprintln(os.Stderr, "Legacy Precision Profile")
	}
	if _, err = p.PrepareTiles(m.DenseQ8()); err != nil {
		return err
	}
	// 预载前开启映射，内存不足以同时缓存源文件时允许分段上传。
	if err = p.SetMapped(true); err != nil {
		return err
	}
	if *flash != "" {
		if err = m.EnableDFlash(*flash); err != nil {
			return err
		}
	}
	prepare := p.PrepareExperts
	if *whole {
		fmt.Fprintln(os.Stderr, "Full-Step HIP Graph · IQ4 embeddings require about 11 GiB extra")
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
	if *ssd != "" {
		if err := m.ConfigureSSDCache(*ssd, *ssdTokens, ssdBytes); err != nil {
			return err
		}
		used, checkpoints, blocks, err := m.SSDUsage()
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "SSD prefix cache · %s · %.2f GiB used · %s limit · %d checkpoints · %d KV blocks\n", *ssd, float64(used)/(1<<30), *ssdSize, checkpoints, blocks)
	}
	if *warmup && prompt == "" {
		fmt.Fprintf(os.Stderr, "Weights loaded · %.2fs · Warming up\n", time.Since(start).Seconds())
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
		fmt.Fprintf(os.Stderr, "Warmup complete · %.2fs\n", time.Since(warmStart).Seconds())
	}
	fmt.Fprintf(os.Stderr, "Model ready · %.2fs\n", time.Since(start).Seconds())
	if command == "serve" {
		if batch > 1 {
			b, err := m.NewBatcher(batch)
			if err != nil {
				return err
			}
			defer b.Close()
			fmt.Fprintf(os.Stderr, "Continuous Batching · %d slots · Greedy Decode\n", batch)
			return serve(addr, modelName, b, *limit, *window)
		}
		return serve(addr, modelName, withVision(m, *mmproj, *dir, 2048), *limit, *window)
	}
	return interact(os.Stdin, os.Stdout, os.Stderr, withVision(m, *mmproj, *dir, 2048), prompt, *limit, *window)
}

// 整步图和主机解码保持原来的精度。手动深度继续使用支持 1–3 个候选的策略。
func inferenceOptions(precision bool, policy string, device, whole, mtp bool, depth int) (mixed, greedy bool, err error) {
	mixed = precision && device && !whole
	switch policy {
	case "default":
		greedy = mixed && mtp && depth == 0
	case "gufo", "greedy":
		if !mtp || depth != 0 {
			return false, false, fmt.Errorf("-mtp-policy greedy requires -mtp and -mtp-depth 0")
		}
		greedy = true
	case "auto":
	default:
		return false, false, fmt.Errorf("-mtp-policy must be default, auto or greedy")
	}
	return mixed, greedy, nil
}

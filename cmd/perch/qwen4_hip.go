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
	start := time.Now()
	fmt.Fprintln(os.Stderr, "正在加载", modelName, "· HIP")
	m, err := qwen4.Open(*dir)
	if err != nil {
		return err
	}
	defer m.Close()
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
	if _, err = p.PrepareTiles(m.DenseQ8()); err != nil {
		return err
	}
	_, eager, err := p.PrepareExperts(m.RoutedMatrices(), qwen4.RoutedExpertCount)
	if err != nil {
		return err
	}
	if !eager {
		return fmt.Errorf("expert preload needs more GPU memory, close other model processes and retry")
	}
	if err = p.SetMapped(true); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "模型已就绪 · %.2fs\n", time.Since(start).Seconds())
	if command == "serve" {
		return serve(addr, m, *limit)
	}
	return interact(os.Stdin, os.Stdout, os.Stderr, m, prompt, *limit)
}

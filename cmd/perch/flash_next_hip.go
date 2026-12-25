//go:build hip && linux && amd64

package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

func runFlashNext(command string, args []string) (err error) {
	flags := flag.NewFlagSet(command+" flash-next", flag.ContinueOnError)
	path := os.Getenv("PERCH_FLASH_NEXT_DIR")
	if path == "" {
		path = filepath.Join(os.Getenv("HOME"), "gufo/models/flash-next/UD-Q4_K_XL")
	}
	mmproj := flags.String("mmproj", "", "path to matching BF16 vision projector")
	dir := flags.String("dir", path, "directory containing four Flash-Next UD-Q4_K_XL shards")
	var prompt, file, addr string
	if command == "serve" {
		flags.StringVar(&addr, "addr", "127.0.0.1:8080", "HTTP listen address")
	} else {
		flags.StringVar(&prompt, "prompt", "", "answer once and exit")
		flags.StringVar(&file, "prompt-file", "", "read a single user message from a text file")
	}
	window := flags.Int("context", 32768, "context window including history, input and output")
	flags.IntVar(window, "c", 32768, "alias for -context")
	mixed := flags.Bool("mixed-precision", true, "use FP16 WMMA for prefill projections and grouped experts (may change predictions)")
	router := flags.Bool("router-f16", false, "screen experts in FP16 and rescore candidates in FP32 (requires mixed precision, may change routing)")
	gufo := flags.Bool("gufo-prefill", false, "use FP16 routed and FP32 shared expert outputs with fused residual updates (may reduce long-context retrieval accuracy)")
	halfOutput := flags.Bool("half-output", false, "store grouped expert outputs in FP16 before mixing (requires mixed precision, may reduce long-context retrieval accuracy)")
	halfKV := flags.Bool("kv-f16", false, "store attention keys and values in FP16 (may change generated tokens)")
	mtp := flags.Bool("mtp", true, "use shared Q8 prediction when available (-mtp=false disables it)")
	depth := flags.Int("mtp-depth", 7, "MTP draft limit (1-7, 0 for adaptive depth)")
	mtpPath := flags.String("mtp-model", os.Getenv("PERCH_FLASH_NEXT_MTP"), "path to shared Flash-Next MTP GGUF")
	limit := flags.Int("tokens", compute.FlashNextContext, "maximum generated tokens per turn")
	flags.IntVar(limit, "n", *limit, "alias for -tokens")
	flags.IntVar(limit, "max-tokens", *limit, "alias for -tokens")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *limit < 1 || *window < 1 || *window > compute.FlashNextContext {
		return fmt.Errorf("invalid arguments for %s flash-next (see -help)", command)
	}
	supplied := map[string]bool{}
	flags.Visit(func(f *flag.Flag) { supplied[f.Name] = true })
	depthSet := supplied["mtp-depth"]
	mtpSet := supplied["mtp"] || supplied["mtp-model"]
	if *depth < 0 || *depth >= compute.FlashNextVerifyRows || !*mtp && depthSet {
		return errors.New("-mtp-depth must be 0 to 7 and cannot be used with -mtp=false")
	}
	if *router && !*mixed {
		return errors.New("-router-f16 requires -mixed-precision")
	}
	if *gufo && (!*mixed || *halfOutput) {
		return errors.New("-gufo-prefill requires -mixed-precision and conflicts with -half-output")
	}
	if *halfOutput && !*mixed {
		return errors.New("-half-output requires -mixed-precision")
	}
	if supplied["prompt"] && supplied["prompt-file"] {
		return errors.New("choose either -prompt or -prompt-file")
	}
	if supplied["prompt-file"] {
		data, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		prompt = string(data)
	}
	if (supplied["prompt-file"] || supplied["prompt"]) && strings.TrimSpace(prompt) == "" {
		return errors.New("empty Flash-Next prompt")
	}
	begin := time.Now()
	w, err := qwen4.OpenFlashNext(*dir)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	// Keep the one-shot CLI memory footprint and output limit for scripts.
	if prompt != "" {
		if !supplied["tokens"] && !supplied["max-tokens"] && !supplied["n"] {
			*limit = 128
		}
		if !supplied["context"] && !supplied["c"] {
			ids, err := w.UserPrompt(prompt)
			if err != nil {
				return err
			}
			if *limit > compute.FlashNextContext-len(ids) {
				return fmt.Errorf("prompt (%d tokens) and generation must fit %d tokens", len(ids), compute.FlashNextContext)
			}
			*window = len(ids) + *limit
		}
	}
	var predictor *qwen4.FlashNextMTP
	if *mtp {
		optional := !mtpSet && !depthSet && *mtpPath == ""
		if *mtpPath == "" {
			*mtpPath = filepath.Join(filepath.Dir(filepath.Clean(*dir)), "MTP", "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf")
		}
		predictor, err = qwen4.OpenFlashNextMTP(*mtpPath)
		if optional && errors.Is(err, os.ErrNotExist) {
			fmt.Fprintf(os.Stderr, "MTP weights missing at %s, using single-token decoding\n", *mtpPath)
		} else if err != nil {
			return err
		} else {
			defer func() { err = errors.Join(err, predictor.Close()) }()
		}
	}
	gpu, err := hip.OpenPacked("build/quant.hsaco")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, gpu.Close()) }()
	gpu.WMMA = *mixed
	gpu.FlashRouterFP16 = *router
	gpu.HalfOutput = *halfOutput
	if *gufo {
		if err := gpu.SetFlashNextGufo(true); err != nil {
			return err
		}
	}
	if *halfKV {
		gpu.TiledKV = true
		if err := gpu.EnableHalfKV(); err != nil {
			return err
		}
	}
	if err := gpu.SetMapped(true); err != nil {
		return err
	}
	s, err := w.NewSessionWithContext(gpu, *window)
	if err != nil {
		return err
	}
	if predictor != nil {
		if err := s.EnableMTP(predictor); err != nil {
			return err
		}
		if err := s.SetMTPDepth(*depth); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "Flash-Next ready · %.2fs · context %d · MTP %t\n", time.Since(begin).Seconds(), *window, predictor != nil)
	if command == "serve" {
		return serve(addr, flashModelName, withVision(s, *mmproj, *dir, 2560), *limit, *window)
	}
	return interact(os.Stdin, os.Stdout, os.Stderr, withVision(s, *mmproj, *dir, 2560), prompt, *limit, *window)
}

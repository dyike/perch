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

func runFlashNext(args []string) (err error) {
	flags := flag.NewFlagSet("run flash-next", flag.ContinueOnError)
	path := os.Getenv("PERCH_FLASH_NEXT_DIR")
	if path == "" {
		path = filepath.Join(os.Getenv("HOME"), "gufo/models/flash-next/UD-Q4_K_XL")
	}
	dir := flags.String("dir", path, "directory containing four Flash-Next UD-Q4_K_XL shards")
	prompt := flags.String("prompt", "", "single user message, thinking disabled")
	file := flags.String("prompt-file", "", "read a single user message from a text file")
	mixed := flags.Bool("mixed-precision", true, "use FP16 WMMA for prefill projections and grouped experts (may change predictions)")
	router := flags.Bool("router-f16", false, "screen experts in FP16 and rescore candidates in FP32 (requires mixed precision, may change routing)")
	gufo := flags.Bool("gufo-prefill", false, "use FP16 routed and FP32 shared expert outputs with fused residual updates (may reduce long-context retrieval accuracy)")
	halfOutput := flags.Bool("half-output", false, "store grouped expert outputs in FP16 before mixing (requires mixed precision, may reduce long-context retrieval accuracy)")
	halfKV := flags.Bool("kv-f16", false, "store attention keys and values in FP16 (may change generated tokens)")
	mtp := flags.Bool("mtp", true, "use shared Q8 prediction when available (-mtp=false disables it)")
	depth := flags.Int("mtp-depth", 7, "MTP draft limit (1-7, 0 for adaptive depth)")
	mtpPath := flags.String("mtp-model", os.Getenv("PERCH_FLASH_NEXT_MTP"), "path to shared Flash-Next MTP GGUF")
	limit := flags.Int("tokens", 128, "maximum generated tokens")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || (*prompt == "") == (*file == "") || *limit < 1 {
		return errors.New("usage: perch run flash-next (-prompt TEXT | -prompt-file PATH) [-tokens N] [-dir DIR] [-mixed-precision=false] [-router-f16] [-half-output | -gufo-prefill] [-kv-f16] [-mtp=false] [-mtp-model PATH] [-mtp-depth 0..7]")
	}
	var depthSet, mtpSet bool
	flags.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "mtp", "mtp-model":
			mtpSet = true
		case "mtp-depth":
			depthSet = true
		}
	})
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
	if *file != "" {
		data, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		*prompt = string(data)
	}
	if strings.TrimSpace(*prompt) == "" {
		return errors.New("empty Flash-Next prompt")
	}
	begin := time.Now()
	w, err := qwen4.OpenFlashNext(*dir)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	ids, err := w.UserPrompt(*prompt)
	if err != nil {
		return err
	}
	if *limit > compute.FlashNextContext-len(ids) {
		return fmt.Errorf("prompt (%d tokens) and generation must fit %d tokens", len(ids), compute.FlashNextContext)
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
	s, err := w.NewSessionWithContext(gpu, len(ids)+*limit)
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
	start := time.Now()
	next, err := s.Next(true, ids)
	if err != nil {
		return err
	}
	first := time.Now()
	out := make([]int, 0, *limit)
	pending := []int{next}
	for len(out) < *limit {
		if len(pending) == 0 {
			if predictor != nil {
				pending, err = s.StepMTP()
			} else {
				next, err = s.Next(false, out[len(out)-1:])
				pending = []int{next}
			}
			if err != nil {
				return err
			}
		}
		id := pending[0]
		pending = pending[1:]
		if id == 248044 || id == 248046 {
			break
		}
		out = append(out, id)
	}
	elapsed := time.Since(first)
	fmt.Println(w.Decode(out))
	fmt.Fprintf(os.Stderr, "load=%v prompt=%d first=%v output=%d", start.Sub(begin), len(ids), first.Sub(start), len(out))
	if len(out) > 1 {
		steps := len(out) - 1
		if len(out) < *limit {
			steps++
		}
		fmt.Fprintf(os.Stderr, " decode=%.2f tok/s", float64(steps)/elapsed.Seconds())
	}
	if predictor != nil {
		fmt.Fprintf(os.Stderr, " mtp-depth=%d", *depth)
	} else {
		fmt.Fprint(os.Stderr, " mtp=off")
	}
	fmt.Fprintln(os.Stderr)
	return nil
}

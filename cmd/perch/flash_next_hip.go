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
	halfKV := flags.Bool("kv-f16", false, "store attention keys and values in FP16 (may change generated tokens)")
	limit := flags.Int("tokens", 128, "maximum generated tokens")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || (*prompt == "") == (*file == "") || *limit < 1 {
		return errors.New("usage: perch run flash-next (-prompt TEXT | -prompt-file PATH) [-tokens N] [-dir DIR] [-mixed-precision=false] [-kv-f16]")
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
	gpu, err := hip.OpenPacked("build/quant.hsaco")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, gpu.Close()) }()
	gpu.WMMA = *mixed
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
	start := time.Now()
	next, err := s.Next(true, ids)
	if err != nil {
		return err
	}
	first := time.Now()
	out := make([]int, 0, *limit)
	for next != 248044 && next != 248046 {
		out = append(out, next)
		if len(out) == *limit {
			break
		}
		next, err = s.Next(false, []int{next})
		if err != nil {
			return err
		}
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
	fmt.Fprintln(os.Stderr)
	return nil
}

package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/dyike/perch/internal/device"
	"github.com/dyike/perch/internal/engine"
	"github.com/dyike/perch/internal/model"
	"github.com/dyike/perch/internal/weights"
)

func main() {
	if len(os.Args) >= 3 && (os.Args[1] == "run" || os.Args[1] == "serve") && (os.Args[2] == asrName || os.Args[2] == ttsName) {
		if err := runSpeech(os.Args[1], os.Args[2], os.Args[3:]); err != nil && !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && (os.Args[1] == "serve" || (os.Args[1] == "run" && len(os.Args) > 2 && !strings.HasPrefix(os.Args[2], "-"))) {
		if err := runQwen4(os.Args[1], os.Args[2:]); err != nil && !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && (os.Args[1] == "chat" || os.Args[1] == "tokenize") {
		if err := runText(os.Stdout, os.Args[1], os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && (os.Args[1] == "attention" || os.Args[1] == "block" || os.Args[1] == "predict") {
		if err := runLayer(os.Stdout, os.Args[1], os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "qkv" {
		if err := project(os.Stdout, os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) < 2 || os.Args[1] != "run" {
		fmt.Fprintln(os.Stderr, "usage: perch run qwen4-35b-a3b [-prompt TEXT] [-tokens N]\n       perch run flash-next [-prompt TEXT] [-tokens N]\n       perch serve flash-next|qwen4-35b-a3b [-addr HOST:PORT]\n       perch run -model FILE -prompt TEXT [-tokens N]\n       perch qkv -model DIR [-token ID] [-backend cpu|hip]\n       perch attention -model DIR -ids 0,1,2 [-head N] [-backend cpu|hip]\n       perch block -model DIR -ids 0,1,2 [-backend cpu|hip]\n       perch predict -model DIR -ids 0,1,2 [-tokens N] [-backend cpu|hip]\n       perch tokenize -model DIR -prompt TEXT\n       perch chat -model DIR -prompt TEXT [-tokens N] [-backend cpu|hip]")
		os.Exit(2)
	}
	flags := flag.NewFlagSet("run", flag.ExitOnError)
	path := flags.String("model", "", "tiny model JSON file")
	prompt := flags.String("prompt", "", "initial text")
	count := flags.Int("tokens", 8, "number of new tokens")
	scores := flags.Bool("scores", false, "print next-token scores in vocabulary order to stderr")
	cache := flags.Bool("kv-cache", true, "reuse transformer keys and values across tokens")
	backend := flags.String("backend", "cpu", "matrix-vector backend: cpu or hip")
	flags.Parse(os.Args[2:])
	if *path == "" || *count < 0 || flags.NArg() != 0 {
		flags.Usage()
		os.Exit(2)
	}
	var trace io.Writer
	if *scores {
		trace = os.Stderr
	}
	if err := generate(os.Stdout, trace, *path, *prompt, *count, *cache, *backend); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func generate(out, trace io.Writer, path, prompt string, count int, useKVCache bool, name string) (err error) {
	backend, err := device.Open(name)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, backend.Close()) }()
	f, err := weights.Load(path)
	if err != nil {
		return err
	}
	var predictor model.Predictor
	if t := f.Transformer; t != nil {
		err = backend.Prepare(t.Query, t.Key, t.Value, t.Up, t.Down, t.Output)
		predictor = model.Transformer{Weights: t, Backend: backend}
	} else {
		err = backend.Prepare(f.Matrix)
		predictor = model.Bigram{Weights: f, Backend: backend}
	}
	if err != nil {
		return err
	}
	s, err := engine.NewSession(predictor, f.Vocabulary, prompt, useKVCache)
	if err != nil {
		return err
	}
	for range count {
		token, scores, err := s.Next()
		if err != nil {
			return err
		}
		if trace != nil {
			if _, err := fmt.Fprintf(trace, "%s %v -> %c\n", f.Vocabulary, scores, token); err != nil {
				return err
			}
		}
		if _, err := fmt.Fprintf(out, "%c", token); err != nil {
			return err
		}
	}
	_, err = fmt.Fprintln(out)
	return err
}

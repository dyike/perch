package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/dyike/perch/internal/compute/cpu"
	"github.com/dyike/perch/internal/engine"
	"github.com/dyike/perch/internal/model"
	"github.com/dyike/perch/internal/weights"
)

func main() {
	if len(os.Args) < 2 || os.Args[1] != "run" {
		fmt.Fprintln(os.Stderr, "usage: perch run -model FILE -prompt TEXT [-tokens N]")
		os.Exit(2)
	}
	flags := flag.NewFlagSet("run", flag.ExitOnError)
	path := flags.String("model", "", "tiny model JSON file")
	prompt := flags.String("prompt", "", "initial text")
	count := flags.Int("tokens", 8, "number of new tokens")
	scores := flags.Bool("scores", false, "print next-token scores in vocabulary order to stderr")
	cache := flags.Bool("kv-cache", true, "reuse transformer keys and values across tokens")
	flags.Parse(os.Args[2:])
	if *path == "" || *count < 0 || flags.NArg() != 0 {
		flags.Usage()
		os.Exit(2)
	}
	var trace io.Writer
	if *scores {
		trace = os.Stderr
	}
	if err := generate(os.Stdout, trace, *path, *prompt, *count, *cache); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func generate(out, trace io.Writer, path, prompt string, count int, useKVCache bool) error {
	f, err := weights.Load(path)
	if err != nil {
		return err
	}
	var predictor model.Predictor = model.Bigram{Weights: f, Backend: cpu.Backend{}}
	if f.Transformer != nil {
		predictor = model.Transformer{Weights: f.Transformer, Backend: cpu.Backend{}}
	}
	s, err := engine.NewSession(predictor, f.Vocabulary, prompt, useKVCache)
	if err != nil {
		return err
	}
	for range count {
		token, scores := s.Next()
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

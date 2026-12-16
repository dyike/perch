package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/dyike/perch/internal/device"
	"github.com/dyike/perch/internal/model/qwen"
)

func runLayer(out io.Writer, command string, args []string) (err error) {
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	dir := flags.String("model", "", "Qwen2 model directory")
	ids := flags.String("ids", "", "comma-separated token IDs")
	backend := flags.String("backend", "cpu", "matrix-vector backend: cpu or hip")
	var head, count int
	if command == "predict" {
		flags.IntVar(&count, "tokens", 1, "number of tokens to predict")
	}
	if command == "attention" {
		flags.IntVar(&head, "head", 0, "query head to trace")
	}
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dir == "" || *ids == "" || flags.NArg() != 0 {
		return fmt.Errorf("usage: perch %s -model DIR -ids 0,1,2 [-backend cpu|hip]", command)
	}
	var tokens []int
	for part := range strings.SplitSeq(*ids, ",") {
		id, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil || id < 0 {
			return fmt.Errorf("invalid token ID %q", part)
		}
		tokens = append(tokens, id)
	}
	d, err := device.Open(*backend)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, d.Close()) }()
	if command == "predict" {
		if count <= 0 {
			return fmt.Errorf("-tokens must be positive")
		}
		m, err := qwen.Load(d, *dir)
		if err != nil {
			return err
		}
		session := m.NewSession()
		for i := range count {
			scores, err := session.Advance(tokens)
			if err != nil {
				return err
			}
			best, err := qwen.Greedy(scores)
			if err != nil {
				return err
			}
			if _, err := fmt.Fprintf(out, "step=%d token=%d logit=%.8g\n", i+1, best, scores[best]); err != nil {
				return err
			}
			if best == m.EndToken() {
				break
			}
			tokens = []int{best}
		}
		return nil
	}
	if command == "block" {
		rows, err := qwen.Block(d, *dir, tokens)
		if err != nil {
			return err
		}
		for i, x := range rows {
			if _, err := fmt.Fprintf(out, "position=%d token=%d hidden[%d] %.7g\n", i, tokens[i], len(x), x[:min(len(x), 5)]); err != nil {
				return err
			}
		}
		return nil
	}
	v, err := qwen.Attention(d, *dir, tokens, head)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "position=%d query_head=%d kv_head=%d weights=%.7g\nhidden[%d] %.7g\n", len(tokens)-1, head, v.KVHead, v.Scores, len(v.Hidden), v.Hidden[:min(5, len(v.Hidden))])
	return err
}

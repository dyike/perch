package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/dyike/perch/internal/device"
	"github.com/dyike/perch/internal/model/qwen"
)

func project(out io.Writer, args []string) (err error) {
	flags := flag.NewFlagSet("qkv", flag.ContinueOnError)
	dir := flags.String("model", "", "Qwen2 model directory")
	token := flags.Int("token", 0, "token ID")
	backend := flags.String("backend", "cpu", "matrix-vector backend: cpu or hip")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dir == "" || flags.NArg() != 0 {
		return fmt.Errorf("usage: perch qkv -model DIR [-token ID] [-backend cpu|hip]")
	}
	d, err := device.Open(*backend)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, d.Close()) }()
	v, err := qwen.Project(d, *dir, *token)
	if err != nil {
		return err
	}
	for i, x := range [][]float32{v.Q, v.K, v.V} {
		if _, err := fmt.Fprintf(out, "%c[%d] %.7g\n", "QKV"[i], len(x), x[:min(5, len(x))]); err != nil {
			return err
		}
	}
	return nil
}

//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
)

func TestDense27MTP(t *testing.T) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	if path == "" {
		t.Skip("set PERCH_QWEN38_GGUF")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	w, err := OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	p.WMMA = true
	s, err := w.NewSession(p, 512)
	check(err)
	if _, err := s.StepMTP(1); err == nil {
		t.Fatal("uninitialized MTP")
	}
	run := func(ids []int, depth, limit int) []int {
		begin := time.Now()
		var id int
		var err error
		if depth == 0 {
			id, err = s.Next(true, ids)
		} else {
			id, err = s.PrefillMTP(ids)
		}
		check(err)
		out := []int{id}
		start := time.Now()
		steps := 0
		for len(out) < limit && out[len(out)-1] != 248046 {
			var tokens []int
			if depth == 0 {
				id, err = s.Next(false, []int{out[len(out)-1]})
				tokens = []int{id}
			} else {
				tokens, err = s.StepMTP(depth)
			}
			check(err)
			steps++
			if i := slices.Index(tokens, 248046); i >= 0 {
				tokens = tokens[:i+1]
			}
			out = append(out, tokens[:min(limit-len(out), len(tokens))]...)
		}
		elapsed := time.Since(start)
		if limit == 128 {
			if len(out) != 128 {
				t.Fatal("short benchmark")
			}
			fmt.Printf("GEN27,%d,%d,%d,%.3f,%.3f,%d\n", depth, len(ids), len(out), start.Sub(begin).Seconds()*1e3, float64(len(out)-1)/elapsed.Seconds(), steps)
			t.Logf("depth=%d steps=%d span=%v tps=%.3f text=%q", depth, steps, elapsed, float64(len(out)-1)/elapsed.Seconds(), w.Decode(out))
		}
		return out
	}
	ids, err := w.UserPrompt("只回答数字，17+25等于几？")
	check(err)
	for depth := 1; depth <= 3; depth++ {
		got := run(ids, depth, 12)
		if got[len(got)-1] != 248046 || w.Decode(got[:len(got)-1]) != "42" {
			t.Fatalf("depth %d: %v", depth, got)
		}
	}
	if os.Getenv("PERCH_DENSE_BENCH") != "" {
		for i := range 3 {
			ids, err := w.UserPrompt(fmt.Sprintf("%d号测试。请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。", i))
			check(err)
			var a, b []int
			if i%2 == 0 {
				a = run(ids, 0, 128)
				b = run(ids, 3, 128)
			} else {
				b = run(ids, 3, 128)
				a = run(ids, 0, 128)
			}
			count := 0
			for count < len(a) && a[count] == b[count] {
				count++
			}
			t.Logf("common prefix=%d", count)
		}
	}
	if os.Getenv("PERCH_DENSE_TASKS") != "" {
		for _, task := range dense27Arithmetic {
			ids, err := w.UserPrompt("只输出最终的阿拉伯数字，不要解释。" + task[0] + "=?")
			check(err)
			got := run(ids, 3, 16)
			if got[len(got)-1] != 248046 || w.Decode(got[:len(got)-1]) != task[1] {
				t.Errorf("%s got %v", task[0], got)
			}
		}
	}

	// Compare draft-only changes with a full FP32 predictor block on
	// identical target states. A subsequent single query checks its KV.
	prompt := slices.Repeat(ids, 257/len(ids)+1)[:257]
	_, err = s.PrefillMTP(prompt)
	check(err)

	// Verify every logit for four real hidden rows, including the last
	// vocabulary group, against the original one-row-per-wave projection.
	head := w.file.matrix("output")
	input := s.draft.hidden[:4*dense27Width]
	wantLogits, gotLogits := make([]float32, 4*head.Rows), make([]float32, 4*head.Rows)
	p.DisableShortMM = true
	check(p.Dense(head, input, wantLogits))
	p.DisableShortMM = false
	check(p.Dense(head, input, gotLogits))
	for i, v := range gotLogits {
		if math.Float32bits(v) != math.Float32bits(wantLogits[i]) {
			t.Fatalf("verification logits differ at token %d row %d", i/head.Rows, i%head.Rows)
		}
	}

	predict := func(wmma bool) [][]float32 {
		p.WMMA = wmma
		d := s.draft
		_, last, err := s.predict(0, d.ids, d.hidden)
		check(err)
		_, next, err := s.predict(len(prompt), ids[:1], d.hidden[:dense27Width])
		check(err)
		return [][]float32{last, next}
	}
	ref, fast := predict(false), predict(true)
	for i, row := range ref {
		var diff, sum float64
		for j, v := range row {
			d := float64(fast[i][j]) - float64(v)
			diff += d * d
			sum += float64(v) * float64(v)
		}
		rel := math.Sqrt(diff / sum)
		t.Logf("draft row=%d relative L2=%.6g", i, rel)
		if !(rel < 0.01) {
			t.Fatal("draft hidden state mismatch")
		}
	}

	// Force a rejection at each slot with the same arithmetic for single
	// and batched rows. Compare the next hidden state, not just its argmax.
	p.WMMA = false
	seed := ids[:5]
	start, err := s.PrefillMTP(seed)
	check(err)
	chain := []int{start}
	var reference [][]float32
	for i := 0; i < 5; i++ {
		check(s.embed(chain[i : i+1]))
		h := make([]float32, dense27Width)
		id, err := s.draft.gpu.GreedyHidden(false, s.buf, h)
		check(err)
		reference = append(reference, h)
		chain = append(chain, id)
	}
	for _, mapped := range []bool{false, true} {
		check(p.SetMapped(mapped))
		for keep := 1; keep <= 4; keep++ {
			_, err := s.PrefillMTP(seed)
			check(err)
			input := slices.Clone(chain[:4])
			if keep < 4 {
				input[keep] = (input[keep] + 1) % s.embedding.Rows
			}
			check(s.embed(input))
			got, err := s.draft.gpu.Verify(s.buf, make([]float32, len(s.buf)), input[1:])
			check(err)
			if !slices.Equal(got, chain[1:keep+1]) {
				t.Fatalf("keep=%d got %v want %v", keep, got, chain[1:keep+1])
			}
			check(s.embed(chain[keep : keep+1]))
			h := make([]float32, dense27Width)
			id, err := s.draft.gpu.GreedyHidden(false, s.buf, h)
			check(err)
			if id != chain[keep+1] || !slices.Equal(h, reference[keep]) {
				t.Errorf("mapped=%t keep=%d next=%d want=%d hidden equal=%t", mapped, keep, id, chain[keep+1], slices.Equal(h, reference[keep]))
			}
		}
	}
}

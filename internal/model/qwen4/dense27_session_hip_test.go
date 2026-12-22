//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
)

func TestDense27Session(t *testing.T) {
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
	p.WMMA = os.Getenv("PERCH_DENSE_FP32") == ""
	s, err := w.NewSession(p, 512)
	check(err)
	if os.Getenv("PERCH_DENSE_PREFILL_AB") != "" {
		if !p.WMMA {
			t.Fatal("enable WMMA for prefill A/B")
		}
		ids, err := w.UserPrompt("1号测试。请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。")
		check(err)
		for _, n := range []int{8, len(ids), 128} {
			x := slices.Repeat(ids, (n+len(ids)-1)/len(ids))[:n]
			for r := range 4 {
				for j := range 2 {
					p.DisableDensePanel = (r+j)%2 == 0
					start := time.Now()
					id, err := s.Next(true, x)
					check(err)
					t.Logf("panel=%t n=%d run=%d ms=%.3f token=%d", !p.DisableDensePanel, n, r, float64(time.Since(start))/1e6, id)
				}
			}
		}
		p.DisableDensePanel = false
	}
	generate := func(text string, limit int) []int {
		t.Helper()
		ids, err := w.UserPrompt(text)
		check(err)
		start := time.Now()
		id, err := s.Next(true, ids)
		check(err)
		first := time.Now()
		var out []int
		for len(out) < limit && id != 248046 {
			out = append(out, id)
			if len(out) == limit {
				break
			}
			id, err = s.Next(false, []int{id})
			check(err)
		}
		elapsed := time.Since(first)
		if limit == 128 && len(out) != limit {
			t.Fatalf("incomplete benchmark: %d tokens", len(out))
		}
		answer := w.Decode(out)
		t.Logf("iq4mv=%t kmv=%t prompt=%d first=%v generated=%d span=%v text=%q", !p.DisableIQ4MV, !p.DisableDenseK, len(ids), first.Sub(start), len(out), elapsed, answer)
		return out
	}
	gen := func(text string, limit int) string { return w.Decode(generate(text, limit)) }
	if got := gen("只回答数字，17+25等于几？", 12); got != "42" {
		t.Fatal("unexpected answer", got)
	}
	ids, err := w.UserPrompt("只回答数字，17+25等于几？")
	check(err)
	_, err = s.Next(true, ids[:16])
	check(err)
	id, err := s.Next(false, ids[16:])
	check(err)
	second, err := s.Next(false, []int{id})
	check(err)
	if w.Decode([]int{id, second}) != "42" {
		t.Fatal("split prompt changed answer", id, second)
	}
	if os.Getenv("PERCH_DENSE_BENCH") != "" {
		for i := range 3 {
			prompt := fmt.Sprintf("%d号测试。请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。", i)
			var disable *bool
			switch os.Getenv("PERCH_DENSE_AB") {
			case "k":
				disable = &p.DisableDenseK
			case "":
				generate(prompt, 128)
				continue
			default:
				disable = &p.DisableIQ4MV
			}
			*disable = i%2 == 0
			a := generate(prompt, 128)
			*disable = !*disable
			b := generate(prompt, 128)
			*disable = false
			if !slices.Equal(a, b) {
				t.Fatalf("dense decode changed token IDs for prompt %d", i)
			}
		}
	}
	if os.Getenv("PERCH_DENSE_TASKS") != "" {
		for _, task := range dense27Arithmetic {
			answer := gen("只输出最终的阿拉伯数字，不要解释。"+task[0]+"=?", 16)
			if answer != task[1] {
				t.Errorf("%s got %q want %s", task[0], answer, task[1])
			}
		}
	}
}

var dense27Arithmetic = [][2]string{
	{"90+72", "162"}, {"135-45", "90"}, {"37+86", "123"}, {"47*18", "846"}, {"83+69", "152"},
	{"163-74", "89"}, {"98+125", "223"}, {"24*17", "408"}, {"126+96", "222"}, {"254-89", "165"},
}

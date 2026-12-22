//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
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
	gen := func(text string, limit int) string {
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
		t.Logf("prompt=%d first=%v generated=%d span=%v text=%q", len(ids), first.Sub(start), len(out), elapsed, answer)
		return answer
	}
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
			gen(fmt.Sprintf("%d号测试。请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。", i), 128)
		}
	}
	if os.Getenv("PERCH_DENSE_TASKS") != "" {
		for _, task := range [][2]string{
			{"90+72", "162"}, {"135-45", "90"}, {"37+86", "123"}, {"47*18", "846"}, {"83+69", "152"},
			{"163-74", "89"}, {"98+125", "223"}, {"24*17", "408"}, {"126+96", "222"}, {"254-89", "165"},
		} {
			answer := gen("只输出最终的阿拉伯数字，不要解释。"+task[0]+"=?", 16)
			if answer != task[1] {
				t.Errorf("%s got %q want %s", task[0], answer, task[1])
			}
		}
	}
}

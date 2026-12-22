//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
)

func TestDense27Long(t *testing.T) {
	path, sizes := os.Getenv("PERCH_QWEN38_GGUF"), os.Getenv("PERCH_DENSE_LENGTHS")
	if path == "" || sizes == "" {
		t.Skip("set PERCH_QWEN38_GGUF and PERCH_DENSE_LENGTHS")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	const limit = 64
	w, err := OpenDense27(path)
	check(err)
	defer w.Close()
	prompt, err := w.UserPrompt("请阅读以下资料。\n请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。")
	check(err)
	filler, err := w.file.Encode("推理过程中，模型先处理输入并保存注意力的键和值。生成阶段每次使用已有的上下文，计算下一个词元的概率。\n")
	check(err)
	var prompts [][]int
	capacity := 0
	cases := strings.Split(sizes, ",")
	for _, v := range cases {
		var ids []int
		if v == "lookup" {
			var b strings.Builder
			b.WriteString("阅读以下清单，最后按要求回答。\n")
			for i := 1; i <= 320; i++ {
				fmt.Fprintf(&b, "第%d号记录，编号%04d。\n", i, (i*7717+341)%10000)
			}
			b.WriteString("请依次列出第17、159、303号记录的编号，只输出用逗号隔开的三个四位数。")
			ids, err = w.UserPrompt(b.String())
			check(err)
		} else {
			n, err := strconv.Atoi(v)
			check(err)
			if n < 128 || n > 262144-limit {
				t.Fatal("bad prompt length")
			}
			// Preserve the chat wrapper and the final question at every length.
			ids = append(ids, prompt[:4]...)
			for len(ids) < n-len(prompt)+4 {
				ids = append(ids, filler...)
			}
			ids = append(ids[:n-len(prompt)+4], prompt[4:]...)
		}
		prompts = append(prompts, ids)
		capacity = max(capacity, len(ids)+limit)
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	p.WMMA = true
	s, err := w.NewSession(p, capacity)
	check(err)
	_, err = s.PrefillMTP(prompt)
	check(err)
	_, err = s.StepMTP(3)
	check(err)
	for index, ids := range prompts {
		n := len(ids)
		t.Logf("start n=%d", n)
		start := time.Now()
		id, err := s.PrefillMTP(ids)
		check(err)
		first := time.Since(start)
		t.Logf("n=%d first=%v prefill=%.2f", n, first, float64(n)/first.Seconds())
		out := []int{id}
		steps := 0
		var second time.Duration
		for len(out) < limit && out[len(out)-1] != 248046 {
			tokens, err := s.StepMTP(3)
			check(err)
			if steps == 0 {
				second = time.Since(start) - first
			}
			steps++
			for _, token := range tokens {
				out = append(out, token)
				if token == 248046 || len(out) == limit {
					break
				}
			}
		}
		span := time.Since(start) - first
		t.Logf("n=%d generated=%d steps=%d firstBatch=%v decode=%.2f text=%q", n, len(out), steps, second, float64(len(out)-1)/span.Seconds(), w.Decode(out))
		if cases[index] == "lookup" && (out[len(out)-1] != 248046 || w.Decode(out[:len(out)-1]) != "1530,7344,8592") {
			t.Errorf("lookup failed: %q", w.Decode(out))
		}
		if len(out) < 2 {
			t.Fatal("no decode")
		}
	}
}

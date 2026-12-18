package qwen4

import (
	"slices"
	"testing"
)

func TestGufoLookup(t *testing.T) {
	// 第一次只匹配到 11 个词。神经预测补出第 12 个后，才允许从历史复制。
	source := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 248046, 16}
	history := append(slices.Clone(source), source[:11]...)
	if got := gufoLookup(history, []int{11}, 7, 3); len(got) != 0 {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{11, 12}, 6, 1); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatal(got)
	}
	history = append(history, 12)
	if got := gufoLookup(history, []int{12}, 2, 3); len(got) != 0 {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{12}, 7, 3); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{12}, 2, 1); !slices.Equal(got, []int{13, 14}) {
		t.Fatal(got)
	}
}

func TestGufoObservations(t *testing.T) {
	var p gufoPolicy
	p.observe(2, 7, 64)
	if !p.rejected[2] || p.rejected[1] || p.hits[3] != 0 || p.misses[3] != 0 || p.retry != 0 {
		t.Fatal(p)
	}
	// 全部接受时，不能把链外的位置记为失败。
	p.observe(3, 3, 64)
	if !p.rejected[2] || p.rejected[3] || p.hits[3] != 0 {
		t.Fatal(p)
	}
	p = gufoPolicy{}
	for range 16 {
		p.observe(0, 1, 64)
	}
	if p.retry != 16 {
		t.Fatal(p)
	}
}

//go:build hip && linux && amd64

package main

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

// 与 TestPrefillComparison 使用完全相同的 ID。服务只接收文本，发送前检查往返编码。
func TestGufoPrefill(t *testing.T) {
	prompt := os.Getenv("PERCH_GUFO_PROMPT")
	if prompt == "" {
		t.Skip("run scripts/test-gufo-prefill")
	}
	m, err := qwen4.Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	base, err := m.Encode(prompt)
	if err != nil || len(base) != 256 {
		t.Fatal(len(base), err)
	}
	ids := slices.Repeat(base, 16)
	sizes := []int{64, 128, 256, 4096}
	profile := os.Getenv("PERCH_GUFO_PROFILE") == "1"
	if profile {
		sizes = []int{4096}
	}
	for _, n := range sizes {
		text := m.Decode(ids[:n])
		got, err := m.Encode(text)
		if err != nil || !slices.Equal(ids[:n], got) {
			t.Fatalf("round trip %d got %d %v", n, len(got), err)
		}
		rounds := 7
		if n > 256 {
			rounds = 3
		}
		var times []float64
		for i := 0; i <= rounds; i++ {
			count := 1
			if i == 0 && !profile {
				count = 8
			}
			r, err := gufo(text, n, count)
			if err != nil {
				t.Fatalf("input %d run %d: %v", n, i, err)
			}
			if r.Draft != 0 {
				t.Fatal("unexpected speculative decoding")
			}
			if i == 0 {
				continue
			}
			ms := r.Prefill.Seconds() * 1e3
			times = append(times, ms)
			fmt.Printf("GUFO,%d,%d,%.3f,%.2f,%.3f,%q\n", n, i, ms, float64(n)*1000/ms, r.First.Seconds()*1e3, r.Text)
		}
		slices.Sort(times)
		fmt.Printf("MEDIAN,%d,%.3f\n", n, times[rounds/2])
	}
}

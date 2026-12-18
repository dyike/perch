//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 直接使用 run 和 serve 的生产路径，无测试词表代理，无固定文本验证器。
func TestMixedGeneration(t *testing.T) {
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	m.ReusePrefix = true
	all, err := m.Encode(strings.TrimSpace(strings.Repeat(os.Getenv("PERCH_BRIDGE")+" ", 4)))
	if err != nil || len(all) != 256 {
		t.Fatal("run scripts/test-mixed")
	}
	run := func(ids []int, count int, mtp bool) Result {
		t.Helper()
		m.MTP, m.GufoMTP = mtp, mtp
		r, err := m.RunIDs(ids, count)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	gpu := m.gpu.(*hip.Packed)
	compare := os.Getenv("PERCH_COMPARE_TILES") == "1"
	wide := os.Getenv("PERCH_COMPARE_WIDE") == "1"
	gpu.DisableW8A8 = compare
	if wide {
		for _, n := range []int{64, 128, 256} {
			var ref [2]Result
			for j := range ref {
				m.ClearPrefix()
				gpu.DisableW8A8 = j == 0
				ref[j] = run(all[:n], 16, false)
				t.Logf("n=%d baseline=%t %q", n, j == 0, ref[j].Text)
			}
			for i := 0; i <= 7; i++ {
				for _, j := range []int{i % 2, 1 - i%2} {
					gpu.DisableW8A8 = j == 0
					m.ClearPrefix()
					got := run(all[:n], 16, true)
					if got.Cached != 0 || got.Stopped != ref[j].Stopped || !slices.Equal(got.IDs, ref[j].IDs) {
						t.Fatalf("n=%d path=%d got %v want %v", n, j, got.IDs, ref[j].IDs)
					}
					if i > 0 {
						fmt.Printf("WIDE,%d,%d,%d,%t,%.3f,%.3f,%.3f,%d,%d,%d\n", j, n, i, slices.Equal(got.IDs, ref[0].IDs), got.Prefill.Seconds()*1e3, got.First.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.Draft-got.Skipped, got.Accepted, got.Restores)
					}
				}
			}
			// 对齐 Gufo 的单输出历史采样，避免把额外草稿层算进预填充。
			gpu.DisableW8A8 = false
			for i := 0; i <= 7; i++ {
				m.ClearPrefix()
				got := run(all[:n], 1, false)
				if got.Cached != 0 || len(got.IDs) != 1 || got.IDs[0] != ref[1].IDs[0] {
					t.Fatalf("n=%d unexpected first token %v", n, got.IDs)
				}
				if i > 0 {
					fmt.Printf("PREFILL,%d,%d,%.3f,%.3f,%d\n", n, i, got.Prefill.Seconds()*1e3, got.First.Seconds()*1e3, got.IDs[0])
				}
			}
		}
		return
	}
	for _, n := range []int{64, 65, 66, 67, 128, 256} {
		m.ClearPrefix()
		gpu.DisableInt8Tile = compare
		greedy := run(all[:n], 16, false)
		rounds := 3
		if compare && n%8 == 0 {
			rounds = 5
		}
		for i := 0; i <= rounds; i++ {
			layouts := []bool{false}
			if compare {
				layouts = []bool{i%2 == 0, i%2 != 0}
			}
			for _, old := range layouts {
				gpu.DisableInt8Tile = old
				m.ClearPrefix()
				got := run(all[:n], 16, true)
				if got.Cached != 0 || !slices.Equal(got.IDs, greedy.IDs) || got.Stopped != greedy.Stopped {
					t.Fatalf("n=%d old=%t greedy=%v got=%v", n, old, greedy.IDs, got.IDs)
				}
				if i > 0 {
					tag := "MIXED"
					if old {
						tag = "BASE"
					}
					fmt.Printf("%s,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d\n", tag, n, i, got.Prefill.Seconds()*1e3, got.First.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.Draft-got.Skipped, got.Accepted, got.Restores)
				}
			}
		}
		t.Logf("n=%d %q", n, greedy.Text)
	}
	gpu.DisableInt8Tile = false
	var expected []int
	for _, mtp := range []bool{false, true} {
		m.ClearPrefix()
		messages := []Message{{"user", "我的代号是松树。只回复收到。"}}
		prompt, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		first := run(prompt, 32, mtp)
		if !first.Stopped {
			t.Fatal("missing EOS")
		}
		messages = append(messages, Message{"assistant", m.Decode(first.IDs[:len(first.IDs)-1])}, Message{"user", "我的代号是什么？"})
		follow, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		next := run(follow, 32, mtp)
		if next.Cached != len(prompt)+len(first.IDs)-1 || !strings.Contains(next.Text, "松树") {
			t.Fatalf("cached=%d text=%q", next.Cached, next.Text)
		}
		t.Logf("mtp=%t cached=%d text=%q", mtp, next.Cached, next.Text)
		both := append(first.IDs, next.IDs...)
		if mtp && !slices.Equal(expected, both) {
			t.Fatalf("different responses %v %v", expected, both)
		}
		expected = both
	}
}

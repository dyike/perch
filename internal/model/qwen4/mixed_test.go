//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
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
	for _, n := range []int{64, 65, 66, 67, 128, 256} {
		m.ClearPrefix()
		greedy := run(all[:n], 16, false)
		for i := 0; i <= 3; i++ {
			m.ClearPrefix()
			got := run(all[:n], 16, true)
			if got.Cached != 0 || !slices.Equal(got.IDs, greedy.IDs) || got.Stopped != greedy.Stopped {
				t.Fatalf("n=%d greedy=%v got=%v", n, greedy.IDs, got.IDs)
			}
			if i > 0 {
				fmt.Printf("MIXED,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d\n", n, i, got.Prefill.Seconds()*1e3, got.First.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.Draft-got.Skipped, got.Accepted, got.Restores)
			}
		}
		t.Logf("n=%d %q", n, greedy.Text)
	}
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

//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"
)

func TestDFlash(t *testing.T) {
	path := os.Getenv("PERCH_DFLASH_MODEL")
	if path == "" {
		t.Skip("run scripts/test-dflash")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	if err := m.EnableDFlash(path); err != nil {
		t.Fatal(err)
	}
	df := m.flash
	text := os.Getenv("PERCH_CONTEXT_PROMPT")
	p, err := m.Encode(text)
	if err != nil || len(p) != 256 {
		t.Fatal(err, len(p))
	}
	var hits int
	run := func(name string, ids []int, n int) {
		t.Helper()
		m.flash = nil
		m.MTP, m.GufoMTP = false, false
		ref, err := m.RunIDs(ids, n)
		if err != nil {
			t.Fatal(err)
		}
		m.MTP, m.GufoMTP = true, true
		for i := 0; i <= 3; i++ {
			for _, j := range []int{i % 2, 1 - i%2} {
				m.flash = nil
				if j == 1 {
					m.flash = df
				}
				got, err := m.RunIDs(ids, n)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got.IDs, ref.IDs) || got.Stopped != ref.Stopped {
					t.Fatalf("%s flash=%d got %v want %v", name, j, got.IDs, ref.IDs)
				}
				if j == 1 {
					hits += got.Accepted
				}
				if i > 0 {
					fmt.Printf("FLASH,%s,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f\n", name, j, i, len(got.IDs), got.Draft, got.Skipped, got.Accepted, got.Restores, got.Prefill.Seconds()*1e3, got.DraftTime.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds())
				}
			}
		}
	}
	for _, n := range []int{64, 128, 256} {
		run(fmt.Sprint(n), p[:n], 16)
	}
	for _, q := range []struct{ name, prompt string }{{"math", "Count from 1 to 30, separated by commas."}, {"zh", "用三句话介绍西湖。"}, {"code", "Write a Python function to reverse a linked list."}} {
		ids, err := m.ChatIDs([]Message{{"user", q.prompt}})
		if err != nil {
			t.Fatal(err)
		}
		run(q.name, ids, 40)
	}
	if hits == 0 {
		t.Fatal("no DFlash2 proposals accepted")
	}

	// 回滚后保留已确认的前缀，再用下一轮追问验证缓存。
	m.flash, m.ReusePrefix = df, true
	m.ClearPrefix()
	first, err := m.RunIDs(p[:64], 16)
	if err != nil {
		t.Fatal(err)
	}
	next := append(slices.Clone(p[:64]), first.IDs...)
	next = append(next, p[64:70]...)
	cached, err := m.RunIDs(next, 12)
	if err != nil || cached.Cached != 64+len(first.IDs)-1 {
		t.Fatal("DFlash2 cache", cached.Cached, err)
	}
	m.flash, m.MTP, m.GufoMTP = nil, false, false
	m.ClearPrefix()
	ref, err := m.RunIDs(next, 12)
	if err != nil || !slices.Equal(cached.IDs, ref.IDs) || cached.Stopped != ref.Stopped {
		t.Fatal("DFlash2 continuation", cached.IDs, ref.IDs, err)
	}
	t.Logf("DFlash2 cached=%d next=%v", cached.Cached, cached.IDs)
}

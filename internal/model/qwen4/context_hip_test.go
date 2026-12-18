//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestLongContext(t *testing.T) {
	text := os.Getenv("PERCH_CONTEXT_PROMPT")
	if text == "" {
		t.Skip("run scripts/test-context")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	m.ReusePrefix = true
	base, err := m.Encode(text)
	if err != nil || len(base) != 256 {
		t.Fatal("expected 256 tokens", err)
	}
	ids := slices.Repeat(base, 64)
	run := func(n, count, cached int) Result {
		t.Helper()
		r, err := m.RunIDs(ids[:n], count)
		if err != nil {
			t.Fatal(n, err)
		}
		if r.Cached != cached || len(r.IDs) != count {
			t.Fatalf("n=%d cached=%d want=%d ids=%v", n, r.Cached, cached, r.IDs)
		}
		fmt.Printf("CONTEXT,%t,%d,%d,%d,%.2f,%.2f,%d,%d,%q\n", m.MTP, n, count, r.Cached, r.Prefill.Seconds()*1000, r.Decode.Seconds()*1000, r.Accepted, r.Restores, r.Text)
		return r
	}
	m.GufoMTP = true
	run(128, 16, 0)
	m.ClearPrefix()
	prev := 0
	for _, n := range []int{2048, 4096, 8192, 16128} {
		run(n, 1, prev)
		prev = n
	}
	got := run(MaxContext-8, 8, prev)
	m.MTP, m.GufoMTP = false, false
	want := run(MaxContext-8, 8, 0)
	if !slices.Equal(got.IDs, want.IDs) {
		t.Fatal(got.IDs, want.IDs)
	}
	if _, err := m.RunIDs(ids, 3); err == nil {
		t.Fatal("accepted overflow")
	}

	// 检查最末位置能否写入。手动补上最后一个位置，避免与上次生成重用部分历史。
	full := append(slices.Clone(ids[:MaxContext-8]), want.IDs...)
	last, err := m.RunIDs(full, 1)
	if err != nil || last.Cached != MaxContext-1 {
		t.Fatal("last position", last.Cached, err)
	}

	m.MTP, m.GufoMTP = true, true
	note := "The archive access code is ORCHID-729. Remember the access code.\n"
	var lines strings.Builder
	for i := 0; i < 350; i++ {
		fmt.Fprintf(&lines, "Entry %d contains the weather report from station %d.\n", i, i%12)
	}
	question := note + lines.String() + "What is the archive access code? Reply with only the code."
	prompt, err := m.ChatIDs([]Message{{"user", question}})
	if err != nil || len(prompt) < 4096 {
		t.Fatal(len(prompt), err)
	}
	r, err := m.RunIDs(prompt, 16)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("recall length=%d result=%q", len(prompt), r.Text)
	if !strings.Contains(r.Text, "ORCHID-729") {
		t.Fatal("missing access code")
	}
}

// 同一个进程内反复预填充相同的 16K 输入，排除前缀命中和首次访问的影响。
func TestContextThroughput(t *testing.T) {
	if os.Getenv("PERCH_LONG_BENCH") != "1" {
		t.Skip("run scripts/test-context --bench")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal("expected 256 tokens", err)
	}
	const count = 8
	ids := slices.Repeat(base, 64)[:MaxContext-count]
	m.ReusePrefix = true
	var want []int
	for run := 0; run <= 3; run++ {
		for _, mtp := range []bool{run%2 == 0, run%2 != 0} {
			m.ClearPrefix()
			m.MTP, m.GufoMTP = mtp, mtp
			r, err := m.RunIDs(ids, count)
			if err != nil || len(r.IDs) != count || r.Cached != 0 {
				t.Fatal("context benchmark", r.IDs, err)
			}
			if want == nil {
				want = r.IDs
			}
			if !slices.Equal(want, r.IDs) {
				t.Fatal("context outputs differ", want, r.IDs)
			}
			fmt.Printf("LONG,%d,%t,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d\n", run, mtp, len(ids), count, r.Prefill.Seconds()*1e3, r.Decode.Seconds()*1e3, float64(count-1)/r.Decode.Seconds(), r.DraftTime.Seconds()*1e3, r.VerifyTime.Seconds()*1e3, r.Accepted, r.Restores)
		}
	}
}

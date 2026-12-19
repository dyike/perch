//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

func TestDraftPipeline(t *testing.T) {
	m := openMTP(t)
	p := m.gpu.(*hip.Packed)
	// 以真实输出权重行作输入，检查稀疏投影胜出的编号是否正确还原。
	han, err := m.Encode("中文")
	if err != nil || len(han) == 0 || han[0] < 32768 {
		t.Fatalf("Han token %v: %v", han, err)
	}
	x := m.tensors["output.weight"].row(han[0])
	w := m.matrix("output")
	want, err := p.Greedy(w, x)
	if err != nil || want != han[0] {
		t.Fatalf("reference token %d want %d: %v", want, han[0], err)
	}
	for _, anchor := range []int{han[0], 11} {
		got, prob, err := p.DraftToken(w, x, anchor, han)
		if err != nil || got != want || !(prob > 0 && prob <= 1) {
			t.Fatalf("draft token %d want %d, probability %g: %v", got, want, prob, err)
		}
	}
	bridge := os.Getenv("PERCH_BRIDGE")
	ids, err := m.Encode(bridge)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 64 {
		t.Fatal("run scripts/test-draft to supply benchmark prompts")
	}
	s := m.newSession()
	hidden := make(vector, len(ids)*wide)
	for i := range hidden {
		hidden[i] = float32(i*37%1001-500) / 512
	}
	for _, n := range []int{1, 2, 3, 7, 8, 9, 31, 64} {
		p.SplitDraft = true
		_, want, _, err := s.draftInput(hidden[:n*wide], ids[:n], true, false)
		if err != nil {
			t.Fatal(err)
		}
		p.SplitDraft = false
		_, got, _, err := s.draftInput(hidden[:n*wide], ids[:n], true, false)
		if err != nil {
			t.Fatal(err)
		}
		var diff, ref float64
		for i, x := range want {
			d := float64(x - got[i])
			diff += d * d
			ref += float64(x) * float64(x)
		}
		rel := math.Sqrt(diff / ref)
		t.Logf("rows=%d relative L2=%g", n, rel)
		if !(rel < 0.01) || n < 8 && !slices.Equal(want, got) {
			t.Fatalf("draft input differs at n=%d", n)
		}
	}
	for _, prompt := range []string{os.Getenv("PERCH_RIVER"), bridge, bridge + " " + bridge, strings.TrimSpace(strings.Repeat(bridge+" ", 4)), ""} {
		ids, err := m.Encode(prompt)
		count := 16
		if prompt == "" {
			ids, err = m.ChatIDs([]Message{{"user", "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。"}})
			count = 64
		}
		if err != nil {
			t.Fatal(err)
		}
		m.MTP = false
		ref, err := m.RunIDs(ids, count)
		if err != nil {
			t.Fatal(err)
		}
		m.MTP = true
		for i := 0; i <= 3; i++ {
			for _, split := range []bool{i%2 == 0, i%2 != 0} {
				p.SplitDraft, m.legacyDraftPolicy = split, split
				r, err := m.RunIDs(ids, count)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(r.IDs, ref.IDs) || r.Stopped != ref.Stopped {
					t.Fatalf("input=%d split=%t got %v want %v", len(ids), split, r.IDs, ref.IDs)
				}
				if i > 0 {
					fmt.Printf("DRAFT,%d,%d,%d,%t,%.3f,%.3f,%.3f,%d,%d,%d,%.3f,%.3f\n", len(ids), len(r.IDs), i, split, r.First.Seconds()*1000, float64(len(r.IDs)-1)/r.Decode.Seconds(), (r.First+r.Decode).Seconds()*1000, r.Draft, r.Skipped, r.Accepted, r.DraftTime.Seconds()*1000/float64(max(1, r.Draft-r.Copied)), r.VerifyTime.Seconds()*1000/float64(max(1, r.VerifyBatches)))
				}
			}
		}
	}
}

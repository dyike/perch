//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// 只改变草稿策略，使用同一份混合精度主干并逐词核对关闭 MTP 的结果。
func TestMTPPolicy(t *testing.T) {
	prompt := os.Getenv("PERCH_POLICY_PROMPT")
	if prompt == "" {
		t.Skip("run scripts/test-mtp-policy")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	ids, err := m.Encode(prompt)
	if err != nil || len(ids) != 256 {
		t.Fatal("expected 256 prompt tokens", err)
	}
	run := func(name string, p []int, count, rounds int) {
		t.Helper()
		m.MTP, m.GufoMTP = false, false
		ref, err := m.RunIDs(p, count)
		if err != nil {
			t.Fatal(err)
		}
		m.MTP, m.GufoMTP = true, true
		var stats [2][6]int
		for i := 0; i <= rounds; i++ {
			for _, j := range []int{i % 2, 1 - i%2} {
				m.adaptiveMTP = j == 1
				orig := m.gpu
				if i == 0 && name == "128" {
					m.gpu = &policyTrace{orig.(*hip.Packed), m}
				}
				r, err := m.RunIDs(p, count)
				m.gpu = orig
				if err != nil {
					t.Fatal(err)
				}
				if r.Cached != 0 || r.Stopped != ref.Stopped || !slices.Equal(ref.IDs, r.IDs) {
					t.Fatalf("%s adaptive=%d got %v want %v", name, j, r.IDs, ref.IDs)
				}
				cur := [6]int{r.Accepted, r.Draft - r.Skipped, r.Skipped, r.Restores, r.VerifyBatches, r.Copied}
				if i == 0 {
					stats[j] = cur
					continue
				}
				if stats[j] != cur {
					t.Fatalf("%s adaptive=%d changed stats %v -> %v", name, j, stats[j], cur)
				}
				fmt.Printf("POLICY,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f\n", name, len(p), len(r.IDs), j, i, cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], r.Prefill.Seconds()*1e3, float64(len(r.IDs)-1)/r.Decode.Seconds())
			}
		}
	}
	for _, n := range []int{32, 64, 128, 256} {
		run(fmt.Sprint(n), ids[:n], 16, 7)
	}
	for _, q := range []struct{ name, text string }{
		{"sky", "请用三句话解释为什么天空是蓝色的。"},
		{"code", "Write a Python function to reverse a linked list."},
		{"count", "从一数到二十，用中文数字和顿号分隔。"},
		{"story", "Tell a short story about a red bicycle."},
		{"sql", "写一条 SQL，按城市统计用户数量，按数量从高到低排序。"},
		{"math", "Explain how to add fractions with different denominators."},
	} {
		p, e := m.ChatIDs([]Message{{"user", q.text}})
		if e != nil {
			t.Fatal(e)
		}
		run(q.name, p, 40, 3)
	}
}

// 只在预热时记录草稿与主干选择，不把打印计入正式样本。
type policyTrace struct {
	*hip.Packed
	model *Model
}

func (p *policyTrace) DraftToken(w compute.PackedMatrix, x []float32, anchor int, recent []int) (int, float32, error) {
	id, prob, err := p.Packed.DraftToken(w, x, anchor, recent)
	if err == nil && id >= 0 {
		fmt.Printf("draft adaptive=%t %q -> %q p=%.5f\n", p.model.adaptiveMTP, p.model.Decode([]int{anchor}), p.model.Decode([]int{id}), prob)
	}
	return id, prob, err
}
func (p *policyTrace) GreedyBatch(w compute.PackedMatrix, x []float32) ([]int, error) {
	ids, err := p.Packed.GreedyBatch(w, x)
	if err == nil {
		fmt.Printf("verify rows=%d choices=%q\n", len(ids), p.model.Decode(ids))
	}
	return ids, err
}

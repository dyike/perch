//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

func TestDraftTrajectory(t *testing.T) {
	m := openMTP(t)
	checkRollbackRows(t, m, 8)
	prompt, err := m.Encode(os.Getenv("PERCH_BRIDGE"))
	if err != nil || len(prompt) != 64 {
		t.Fatal("run scripts/test-trajectory")
	}
	m.MTP = false
	r, err := m.RunIDs(prompt, 16)
	if err != nil {
		t.Fatal(err)
	}
	other, err := m.Encode(` said, "No, no, no, you can't go that way.`)
	if err != nil {
		t.Fatal(err)
	}
	m.MTP = true
	if len(r.IDs) != 16 || len(other) != 16 {
		t.Fatal("expected two 16-token trajectories")
	}
	m.GufoMTP = true
	for path, ids := range [][]int{r.IDs, other} {
		t.Logf("path=%d text=%q ids=%v", path, m.Decode(ids), ids)
		s := m.newSession()
		s.draft = &session{Model: m}
		s.prefill(prompt)
		if s.err != nil {
			t.Fatal(s.err)
		}
		for i, anchor := range ids[:len(ids)-1] {
			d := s.draft
			guess, err := d.predict(s.rows[len(s.rows)-wide:], ids[i:i+1], false)
			if err != nil {
				t.Fatal(err)
			}
			if guess < 0 {
				t.Fatal("no prediction")
			}
			// 对照这两条英文路径的前缀词表，查看正确词与第一名的差距。
			head, _ := d.mix("blk.40.nextn.hc_head", d.rows)
			logits := d.mat("output", head)
			if d.err != nil {
				t.Fatal(d.err)
			}
			want := ids[i+1]
			if want >= 32768 || anchor >= 32768 {
				t.Fatal("expected prefix vocabulary")
			}
			rank := 1
			for _, v := range logits[:32768] {
				if v > logits[want] {
					rank++
				}
			}
			gap := logits[guess] - logits[want]
			p := d.confidence
			save := d.pos
			second, err := d.predict(d.rows, []int{guess}, false)
			if err != nil {
				t.Fatal(err)
			}
			d.pos = save
			x := s.hidden(anchor)
			if s.err != nil {
				t.Fatal(s.err)
			}
			scores := s.mat("output", x)
			if s.err != nil {
				t.Fatal(s.err)
			}
			winner, err := bestToken(scores)
			if err != nil {
				t.Fatal(err)
			}
			if path == 0 && winner != ids[i+1] {
				t.Fatalf("baseline differs at %d", i)
			}
			if i == 2 {
				t.Logf("You=%.5f No=%.5f", scores[r.IDs[3]], scores[other[3]])
			}
			fmt.Printf("PATH,%d,%d,%d,%d,%d,%d,%.5f,%d,%.5f,%.5f,%d,%.5f\n", path, i, anchor, ids[i+1], winner, guess, p, second, d.confidence, scores[winner]-scores[ids[i+1]], rank, gap)
		}
	}

	// 强制序列只用于诊断，绝不把这部分的时间或结果计为实际生成。
	gpu := &headProbe{Packed: m.gpu.(*hip.Packed)}
	for path, ids := range [][]int{r.IDs, other} {
		for _, gufo := range []bool{false, true} {
			m.GufoMTP = gufo
			stats := replayDraft(t, m, gpu, prompt, ids, path)
			if path == 1 && stats.Copied != 0 {
				t.Fatal("unexpected lookup on short repetition")
			}
			t.Logf("forced path=%d gufo=%t accepted=%d verified=%d", path, gufo, stats.Accepted, stats.Draft-stats.Skipped)
		}
	}
	bridge := os.Getenv("PERCH_BRIDGE")
	for _, pr := range []string{bridge, os.Getenv("PERCH_RIVER"), strings.TrimSpace(strings.Repeat(bridge+" ", 2)), strings.TrimSpace(strings.Repeat(bridge+" ", 4)), "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。", "请逐字重复下面的英文句子，不要解释，只输出原句。\n" + bridge} {
		var ids []int
		count := 16
		if strings.HasPrefix(pr, "请") {
			ids, err = m.ChatIDs([]Message{{"user", pr}})
			count = 64
		} else {
			ids, err = m.Encode(pr)
		}
		if err != nil {
			t.Fatal(err)
		}
		m.MTP = false
		m.GufoMTP = false
		ref, err := m.RunIDs(ids, count)
		if err != nil {
			t.Fatal(err)
		}
		m.MTP = true
		for run := 0; run <= 3; run++ {
			for _, gufo := range []bool{run%2 == 0, run%2 != 0} {
				m.GufoMTP = gufo
				got, err := m.RunIDs(ids, count)
				if err != nil || !slices.Equal(got.IDs, ref.IDs) || got.Stopped != ref.Stopped {
					t.Fatalf("input=%d gufo=%t got %v want %v err=%v", len(ids), gufo, got.IDs, ref.IDs, err)
				}
				if run > 0 {
					fmt.Printf("LIVE,%d,%d,%d,%t,%.3f,%.3f,%d,%d,%d,%d,%d\n", len(ids), len(got.IDs), run, gufo, got.First.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.Draft-got.Skipped, got.Accepted, got.Copied, got.Restores, got.VerifyBatches)
				}
			}
		}
	}
}

// teacher 仅在测试中用固定后续词决定提交长度。主干仍须计算真实的隐藏向量。
type teacher struct {
	*headProbe
	next []int
}

func (g *teacher) GreedyBatch(w compute.PackedMatrix, x []float32) ([]int, error) {
	return g.next[:len(x)/width], nil
}

func replayDraft(t *testing.T, m *Model, gpu *headProbe, prompt, ids []int, path int) Result {
	t.Helper()
	prev := m.gpu
	defer func() { m.gpu = prev }()
	replay := &teacher{headProbe: gpu}
	m.gpu = replay
	s := m.newSession()
	s.draft = &session{Model: m}
	s.prefill(prompt)
	if s.err != nil {
		t.Fatal(s.err)
	}
	var stats Result
	var policy gufoPolicy
	streak := 0
	for i := 0; i < len(ids)-1; {
		replay.next = ids[i+1:]
		before := stats
		_, err := s.step(ids[i], len(ids)-1-i, append(slices.Clone(prompt), ids[:i+1]...), streak, &policy, &stats)
		if err != nil {
			t.Fatal(err)
		}
		accepted := stats.Accepted - before.Accepted
		if !slices.Equal(stats.IDs[len(before.IDs):], ids[i+1:i+1+accepted]) {
			t.Fatal("bad replay")
		}
		if stats.Restores == before.Restores && accepted > 0 {
			streak += accepted
		} else {
			streak = 0
		}
		if path >= 0 {
			fmt.Printf("CYCLE,%d,%t,%d,%d,%d,%d\n", path, m.GufoMTP, i, stats.Draft-before.Draft-stats.Skipped+before.Skipped, accepted, stats.Copied-before.Copied)
		}
		i += accepted + 1
	}
	return stats
}

//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"
)

// 固定关闭推测时的贪心序列。每次把正确的词送回主干，不让猜错改变后续输入。
func TestVerifyReplay(t *testing.T) {
	m := openMTP(t)
	checkRollback(t, m)
	prompt, err := m.Encode(os.Getenv("PERCH_BRIDGE"))
	if err != nil || len(prompt) != 64 {
		t.Fatalf("run scripts/test-verify: %v", err)
	}
	m.MTP = false
	ref, err := m.RunIDs(prompt, 32)
	if err != nil || len(ref.IDs) != 32 {
		t.Fatalf("reference: %v %v", err, ref.IDs)
	}
	m.MTP = true
	m.draftThreshold = .20 // 记录旧门槛下的候选，-1 表示置信度不足。
	cp := m.gpu.(checkpointer)
	for run := 0; run <= 3; run++ {
		for _, n := range []int{1 + run%2, 2 - run%2} {
			s := m.newSession()
			s.draft = &session{Model: m}
			s.prefill(prompt)
			if s.err != nil {
				t.Fatal(s.err)
			}
			var trunk, head, selectID time.Duration
			const count = 30
			for i := 0; i < count; i += n {
				chain := ref.IDs[i : i+n]
				if n == 1 && run == 0 {
					id, err := s.draft.predict(s.rows[len(s.rows)-wide:], chain, false)
					if err != nil {
						t.Fatal(err)
					}
					fmt.Printf("TRACE,%d,%d,%d,%d,%.5f\n", i, chain[0], ref.IDs[i+1], id, s.draft.confidence)
				}
				start := time.Now()
				if n > 1 {
					if err := cp.BeginVerify(n); err != nil {
						t.Fatal(err)
					}
				}
				s.trunk(chain...)
				if s.err != nil {
					t.Fatal(s.err)
				}
				trunk += time.Since(start)
				start = time.Now()
				heads, _ := s.mix("output_hc", s.rows[:n*wide])
				if s.err != nil {
					t.Fatal(s.err)
				}
				head += time.Since(start)
				start = time.Now()
				var got []int
				if n == 1 {
					id, e := s.gpu.Greedy(m.matrix("output"), heads)
					got, err = []int{id}, e
				} else {
					got, err = cp.GreedyBatch(m.matrix("output"), heads)
					if e := cp.EndVerify(n); e != nil {
						t.Fatal(e)
					}
				}
				selectID += time.Since(start)
				if err != nil || !slices.Equal(got, ref.IDs[i+1:i+1+n]) {
					t.Fatalf("pos=%d got %v want %v err=%v", i, got, ref.IDs[i+1:i+1+n], err)
				}
			}
			ms := func(d time.Duration) float64 { return d.Seconds() * 1000 * float64(n) / count }
			if run > 0 {
				fmt.Printf("REPLAY,%d,%d,%.4f,%.4f,%.4f,%.4f\n", run, n, ms(trunk), ms(head), ms(selectID), ms(trunk+head+selectID))
			}
		}
	}

	chat, err := m.ChatIDs([]Message{{"user", "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。"}})
	if err != nil {
		t.Fatal(err)
	}
	bridge := os.Getenv("PERCH_BRIDGE")
	for _, pr := range []string{bridge, os.Getenv("PERCH_RIVER"), bridge + " " + bridge, bridge + " " + bridge + " " + bridge + " " + bridge, "", "Explain why the sky looks blue during the day and orange near sunset.", "用一个生活中的例子解释二分查找的原理。"} {
		ids := chat
		count := 16
		if pr == "" {
			count = 64
		} else {
			ids, err = m.Encode(pr)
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
		gates := []float32{.2, 0}
		if os.Getenv("PERCH_VERIFY_SWEEP") == "1" {
			gates = []float32{.2, .32, 0, .4}
		}
		for i := 0; i <= 3; i++ {
			for j := range gates {
				g := gates[(i+j)%len(gates)]
				m.draftThreshold = g
				g = m.draftFloor()
				r, err := m.RunIDs(ids, count)
				if err != nil || !slices.Equal(r.IDs, ref.IDs) || r.Stopped != ref.Stopped {
					t.Fatalf("len=%d gate=%g got %v want %v: %v", len(ids), g, r.IDs, ref.IDs, err)
				}
				if i > 0 {
					fmt.Printf("POLICY,%d,%d,%d,%.2f,%.3f,%.3f,%d,%d,%d,%d,%.4f,%.3f\n", len(ids), len(r.IDs), i, g, r.First.Seconds()*1e3, float64(len(r.IDs)-1)/r.Decode.Seconds(), r.Draft, r.Skipped, r.Accepted, r.Restores, r.RestoreTime.Seconds()*1e3/float64(max(1, r.Restores)), r.VerifyTime.Seconds()*1e3/float64(max(1, r.VerifyBatches)))
				}
			}
		}
	}
}

// 用同一组输入逐元素核对批量输出头，再覆盖每个可能的回滚位置。
func TestVerifyHeadBatch(t *testing.T) {
	if os.Getenv("PERCH_VERIFY_HEAD") != "1" {
		t.Skip("run scripts/test-verify --head")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	s := m.newSession()
	rows := make(vector, 8*wide)
	for i := range rows {
		rows[i] = float32(i*31%1237-618) / 512
	}
	for n := 2; n <= 8; n++ {
		var ref vector
		for run := 0; run <= 5; run++ {
			for _, batch := range []int{run % 2, 1 - run%2} {
				start := time.Now()
				for range 20 {
					var got vector
					if batch == 1 {
						got, _ = s.mix("output_hc", rows[:n*wide])
					} else {
						for j := range n {
							x, _ := s.mix("output_hc", rows[j*wide:(j+1)*wide])
							got = append(got, x...)
						}
					}
					if s.err != nil {
						t.Fatal(s.err)
					}
					if ref == nil {
						ref = got
					}
					if !slices.Equal(ref, got) {
						t.Fatalf("output head differs for %d rows", n)
					}
				}
				if run > 0 {
					fmt.Printf("HEAD,%d,%d,%d,%.3f\n", n, batch, run, float64(time.Since(start).Nanoseconds())/20000)
				}
			}
		}
	}
	checkRollbackRows(t, m, 8)
}

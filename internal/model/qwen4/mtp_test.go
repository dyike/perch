//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 同一进程内交替测量，避免在共享显存机器上装入两份模型。
func TestMTPThroughput(t *testing.T) {
	m := openMTP(t)
	runMTP(t, m)
}

func openMTP(t *testing.T) *Model {
	t.Helper()
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-mtp")
	}
	m, err := Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Close() })
	if os.Getenv("PERCH_KV_F16") == "1" {
		if err := p.EnableHalfKV(); err != nil {
			t.Fatal(err)
		}
	}
	if os.Getenv("PERCH_VERIFY_GRAPH") == "1" {
		p.VerifyGraphs = true
		t.Cleanup(func() {
			if p.VerifyGraphLaunches() == 0 {
				t.Error("verification graph unused")
			} else {
				t.Log("verification graph launches", p.VerifyGraphLaunches())
			}
		})
	}
	m.MTP, m.DeviceDecode = true, true
	m.PrefillBatch = 1024
	if os.Getenv("PERCH_GUFO_ALIGNED") == "1" {
		p.DisablePackedEmbedding = os.Getenv("PERCH_HOST_EMBEDDING") == "1"
		p.WideInt8 = os.Getenv("PERCH_WIDE_INT8") == "1"
		if os.Getenv("PERCH_PREFILL_ALIGNED") == "1" {
			if err := p.EnableNarrowProjections(); err != nil {
				t.Fatal(err)
			}
			if err := p.EnableGDNFMA(); err != nil {
				t.Fatal(err)
			}
		}
		if err := p.EnableGufoPrefill(); err != nil {
			t.Fatal(err)
		}
		m.Gufo043 = true
		m.PrefillBatch = 4096
	}
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), RoutedExpertCount); err != nil || !ok {
		t.Fatalf("full preload: %v %v", ok, err)
	}

	return m
}

func runMTP(t *testing.T, m *Model) {
	river, bridge := os.Getenv("PERCH_RIVER"), os.Getenv("PERCH_BRIDGE")
	for _, prompt := range []string{river, bridge, bridge + " " + bridge, bridge + " " + bridge + " " + bridge + " " + bridge} {
		ids, err := m.Encode(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var ref []int
		for i := -1; i <= 5; i++ {
			for _, mode := range []bool{i%2 != 0, i%2 == 0} {
				m.MTP = mode
				r, err := m.RunIDs(ids, 16)
				if err != nil {
					t.Fatal(err)
				}
				if len(r.IDs) != 16 || mode && r.Draft == 0 {
					t.Fatalf("unexpected output: %+v", r)
				}
				if ref == nil {
					ref = r.IDs
					t.Logf("ids %d %v", len(ids), ref)
				}
				if !slices.Equal(ref, r.IDs) {
					t.Fatalf("input %d mtp=%v got %v want %v", len(ids), mode, r.IDs, ref)
				}
				if i > 0 {
					fmt.Printf("MTP,%d,%d,%t,%.3f,%.3f,%d,%d,%d,%.3f,%.3f,%.3f\n", len(ids), i, mode, r.First.Seconds()*1000, 15/r.Decode.Seconds(), r.Draft, r.Accepted, r.Skipped, r.DraftTime.Seconds()*1000/float64(max(1, r.Draft)), r.VerifyTime.Seconds()*1000/float64(max(1, r.VerifyBatches)), r.RestoreTime.Seconds()*1000/float64(max(1, r.Restores)))
				}
			}
		}
	}
}

// 同进程轮换顺序，每次从空上下文开始。统计真正执行的验证宽度。
func TestMTPDepth(t *testing.T) {
	m := openMTP(t)
	checkRollback(t, m)
	bridge := os.Getenv("PERCH_BRIDGE")
	chat, err := m.ChatIDs([]Message{{"user", "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。"}})
	if err != nil {
		t.Fatal(err)
	}
	repeat, err := m.ChatIDs([]Message{{"user", "请逐字重复下面的英文句子，不要解释，只输出原句。\n" + bridge}})
	if err != nil {
		t.Fatal(err)
	}
	var cases [][]int
	for _, prompt := range []string{os.Getenv("PERCH_RIVER"), bridge, bridge + " " + bridge, bridge + " " + bridge + " " + bridge + " " + bridge} {
		ids, err := m.Encode(prompt)
		if err != nil {
			t.Fatal(err)
		}
		cases = append(cases, ids)
	}
	for i, ids := range append(cases, chat, repeat) {
		count := 16
		if i >= 4 {
			count = 64
		}
		m.MTP = false
		ref, err := m.RunIDs(ids, count)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i <= 3; i++ {
			for j := 0; j < 5; j++ {
				depth := (i+j)%5 - 1
				m.MTP = depth >= 0
				m.MTPDepth = max(0, depth)
				r, err := m.RunIDs(ids, count)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(ref.IDs, r.IDs) || ref.Stopped != r.Stopped {
					t.Fatalf("input=%d depth=%d got %v want %v", len(ids), depth, r.IDs, ref.IDs)
				}
				if i > 0 {
					fmt.Printf("DEPTH,%d,%d,%d,%d,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%d\n", len(ids), len(r.IDs), i, depth, r.First.Seconds()*1000, float64(len(r.IDs)-1)/r.Decode.Seconds(), r.Draft, r.Skipped, r.Accepted, r.Widths[1], r.Widths[2], r.Widths[3], r.Restores, r.Copied)
				}
			}
		}
	}
}

// 用真实主干输出构造命中前缀，并在指定位置故意放错一个词。
// 命中个数不依赖草稿模型的准确率。继续算三行，检查被丢弃的状态没有泄漏。
func checkRollback(t *testing.T, m *Model) {
	t.Helper()
	checkRollbackRows(t, m, 4)
}

func checkRollbackRows(t *testing.T, m *Model, maxRows int) {
	t.Helper()
	ids, err := m.Encode(os.Getenv("PERCH_RIVER"))
	if err != nil {
		t.Fatal(err)
	}
	m.MTP = false
	ref, err := m.RunIDs(ids, maxRows+6)
	if err != nil || len(ref.IDs) != maxRows+6 {
		t.Fatalf("reference: %v %v", ref.IDs, err)
	}
	m.MTP = true
	cases := 0
	for rows := 2; rows <= maxRows; rows++ {
		if rows > 8 && !slices.Contains([]int{9, 16, 31, 32, 64}, rows) {
			continue
		}
		for keep := 1; keep <= rows; keep++ {
			if rows > 8 && keep != 1 && keep != 8 && keep != rows-1 && keep != rows {
				continue
			}
			cases++
			s := m.newSession()
			s.draft = &session{Model: m}
			s.prefill(ids)
			if s.err != nil {
				t.Fatal(s.err)
			}
			chain := slices.Clone(ref.IDs[:rows])
			if keep < rows {
				chain[keep]++
			}
			if _, err := s.draft.predict(s.rows[len(s.rows)-wide:], chain[:1], true); err != nil {
				t.Fatal(err)
			}
			var result Result
			x, err := s.verify(chain, &result)
			if err != nil {
				t.Fatal(err)
			}
			if s.pos != len(ids)+keep || s.draft.pos != s.pos-1 || !slices.Equal(result.IDs, ref.IDs[1:keep]) || x != nil {
				t.Fatalf("rows=%d keep=%d pos=%d draft=%d accepted=%v", rows, keep, s.pos, s.draft.pos, result.IDs)
			}
			for j := keep; j < keep+4; j++ {
				id := s.verified
				if x != nil {
					id, err = m.gpu.Greedy(s.matrix("output"), x)
					if err != nil {
						t.Fatal(err)
					}
				}
				if id != ref.IDs[j] {
					t.Fatalf("rows=%d keep=%d step=%d got %d want %d", rows, keep, j, id, ref.IDs[j])
				}
				h := s.consume([]int{id})
				if s.err != nil {
					t.Fatal(s.err)
				}
				x, _ = s.mix("output_hc", h)
				if s.err != nil {
					t.Fatal(s.err)
				}
			}
		}
	}
	t.Logf("all %d acceptance and rollback cases passed", cases)
}

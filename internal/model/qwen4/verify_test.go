//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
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
	m.GufoMTP = true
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
	checkRollbackRows(t, m, 64)
	// 连续复制扩大到 64 行。最后一词已验证时，续写应从下一个位置开始。
	prompt, err := m.ChatIDs([]Message{{"user", "请逐字重复下面的英文，不要解释，只输出原文。\n" + strings.Repeat("When the sun came up over the hills we could see the river from our house and the old bridge that led to the town on the other side of the water. ", 8)}})
	if err != nil {
		t.Fatal(err)
	}
	m.ReusePrefix = true
	const count = 202
	got, err := m.RunIDs(prompt, count)
	if err != nil {
		t.Fatal(err)
	}
	if got.Widths[63] == 0 || len(m.prefix) != len(prompt)+count {
		t.Fatalf("wide copy: widths=%v cached=%d output=%d", got.Widths, len(m.prefix)-len(prompt), len(got.IDs))
	}
	follow := append(slices.Clone(prompt), got.IDs...)
	follow = append(follow, prompt[0])
	next, err := m.RunIDs(follow, 4)
	if err != nil || next.Cached != len(follow)-1 {
		t.Fatalf("follow: cached=%d err=%v", next.Cached, err)
	}
	m.ClearPrefix()
	m.MTP = false
	want, err := m.RunIDs(prompt, count)
	if err != nil || !slices.Equal(want.IDs, got.IDs) {
		t.Fatalf("wide copy differs from greedy: %v", err)
	}
	ref, err := m.RunIDs(follow, 4)
	if err != nil || !slices.Equal(next.IDs, ref.IDs) {
		t.Fatalf("follow differs: %v %v %v", next.IDs, ref.IDs, err)
	}
	t.Logf("copy widths=%v cached=%d", got.Widths, next.Cached)
}

// 同一模型交错运行。首轮包含捕获开销，单独保留，不计入稳态结果。
func TestVerifyGraphs(t *testing.T) {
	combined := os.Getenv("PERCH_MTP_COMPARE") == "1"
	trunk := combined || os.Getenv("PERCH_TRUNK_COMPARE") == "1"
	vocab := combined || os.Getenv("PERCH_VOCAB_COMPARE") == "1"
	if !vocab && !trunk && os.Getenv("PERCH_GRAPH_COMPARE") != "1" {
		t.Skip("run scripts/test-verify --graph, --trunk, --vocab or --mtp")
	}
	m := openMTP(t)
	m.GufoMTP = true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	gpu := m.gpu.(*hip.Packed)
	type sampleCase struct{ name, prompt string }
	samples := []sampleCase{
		{"bridge", os.Getenv("PERCH_BRIDGE")},
		{"code", "Write a Python function to reverse a linked list."},
		{"sky", "请用三句话解释为什么天空是蓝色的。"},
	}
	label := "GRAPH"
	if trunk {
		label = "TRUNK"
	}
	if vocab {
		label = "VOCAB"
		samples = append(samples, sampleCase{"repeat", "Repeat the following line exactly three times, without explanation: Kubernetes PostgreSQL Elasticsearch Prometheus Grafana Redis Kafka."},
			sampleCase{"sql", "写一条 SQL，按城市统计用户数量，按数量从高到低排序。"},
			sampleCase{"polyglot", "Translate this into French, German and Spanish: The weather is nice today."})
	}
	if combined {
		label = "MTP"
	}
	for _, sample := range samples {
		ids, err := m.ChatIDs([]Message{{"user", sample.prompt}})
		if err != nil {
			t.Fatal(err)
		}
		var want Result
		if vocab || trunk {
			m.MTP, m.GufoMTP = false, false
			want, err = m.RunIDs(ids, 48)
			if err != nil {
				t.Fatal(err)
			}
			m.MTP, m.GufoMTP = true, true
		}
		for run := 0; run <= 3; run++ {
			for _, mode := range []int{run % 2, 1 - run%2} {
				m.disableShortBuffers = trunk && mode == 0
				gpu.DisableVerifyProjections = trunk && mode == 0
				gpu.VerifyGraphs = !trunk && !vocab && mode == 1
				m.fixedDraftVocab = vocab && mode == 0
				before := gpu.VerifyGraphLaunches()
				var pre, post runtime.MemStats
				if trunk {
					runtime.ReadMemStats(&pre)
				}
				got, err := m.RunIDs(ids, 48)
				if err != nil {
					t.Fatal(err)
				}
				if trunk {
					runtime.ReadMemStats(&post)
				}
				if run == 0 && mode == 0 {
					if (vocab || trunk) && !slices.Equal(want.IDs, got.IDs) {
						t.Fatal(sample.name, "greedy mismatch")
					}
					want = got
				}
				if !slices.Equal(got.IDs, want.IDs) || !vocab && (got.Accepted != want.Accepted || got.Draft != want.Draft) || got.Cached != 0 {
					t.Fatalf("%s mode=%d output changed", sample.name, mode)
				}
				stat := gpu.VerifyGraphLaunches() - before
				if trunk {
					stat = post.TotalAlloc - pre.TotalAlloc
				}
				// 每个验证批次还包含已发出的起始词。
				rows := got.Draft - got.Skipped + got.VerifyBatches
				fmt.Printf("%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%d,%.3f,%.3f\n", label, sample.name, run, mode, len(got.IDs), got.Accepted, got.Draft-got.Skipped, stat, got.VerifyTime.Seconds()*1000, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.VerifyBatches, float64(rows)/got.VerifyTime.Seconds(), got.DraftTime.Seconds()*1000)
			}
		}
	}
	if !trunk && !vocab && gpu.VerifyGraphLaunches() == 0 {
		t.Fatal("no graph launched")
	}
}

// Independent prompts check the generated tokens, including rejected drafts.
func TestVerifyTasks(t *testing.T) {
	if os.Getenv("PERCH_VERIFY_TASKS") != "1" {
		t.Skip("run scripts/test-verify --tasks")
	}
	m := openMTP(t)
	m.GufoMTP = true
	m.ReusePrefix = false
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ name, text string }{
		{"arithmetic", "仓库原有 135 箱货物，运出三分之一后又收到 4 车，每车 18 箱。现在有多少箱？先给出答案再简述算式。"},
		{"rates", "一辆车去程时速 60 公里，原路返回时速 40 公里，中间不停留。往返平均时速是多少？先给答案再解释。"},
		{"west-lake", "用三句话介绍西湖。"},
		{"chinese", "请用两句话解释为什么雨后会出现彩虹。"},
		{"sequence", "List the integers from 7 to 26, separated by commas."},
		{"context", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ids, err := m.ChatIDs([]Message{{"user", tc.text}})
			if tc.name == "context" {
				ids, err = m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
				if err != nil || len(ids) != 256 {
					t.Fatal(err, len(ids))
				}
				ids = slices.Repeat(ids, 16)
			}
			if err != nil {
				t.Fatal(err)
			}
			m.MTP, m.GufoMTP = false, false
			want, err := m.RunIDs(ids, 64)
			if err != nil {
				t.Fatal(err)
			}
			m.MTP, m.GufoMTP = true, true
			got, err := m.RunIDs(ids, 64)
			if err != nil {
				t.Fatal(err)
			}
			if len(got.IDs) < 2 || got.Cached != 0 || want.Cached != 0 || !slices.Equal(want.IDs, got.IDs) {
				t.Fatalf("cached=%d/%d greedy=%q MTP=%q", want.Cached, got.Cached, m.Decode(want.IDs), m.Decode(got.IDs))
			}
			generated := float64(len(got.IDs) - 1)
			fmt.Printf("TASK,%s,%d,%d,%d,%d,%.2f,%.2f\n", tc.name, len(ids), len(got.IDs), got.Accepted, got.Draft, generated/want.Decode.Seconds(), generated/got.Decode.Seconds())
			t.Logf("output=%q", m.Decode(got.IDs))
		})
	}
}

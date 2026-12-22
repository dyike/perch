//go:build hip && linux && amd64

package qwen4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// 生成两端共用的请求。长文本按 ID 重复，避免字符串拼接改变分词。
type referenceCase struct {
	Name               string
	Text               string
	Chat               bool
	Input, Limit, Runs int
}

func TestReferenceCases(t *testing.T) {
	if os.Getenv("PERCH_REFERENCE") != "cases" {
		t.Skip("run scripts/bench-reference")
	}
	m, err := Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(len(base), err)
	}
	ids := slices.Repeat(base, 64)
	var cases []referenceCase
	add := func(name, text string, chat bool, n, limit, runs int) {
		tok, e := m.Encode(text)
		if chat {
			tok, e = m.ChatIDs([]Message{{"user", text}})
		}
		if e != nil || n > 0 && !slices.Equal(tok, ids[:n]) {
			t.Fatal(name, len(tok), e)
		}
		cases = append(cases, referenceCase{name, text, chat, len(tok), limit, runs})
	}
	write := func() {
		data, err := json.Marshal(cases)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(os.Getenv("PERCH_REFERENCE_CASES"), data, 0644); err != nil {
			t.Fatal(err)
		}
	}
	if os.Getenv("PERCH_REFERENCE_SCALE") == "1" {
		ids = slices.Repeat(base, MaxContext/len(base))
		for _, size := range []int{4096, 32768 - 64, 131072 - 64, MaxContext - 64} {
			add(fmt.Sprintf("cold-%d", size), m.Decode(ids[:size]), false, size, 16, 1)
		}
		write()
		return
	}
	for i, text := range []string{"Hello", "Hello, I'm trying to use the", "请用简单的语言解释大模型推理中的预填充和解码有什么区别。", os.Getenv("PERCH_RIVER"), m.Decode(ids[:64])} {
		add(fmt.Sprintf("stage-%d", i), text, false, 0, 16, 5)
	}
	for _, n := range []int{32, 64, 128, 256, 512, 1023, 1024, 1025, 2048, 4096, 8192} {
		runs := 7
		if n > 4096 {
			runs = 3
		}
		add(fmt.Sprintf("prefill-%d", n), m.Decode(ids[:n]), false, n, 1, runs)
	}
	for _, n := range []int{65, 66, 67, 128, 256, 512, 1024, 4096} {
		add(fmt.Sprintf("decode-%d", n), m.Decode(ids[:n]), false, n, 16, 5)
	}
	add("explain", "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。", true, 0, 64, 3)
	add("copy", "请逐字重复下面的英文句子，不要解释，只输出原句。\n"+m.Decode(ids[:64]), true, 0, 64, 3)
	add("capital", "What is the capital of China? Reply only with its English name.", true, 0, 24, 3)
	var note strings.Builder
	note.WriteString("The archive access code is ORCHID-729. Remember the access code.\n")
	for i := 0; i < 350; i++ {
		fmt.Fprintf(&note, "Entry %d contains the weather report from station %d.\n", i, i%12)
	}
	add("recall", note.String()+"What is the archive access code? Reply with only the code.", true, 0, 16, 3)
	add("context", m.Decode(ids[:16384-8]), false, 16384-8, 8, 3)
	for i, q := range []string{"Count from 1 to 30, separated by commas.", "用三句话介绍西湖。", "Write a Python function to reverse a linked list.", "List the months of the year in French.", "Explain photosynthesis.", "请简要介绍长江。", "Write a short poem about clouds.", "What are prime numbers?"} {
		if i < 3 {
			add([]string{"math", "zh", "code"}[i], q, true, 0, 40, 3)
		}
		add(fmt.Sprintf("batch-%d", i), q, true, 0, 24, 3)
	}
	if os.Getenv("PERCH_REFERENCE_SINGLE") == "1" {
		cases = slices.DeleteFunc(cases, func(c referenceCase) bool {
			switch c.Name {
			case "explain", "copy", "math", "zh", "code":
				return false
			}
			return true
		})
		for _, n := range []int{128, 1023, 1024, 1025, 2047, 4095, 4096} {
			add(fmt.Sprintf("decode-%d", n), m.Decode(ids[:n]), false, n, 16, 3)
		}
		write()
		return
	}
	// 独立首词防止 Gufo 复用前面长文本测试留下的 RAM 检查点。
	first, err := m.Encode("Once")
	if err != nil || len(first) != 1 || first[0] == ids[0] {
		t.Fatal("expected unique prefix")
	}
	ids[0] = first[0]
	for _, n := range []int{2048, 4096, 8192, 16128, 16384 - 8} {
		count := 1
		if n == 16384-8 {
			count = 8
		}
		add(fmt.Sprintf("extend-%d", n), m.Decode(ids[:n]), false, n, count, 1)
	}
	write()
}

// 与 Gufo 流式响应的首个、末个可见片段对齐，单独记录内部计时。
type referenceEngine interface {
	Generate([]int, int, func(string) error) (Result, error)
	ChatIDs([]Message) ([]int, error)
}
type referenceRow map[string]any

func measureReference(engine referenceEngine, name string, run int, ids []int, limit int) (referenceRow, error) {
	var stamps []float64
	var text strings.Builder
	start := time.Now()
	r, err := engine.Generate(ids, limit, func(s string) error {
		stamps = append(stamps, float64(time.Since(start))/1e6)
		text.WriteString(s)
		return nil
	})
	if err != nil || len(stamps) == 0 {
		return nil, fmt.Errorf("%s: no output or generation error: %v", name, err)
	}
	return referenceRow{"name": name, "run": run, "input": len(ids), "output": len(stamps), "text": text.String(), "timestamps": stamps,
		"first_ms": stamps[0], "decode_ms": stamps[len(stamps)-1] - stamps[0], "prompt_ms": float64(r.Prefill) / 1e6,
		"cache_n": r.Cached, "draft_n": r.Draft - r.Skipped, "draft_n_accepted": r.Accepted, "copied": r.Copied, "restores": r.Restores,
		"verify_widths": r.Widths, "verify_ms": float64(r.VerifyTime) / 1e6, "draft_ms": float64(r.DraftTime) / 1e6, "restore_ms": float64(r.RestoreTime) / 1e6}, nil
}

func referenceDialog(engine referenceEngine, project string, run int) ([]referenceRow, error) {
	name := fmt.Sprintf("%s-%d", project, run)
	msgs := []Message{{"user", "Remember this project name for the next question: " + name + ". Reply only with OK."}}
	var rows []referenceRow
	for _, turn := range []string{"first", "follow"} {
		ids, err := engine.ChatIDs(msgs)
		if err != nil {
			return nil, err
		}
		row, err := measureReference(engine, project+"-"+turn, run, ids, 48)
		if err != nil {
			return nil, err
		}
		answer := row["text"].(string)
		if turn == "follow" && !strings.Contains(answer, name) {
			return nil, fmt.Errorf("%s: %q", name, answer)
		}
		rows = append(rows, row)
		msgs = append(msgs, Message{"assistant", answer}, Message{"user", "What project name did I just give you? Reply with only the name."})
	}
	return rows, nil
}

func TestReferencePerch(t *testing.T) {
	if os.Getenv("PERCH_REFERENCE") != "perch" {
		t.Skip("run scripts/bench-reference")
	}
	path := os.Getenv("PERCH_REFERENCE_CASES")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases []referenceCase
	if err = json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	m := openMTP(t)
	m.GufoMTP = true
	if err = m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	m.ReusePrefix = true
	var group []referenceCase
	for _, c := range cases {
		if strings.HasPrefix(c.Name, "batch-") {
			group = append(group, c)
		}
	}
	for _, mode := range []string{"off", "mtp", "batch", "dflash2"} {
		t.Run(mode, func(t *testing.T) {
			f, err := os.Create(filepath.Join(filepath.Dir(path), "perch-"+mode+".jsonl"))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			enc := json.NewEncoder(f)
			write := func(row referenceRow) {
				if err := enc.Encode(row); err != nil {
					t.Fatal(err)
				}
			}
			m.ClearPrefix()
			m.MTP = mode == "mtp" || mode == "dflash2"
			m.GufoMTP = m.MTP
			if mode == "dflash2" {
				if err = m.EnableDFlash(os.Getenv("PERCH_DFLASH_MODEL")); err != nil {
					t.Fatal(err)
				}
			}
			if mode == "batch" {
				b, err := m.NewBatcher(8)
				if err != nil {
					t.Fatal(err)
				}
				defer b.Close()
				for run := 0; run <= 3; run++ {
					sizes := []int{1, 2, 4, 8}
					if run%2 == 0 {
						slices.Reverse(sizes)
					}
					for _, size := range sizes {
						rows := make([]referenceRow, size)
						errs := make([]error, size)
						var wg sync.WaitGroup
						start := time.Now()
						for i, c := range group[:size] {
							wg.Go(func() {
								ids, e := b.ChatIDs([]Message{{"user", c.Text}})
								if e != nil {
									errs[i] = e
									return
								}
								rows[i], errs[i] = measureReference(b, fmt.Sprintf("%d-%s", size, c.Name), run, ids, c.Limit)
							})
						}
						wg.Wait()
						elapsed := float64(time.Since(start)) / 1e6
						for i, row := range rows {
							if errs[i] != nil {
								t.Fatal(errs[i])
							}
							row["batch_ms"] = elapsed
							write(row)
						}
					}
				}
				for run := 0; run <= 3; run++ {
					var rows [2][]referenceRow
					var errs [2]error
					var wg sync.WaitGroup
					for i, name := range []string{"Orion", "Vega"} {
						wg.Go(func() { rows[i], errs[i] = referenceDialog(b, name, run) })
					}
					wg.Wait()
					for i, list := range rows {
						if errs[i] != nil {
							t.Fatal(errs[i])
						}
						for _, row := range list {
							write(row)
						}
					}
				}
				return
			}
			for _, c := range cases {
				if strings.HasPrefix(c.Name, "batch-") || mode == "mtp" && c.Limit == 1 && !strings.HasPrefix(c.Name, "extend-") {
					continue
				}
				if mode == "dflash2" && !slices.Contains([]string{"stage-4", "decode-128", "decode-256", "math", "zh", "code"}, c.Name) {
					continue
				}
				ids, e := m.Encode(c.Text)
				if c.Chat {
					ids, e = m.ChatIDs([]Message{{"user", c.Text}})
				}
				if e != nil || len(ids) != c.Input {
					t.Fatal(c.Name, e)
				}
				t.Log(c.Name)
				extend := strings.HasPrefix(c.Name, "extend-")
				begin := 0
				if extend {
					begin = 1
				}
				for run := begin; run <= c.Runs; run++ {
					if !extend || c.Name == "extend-2048" {
						m.ClearPrefix()
					}
					row, e := measureReference(m, c.Name, run, ids, c.Limit)
					if e != nil {
						t.Fatal(e)
					}
					write(row)
				}
			}
			if mode != "dflash2" {
				for i := 0; i <= 3; i++ {
					m.ClearPrefix()
					rows, e := referenceDialog(m, "Orion", i)
					if e != nil {
						t.Fatal(e)
					}
					for _, row := range rows {
						write(row)
					}
				}
			}
		})
	}
}

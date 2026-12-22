//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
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
	window := 16384
	if os.Getenv("PERCH_EXTENDED_CONTEXT") == "1" {
		window = 32768
		if value := os.Getenv("PERCH_CONTEXT_WINDOW"); value != "" {
			window, err = strconv.Atoi(value)
			if err != nil || window < 32768 || window > MaxContext || window%4096 != 0 {
				t.Fatal("invalid context window", value)
			}
		}
	}
	ids := slices.Repeat(base, window/len(base))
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
	if window > 16384 {
		run(16384, 1, prev)
		run(20480, 1, 16384)
		prev = 20480
	}
	got := run(window-8, 8, prev)
	m.MTP, m.GufoMTP = false, false
	want := run(window-8, 8, 0)
	if !slices.Equal(got.IDs, want.IDs) {
		t.Fatal(got.IDs, want.IDs)
	}
	if _, err := m.RunIDs(ids, MaxContext-len(ids)+2); err == nil {
		t.Fatal("accepted overflow")
	}

	// 检查最末位置能否写入。手动补上最后一个位置，避免与上次生成重用部分历史。
	full := append(slices.Clone(ids[:window-8]), want.IDs...)
	last, err := m.RunIDs(full, 1)
	if err != nil || last.Cached != window-1 {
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
	ids := slices.Repeat(base, 64)[:16384-count]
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

// 相同常驻权重下交替执行，先检查预测，再对比 4K 之后的注意力耗时。
func TestLongAttentionComparison(t *testing.T) {
	if os.Getenv("PERCH_COMPARE_LONG") != "1" {
		t.Skip("run scripts/test-context --attention")
	}
	m := openMTP(t)
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	p := m.gpu.(*hip.Packed)
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(len(base), err)
	}
	ids := slices.Repeat(base, 64)
	m.ReusePrefix = true
	m.MTP = false
	for _, n := range []int{8192, 16384 - 8} {
		var ref []int
		for run := 0; run <= 3; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				p.DisableLongAttention = path == 0
				m.ClearPrefix()
				r, err := m.RunIDs(ids[:n], 8)
				if err != nil || len(r.IDs) != 8 || r.Cached != 0 {
					t.Fatal(n, r.IDs, err)
				}
				if ref == nil {
					ref = r.IDs
				}
				if !slices.Equal(ref, r.IDs) {
					t.Fatal("long prompt output", n, ref, r.IDs)
				}
				if run > 0 {
					fmt.Printf("ATTENTION,%d,%d,%d,%.3f,%d\n", n, path, run, r.Prefill.Seconds()*1000, r.IDs[0])
				}
			}
		}
	}
}

// 同一模型、相同分块重跑，检查冷启动和复用缓存的续写，避免重复预填充掩盖吞吐。
func TestContextScale(t *testing.T) {
	if os.Getenv("PERCH_CONTEXT_SCALE") != "1" {
		t.Skip("run scripts/test-context --scale")
	}
	m := openMTP(t)
	m.GufoMTP, m.ReusePrefix = true, true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(err, len(base))
	}
	gpu := m.gpu.(*hip.Packed)
	if v, ok := os.LookupEnv("PERCH_TEST_TILED_KV"); ok {
		gpu.TiledKV = v == "1"
	}
	if os.Getenv("PERCH_TEST_GATE_PANELS") == "1" {
		start := time.Now()
		bytes, err := gpu.PrepareGatePanels(m.RoutedMatrices()[:40*3])
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("GATE_PANELS,%d,%.3f\n", bytes, float64(time.Since(start))/1e6)
	}
	gpu.DisableDecodeIndex = os.Getenv("PERCH_TEST_DECODE_INDEX") == "0"
	cold := os.Getenv("PERCH_CONTEXT_COLD") == "1"
	compareScreen := os.Getenv("PERCH_CONTEXT_BASELINE") == "screen"
	gpu.DisableIndexTiles = os.Getenv("PERCH_CONTEXT_UNTILED") == "1"
	window := 131072
	if v := os.Getenv("PERCH_CONTEXT_WINDOW"); v != "" {
		window, err = strconv.Atoi(v)
		if err != nil || window < 32768 || window > MaxContext || window%4096 != 0 {
			t.Fatal("invalid context window", v)
		}
	}
	ids := slices.Repeat(base, window/256)
	const count = 16
	sizes := slices.Compact([]int{32768, window})
	if os.Getenv("PERCH_CONTEXT_SINGLE") == "1" {
		sizes = []int{window}
	}
	if compareScreen {
		if window < 65536 || gpu.DisableIndexTiles {
			t.Fatal("screen comparison requires a tiled window of 65536 or larger")
		}
		sizes = []int{window}
	}
	if cold {
		if _, err := m.RunIDs(ids[:4096], count); err != nil {
			t.Fatal(err)
		}
	}
	for _, size := range sizes {
		var ref []int
		paths := []bool{false}
		if compareScreen || size == 32768 || os.Getenv("PERCH_CONTEXT_BASELINE") == "1" {
			paths = []bool{true, false}
		}
		for _, old := range paths {
			m.ClearPrefix()
			gpu.DisableLongIndex = old && !compareScreen
			gpu.DisableIndexScreen = old && compareScreen
			prompt := ids[:size-64]
			cached := 0
			// 超长输入按 64K 留下进度点。单词探测不写回生成词，下一段只接着消费原文。
			for end := 65536; !cold && size > 131072 && end < len(prompt); end += 65536 {
				r, err := m.RunIDs(prompt[:end], 1)
				if err != nil || r.Cached != cached {
					t.Fatal("prefix", end, err, r.Cached, cached)
				}
				fmt.Printf("SCALE,%d,%t,-1,%d,%d,%.2f,0,0,0\n", size, !old, end, r.Cached, r.First.Seconds()*1e3)
				cached = end
			}
			for turn := 0; turn < 2; turn++ {
				r, err := m.RunIDs(prompt, count)
				if err != nil || len(r.IDs) != count || turn == 0 && r.Cached != cached || turn == 1 && r.Cached < len(prompt)-2 {
					t.Fatal(size, turn, err, r.Cached, r.IDs)
				}
				if old {
					ref = append(ref, r.IDs...)
				} else if len(ref) > 0 && !slices.Equal(ref[turn*count:(turn+1)*count], r.IDs) {
					t.Fatal("different tokens", size, turn, r.IDs, ref)
				}
				if os.Getenv("PERCH_COMPARE_TOKEN_IDS") == "1" {
					fmt.Printf("SCALE_IDS,%d,%t,%d,%v\n", size, !old, turn, r.IDs)
				}
				if turn == 0 && r.Cached == 0 {
					// Prefill ends at the first token ID. TTFT also includes decoding it to text.
					fmt.Printf("COLD,%d,%t,%d,%d,%.3f,%.3f,%.2f\n", size, !old, len(prompt), r.Cached, r.Prefill.Seconds()*1000, r.First.Seconds()*1000, float64(len(prompt))/r.Prefill.Seconds())
				}
				fmt.Printf("SCALE,%d,%t,%d,%d,%d,%.2f,%.2f,%.2f,%d\n", size, !old, turn, len(prompt), r.Cached, r.First.Seconds()*1e3, r.Decode.Seconds()*1e3, float64(count-1)/r.Decode.Seconds(), r.Accepted)
				prompt = append(slices.Clone(prompt), r.IDs...)
				prompt = append(prompt, base[0])
			}
			if size == MaxContext {
				// 用少量新增输入填至窗口上限，明确检查最后一个位置。
				prompt = append(prompt, base[:size-len(prompt)]...)
				r, err := m.RunIDs(prompt, 1)
				if err != nil || r.Cached < size-34 || len(r.IDs) != 1 {
					t.Fatal("last position", r.Cached, r.IDs, err)
				}
				fmt.Printf("SCALE,%d,%t,2,%d,%d,%.2f,0,0,0\n", size, !old, len(prompt), r.Cached, r.First.Seconds()*1e3)
			}
		}
	}
}

func TestDeviceDraftPrefill(t *testing.T) {
	if os.Getenv("PERCH_TEST_DEVICE_DRAFT") != "1" {
		t.Skip("run scripts/test-context --draft")
	}
	m := openMTP(t)
	m.GufoMTP, m.ReusePrefix = true, true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(err, len(base))
	}
	gpu := m.gpu.(*hip.Packed)
	if v, ok := os.LookupEnv("PERCH_TEST_TILED_KV"); ok {
		gpu.TiledKV = v == "1"
	}
	embeddingOnly := os.Getenv("PERCH_TEST_EMBEDDING") == "1"
	if embeddingOnly && !gpu.UsePackedEmbedding() {
		t.Fatal("packed embedding unavailable")
	}
	paths := []bool{true, false}
	if embeddingOnly {
		// 两种顺序各跑一次，避免把第一轮分配缓存的时间都算在原路径上。
		paths = []bool{true, false, false, true}
	}
	ids := slices.Repeat(base, 33)
	for _, size := range []int{8192, 8192 + 123} {
		var ref Result
		for run, old := range paths {
			m.ClearPrefix()
			if embeddingOnly {
				gpu.DisablePackedEmbedding = old
			} else {
				gpu.DisableDeviceDraft = old
				gpu.DisableMoeNorm = old
			}
			before := gpu.MappedSyncs
			r, e := m.RunIDs(ids[:size], 32)
			if e != nil || r.Cached != 0 || len(r.IDs) != 32 {
				t.Fatal(size, e, r.IDs)
			}
			fmt.Printf("DEVICE_DRAFT,%d,%t,%.2f,%d,%d,%d\n", size, !old, r.Prefill.Seconds()*1000, gpu.MappedSyncs-before, r.Draft, r.Accepted)
			if run == 0 {
				ref = r
			} else if !slices.Equal(ref.IDs, r.IDs) || ref.Accepted != r.Accepted || ref.Draft != r.Draft {
				t.Fatalf("input %d: ids %v vs %v, accepted/drafted %d/%d vs %d/%d", size, ref.IDs, r.IDs, ref.Accepted, ref.Draft, r.Accepted, r.Draft)
			}
		}
	}
}

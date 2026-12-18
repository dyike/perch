//go:build hip && linux && amd64

package qwen4

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 需要完整的主干与 MTP 专家池，和普通 HIP 单元测试分开运行。
func TestDeviceDecodeAndReuse(t *testing.T) {
	if os.Getenv("PERCH_TEST_DECODE") != "1" {
		t.Skip("run scripts/test-decode")
	}
	m, err := Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	m.MTP = true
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
		t.Fatalf("full preload: %v, %v", ok, err)
	}
	run := func(ids []int, n int) Result {
		t.Helper()
		var out strings.Builder
		r, err := m.Generate(ids, n, func(s string) error { out.WriteString(s); return nil })
		if err != nil {
			t.Fatal(err)
		}
		k := len(r.IDs)
		if r.Stopped {
			k--
		}
		if out.String() != m.Decode(r.IDs[:k]) {
			t.Fatalf("stream %q, ids %v", out.String(), r.IDs)
		}
		return r
	}
	ids, err := m.Encode("When the sun came up over the hills we could see the river from our house and the old bridge that led to the town on the other side of the water")
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 2, 7, 8, 9, 32} {
		m.MTP, m.DeviceDecode = false, false
		old := run(ids[:n], 16)
		m.DeviceDecode = true
		fast := run(ids[:n], 16)
		m.MTP = true
		spec := run(ids[:n], 16)
		t.Logf("input=%d old=%v device=%v mtp=%v accepted=%d/%d", n, old.IDs, fast.IDs, spec.IDs, spec.Accepted, spec.Draft)
		if !slices.Equal(old.IDs, fast.IDs) || !slices.Equal(fast.IDs, spec.IDs) {
			t.Errorf("MTP differs at length %d", n)
		}
		if n == 32 && (spec.Accepted == 0 || spec.Accepted >= spec.Draft-spec.Skipped || spec.Skipped == 0) {
			t.Error("missing acceptance, rejection or skip coverage")
		}
	}
	// 跨过 64 行草稿批次边界，并覆盖中文高编号 token 和输出长度限制。
	chinese, err := m.Encode(strings.Repeat("请用简短的中文解释为什么天是蓝色的。", 7))
	if err != nil {
		t.Fatal(err)
	}
	for _, limit := range []int{1, 2, 3, 17} {
		m.MTP = false
		ref := run(chinese, limit)
		m.MTP = true
		got := run(chinese, limit)
		if !slices.Equal(got.IDs, ref.IDs) {
			t.Fatalf("Chinese output limit %d: %v vs %v", limit, got.IDs, ref.IDs)
		}
	}
	// 单轮中文聊天与跨轮缓存。用不同长度的真实输出验证每个 ID。
	chat, err := m.ChatIDs([]Message{{"user", "请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。"}})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		var ref []int
		for _, enabled := range []bool{i%2 != 0, i%2 == 0} {
			m.MTP = enabled
			r := run(chat, 64)
			if ref != nil && !slices.Equal(ref, r.IDs) {
				t.Fatalf("chat output differs %v vs %v", ref, r.IDs)
			}
			ref = r.IDs
			if i > 0 {
				t.Logf("CHAT,%d,%d,%t,%d,%.3f,%.3f,%d,%d,%d", len(chat), i, enabled, len(r.IDs), r.First.Seconds()*1000, float64(len(r.IDs)-1)/r.Decode.Seconds(), r.Draft, r.Skipped, r.Accepted)
			}
		}
	}
	// 固定 256 个历史位置，追加 16 个位置，比较复用与完整重算。
	m.MTP, m.ReusePrefix = false, true
	prefix := slices.Repeat(ids, 8)
	full := append(slices.Clone(prefix), ids[:16]...)
	for range 3 {
		m.ClearPrefix()
		run(prefix, 1)
		warm := run(full, 1)
		cold := run(full, 1)
		if warm.Cached != 256 || cold.Cached != 0 {
			t.Fatal("unexpected prefix reuse")
		}
		t.Logf("reuse=256 first=%v id=%d, reuse=0 first=%v id=%d", warm.First, warm.IDs[0], cold.First, cold.IDs[0])
	}
	for _, depth := range []int{0, 1, 3, -1} {
		m.GufoMTP = depth < 0
		m.MTP, m.MTPDepth, m.ReusePrefix = depth != 0, max(0, depth), true
		m.ClearPrefix()
		first := run(ids, 8)
		more := append(slices.Clone(ids), first.IDs...)
		more = append(more, ids[:5]...)
		second := run(more, 8)
		if second.Cached != len(ids)+len(first.IDs)-1 {
			t.Fatalf("cached %d", second.Cached)
		}
		m.ClearPrefix()
		run(ids, 8)
		again := run(more, 8)
		if !slices.Equal(again.IDs, second.IDs) {
			t.Fatal("unstable history")
		}
		if r := run(ids, 8); r.Cached != 0 || !slices.Equal(first.IDs, r.IDs) {
			t.Fatal("prefix mismatch leaked state")
		}
		sentinel := errors.New("disconnect")
		if _, err := m.Generate(more, 8, func(string) error { return sentinel }); !errors.Is(err, sentinel) || m.cached != nil {
			t.Fatalf("cancel %v", err)
		}
		if r := run(more, 8); r.Cached != 0 {
			t.Fatal("reused canceled request")
		}
	}
	// 自动深度下，停止标记只能结束当前回答，下一轮必须继承正确的已确认前缀。
	var expected []int
	for _, mode := range []string{"off", "auto", "gufo"} {
		enabled := mode != "off"
		m.GufoMTP = mode == "gufo"
		m.ClearPrefix()
		m.MTP, m.MTPDepth, m.ReusePrefix = enabled, 0, true
		messages := []Message{{"user", "我的代号是松树。只回复收到。"}}
		prompt, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		first := run(prompt, 32)
		if !first.Stopped {
			t.Fatal("expected EOS")
		}
		messages = append(messages, Message{"assistant", m.Decode(first.IDs[:len(first.IDs)-1])}, Message{"user", "我的代号是什么？"})
		follow, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		next := run(follow, 32)
		if next.Cached != len(prompt)+len(first.IDs)-1 {
			t.Fatalf("unexpected reused length %d", next.Cached)
		}
		both := append(first.IDs, next.IDs...)
		if enabled && !slices.Equal(expected, both) {
			t.Fatalf("continuation differs %v %v", expected, both)
		}
		expected = both
	}

}

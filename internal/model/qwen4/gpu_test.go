//go:build hip && linux && amd64

package qwen4

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

func TestPackedRows(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("set PERCH_QWEN4_DIR and build quant.hsaco")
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
	// Q8_0 的单块只有 32 列，不能传给假设整 256 列的专用内核。
	block := make([]byte, 34)
	block[0], block[1], block[2] = 0, 0x3c, 3 // FP16 缩放为 1，首个权重为 3。
	if err := p.PreparePacked(block); err != nil {
		t.Fatal(err)
	}
	small := make(vector, 32)
	small[0] = 2
	out := make(vector, 1)
	if err := p.Mul(block, q8, 32, 1, nil, small, out); err != nil {
		t.Fatal(err)
	}
	if out[0] != 6 {
		t.Fatalf("short Q8 row got %v", out)
	}
	for _, name := range []string{"blk.0.ffn_gate_inp", "blk.0.hc_attn_down_inject", "blk.0.attn_qkv_gate", "blk.0.ffn_gate_exps", "blk.0.ffn_down_exps", "blk.30.ffn_down_exps", "output"} {
		w := m.tensors[name+".weight"]
		var ex []int
		if w.experts > 1 {
			ex = []int{0, 17}
		} else if err := p.PreparePacked(w.data); err != nil {
			t.Fatal(err)
		}
		x := make(vector, w.cols)
		for i := range x {
			x[i] = float32(i%29-14) / 32
		}
		got := make(vector, w.rows*max(1, len(ex)))
		if err := p.Mul(w.data, w.kind, w.cols, w.rows, ex, x, got); err != nil {
			t.Fatal(err)
		}
		generic := make(vector, len(got))
		p.Generic = true
		if err := p.Mul(w.data, w.kind, w.cols, w.rows, ex, x, generic); err != nil {
			t.Fatal(err)
		}
		p.Generic = false
		if !slices.Equal(generic, got) {
			t.Fatalf("%s specialized output differs from generic", name)
		}
		if ex == nil {
			ex = []int{0}
		}
		for j, e := range ex {
			for _, row := range []int{0, 1, 30, w.rows - 1} {
				want := dot(w.row(e*w.rows+row), x)
				if !(math.Abs(float64(want-got[j*w.rows+row])) < 1e-4) {
					t.Fatalf("%s e=%d row=%d want %g got %g", name, e, row, want, got[j*w.rows+row])
				}
			}
		}
		t.Log(name, w.kind, got[0])
	}
}

func TestGPUDecode(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("set PERCH_QWEN4_DIR and build quant.hsaco")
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
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	id, err := m.Prompt("Hello")
	if err != nil {
		t.Fatal(err)
	}
	// 既检查有四个写回系数的层，也检查不带系数的最终输出层。
	res := make(vector, wide)
	for i := range res {
		res[i] = float32(i%29-14) / 32
	}
	for _, name := range []string{"blk.0.hc_attn", "blk.39.hc_ffn", "output_hc"} {
		session := m.newSession()
		m.SplitMix = true
		want, inject := session.mix(name, res)
		m.SplitMix = false
		got, extra := session.mix(name, res)
		if session.err != nil {
			t.Fatal(session.err)
		}
		if !slices.Equal(inject, extra) {
			t.Fatalf("%s injection coefficients changed", name)
		}
		var peak float64
		for i := range got {
			diff := math.Abs(float64(got[i] - want[i]))
			if !(diff < 1e-4) {
				t.Fatalf("%s channel %d diff %g", name, i, diff)
			}
			peak = max(peak, diff)
		}
		t.Logf("%s max absolute difference %.3g", name, peak)
	}
	// 比较卷积历史填满前后和重置后的每个输出通道。
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		for layer, prefix := range map[int]string{0: "blk.0.", 29: "blk.38."} {
			run := func(split bool) []vector {
				m.SplitDelta = split
				var history state
				s := m.newSession()
				var results []vector
				for _, pos := range []int{0, 1, 2, 3, 4, 0} {
					if pos == 0 {
						history = state{}
					}
					s.pos = pos
					x := make(vector, width)
					for j := range x {
						x[j] = float32((j+pos)%23-11) / 16
					}
					results = append(results, s.recurrent(layer, prefix, &history, x))
					if s.err != nil {
						t.Fatal(s.err)
					}
				}
				return results
			}
			want, got := run(true), run(false)
			var peak float64
			for i, row := range got {
				for j, v := range row {
					diff := math.Abs(float64(v - want[i][j]))
					if !(diff < 1e-4) {
						t.Fatalf("layer %d step %d channel %d got %g want %g", layer, i, j, v, want[i][j])
					}
					peak = max(peak, diff)
				}
			}
			t.Logf("mapped=%t layer %d recurrent max error %.3g", mapped, layer, peak)
		}
	}
	m.ReadLogits = true
	m.SplitDelta = true
	m.SplitMoE = true
	r, err := m.Run(id, 8)
	m.ReadLogits = false
	m.SplitMoE = false
	m.SplitDelta = false
	if err != nil {
		t.Fatal(err)
	}
	if len(r.IDs) != 8 || !slices.Equal(r.IDs[:7], []int{11, 353, 2688, 4313, 310, 958, 279}) {
		t.Fatalf("unexpected Hello completion: %+v", r)
	}
	// 比较混合后的全部 2048 个元素，避免只检查最后选中的 token。
	x := make(vector, width)
	for i := range x {
		x[i] = float32(i%23-11) / 16
	}
	ids := []int{255, 17, 32, 0, 128, 7, 93, 6}
	weights := vector{.3, .2, .15, .1, .1, .07, .05, .03}
	for _, prefix := range []string{"blk.0.", "blk.30."} {
		s := m.newSession()
		want := s.splitExperts(prefix, x, ids, weights)
		if s.err != nil {
			t.Fatal(s.err)
		}
		got := make(vector, width)
		if err := p.Experts(m.expertWeights(prefix), ids, weights, x, got); err != nil {
			t.Fatal(err)
		}
		var peak float64
		for j, v := range got {
			diff := math.Abs(float64(v - want[j]))
			if !(diff < 1e-4) {
				t.Fatalf("%s feature %d: got %g, want %g", prefix, j, v, want[j])
			}
			peak = max(peak, diff)
		}
		t.Logf("%s max absolute difference %.3g", prefix, peak)
	}
	// 故意只存下少量矩阵，同时覆盖常驻和临时区两条路径。
	if err := p.CacheExperts(8 << 20); err != nil {
		t.Fatal(err)
	}
	// 连续两轮都执行图，覆盖首次捕获、普通重放和新会话的状态重置。
	p.Graphs = true
	for i := range 2 {
		hits, bytes := p.Hits, p.Uploaded
		cached, err := m.Run(id, 8)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r.IDs, cached.IDs) || p.Uploaded == bytes {
			t.Fatalf("partial cache: %+v", cached)
		}
		if hits == p.Hits && i == 1 {
			t.Fatal("expected expert hits")
		}
	}
}

// 令 q、k 只在末列取值 1，便能手算每行状态，且覆盖 wave 的最后一个线程。
func TestDeltaHistory(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("build quant.hsaco and enable HIP integration tests")
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	input, out := make(vector, 8256), make(vector, 4096)
	for i := 127; i < 4096; i += 128 {
		input[i] = 1
	}
	for i := range out {
		input[4096+i] = 2
	}
	for i := 8192; i < len(input); i++ {
		input[i] = 0.5
	}
	for _, tc := range []struct {
		layer int
		reset bool
		want  float32
	}{{0, true, 1}, {29, true, 1}, {29, false, 1.25}, {0, false, 1.25}, {0, true, 1}} {
		if err := p.Delta(tc.layer, tc.reset, input, out); err != nil {
			t.Fatal(err)
		}
		for j, v := range out {
			if v != tc.want {
				t.Fatalf("%+v row %d got %g", tc, j, v)
			}
		}
	}
}

func TestMultiTokenPrefill(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prefix, err := m.Encode("Hello, I'm trying to use the")
	if err != nil || !slices.Equal(prefix, []int{9419, 11, 353, 2688, 4313, 310, 958, 279}) {
		t.Fatalf("prefix %v: %v", prefix, err)
	}
	for _, text := range []string{"请用简单的语言解释大模型推理中的预填充和解码有什么区别。", "A  test?!\n\ne\u0301 42"} {
		ids, err := m.Encode(text)
		if err != nil || m.Decode(ids) != text {
			t.Fatalf("%q round trip %v: %v", text, ids, err)
		}
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err = m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	for _, ids := range [][]int{nil, {-1}, {len(m.tokens)}, make([]int, MaxContext)} {
		if _, err = m.RunIDs(ids, 2); err == nil {
			t.Fatal("accepted invalid prompt or generation length")
		}
	}
	// 先连续生成，再把前七个预测放回输入，后续 ID 必须一致。
	full, err := m.Run(prefix[0], 10)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 3} {
		r, err := m.RunIDs(prefix, n)
		if err != nil {
			t.Fatal(err)
		}
		if len(full.IDs) != 10 || !slices.Equal(full.IDs[7:7+n], r.IDs) || r.Prefill <= 0 || r.First < r.Prefill || (n == 1) != (r.Decode == 0) {
			t.Fatalf("prefill mismatch %+v / %+v", full, r)
		}
	}

	// 直接比较全部 2048 个分量，避免只看选词掩盖状态偏差。
	ids := slices.Repeat(prefix, 3)
	for _, n := range []int{3, 8, 9, 17} {
		if err := p.SetMapped(n != 3); err != nil {
			t.Fatal(err)
		}
		run := func(serial bool) vector {
			m.SerialPrefill = serial
			s := m.newSession()
			last := s.prefill(ids[:n])
			if s.err != nil {
				t.Fatal(s.err)
			}
			next := s.hidden(ids[n])
			if s.err != nil {
				t.Fatal(s.err)
			}
			if s.pos != n+1 {
				t.Fatalf("position %d", s.pos)
			}
			return slices.Concat(last, next)
		}
		want, got := run(true), run(false)
		for i, x := range want {
			if x != got[i] {
				t.Fatalf("prefix=%d component=%d serial=%g batch=%g", n, i, x, got[i])
			}
		}

		// 使用同一批量投影，独立检查逐位置提交和图重放两种路径。
		if n == 17 {
			p.Graphs = true
			for _, step := range []bool{true, false} {
				p.SerialState = step
				if !slices.Equal(want, run(false)) {
					t.Fatalf("graph changed state, serial steps=%t", step)
				}
			}
			p.Graphs = false
		}
		if n == 8 {
			if err := p.SetMappedExperts(true); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(want, run(false)) {
				t.Fatal("mapped expert staging changed state")
			}
			if err := p.SetMappedExperts(false); err != nil {
				t.Fatal(err)
			}
		}
	}
}

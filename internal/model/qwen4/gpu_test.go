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
	// 用第一层实际权重验证整层预载，不要求测试机再腾出整个模型的空间。
	weights := m.RoutedMatrices()
	var total int
	for _, w := range weights {
		total += len(w.Data)
	}
	if len(weights) != 120 || total != 20400<<20 {
		t.Fatalf("unexpected expert footprint %d matrices, %d bytes", len(weights), total)
	}
	budget, eager, err := p.PrepareExperts(weights[:3], 256)
	if err != nil {
		t.Fatal(err)
	}
	if !eager || p.DeviceExpertBytes() != budget {
		t.Fatalf("first layer preload: eager=%t bytes=%d/%d", eager, p.DeviceExpertBytes(), budget)
	}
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
		if len(ex) > 0 && name[:6] == "blk.0." && p.Uploaded != 0 {
			t.Fatalf("preloaded matrix uploaded again: %s", name)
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
					results = append(results, s.recurrent(layer, prefix, &history, x, nil, nil))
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
	m.PrefillBatch = 128 // 覆盖 129 个位置拆成两批的情况。
	ids := slices.Repeat(prefix, 17)
	for _, n := range []int{3, 8, 9, 17, 65, 129} {
		if err := p.SetMapped(n != 3); err != nil {
			t.Fatal(err)
		}
		run := func(serial bool) vector {
			m.SerialPrefill = serial
			m.SplitRouter = serial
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
			p.ParallelCopies = true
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

// 同一矩阵的前三个专家分别走常驻池、文件注册和临时上传，第四项重复第二个专家。
func TestRegisteredExpertBudget(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	w := m.tensors["blk.0.ffn_gate_exps.weight"]
	size := uintptr(w.stride * w.rows)
	ids := []int{0, 1, 2, 1}
	x := make(vector, w.cols)
	for i := range x {
		x[i] = float32(i%31-15) / 8
	}
	// 相同地址重新注册，检查 Close 已释放第一轮的注册。
	for range 2 {
		p, err := hip.OpenPacked("../../../build/quant.hsaco")
		if err != nil {
			t.Fatal(err)
		}
		func() {
			defer func() {
				if err := p.Close(); err != nil {
					t.Fatal(err)
				}
			}()
			if err := p.SetMapped(true); err != nil {
				t.Fatal(err)
			}
			project := func() vector {
				y := make(vector, len(ids)*w.rows)
				if err := p.Mul(w.data, w.kind, w.cols, w.rows, ids, x, y); err != nil {
					t.Fatal(err)
				}
				return y
			}
			want := project()
			if err := p.CacheExperts(size); err != nil {
				t.Fatal(err)
			}
			if err := p.RegisterExperts(size); err != nil {
				t.Fatal(err)
			}
			if p.RegisterExperts(size) == nil {
				t.Fatal("accepted second registration budget")
			}
			start := p.Uploaded
			for range 2 {
				if !slices.Equal(want, project()) {
					t.Fatal("registered expert output changed")
				}
			}
			if p.RegisteredBytes() != size || p.Uploaded-start != uint64(3*size) || p.Hits != 4 {
				t.Fatalf("registered=%d copied=%d hits=%d size=%d", p.RegisteredBytes(), p.Uploaded-start, p.Hits, size)
			}
		}()
	}
}

// 比较完整词表的分数，防止只看最终文本掩盖混合精度偏差。
func TestWidePrefillScores(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := p.Close(); err != nil {
			t.Error(err)
		}
	}()
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if size, err := p.PrepareTiles(m.DenseQ8()); err != nil || size == 0 {
		t.Fatalf("preparing Q8 tiles: %v", err)
	}
	checkPair := os.Getenv("PERCH_PAIR") == "1" || os.Getenv("PERCH_HALF_DOWN") == "1"
	if checkPair {
		if _, eager, err := p.PrepareExperts(m.RoutedMatrices(), RoutedExpertCount); err != nil || !eager {
			t.Fatalf("paired expert preload: eager=%t err=%v", eager, err)
		}
	} else if err := p.RegisterExperts(6144 << 20); err != nil {
		t.Fatal(err)
	}
	river := "When the sun came up over the hills we could see the river from our house and the old bridge that led to the town on the other side of the water"
	bridge := river + ". We had made plans to cross the bridge before the first train came in but a man with a red hat was standing in the middle of the road and he"
	scores := func(ids []int, fast, mmq bool) vector {
		p.MMQ = mmq
		p.WMMA = fast
		p.DotExperts = fast
		s := m.newSession()
		h := s.prefill(ids)
		if s.err != nil {
			t.Fatal(s.err)
		}
		v := s.mat("output", h)
		if s.err != nil {
			t.Fatal(s.err)
		}
		return v
	}
	for _, text := range []string{river, bridge, "请用简单的语言解释大模型推理中的预填充和解码有什么区别。", "请用简单的语言解释大模型推理中的预填充和解码有什么区别。请举一个具体的例子。", bridge + " " + river} {
		ids, err := m.Encode(text)
		if err != nil {
			t.Fatal(err)
		}
		ref, got := scores(ids, false, false), scores(ids, true, false)
		m.HostMix = true
		viaHost := scores(ids, true, false)
		m.HostMix = false
		if !slices.Equal(got, viaHost) {
			t.Fatalf("device mix changed logits for %d tokens", len(ids))
		}
		a, err := bestToken(ref)
		if err != nil {
			t.Fatal(err)
		}
		b, err := bestToken(got)
		if err != nil {
			t.Fatal(err)
		}
		cos := float64(dot(ref, got)) / math.Sqrt(float64(dot(ref, ref))*float64(dot(got, got)))
		t.Logf("input=%d reference=%d mixed=%d cosine=%.7f", len(ids), a, b, cos)
		if a != b {
			t.Errorf("top token changed %d -> %d", a, b)
		}
		if !(cos > 0.98) {
			t.Errorf("low logit similarity %.6f", cos)
		}
	}
	// 比较相同混合精度下的两种分批方式，同时检查下一位置所用的历史。
	ids, err := m.Encode(bridge + " " + bridge + " " + bridge + " " + bridge)
	if err != nil || len(ids) != 256 {
		t.Fatalf("long prompt length=%d err=%v", len(ids), err)
	}
	run := func(batch int) vector {
		m.PrefillBatch = batch
		s := m.newSession()
		last := s.prefill(ids)
		if s.err != nil {
			t.Fatal(s.err)
		}
		next := s.hidden(ids[0])
		if s.err != nil {
			t.Fatal(s.err)
		}
		if s.pos != 257 {
			t.Fatalf("position=%d", s.pos)
		}
		return slices.Concat(last, next)
	}
	for _, n := range []int{128, 256} {
		ref, fast := scores(ids[:n], true, false), scores(ids[:n], true, true)
		if checkPair {
			p.HalfDown = os.Getenv("PERCH_HALF_DOWN") == "1"
			p.PairExperts = true
			fused := scores(ids[:n], true, true)
			p.SerialExperts = true
			if !slices.Equal(fused, scores(ids[:n], true, true)) {
				t.Fatal("parallel fused logits changed")
			}
			p.HalfDown = false
			p.PairExperts = false
			a, err := bestToken(fast)
			if err != nil {
				t.Fatal(err)
			}
			b, err := bestToken(fused)
			if err != nil {
				t.Fatal(err)
			}
			cos := float64(dot(fast, fused)) / math.Sqrt(float64(dot(fast, fast))*float64(dot(fused, fused)))
			t.Logf("pair n=%d mmq=%d fused=%d cosine=%.7f", n, a, b, cos)
			if a != b || !(cos > 0.98) {
				t.Errorf("paired logits changed for %d tokens", n)
			}
		}
		p.SerialExperts = true
		if !slices.Equal(ref, scores(ids[:n], true, false)) || !slices.Equal(fast, scores(ids[:n], true, true)) {
			t.Fatalf("parallel experts changed logits for %d tokens", n)
		}
		p.SerialExperts = false
		p.MMQ = false
		a, err := bestToken(ref)
		if err != nil {
			t.Fatal(err)
		}
		b, err := bestToken(fast)
		if err != nil {
			t.Fatal(err)
		}
		cos := float64(dot(ref, fast)) / math.Sqrt(float64(dot(ref, ref))*float64(dot(fast, fast)))
		t.Logf("MMQ n=%d dot=%d mmq=%d cosine=%.7f", n, a, b, cos)
		if a != b || !(cos > 0.98) {
			t.Errorf("MMQ logits changed for %d tokens", n)
		}
	}
	if os.Getenv("PERCH_HALF_DOWN") == "1" {
		p.HalfDown, p.PairExperts = true, true
		if !slices.Equal(run(128), run(0)) {
			t.Fatal("half down split prefill or following decode changed")
		}
		p.HalfDown, p.PairExperts = false, false
	}
	want, got := run(128), run(0)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("256 positions, component=%d split=%g single=%g", i, want[i], got[i])
		}
	}

}

// 用恰好落在 int8 网格上的输入隔离位拆解错误，再单独测普通输入的量化误差。
func TestExpertDot(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	// 同一批用第 0 层检查连续设备地址，第 30 层检查按需上传。
	if _, eager, err := p.PrepareExperts(m.RoutedMatrices()[:3], 256); err != nil || !eager {
		t.Fatalf("preload first layer: eager=%t err=%v", eager, err)
	}
	// 短批覆盖尾组。长批让同一专家连续处理多个满组，同时保留低频专家。
	for _, n := range []int{17, 128, 256} {
		checkExpertDotBatch(t, m, p, n)
	}
}

func checkExpertDotBatch(t *testing.T, m *Model, p *hip.Packed, n int) {
	t.Helper()
	ids := make([]int, n*8)
	for i := range ids {
		ids[i] = i % 13
	}
	ids[0] = 255
	for _, name := range []string{"blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps", "blk.30.ffn_down_exps"} {
		w := m.matrix(name)
		count := len(ids)
		if w.Cols == 2048 {
			count /= 8
		}
		x := make(vector, w.Cols*count)
		ref, got := make(vector, len(ids)*w.Rows), make(vector, len(ids)*w.Rows)
		for _, exact := range []bool{true, false} {
			for i := range x {
				x[i] = float32((i*73)%251-125) / 128
				if exact && i%16 == 0 {
					x[i] = 127.0 / 128
				}
			}
			clear(x[:16])
			for _, fast := range []bool{false, true} {
				p.DotExperts = fast
				y := ref
				if fast {
					y = got
				}
				if err := p.Mul(w.Data, w.Kind, w.Cols, w.Rows, ids, x, y); err != nil {
					t.Fatal(err)
				}
			}
			if n >= 128 && w.Kind <= 13 {
				p.MMQ = true
				mmq := make(vector, len(got))
				if err := p.Mul(w.Data, w.Kind, w.Cols, w.Rows, ids, x, mmq); err != nil {
					t.Fatal(err)
				}
				p.MMQ = false
				var sum, energy float64
				for i, v := range got {
					d := float64(mmq[i] - v)
					sum += d * d
					energy += float64(v) * float64(v)
				}
				rel := math.Sqrt(sum / energy)
				t.Logf("MMQ %s kind=%d n=%d rel=%g", name, w.Kind, n, rel)
				if !(rel < 1e-5) {
					t.Fatal("MMQ error")
				}
			}
			var diff, energy float64
			for i, v := range got {
				d := float64(v - ref[i])
				diff += d * d
				energy += float64(ref[i]) * float64(ref[i])
			}
			rel := math.Sqrt(diff / energy)
			t.Logf("%s tokens=%d exact=%t relative error %.8g", name, n, exact, rel)
			if !(rel < 0.01) || (exact && rel > 1e-5) {
				t.Fatal("expert dot error")
			}
		}
	}
}

// 先用主机旋转作参照，再验证设备路径的历史前缀、新增 K/V 和输出。
func TestAttentionWithPast(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	const prefix = "blk.3."
	const n, past = 17, 5
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		s := m.newSession()
		s.pos = past
		x := make(vector, n*width)
		for i := range x {
			x[i] = float32(i%97-48) / 64
		}
		q, k, v := s.mat(prefix+"attn_q", x), s.mat(prefix+"attn_k", x), s.mat(prefix+"attn_v", x)
		if s.err != nil {
			t.Fatal(s.err)
		}
		qw, kw := s.values(prefix+"attn_q_norm"), s.values(prefix+"attn_k_norm")
		for i := 0; i < len(q); i += 512 {
			rotate(q[i:i+256], qw, past+i/8192)
		}
		for i := 0; i < len(k); i += 256 {
			rotate(k[i:i+256], kw, past+i/512)
		}
		var b state
		b.k, b.v = make(vector, past*512), make(vector, past*512)
		for i := range b.k {
			b.k[i], b.v[i] = float32(i%3), float32(i%7)
		}
		keys, values := slices.Concat(b.k, k), slices.Concat(b.v, v)
		want := make(vector, len(x))
		if used, err := p.PrefillAttention(s.matrix(prefix+"attn_output"), q, keys, values, want); err != nil || !used {
			t.Fatalf("reference attention: %v", err)
		}
		got := s.attention(prefix, &b, x, nil)
		if s.err != nil {
			t.Fatal(s.err)
		}
		if !slices.Equal(keys, b.k) || !slices.Equal(values, b.v) || !slices.Equal(want, got) {
			t.Fatalf("mapped=%t attention or history mismatch", mapped)
		}
	}
}

func TestPLEHistory(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR for real checkpoint tests")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		ref, fast := m.newSession(), m.newSession()
		for _, n := range []int{17, 128} {
			ids := make([]int, n)
			for i := range ids {
				ids[i] = 100 + i
			}
			x := make(vector, n*wide)
			for i := range x {
				x[i] = float32(i%113-56) / 128
			}
			y := slices.Clone(x)
			p.HostPLE = true
			ref.ple(ids, x, nil)
			p.HostPLE = false
			fast.ple(ids, y, nil)
			if ref.err != nil || fast.err != nil {
				t.Fatalf("reference=%v gpu=%v", ref.err, fast.err)
			}
			check := func(name string, a, b vector) {
				var worst float64
				for i, v := range a {
					worst = max(worst, math.Abs(float64(v-b[i])))
				}
				t.Logf("mapped=%t n=%d %s max abs=%g", mapped, n, name, worst)
				if !(worst < 1e-5) {
					t.Fail()
				}
			}
			check("residual", x, y)
			check("history", ref.pleHistory, fast.pleHistory)
		}
	}
}

// 同一层、同一份路由，比较分开的三个算子和融合算子，包含只有一个槽的专家。
func TestPairedExperts(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN4_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN4_DIR")
	}
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	mats := m.RoutedMatrices()
	if _, ok, err := p.PrepareExperts(append(slices.Clone(mats[:3]), mats[90:93]...), 256); err != nil || !ok {
		t.Fatalf("preload %t %v", ok, err)
	}
	for _, prefix := range []string{"blk.0.", "blk.30."} {
		w := m.expertWeights(prefix)
		for _, data := range [][]byte{w.Shared.Gate.Data, w.Shared.Up.Data, w.Shared.Down.Data, w.SharedGate.Data} {
			if err = p.PreparePacked(data); err != nil {
				t.Fatal(err)
			}
		}
		p.WMMA, p.DotExperts, p.MMQ = true, true, true
		for _, n := range []int{17, 128, 256} {
			ids, weights, x := make([]int, n*8), make(vector, n*8), make(vector, n*2048)
			for i := range ids {
				ids[i] = i % 97
				weights[i] = 0.125
			}
			ids[0] = 255
			for i := range x {
				x[i] = float32(i*73%251-125) / 128
			}
			run := func(pair, half bool) vector {
				p.HalfDown = half
				p.PairExperts = pair
				p.Projections = &hip.ProjectionTiming{}
				y := make(vector, len(x))
				if err := p.Experts(w, ids, weights, x, y); err != nil {
					t.Fatal(err)
				}
				a := p.Projections
				if pair && a.PairSlots != len(ids) {
					t.Fatal("fusion not exercised")
				}
				if half && a.HalfSlots != len(ids) {
					t.Fatal("half down not exercised")
				}
				t.Logf("n=%d pair=%t half=%t kind=%d padded=%d down=%v", n, pair, half, w.Routed.Down.Kind, a.PairPadded, a.Down)
				return y
			}
			ref := run(false, false)
			for _, got := range []vector{run(true, false), run(true, true)} {
				var diff, norm float64
				for i, v := range ref {
					d := float64(v - got[i])
					diff += d * d
					norm += float64(v) * float64(v)
				}
				rel := math.Sqrt(diff / norm)
				t.Logf("n=%d relative error=%g", n, rel)
				if !(rel < 0.04) {
					t.Fatal("paired experts mismatch")
				}
			}
		}
	}
}

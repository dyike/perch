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
	for _, name := range []string{"blk.0.attn_qkv_gate", "blk.0.ffn_gate_exps", "blk.0.ffn_down_exps", "blk.30.ffn_down_exps", "output"} {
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
	m.SplitMoE = true
	r, err := m.Run(id, 8)
	m.SplitMoE = false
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

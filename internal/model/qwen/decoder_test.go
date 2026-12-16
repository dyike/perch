package qwen

import (
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/cpu"
)

func TestGreedy(t *testing.T) {
	id, err := Greedy([]float32{-5, -2, -2})
	if err != nil || id != 1 {
		t.Fatalf("got %d, %v", id, err)
	}
	for _, bad := range [][]float32{nil, {0, float32(math.NaN())}, {float32(math.Inf(-1))}} {
		if _, err := Greedy(bad); err == nil {
			t.Fatalf("accepted %v", bad)
		}
	}
}

// 在输出投影失败时，所有层都已经计算过，最容易暴露缓存提前提交的问题。
type failOutput struct{ cpu.Backend }

func (f failOutput) MatVec(y, w, x []float32) error {
	if len(y) == 3 {
		return errors.New("test output failure")
	}
	return f.Backend.MatVec(y, w, x)
}

func TestDecoderSession(t *testing.T) {
	c := config{Width: 2, Heads: 1, KVHeads: 1, Theta: 100, MaxPositions: 2, Vocab: 3, Epsilon: 1e-6}
	mat := linear{weight: []float32{1, 0, 0, 1}}
	scale := []float32{1, 1}
	p := &projections{c: c, scale: scale, q: mat, k: mat, v: mat}
	l := layer{p, mat, feedForward{scale, mat, mat, mat, c.Epsilon}}
	emb := []float32{1, 0, 0, 1, 1, 1}
	m := &Decoder{c: c, d: cpu.Backend{}, layers: []layer{l, l}, embedding: slices.Clone(emb), scale: scale, output: linear{weight: emb}}
	s := m.NewSession()
	if _, err := s.Advance([]int{0}); err != nil {
		t.Fatal(err)
	}
	for _, ids := range [][]int{nil, {-1}, {3}, {1, 2}} {
		if _, err := s.Advance(ids); err == nil {
			t.Fatalf("accepted %v", ids)
		}
	}
	m.d = failOutput{}
	if _, err := s.Advance([]int{1}); err == nil {
		t.Fatal("expected output failure")
	}
	for _, history := range s.history {
		if len(history) != 1 {
			t.Fatal("cache changed on error")
		}
	}
	m.d = cpu.Backend{}
	got, err := s.Advance([]int{1})
	if err != nil {
		t.Fatal(err)
	}
	want, err := m.NewSession().Advance([]int{0, 1})
	if err != nil || !slices.Equal(got, want) || !slices.Equal(m.embedding, emb) {
		t.Fatalf("retry %v, full %v, error %v", got, want, err)
	}
}

func TestDecoderCheckpoint(t *testing.T) { checkDecoder(t, cpu.Backend{}) }

func checkDecoder(t *testing.T, d compute.Device) {
	t.Helper()
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	m, err := Load(d, dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.layers) != 24 || &m.embedding[0] != &m.output.weight[0] {
		t.Fatal("expected 24 layers with tied embeddings")
	}
	s := m.NewSession()
	ids := []int{0, 1, 2}
	var logits []float32
	// 独立的双精度计算得到的预测及词表首尾分数。
	for _, tc := range []struct {
		next              int
		peak, first, last float64
	}{
		{16, 12.42308444, 7.70980895, -.55496828}, {15, 13.09575185, 8.55909939, -1.79728016},
	} {
		logits, err = s.Advance(ids)
		if err != nil {
			t.Fatal(err)
		}
		best, err := Greedy(logits)
		if err != nil || best != tc.next || len(logits) != 151936 {
			t.Fatalf("best=%d size=%d err=%v", best, len(logits), err)
		}
		for i, want := range map[int]float64{0: tc.first, best: tc.peak, len(logits) - 1: tc.last} {
			if math.Abs(float64(logits[i])-want) > 1e-3 {
				t.Fatalf("logit %d: %g want %g", i, logits[i], want)
			}
		}
		t.Logf("next=%d score=%.8g", best, logits[best])
		ids = []int{best}
	}
	full, err := m.NewSession().Advance([]int{0, 1, 2, 16})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(full, logits) {
		t.Fatal("cached and full logits differ")
	}
}

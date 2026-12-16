package qwen

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
)

func TestSplitHalfRoPE(t *testing.T) {
	x := []float32{1, 2, 0, 0, 0, 0, 1, 2}
	original := slices.Clone(x)
	rotate(x, 4, 0, 100)
	if !slices.Equal(x, original) {
		t.Fatal("position zero changed input")
	}
	rotate(x, 4, 1, 100)
	// The first pair rotates by 1 radian, the second by 1/sqrt(100).
	want := []float64{math.Cos(1), 2 * math.Cos(.1), math.Sin(1), 2 * math.Sin(.1), -math.Sin(1), -2 * math.Sin(.1), math.Cos(1), 2 * math.Cos(.1)}
	for i, v := range x {
		if !(math.Abs(float64(v)-want[i]) < 1e-6) {
			t.Fatalf("component %d: got %g want %g", i, v, want[i])
		}
	}
}

func TestGroupedAttention(t *testing.T) {
	c := config{Width: 8, Heads: 4, KVHeads: 2}
	q := []float32{1, 0, 0, 1, 1, 0, 0, 1}
	history := []kv{
		{[]float32{2000, 0, 0, 0}, []float32{1, 2, 3, 4}},
		{[]float32{0, 0, 0, 2000}, []float32{5, 6, 7, 8}},
	}
	first, prob := groupedAttention(q, history[:1], c, 0)
	if !slices.Equal(first, []float32{1, 2, 1, 2, 3, 4, 3, 4}) || !slices.Equal(prob, []float64{1}) {
		t.Fatalf("first position: %v %v", first, prob)
	}
	out, prob := groupedAttention(q, history, c, 2)
	if !slices.Equal(out, []float32{1, 2, 3, 4, 5, 6, 7, 8}) || !slices.Equal(prob, []float64{.5, .5}) {
		t.Fatalf("two positions: %v %v", out, prob)
	}
}

func TestAttentionCheckpoint(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	// Independent float64 reference with complex multiplication for RoPE.
	var previous []float32
	for _, tc := range []struct {
		head, kv int
		prob     []float64
	}{
		{6, 0, []float64{.188174592909, .109639322982, .702186084109}},
		{7, 1, []float64{.580360139437, .418043520626, .001596339937}},
	} {
		result, err := Attention(cpu.Backend{}, dir, []int{0, 1, 2}, tc.head)
		if err != nil {
			t.Fatal(err)
		}
		if result.KVHead != tc.kv || len(result.Scores) != 3 || len(result.Hidden) != 896 {
			t.Fatal("unexpected group or dimensions")
		}
		for i, want := range tc.prob {
			if !(math.Abs(result.Scores[i]-want) < 5e-6) {
				t.Fatalf("head %d: %v", tc.head, result.Scores)
			}
		}
		if previous != nil && !slices.Equal(previous, result.Hidden) {
			t.Fatal("trace selection changed projection")
		}
		previous = result.Hidden
		for i, want := range map[int]float64{0: -.025597077084, 447: -.016471870699, 448: .025873848907, 895: .007697733769} {
			if !(math.Abs(float64(previous[i])-want) < 1e-6) {
				t.Fatalf("hidden[%d] = %g, want %g", i, previous[i], want)
			}
		}
	}
}

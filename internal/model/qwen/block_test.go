package qwen

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
)

func TestSwiGLU(t *testing.T) {
	gate := []float32{0, 1, -1, 2}
	up := []float32{3, 2, 2, 1}
	swiglu(gate, up)
	for i, want := range []float64{0, 1.462117157, -0.537882843, 1.761594156} {
		if !(math.Abs(float64(up[i])-want) < 1e-6) {
			t.Fatalf("index %d: got %g want %g", i, up[i], want)
		}
	}
}

func TestFeedForward(t *testing.T) {
	// 输入 [2,0] 归一化成 [1,0]。扩成三维后，gate=[1,0,-1]，up=[2,9,2]。
	f := feedForward{
		scale: []float32{1, 1}, epsilon: 2,
		gate: linear{weight: []float32{1, 0, 0, 0, -1, 0}},
		up:   linear{weight: []float32{2, 0, 9, 0, 2, 0}},
		down: linear{weight: []float32{1, 1, 0, 0, 1, 1}},
	}
	h := []float32{2, 0}
	got, err := f.apply(cpu.Backend{}, h)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(h, []float32{2, 0}) {
		t.Fatal("residual modified")
	}
	for i, want := range []float64{3.462117157, -0.537882843} {
		if !(math.Abs(float64(got[i])-want) < 1e-6) {
			t.Fatalf("got %v", got)
		}
	}
}

func TestBlockCheckpoint(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	d := cpu.Backend{}
	got, err := Block(d, dir, []int{0, 1, 2})
	if err != nil {
		t.Fatal(err)
	}
	// Independent float64 reference using a causal mask and matrix products.
	want := [][3]float64{{.13875361, -.06643695, .02257316}, {.38276022, .03092244, .22509923}, {.10317992, -.08890549, -.00262893}}
	if len(got) != len(want) {
		t.Fatalf("got %d positions", len(got))
	}
	for pos, row := range got {
		if len(row) != 896 {
			t.Fatalf("width %d", len(row))
		}
		for i, col := range []int{0, 447, 895} {
			if !(math.Abs(float64(row[col])-want[pos][i]) < 5e-6) {
				t.Fatalf("position %d index %d: %g", pos, col, row[col])
			}
		}
	}
	// 末尾新增的 token 不应改变前面位置的输出。
	prefix, err := Block(d, dir, []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(prefix) != 2 || !slices.Equal(prefix[0], got[0]) || !slices.Equal(prefix[1], got[1]) {
		t.Fatal("future token changed prefix")
	}
}

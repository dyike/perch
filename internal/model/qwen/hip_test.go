//go:build hip && linux && amd64

package qwen

import (
	"math"
	"os"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
	"github.com/dyike/perch/internal/compute/hip"
)

func TestQwenCheckpoint(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	ref, err := Project(cpu.Backend{}, dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := hip.New()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := gpu.Close(); err != nil {
			t.Error(err)
		}
	}()
	got, err := Project(gpu, dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	// First components computed independently using Python float64 and math.fsum.
	for _, v := range []struct {
		name     string
		cpu, hip []float32
		size     int
		first    float64
	}{
		{"Q", ref.Q, got.Q, 896, 0.05879726230222837},
		{"K", ref.K, got.K, 128, -8.833142520022086},
		{"V", ref.V, got.V, 128, -0.004304343542716334},
	} {
		if len(v.cpu) != v.size || len(v.hip) != v.size || math.Abs(float64(v.cpu[0])-v.first) > 2e-6 {
			t.Fatalf("unexpected %s projection", v.name)
		}
		var largest float64
		for i, w := range v.cpu {
			diff := math.Abs(float64(v.hip[i]) - float64(w))
			if !(diff <= 2e-5+1e-5*math.Abs(float64(w))) {
				t.Fatalf("%s[%d] CPU %g HIP %g", v.name, i, w, v.hip[i])
			}
			largest = max(largest, diff)
		}
		t.Logf("%s[%d] max absolute error %.8g", v.name, v.size, largest)
	}
}

func TestAttentionHIP(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	ids := []int{0, 1, 2}
	ref, err := Attention(cpu.Backend{}, dir, ids, 7)
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := hip.New()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := gpu.Close(); err != nil {
			t.Error(err)
		}
	}()
	got, err := Attention(gpu, dir, ids, 7)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Hidden) != 896 || len(got.Scores) != len(ids) || got.KVHead != 1 {
		t.Fatal("incorrect shape or group")
	}
	for i, want := range ref.Scores {
		if !(math.Abs(got.Scores[i]-want) < 1e-5) {
			t.Fatalf("attention weight %d: %v vs %v", i, want, got.Scores[i])
		}
	}
	var largest float64
	for i, want := range ref.Hidden {
		diff := math.Abs(float64(got.Hidden[i]) - float64(want))
		if !(diff < 1e-5) {
			t.Fatalf("hidden[%d] CPU %g HIP %g", i, want, got.Hidden[i])
		}
		largest = max(largest, diff)
	}
	t.Logf("hidden[%d] max absolute error %.8g", len(got.Hidden), largest)
}

func TestBlockHIP(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	ids := []int{0, 1, 2}
	ref, err := Block(cpu.Backend{}, dir, ids)
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := hip.New()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := gpu.Close(); err != nil {
			t.Error(err)
		}
	}()
	got, err := Block(gpu, dir, ids)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(ids) {
		t.Fatalf("got %d positions", len(got))
	}
	var largest float64
	for pos, row := range got {
		if len(row) != 896 {
			t.Fatalf("width %d", len(row))
		}
		for i, v := range row {
			diff := math.Abs(float64(v) - float64(ref[pos][i]))
			if !(diff < 1e-5) {
				t.Fatalf("position %d hidden[%d] CPU %g HIP %g", pos, i, ref[pos][i], v)
			}
			largest = max(largest, diff)
		}
	}
	t.Logf("3 x 896 max absolute error %.8g", largest)
}

func TestDecoderHIP(t *testing.T) {
	if os.Getenv("PERCH_QWEN_DIR") == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	d, err := hip.New()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	}()
	checkDecoder(t, d)
}

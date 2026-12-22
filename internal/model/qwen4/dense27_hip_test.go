//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

func denseReference(m compute.PackedMatrix, x []float32) []float32 {
	out := make([]float32, m.Rows)
	stride := rowBytes(m.Kind, m.Cols)
	row := make([]float32, m.Cols)
	for i := range out {
		unpack(m.Kind, m.Data[i*stride:], row)
		out[i] = dot(row, x)
	}
	return out
}

func TestDense27FFN(t *testing.T) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	if path == "" {
		t.Skip("set PERCH_QWEN38_GGUF")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	w, err := OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	counts := map[int]int{}
	var layers [65]compute.ExpertFFN
	x := make([]float32, 5120*9)
	for i := range x {
		x[i] = float32((i*71+i/23)%503-251) / 128
	}
	for block := range layers {
		f, err := w.FFN(block)
		check(err)
		layers[block] = f
		for _, m := range []compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			counts[m.Kind]++
			check(p.PreparePacked(m.Data))
			out := make([]float32, m.Rows)
			check(p.Mul(m.Data, m.Kind, m.Cols, m.Rows, nil, x[:m.Cols], out))
			row := make([]float32, m.Cols)
			stride := rowBytes(m.Kind, m.Cols)
			for _, i := range []int{0, 1, m.Rows / 2, m.Rows - 1} {
				unpack(m.Kind, m.Data[i*stride:], row)
				want := dot(row, x[:m.Cols])
				if !(math.Abs(float64(out[i]-want)) < 0.0001*(1+math.Abs(float64(want)))) {
					t.Fatalf("block %d kind %d row %d got %g want %g", block, m.Kind, i, out[i], want)
				}
			}
		}
		if block < 2 || block == 3 || block == 59 {
			gate := denseReference(f.Gate, x[:5120])
			up := denseReference(f.Up, x[:5120])
			for i, g := range gate {
				gate[i] = float32(float64(g)/(1+math.Exp(-float64(g)))) * up[i]
			}
			want := denseReference(f.Down, gate)
			got := make([]float32, len(want))
			check(p.DenseFFN(f, x[:5120], got))
			var diff, norm float64
			for i, v := range got {
				d := float64(v - want[i])
				diff += d * d
				norm += float64(want[i]) * float64(want[i])
			}
			rel := math.Sqrt(diff / norm)
			if !(rel < 1e-5) {
				t.Fatalf("block %d relative L2 %g", block, rel)
			}
			t.Logf("block %d relative L2 %.3g", block, rel)
			ref := make([]float32, len(x))
			for i := 0; i < len(x); i += 5120 {
				check(p.DenseFFN(f, x[i:i+5120], ref[i:i+5120]))
			}
			for n := 2; n <= 9; n++ {
				batch := make([]float32, n*5120)
				check(p.DenseFFN(f, x[:len(batch)], batch))
				if !slices.Equal(batch, ref[:len(batch)]) {
					t.Fatalf("block %d batch %d", block, n)
				}
			}
		}
	}
	t.Log(counts)
	if len(counts) != 6 {
		t.Fatal("missing FFN quantization formats", counts)
	}
	// Mapped allocations share the same x and y offsets as device allocations.
	batch := x[:7*5120]
	want, got := make([]float32, len(batch)), make([]float32, len(batch))
	check(p.DenseFFN(layers[0], batch, want))
	check(p.SetMapped(true))
	check(p.DenseFFN(layers[0], batch, got))
	if !slices.Equal(got, want) {
		t.Fatal("mapped FFN mismatch")
	}
	check(p.SetMapped(false))
	for _, n := range []int{1, 2, 5, 8} {
		out := make([]float32, n*5120*64)
		var ref []float32
		for run := 0; run < 6; run++ {
			for i := range 2 {
				p.DisableShortMM = (run+i)%2 == 0
				start := time.Now()
				for b, f := range layers[:64] {
					check(p.DenseFFN(f, x[:n*5120], out[b*n*5120:(b+1)*n*5120]))
				}
				ms := float64(time.Since(start)) / 1e6
				if ref == nil {
					ref = slices.Clone(out)
				} else if !slices.Equal(out, ref) {
					t.Fatal("different FFN output", n, run, i)
				}
				fmt.Printf("FFN27,%d,%d,%t,%.3f\n", n, run, !p.DisableShortMM, ms)
			}
		}
	}
}

//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/model/qwen4"
)

// Measure one decode pass over the real trunk projections, grouped by GGUF kind.
func TestDense27DecodeMV(t *testing.T) {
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
	w, err := qwen4.OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	if slices.Contains(p.denseMVK[:], uintptr(0)) || p.denseMVXS == 0 || p.denseMVNL == 0 {
		t.Fatal("rebuild with scripts/build-quant")
	}
	byKind := map[int][]compute.PackedMatrix{}
	add := func(ms ...compute.PackedMatrix) {
		for _, m := range ms {
			if m.Kind != 20 && m.Kind != 23 && (m.Kind < 12 || m.Kind > 14) {
				continue
			}
			check(p.PreparePacked(m.Data))
			byKind[m.Kind] = append(byKind[m.Kind], m)
		}
	}
	for i := range 64 {
		f, err := w.FFN(i)
		check(err)
		add(f.Gate, f.Up, f.Down)
		if i%4 == 3 {
			a, err := w.Attention(i, 1)
			check(err)
			add(a.Q, a.K, a.V, a.Out)
		} else {
			g, err := w.GDN(i)
			check(err)
			add(g.QKV, g.Gate, g.Alpha, g.Beta, g.Out)
		}
	}
	x := make([]float32, 17408)
	for i := range x {
		x[i] = float32((i*17+i/31)%97-48) / 32
	}
	check(p.writeInput(p.x, x))
	for _, kind := range []int{12, 13, 14, 20, 23} {
		ms := byKind[kind]
		total, size := 0, 0
		for _, m := range ms {
			total += m.Rows
			size += len(m.Data)
		}
		if total == 0 || total > workspace {
			t.Fatalf("unexpected row count %d", total)
		}
		ref, got := make([]float32, total), make([]float32, total)
		for r := range 8 {
			for j := range 2 {
				path := (r + j) % 2
				p.DisableIQ4MV = kind >= 20 && path == 0
				p.DisableDenseK = kind <= 14 && path == 0
				if r == 0 {
					check(p.writeInput(p.y, make([]float32, total)))
				}
				start := time.Now()
				off := 0
				for _, m := range ms {
					check(p.dense(m, p.x, p.y+uintptr(off*4), 1, m.Cols, m.Rows))
					off += m.Rows
				}
				check(p.check("sync", p.mapped.sync(0)))
				msElapsed := float64(time.Since(start)) / 1e6
				fmt.Printf("MV27,%d,%d,%d,%.4f,%.1f\n", kind, r, path, msElapsed, float64(size)/msElapsed/1e6)
				if r == 0 {
					if path == 0 {
						check(p.readOutput(p.y, ref))
					} else {
						check(p.readOutput(p.y, got))
						if !slices.Equal(got, ref) {
							t.Fatalf("kind %d output changed", kind)
						}
					}
				}
			}
		}
	}
}

// Compare all tile counts and partial last tiles against FP32 projections.
func TestDense27Panels(t *testing.T) {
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
	w, err := qwen4.OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	seen := map[int]bool{}
	for i := range 64 {
		f, err := w.FFN(i)
		check(err)
		for _, m := range []compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			if m.Kind == 11 || seen[m.Kind] {
				continue
			}
			seen[m.Kind] = true
			if slices.Contains(p.densePanel[m.Kind][:], uintptr(0)) {
				t.Fatal("rebuild dense panel kernels")
			}
			check(p.PreparePacked(m.Data))
			for _, n := range []int{3, 16, 19, 32, 44, 64, 65, 129} {
				x := make([]float32, n*m.Cols)
				for j := range x {
					x[j] = float32((j*17+j/31)%97-48) / 32
				}
				ref, got := make([]float32, n*m.Rows), make([]float32, n*m.Rows)
				p.WMMA = false
				check(p.Dense(m, x, ref))
				p.WMMA = true
				check(p.Dense(m, x, got))
				var d, sum float64
				for j, v := range ref {
					diff := float64(got[j] - v)
					d += diff * diff
					sum += float64(v) * float64(v)
				}
				rel := math.Sqrt(d / sum)
				t.Logf("kind=%d n=%d rel=%.6g", m.Kind, n, rel)
				if !(rel < 0.002) {
					t.Fatalf("wrong panel output")
				}
			}
		}
	}
	if len(seen) != 5 {
		t.Fatal("missing formats", seen)
	}
}

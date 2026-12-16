//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
)

// Qwen2.5-0.5B projection shapes, synthetic FP32 values.
func BenchmarkMatVec(b *testing.B) {
	for _, rows := range []int{896, 4864} {
		a, x, y, want := make([]float32, rows*896), make([]float32, 896), make([]float32, rows), make([]float32, rows)
		for i := range a {
			a[i] = float32(i%11 - 5)
		}
		for i := range x {
			x[i] = float32(i%7 - 3)
		}
		if err := (cpu.Backend{}).MatVec(want, a, x); err != nil {
			b.Fatal(err)
		}
		for _, mode := range []string{"fresh", "reuse", "resident"} {
			b.Run(fmt.Sprintf("%dx896/%s", rows, mode), func(b *testing.B) {
				gpu, err := New()
				if err != nil {
					b.Fatal(err)
				}
				b.Cleanup(func() {
					if err := gpu.Close(); err != nil {
						b.Error(err)
					}
				})
				if mode == "resident" {
					if err := gpu.Prepare(a); err != nil {
						b.Fatal(err)
					}
				}
				if err := gpu.MatVec(y, a, x); err != nil {
					b.Fatal(err)
				}
				if !slices.Equal(y, want) {
					b.Fatal("GPU result differs from CPU")
				}
				b.ReportAllocs()
				for b.Loop() {
					if mode == "fresh" {
						if err := gpu.Close(); err != nil {
							b.Fatal(err)
						}
						gpu, err = New()
						if err != nil {
							b.Fatal(err)
						}
					}
					if err := gpu.MatVec(y, a, x); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
)

func TestMatVec(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := b.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, cols := range []int{2, 8, 9, 31, 32, 33, 65} {
		t.Run(fmt.Sprintf("3x%d", cols), func(t *testing.T) {
			// Small integers keep every intermediate sum exact in float32.
			a, x := make([]float32, 3*cols), make([]float32, cols)
			for i := range a {
				a[i] = float32(i%11 - 5)
			}
			for j := range x {
				x[j] = float32(j%7 - 3)
			}
			got, want := make([]float32, 3), make([]float32, 3)
			if err := (cpu.Backend{}).MatVec(want, a, x); err != nil {
				t.Fatal(err)
			}
			if err := b.MatVec(got, a, x); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("HIP %v, CPU %v", got, want)
			}
		})
	}
}

func TestResidentLifecycle(t *testing.T) {
	gpu, err := New()
	if err != nil {
		t.Fatal(err)
	}
	d := gpu.(*device)
	t.Cleanup(func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	})
	// Instrument only this handle, leaving the process-wide bindings intact.
	local := *d.api
	d.api = &local
	upload, malloc, free := local.upload, local.malloc, local.free
	var uploads, allocs, frees int
	local.upload = func(dst uintptr, src *float32, size uintptr, kind int32) int32 {
		uploads++
		return upload(dst, src, size, kind)
	}
	local.malloc = func(dst *uintptr, size uintptr) int32 { allocs++; return malloc(dst, size) }
	local.free = func(ptr uintptr) int32 { frees++; return free(ptr) }
	a, x, y := []float32{1, 2, 3, 4}, []float32{1, 2}, make([]float32, 2)
	if err := d.Prepare(a, a); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		if err := d.MatVec(y, a, x); err != nil {
			t.Fatal(err)
		}
	}
	if uploads != 4 || allocs != 2 {
		t.Fatalf("got %d uploads, %d allocations, want 1 weight + 3 vectors, 2 allocations", uploads, allocs)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if frees != allocs {
		t.Fatalf("allocated %d, freed %d", allocs, frees)
	}
	if d.MatVec(y, a, x) != errClosed || d.Prepare(a) != errClosed {
		t.Fatal("closed device accepted work")
	}
}

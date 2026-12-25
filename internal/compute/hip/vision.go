//go:build hip && linux && amd64

package hip

import (
	"fmt"

	"github.com/ebitengine/purego"
)

// VisionGEMM reuses a single workspace across the projector's layers.
// Rows of w are output channels. rocBLAS sees the row-major inputs transposed.
func VisionGEMM() (func(x, w, y []float32, k int) error, func(), error) {
	a, err := load()
	if err != nil {
		return nil, nil, err
	}
	lib, err := purego.Dlopen("librocblas.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, nil, err
	}
	var gemm func(uintptr, int32, int32, int32, int32, int32, *float32, uintptr, int32, uintptr, int32, *float32, uintptr, int32) int32
	if err := bind(lib, "rocblas_sgemm", &gemm); err != nil {
		purego.Dlclose(lib)
		return nil, nil, err
	}
	var handle, base, capacity uintptr
	if rc := a.create(&handle); rc != 0 {
		purego.Dlclose(lib)
		return nil, nil, fmt.Errorf("vision rocBLAS handle: %d", rc)
	}
	close := func() {
		if base != 0 {
			a.free(base)
		}
		a.destroy(handle)
		purego.Dlclose(lib)
	}
	return func(x, w, y []float32, k int) error {
		if k <= 0 || len(x) == 0 || len(w) == 0 || len(x)%k != 0 || len(w)%k != 0 || len(y) != (len(x)/k)*(len(w)/k) {
			return fmt.Errorf("invalid vision matrix dimensions")
		}
		size := uintptr(len(x)+len(w)+len(y)) * 4
		if size > capacity {
			if base != 0 {
				a.free(base)
				base = 0
				capacity = 0
			}
			if err := a.check("vision workspace", a.malloc(&base, size)); err != nil {
				return err
			}
			capacity = size
		}
		wp := base + uintptr(len(x))*4
		yp := wp + uintptr(len(w))*4
		if err := a.check("vision input", a.upload(base, &x[0], wp-base, hostToDevice)); err != nil {
			return err
		}
		if err := a.check("vision weights", a.upload(wp, &w[0], yp-wp, hostToDevice)); err != nil {
			return err
		}
		one, zero := float32(1), float32(0)
		m, n, l := int32(len(w)/k), int32(len(x)/k), int32(k)
		if rc := gemm(handle, transpose, 111, m, n, l, &one, wp, l, base, l, &zero, yp, m); rc != 0 {
			return fmt.Errorf("vision sgemm: %d", rc)
		}
		return a.check("vision output", a.download(&y[0], yp, uintptr(len(y))*4, deviceToHost))
	}, close, nil
}

//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"sync"

	"github.com/ebitengine/purego"
)

// Device addresses and opaque handles are pointer-sized. rocblas_int and
// the HIP/rocBLAS enums are 32-bit in the standard (non-ILP64) API.
type api struct {
	malloc func(*uintptr, uintptr) int32
	free   func(uintptr) int32
	// Bind hipMemcpy in both directions so Go pointers stay typed during the call.
	upload      func(dst uintptr, src *float32, size uintptr, kind int32) int32
	download    func(dst *float32, src uintptr, size uintptr, kind int32) int32
	errorString func(int32) string
	create      func(*uintptr) int32
	destroy     func(uintptr) int32
	sgemv       func(handle uintptr, trans, m, n int32, alpha *float32, a uintptr, lda int32, x uintptr, incx int32, beta *float32, y uintptr, incy int32) int32
}

func bind(lib uintptr, name string, fn any) error {
	sym, err := purego.Dlsym(lib, name)
	if err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	purego.RegisterFunc(fn, sym)
	return nil
}

// Registered functions remain valid while the libraries stay loaded.
var load = sync.OnceValues(func() (*api, error) {
	hip, err := purego.Dlopen("libamdhip64.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, fmt.Errorf("load HIP: %w", err)
	}
	blas, err := purego.Dlopen("librocblas.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		purego.Dlclose(hip)
		return nil, fmt.Errorf("load rocBLAS: %w", err)
	}
	a := new(api)
	for _, s := range []struct {
		lib  uintptr
		name string
		fn   any
	}{
		{hip, "hipMalloc", &a.malloc}, {hip, "hipFree", &a.free},
		{hip, "hipMemcpy", &a.upload}, {hip, "hipMemcpy", &a.download}, {hip, "hipGetErrorString", &a.errorString},
		{blas, "rocblas_create_handle", &a.create}, {blas, "rocblas_destroy_handle", &a.destroy},
		{blas, "rocblas_sgemv", &a.sgemv},
	} {
		if err := bind(s.lib, s.name, s.fn); err != nil {
			purego.Dlclose(blas)
			purego.Dlclose(hip)
			return nil, err
		}
	}
	return a, nil
})

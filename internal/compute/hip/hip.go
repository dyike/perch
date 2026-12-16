//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const (
	hostToDevice = 1
	deviceToHost = 2
	transpose    = 112
	width        = unsafe.Sizeof(float32(0))
)

// A typed pointer keeps the backing array alive. Length distinguishes
// matrices that start at the same element of a packed weight file.
type key struct {
	first    *float32
	elements int
}

type device struct {
	*api
	mu                sync.Mutex
	handle            uintptr
	weights           map[key]uintptr
	scratch, capacity uintptr
	alpha, beta       float32
}

func New() (compute.Device, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	d := &device{api: a, weights: make(map[key]uintptr), alpha: 1}
	if status := a.create(&d.handle); status != 0 {
		return nil, fmt.Errorf("rocblas_create_handle: status %d", status)
	}
	return d, nil
}

func (a *api) check(op string, status int32) error {
	if status != 0 {
		return fmt.Errorf("%s: %s", op, a.errorString(status))
	}
	return nil
}

var errClosed = errors.New("HIP device closed")

func (d *device) Prepare(matrices ...[]float32) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle == 0 {
		return errClosed
	}
	for _, matrix := range matrices {
		if len(matrix) == 0 {
			return errors.New("empty HIP matrix")
		}
		k := key{&matrix[0], len(matrix)}
		if _, ok := d.weights[k]; ok {
			continue
		}
		size := uintptr(len(matrix)) * width
		var ptr uintptr
		if err := d.check("allocate weight", d.malloc(&ptr, size)); err != nil {
			return err
		}
		if err := d.check("upload weight", d.upload(ptr, k.first, size, hostToDevice)); err != nil {
			return errors.Join(err, d.check("free weight", d.free(ptr)))
		}
		d.weights[k] = ptr
	}
	return nil
}

func (d *device) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle == 0 {
		return nil
	}
	var err error
	if status := d.destroy(d.handle); status != 0 {
		err = fmt.Errorf("rocblas_destroy_handle: status %d", status)
	}
	d.handle = 0
	for _, ptr := range d.weights {
		err = errors.Join(err, d.check("free weight", d.free(ptr)))
	}
	d.weights = nil
	if d.scratch != 0 {
		err = errors.Join(err, d.check("free scratch", d.free(d.scratch)))
	}
	return err
}

func (d *device) reserve(size uintptr) error {
	if d.capacity >= size {
		return nil
	}
	if d.scratch != 0 {
		if err := d.check("free scratch", d.free(d.scratch)); err != nil {
			return err
		}
		d.scratch, d.capacity = 0, 0
	}
	var ptr uintptr
	if err := d.check("allocate scratch", d.malloc(&ptr, size)); err != nil {
		return err
	}
	d.scratch, d.capacity = ptr, size
	return nil
}

func (d *device) MatVec(dst, matrix, vector []float32) error {
	rows, cols := len(dst), len(vector)
	if rows == 0 || cols == 0 || rows > math.MaxInt32 || cols > math.MaxInt32 || len(matrix) != rows*cols {
		return fmt.Errorf("invalid HIP MatVec shape: %d x %d, %d weights", rows, cols, len(matrix))
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle == 0 {
		return errClosed
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	// Scratch starts with x and y. Only mutable matrices need extra space.
	sizeX, sizeY := uintptr(cols)*width, uintptr(rows)*width
	size := sizeX + sizeY
	a, resident := d.weights[key{&matrix[0], len(matrix)}]
	if !resident {
		size += uintptr(len(matrix)) * width
	}
	if err := d.reserve(size); err != nil {
		return err
	}
	x, y := d.scratch, d.scratch+sizeX
	if !resident {
		a = y + sizeY
		if err := d.check("copy matrix", d.upload(a, &matrix[0], uintptr(len(matrix))*width, hostToDevice)); err != nil {
			return err
		}
	}
	if err := d.check("copy vector", d.upload(x, &vector[0], sizeX, hostToDevice)); err != nil {
		return err
	}
	// Column-major view of row-major A is Aᵀ.
	m, n := int32(cols), int32(rows)
	if status := d.sgemv(d.handle, transpose, m, n, &d.alpha, a, m, x, 1, &d.beta, y, 1); status != 0 {
		return fmt.Errorf("rocblas_sgemv: status %d", status)
	}
	return d.check("copy result", d.download(&dst[0], y, sizeY, deviceToHost))
}

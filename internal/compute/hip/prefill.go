//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const maxTokens = compute.MaxPrefillBatch

// Dense 以 token 为行计算 X Wᵀ。单个 token 继续使用解码时的矩阵向量内核。
func (p *Packed) Dense(m compute.PackedMatrix, x, y []float32) error {
	if p.mod == 0 || m.Cols < 1 || m.Rows < 1 || len(x) == 0 || len(x) > maxFloats || len(y) > maxFloats || len(x)%m.Cols != 0 {
		return errors.New("invalid dense buffers")
	}
	n := len(x) / m.Cols
	if n > maxTokens || m.Rows > maxFloats || len(y) != n*m.Rows {
		return errors.New("invalid dense batch")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.dense(m, p.x, p.y, n, m.Cols, m.Rows); err != nil {
		return err
	}
	return p.readOutput(p.y, y)
}

// pitch 是输入相邻两行的间距。残差降维的 260 项中，升维只读前 256 项。
func (p *Packed) dense(m compute.PackedMatrix, x, y uintptr, n, pitch, rows int) error {
	if n < 1 || n > maxTokens || m.Rows != rows || rows <= 0 || rows > maxFloats/n || m.Cols <= 0 || m.Cols > 8192 || m.Cols%32 != 0 || pitch < m.Cols || pitch > 8192 {
		return errors.New("invalid dense projection")
	}
	if n == 1 {
		return p.project(m, nil, x, y, m.Cols, rows)
	}
	var fn uintptr
	var stride int
	switch m.Kind {
	case 0:
		fn, stride = p.mmF32, m.Cols*4
	case 8:
		fn, stride = p.mmQ8, m.Cols/32*34
	case 30:
		fn, stride = p.mmBF16, m.Cols*2
	default:
		return fmt.Errorf("unsupported GEMM format %d", m.Kind)
	}
	if len(m.Data) < rows*stride {
		return errors.New("short GEMM weight")
	}
	addr := p.cache[&m.Data[0]]
	if addr == 0 {
		return errors.New("GEMM weight not resident")
	}
	dims := [5]uint32{uint32(m.Cols), uint32(stride), uint32(rows), uint32(pitch), uint32(n)}
	args := [8]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	status := p.launch(fn, uint32(rows), uint32((n+3)/4), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("packed GEMM", status)
}

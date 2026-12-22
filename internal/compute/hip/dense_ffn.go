//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

func validDenseFFN(f compute.ExpertFFN) bool {
	return f.Gate.Cols == denseWidth && f.Gate.Rows == 17408 && f.Up.Cols == denseWidth && f.Up.Rows == 17408 && f.Down.Cols == 17408 && f.Down.Rows == denseWidth
}

// DenseFFN evaluates down(silu(gate(x)) * up(x)) without copying the
// intermediate activations to the host. All three matrices must be resident.
func (p *Packed) DenseFFN(f compute.ExpertFFN, x, y []float32) error {
	if p.mod == 0 || !validDenseFFN(f) || len(x) == 0 || len(x)%denseWidth != 0 || len(x) != len(y) || len(x)/denseWidth > maxTokens {
		return errors.New("invalid dense FFN dimensions")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.runDenseFFN(f, len(x)/denseWidth); err != nil {
		return err
	}
	return p.readOutput(p.x, y)
}

func (p *Packed) runDenseFFN(f compute.ExpertFFN, n int) error {
	width, hidden := f.Gate.Cols, f.Gate.Rows
	// The input and up projection fit in x (5120+17408 < 32768 floats per token).
	// The gate buffer in y can be reused once the down projection completes.
	up := p.x + uintptr(n*width*4)
	var packing densePacking
	if err := p.denseWith(f.Gate, p.x, p.y, n, width, hidden, &packing); err != nil {
		return err
	}
	packedDown := !p.disableInputReuse && p.swigluHalf != 0 && p.widePanel27(f.Down, n, p.x) != 0
	mode := denseAll
	// The fused store writes a padded FP16 product into the up buffer.
	if packedDown && packing == packedDenseWide {
		mode = denseSwiGLU
	}
	if err := p.denseProjection(f.Up, p.x, up, n, width, hidden, &packing, mode); err != nil {
		return err
	}
	// Feed SwiGLU directly into the same padded layout as packHalf.
	if packing == packedDenseProduct {
		return p.denseWith(f.Down, up, p.x, n, hidden, width, &packing)
	}
	if packedDown {
		cols, count := uint32(hidden), uint32(n)
		args := [5]unsafe.Pointer{unsafe.Pointer(&p.y), unsafe.Pointer(&up), unsafe.Pointer(&p.halfWorkspace), unsafe.Pointer(&cols), unsafe.Pointer(&count)}
		if err := p.check("pack dense SwiGLU", p.launch(p.swigluHalf, cols/32, (count+127)/128*8, 1, 32, 1, 1, 0, p.stream, &args[0], 0)); err != nil {
			return err
		}
		packing = packedDenseWide
		return p.denseWith(f.Down, p.y, p.x, n, hidden, width, &packing)
	}
	if err := p.decodeKernel(p.swiglu, uint32(n*hidden/32), p.y, up); err != nil {
		return err
	}
	return p.dense(f.Down, p.y, p.x, n, hidden, width)
}

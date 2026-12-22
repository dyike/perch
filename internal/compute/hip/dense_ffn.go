//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// DenseFFN evaluates down(silu(gate(x)) * up(x)) without copying the
// intermediate activations to the host. All three matrices must be resident.
func (p *Packed) DenseFFN(f compute.ExpertFFN, x, y []float32) error {
	width, hidden := f.Gate.Cols, f.Gate.Rows
	if p.mod == 0 || width != 5120 || hidden != 17408 || len(x) == 0 || len(x)%width != 0 || len(x) != len(y) || len(x)/width > maxTokens ||
		f.Up.Cols != width || f.Up.Rows != hidden || f.Down.Cols != hidden || f.Down.Rows != width {
		return errors.New("invalid dense FFN dimensions")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	n := len(x) / width
	// The input and up projection fit in x (5120+17408 < 32768 floats per token).
	// The gate buffer in y can be reused once the down projection completes.
	up := p.x + uintptr(len(x)*4)
	if err := p.dense(f.Gate, p.x, p.y, n, width, hidden); err != nil {
		return err
	}
	if err := p.dense(f.Up, p.x, up, n, width, hidden); err != nil {
		return err
	}
	if err := p.decodeKernel(p.swiglu, uint32(n*hidden/32), p.y, up); err != nil {
		return err
	}
	if err := p.dense(f.Down, p.y, p.x, n, hidden, width); err != nil {
		return err
	}
	return p.readOutput(p.x, y)
}

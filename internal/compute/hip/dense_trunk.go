//go:build hip && linux && amd64

package hip

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

type denseLayer struct {
	f             compute.ExpertFFN
	before, after uintptr
	run           func(bool, int) error
	attention     *DenseAttention
}

// DenseTrunk keeps activations on device between blocks, with one sequence
// per instance. All GPU allocations are owned by the associated Packed.
type DenseTrunk struct {
	p             *Packed
	layers        [64]denseLayer
	pos, capacity int
	norm          uintptr
	output        compute.PackedMatrix
}

func (p *Packed) NewDenseTrunk(src compute.Dense27Source, capacity int, norm []byte, output compute.PackedMatrix) (compute.Dense27Trunk, error) {
	if capacity < 1 || capacity > 262144 || len(norm) != 4*denseWidth || output.Cols != denseWidth || output.Rows != maxFloats {
		return nil, fmt.Errorf("invalid dense model or context")
	}
	for _, b := range [][]byte{norm, output.Data} {
		if err := p.PreparePacked(b); err != nil {
			return nil, err
		}
	}
	d := &DenseTrunk{p: p, capacity: capacity, pos: -1, norm: p.cache[&norm[0]], output: output}
	for i := range d.layers {
		l := &d.layers[i]
		f, err := src.FFN(i)
		if err != nil {
			return nil, err
		}
		if !validDenseFFN(f) {
			return nil, fmt.Errorf("invalid layer %d FFN", i)
		}
		for _, m := range [...]compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			if err := p.PreparePacked(m.Data); err != nil {
				return nil, err
			}
		}
		l.f = f
		if i%4 == 3 {
			w, err := src.Attention(i, capacity)
			if err != nil {
				return nil, err
			}
			a, err := p.NewDenseAttention(w)
			if err != nil {
				return nil, err
			}
			if a.capacity != capacity {
				return nil, fmt.Errorf("wrong KV capacity at layer %d", i)
			}
			l.before, l.after = p.cache[&w.Before[0]], p.cache[&w.After[0]]
			l.run, l.attention = a.run, a
		} else {
			w, err := src.GDN(i)
			if err != nil {
				return nil, err
			}
			g, err := p.NewDenseGDN(w)
			if err != nil {
				return nil, err
			}
			l.before, l.after, l.run = g.before, g.after, g.run
		}
	}
	return d, nil
}

// Greedy appends token embeddings and projects only the final position.
func (d *DenseTrunk) Greedy(reset bool, x []float32) (int, error) {
	p := d.p
	n := len(x) / denseWidth
	pos := d.pos
	if reset {
		pos = 0
	}
	if p.mod == 0 || pos < 0 || n < 1 || n > maxTokens || n*denseWidth != len(x) || n+pos > d.capacity {
		return 0, fmt.Errorf("invalid dense batch of %d at %d", n, pos)
	}
	d.pos = -1
	if err := p.writeInput(p.x, x); err != nil {
		return 0, err
	}
	for i := range d.layers {
		l := &d.layers[i]
		if l.attention != nil {
			l.attention.pos = pos
		}
		if err := p.runDenseBlock(reset, n, &l.f, l.before, l.after, l.run); err != nil {
			return 0, fmt.Errorf("layer %d: %w", i, err)
		}
	}
	last := p.x + uintptr((n-1)*denseWidth*4)
	if err := p.decodeKernel(p.gdn27.rms, 1, last, p.y, d.norm, 0); err != nil {
		return 0, err
	}
	if err := p.project(d.output, nil, last, p.scratch, denseWidth, maxFloats); err != nil {
		return 0, err
	}
	id, err := p.selectToken()
	if err == nil {
		d.pos = pos + n
	}
	return id, err
}

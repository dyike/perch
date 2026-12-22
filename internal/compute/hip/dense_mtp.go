//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"

	"github.com/dyike/perch/internal/compute"
)

const denseStateBytes = 4 * (gdnMatrix + gdnHistory)

type densePrediction struct {
	attn *DenseAttention
	f    compute.ExpertFFN
	mix  compute.PackedMatrix
	norm uintptr
}

func (d *DenseTrunk) PrepareMTP(w compute.DenseAttentionWeights, f compute.ExpertFFN, mix compute.PackedMatrix, norm []byte) error {
	p := d.p
	if p.gdn27.verifyConv == 0 || p.gdn27.verifyDelta == 0 || !validDenseFFN(f) || len(norm) != 4*denseWidth || mix.Rows != denseWidth || mix.Cols != 2*denseWidth || len(w.Angles) != 64*d.capacity || d.draft != nil {
		return fmt.Errorf("invalid or unavailable dense MTP")
	}
	for _, b := range [][]byte{f.Gate.Data, f.Up.Data, f.Down.Data, mix.Data, norm} {
		if err := p.PreparePacked(b); err != nil {
			return err
		}
	}
	a, err := p.NewDenseAttention(w)
	if err != nil {
		return err
	}
	var slots uintptr
	if err := p.check("allocate dense checkpoints", p.malloc(&slots, 48*3*denseStateBytes)); err != nil {
		return err
	}
	p.denseStates = append(p.denseStates, slots)
	for i := range d.layers {
		l := &d.layers[i]
		if l.gdn != nil {
			l.slots = slots
			slots += 3 * denseStateBytes
		}
	}
	d.draft = &densePrediction{a, f, mix, p.cache[&norm[0]]}
	return nil
}

// Draft replaces the uncommitted suffix of the predictor's separate KV.
func (d *DenseTrunk) Draft(pos int, input, hidden []float32) (int, error) {
	p, m := d.p, d.draft
	n := len(input) / (2 * denseWidth)
	if p.mod == 0 || m == nil || n < 1 || n > maxTokens || len(input) != 2*n*denseWidth || len(hidden) != denseWidth || pos < 0 || pos > d.capacity-n {
		return 0, fmt.Errorf("invalid dense draft")
	}
	if err := p.beginInput(); err != nil {
		return 0, err
	}
	if err := p.writeInput(p.y, input); err != nil {
		return 0, err
	}
	if err := p.dense(m.mix, p.y, p.x, n, m.mix.Cols, denseWidth); err != nil {
		return 0, err
	}
	a := m.attn
	a.pos = pos
	before, after := p.cache[&a.w.Before[0]], p.cache[&a.w.After[0]]
	last := p.x + uintptr((n-1)*denseWidth*4)
	if n >= 128 && p.WMMA && !p.DisableDensePanel {
		// Preserve all residuals until the attention projection has
		// consumed x. The last residual then feeds a single FFN row.
		res := p.x + uintptr(workspace-n*denseWidth)*4
		if err := p.decodeKernel(p.gdn27.rms, uint32(n), p.x, res, before, 0); err != nil {
			return 0, err
		}
		if err := a.runQueries(pos == 0, n, true); err != nil {
			return 0, err
		}
		if err := p.finishDenseFFN(&m.f, 1, p.x+uintptr(workspace-denseWidth)*4, after, false); err != nil {
			return 0, err
		}
		last = p.x
	} else if err := p.runDenseBlock(pos == 0, n, &m.f, before, after, a.run); err != nil {
		return 0, err
	}
	if err := p.readDenseHidden(last, hidden); err != nil {
		return 0, err
	}
	if err := p.decodeKernel(p.gdn27.rms, 1, last, p.y, m.norm, 0); err != nil {
		return 0, err
	}
	if err := p.project(d.output, nil, last, p.scratch, denseWidth, maxFloats); err != nil {
		return 0, err
	}
	return p.selectToken()
}

// Verify consumes the known token and up to three guesses. On a mismatch,
// commit the state preceding the first wrong guess and return the correction.
func (d *DenseTrunk) Verify(x, hidden []float32, drafts []int) ([]int, error) {
	p := d.p
	n := len(drafts) + 1
	if d.draft == nil || n < 2 || n > 4 || len(x) != n*denseWidth || len(hidden) != len(x) {
		return nil, fmt.Errorf("invalid dense verification batch")
	}
	pos, err := d.forward(false, x, true)
	if err != nil {
		return nil, err
	}
	if err := p.readDenseHidden(p.x, hidden); err != nil {
		return nil, err
	}
	if err := p.decodeKernel(p.gdn27.rms, uint32(n), p.x, p.y, d.norm, 0); err != nil {
		return nil, err
	}
	if err := p.dense(d.output, p.x, p.scratch, n, denseWidth, maxFloats); err != nil {
		return nil, err
	}
	result := p.y + uintptr(n*512*4)
	if err := p.argmaxBatch(maxFloats, uint32(n), result); err != nil {
		return nil, err
	}
	var raw [4]float32
	if err := p.readOutput(result, raw[:n]); err != nil {
		return nil, err
	}
	ids := make([]int, 0, n)
	for i, v := range raw[:n] {
		id := int(math.Float32bits(v))
		if id >= maxFloats {
			return nil, fmt.Errorf("invalid verification token %d", id)
		}
		ids = append(ids, id)
		if i < len(drafts) && id != drafts[i] {
			break
		}
	}
	keep := len(ids)
	if keep < n {
		for i := range d.layers {
			l := &d.layers[i]
			if l.gdn == nil {
				continue
			}
			src := l.slots + uintptr(keep-1)*denseStateBytes
			if err := p.check("restore dense state", p.copyGPU(l.gdn.state, src, denseStateBytes)); err != nil {
				return nil, err
			}
		}
	}
	d.pos = pos + keep
	return ids, nil
}

// Reading the intermediate state completes mapped work. Track the following
// output projection as a new batch so its result is synchronized too.
func (p *Packed) readDenseHidden(addr uintptr, hidden []float32) error {
	if err := p.readOutput(addr, hidden); err != nil {
		return err
	}
	return p.beginInput()
}

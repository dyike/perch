//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

const (
	denseWidth  = 5120
	gdnChannels = 10240
	gdnHeads    = 48
	gdnValues   = gdnHeads * 128
	gdnMatrix   = gdnValues * 128
	gdnHistory  = 3 * gdnChannels
)

type denseGDNKernels struct {
	verifyConv, verifyDelta, q8        uintptr
	triple                             uintptr
	conv, gates, delta, head, rms, add uintptr
}

// DenseGDN owns the recurrent state of one layer and one sequence. The
// Packed backend releases it on Close. Calls sharing a backend must be serialized.
type DenseGDN struct {
	snap                     uintptr
	p                        *Packed
	w                        compute.DenseGDNWeights
	state, conv, norm, a, dt uintptr
	before, after            uintptr
	ready                    bool
}

// NewDenseGDN shares resident matrices across sequences but allocates a
// separate FP32 state and convolution history for each instance.
func (p *Packed) NewDenseGDN(w compute.DenseGDNWeights) (*DenseGDN, error) {
	return p.newGDN(w, denseWidth)
}

// NewFlashNextGDN reuses the 48-head state and convolution with the
// narrower input projection and a sigmoid output gate. One token per call.
func (p *Packed) NewFlashNextGDN(w compute.DenseGDNWeights) (func(bool, []float32, []float32) error, error) {
	const width = 2560
	g, err := p.newGDN(w, width)
	if err != nil {
		return nil, err
	}
	return func(reset bool, x, y []float32) error {
		if p.mod == 0 || len(x) != width || len(y) != width || !reset && !g.ready {
			return errors.New("invalid Flash-Next GDN input or history")
		}
		g.ready = false
		if err := p.writeInput(p.x, x); err != nil {
			return err
		}
		if err := g.run(reset, 1); err != nil {
			return err
		}
		if err := p.readOutput(p.x, y); err != nil {
			return err
		}
		g.ready = true
		return nil
	}, nil
}

func (p *Packed) newGDN(w compute.DenseGDNWeights, width int) (*DenseGDN, error) {
	k := &p.gdn27
	if p.mod == 0 || k.conv == 0 || k.delta == 0 || k.gates == 0 || width != denseWidth && p.flashHead == 0 || k.head == 0 || k.rms == 0 || k.add == 0 {
		return nil, errors.New("missing GDN kernels, run scripts/build-quant")
	}
	if w.QKV.Cols != width || w.QKV.Rows != gdnChannels || w.Gate.Cols != width || w.Gate.Rows != gdnValues ||
		w.Alpha.Cols != width || w.Alpha.Rows != gdnHeads || w.Beta.Cols != width || w.Beta.Rows != gdnHeads ||
		w.Out.Cols != gdnValues || w.Out.Rows != width ||
		len(w.Conv) != 4*4*gdnChannels || len(w.Norm) != 4*128 || len(w.A) != 4*gdnHeads || len(w.DT) != 4*gdnHeads ||
		width == denseWidth && (len(w.Before) != 4*width || len(w.After) != 4*width) {
		return nil, errors.New("invalid GDN weights")
	}
	buffers := [][]byte{w.QKV.Data, w.Gate.Data, w.Alpha.Data, w.Beta.Data, w.Out.Data, w.Conv, w.Norm, w.A, w.DT}
	if width == denseWidth {
		buffers = append(buffers, w.Before, w.After)
	}
	for _, b := range buffers {
		if err := p.PreparePacked(b); err != nil {
			return nil, err
		}
	}
	g := &DenseGDN{p: p, w: w, conv: p.cache[&w.Conv[0]], norm: p.cache[&w.Norm[0]], a: p.cache[&w.A[0]], dt: p.cache[&w.DT[0]]}
	if width == denseWidth {
		g.before, g.after = p.cache[&w.Before[0]], p.cache[&w.After[0]]
	}
	if err := p.check("allocate dense GDN state", p.malloc(&g.state, 4*(gdnMatrix+gdnHistory))); err != nil {
		return nil, err
	}
	p.denseStates = append(p.denseStates, g.state)
	return g, nil
}

// Forward consumes normalized rows and returns the projected update before
// the residual addition. Reset starts a new sequence, including convolution.
func (g *DenseGDN) Forward(reset bool, x, y []float32) error {
	return g.forward(reset, nil, x, y)
}

// Block applies both residual updates and both RMS normalizations on device.
// The FFN weights are uploaded once and shared with DenseFFN.
func (g *DenseGDN) Block(reset bool, f compute.ExpertFFN, x, y []float32) error {
	if !validDenseFFN(f) {
		return errors.New("invalid recurrent block FFN")
	}
	return g.forward(reset, &f, x, y)
}

func (g *DenseGDN) forward(reset bool, f *compute.ExpertFFN, x, y []float32) error {
	p := g.p
	n := len(x) / denseWidth
	if p == nil || p.mod == 0 || n < 1 || n > maxTokens || len(x) != denseWidth*n || len(y) != len(x) {
		return errors.New("invalid dense GDN input")
	}
	if !reset && !g.ready {
		return errors.New("reset dense GDN before continuing")
	}
	g.ready = false
	if err := p.denseBlock(reset, f, x, y, g.before, g.after, g.run); err != nil {
		return err
	}
	g.ready = true
	return nil
}

// denseBlock shares the pre-norm and residual path between recurrent and attention layers.
func (p *Packed) denseBlock(reset bool, f *compute.ExpertFFN, x, y []float32, before, after uintptr, run func(bool, int) error) error {
	n := len(x) / denseWidth
	if f != nil {
		for _, m := range [...]compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			if err := p.PreparePacked(m.Data); err != nil {
				return err
			}
		}
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.runDenseBlock(reset, n, f, before, after, run); err != nil {
		return err
	}
	return p.readOutput(p.x, y)
}

func (p *Packed) runDenseBlock(reset bool, n int, f *compute.ExpertFFN, before, after uintptr, run func(bool, int) error) error {
	return p.runDenseLayer(reset, n, f, before, after, run, false, false)
}

// Keep the residual at the end of x, beyond the FFN up projection.
// The next trunk layer can add it as part of its input normalization.
func (p *Packed) runDenseLayer(reset bool, n int, f *compute.ExpertFFN, before, after uintptr, run func(bool, int) error, carryIn, carryOut bool) error {
	res := p.x + uintptr(workspace-n*denseWidth)*4
	if f != nil {
		var add uintptr
		if carryIn {
			add = 1
		}
		if err := p.decodeKernel(p.gdn27.rms, uint32(n), p.x, res, before, add); err != nil {
			return err
		}
	}
	if err := run(reset, n); err != nil {
		return err
	}
	if f != nil {
		return p.finishDenseFFN(f, n, res, after, carryOut)
	}
	return nil
}

func (p *Packed) finishDenseFFN(f *compute.ExpertFFN, n int, res, after uintptr, carryOut bool) error {
	if err := p.decodeKernel(p.gdn27.rms, uint32(n), p.x, res, after, 1); err != nil {
		return err
	}
	if err := p.runDenseFFN(*f, n); err != nil {
		return err
	}
	if carryOut {
		return nil
	}
	return p.decodeKernel(p.gdn27.add, uint32(n*denseWidth/128), p.x, res)
}

func (g *DenseGDN) run(reset bool, n int) error {
	p, w := g.p, &g.w
	// 22720 FP32 values per position fit in y. Reuse x only after all four
	// input projections have consumed it.
	qkv := p.y
	gate := qkv + uintptr(n*gdnChannels*4)
	alpha := gate + uintptr(n*gdnValues*4)
	beta := alpha + uintptr(n*gdnHeads*4)
	coeff := beta + uintptr(n*gdnHeads*4)
	out := coeff + uintptr(n*2*gdnHeads*4)
	var packing densePacking
	project := func(m compute.PackedMatrix, dst uintptr) error {
		return p.denseWith(m, p.x, dst, n, w.QKV.Cols, m.Rows, &packing)
	}
	if err := project(w.QKV, qkv); err != nil {
		return err
	}
	if err := project(w.Gate, gate); err != nil {
		return err
	}
	dual, err := p.flashDual(w.Alpha, w.Beta, alpha, beta, n)
	if err != nil {
		return err
	}
	if !dual {
		if err := project(w.Alpha, alpha); err != nil {
			return err
		}
		if err := project(w.Beta, beta); err != nil {
			return err
		}
	}
	var clear uintptr
	if reset {
		clear = 1
	}
	k := &p.gdn27
	if err := p.decodeKernel(k.gates, uint32((n*gdnHeads+31)/32), alpha, beta, g.a, g.dt, coeff, uintptr(n)); err != nil {
		return err
	}
	if g.snap != 0 {
		hist := g.snap + 4*gdnMatrix
		if err := p.decodeKernel(k.verifyConv, gdnChannels/128, qkv, g.conv, g.state+4*gdnMatrix, clear, uintptr(n), hist, hist+denseStateBytes, hist+2*denseStateBytes); err != nil {
			return err
		}
		if err := p.decodeKernel(k.verifyDelta, gdnValues/4, g.state, qkv, out, clear, coeff, uintptr(n), g.snap); err != nil {
			return err
		}
	} else {
		if err := p.decodeKernel(k.conv, gdnChannels/128, qkv, g.conv, g.state+4*gdnMatrix, clear, uintptr(n)); err != nil {
			return err
		}
		fn, waves := k.delta, uint32(gdnValues/4)
		if n >= 256 && k.triple != 0 {
			fn, waves = k.triple, waves/3
		}
		if err := p.decodeKernel(fn, waves, g.state, qkv, out, clear, coeff, uintptr(n)); err != nil {
			return err
		}
	}
	if w.QKV.Cols != denseWidth {
		if err := p.decodeKernel(p.flashHead, uint32(n*gdnHeads), out, gate, g.norm); err != nil {
			return err
		}
		return p.dense(w.Out, out, p.x, n, gdnValues, w.Out.Rows)
	}
	if err := p.decodeKernel(k.head, uint32(n*gdnHeads), out, gate, g.norm); err != nil {
		return err
	}
	return p.dense(w.Out, out, p.x, n, gdnValues, denseWidth)
}

// ReadState copies the persistent state and the three preceding raw QKV rows.
func (g *DenseGDN) ReadState(matrix, history []float32) error {
	if !g.ready || g.p.mod == 0 || len(matrix) != gdnMatrix || len(history) != gdnHistory {
		return errors.New("invalid dense GDN state")
	}
	p := g.p
	if err := p.check("read dense GDN matrix", p.download(&matrix[0], g.state, 4*gdnMatrix, deviceToHost)); err != nil {
		return err
	}
	return p.check("read dense GDN convolution", p.download(&history[0], g.state+4*gdnMatrix, 4*gdnHistory, deviceToHost))
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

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
	input, qkvConv, boundary, headPack                uintptr
	verifyConv, verifyConv8, verifyDelta, deltaTo, q8 uintptr
	triple, tripleRows8                               uintptr
	conv, gates, delta, head, rms, add                uintptr
}

// DenseGDN owns the recurrent state of one layer and one sequence. The
// Packed backend releases it on Close. Calls sharing a backend must be serialized.
type DenseGDN struct {
	snap                     uintptr
	history                  uintptr
	replay                   *flashReplay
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
	g.history = g.state + 4*gdnMatrix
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

// Pack the 2560-wide input for both QKV and Z. The joint kernel also
// projects alpha and beta using the same FP32 rows before conversion.
func (g *DenseGDN) flashInput(n int, alpha, beta uintptr) (bool, error) {
	p, w := g.p, &g.w
	const width = 2560
	panels := uint32((n + 127) / 128 * 8)
	if p.gdn27.input != 0 && w.Alpha.Kind == 0 && w.Beta.Kind == 0 &&
		len(w.Alpha.Data) == gdnHeads*width*4 && len(w.Beta.Data) == gdnHeads*width*4 {
		a, b := p.cache[&w.Alpha.Data[0]], p.cache[&w.Beta.Data[0]]
		if a != 0 && b != 0 {
			// Per 16 tokens: 80 packing waves plus 12 per projection.
			const groups = width/32 + 2*(gdnHeads/8)*(16/8)
			return true, p.kernelGrid(p.gdn27.input, groups, panels, 32, p.x, p.halfWorkspace, a, b, alpha, beta, uintptr(n))
		}
	}
	return false, p.kernelGrid(p.packHalf, width/32, panels, 32, p.x, p.halfWorkspace, width, width, uintptr(n))
}

// Convolve inside each 128-token projection tile. Its first and last
// three raw rows live in the future DeltaNet output region until the
// boundary kernel has consumed them. At 4096 rows, the end of this
// temporary plane is below 422 MiB in the 512 MiB y allocation.
func (g *DenseGDN) flashQKV(n int, raw, filtered uintptr) error {
	p := g.p
	const width = 2560
	const stride = width / 32 * 34
	w := p.cache[&g.w.QKV.Data[0]]
	if w == 0 {
		return errors.New("Flash Next QKV weights not resident")
	}
	if err := p.kernelGrid(p.packQ8, width/32, gdnChannels/16, 32, w, p.scratch, stride, gdnChannels); err != nil {
		return err
	}
	full := n / 128 * 128
	dims := [5]uint32{width, stride, gdnChannels, width, uint32(full)}
	args := [10]unsafe.Pointer{
		unsafe.Pointer(&p.scratch), unsafe.Pointer(&p.halfWorkspace), unsafe.Pointer(&raw),
		unsafe.Pointer(&dims[0]), unsafe.Pointer(&dims[1]), unsafe.Pointer(&dims[2]),
		unsafe.Pointer(&dims[3]), unsafe.Pointer(&dims[4]), unsafe.Pointer(&g.conv), unsafe.Pointer(&filtered),
	}
	rc := p.launch(p.gdn27.qkvConv, 2, uint32(n/128), gdnChannels/512, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("Flash Next QKV convolution", rc); err != nil || full == n {
		return err
	}
	// Reuse both panels for the partial tile. Write only its live rows
	// to the unfiltered tail, leaving the prefix boundary data in raw.
	x := p.halfWorkspace + uintptr(full*width*2)
	y := filtered + uintptr(full*gdnChannels*4)
	dims[4] = uint32(n - full)
	args[1], args[2] = unsafe.Pointer(&x), unsafe.Pointer(&y)
	rc = p.launch(p.wideQKV, 2, 1, gdnChannels/512, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("Flash Next QKV tail", rc)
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
	if g.replay != nil {
		qkv, coeff = g.replay.qkv, g.replay.coeff
	}
	var packing densePacking
	project := func(m compute.PackedMatrix, dst uintptr) error {
		return p.denseWith(m, p.x, dst, n, w.QKV.Cols, m.Rows, &packing)
	}
	k := &p.gdn27
	useQ8 := w.QKV.Cols == 2560 && w.QKV.Kind == 8 && w.Gate.Kind == 8 && p.useFlashDecodeQ8(n)
	useF16Q8 := !useQ8 && w.QKV.Cols == 2560 && w.QKV.Kind == 8 && w.Gate.Kind == 8 && w.Out.Kind == 8 &&
		p.useFlashF16Q8(n) && p.flashW8A8.f16Q8QKVConv != 0 && p.flashW8A8.convBoundary32 != 0 &&
		p.flashW8A8.gdnPrefillF16 != 0 && p.flashW8A8.f32ABPrefill != 0 &&
		w.Alpha.Kind == 0 && w.Beta.Kind == 0 && g.snap == 0 && g.replay == nil
	wide := !useF16Q8 && w.QKV.Cols == 2560 && n >= 512 && n <= compute.FlashNextBatch &&
		p.WMMA && !p.DisableDensePanel && !p.mixed && p.Probe == 0 && p.stream == 0 &&
		p.packHalf != 0 && p.packQ8 != 0 && p.wideQKV != 0 && g.snap == 0
	fused := wide && w.QKV.Kind == 8 && len(w.QKV.Data) >= gdnChannels*2560/32*34 && k.qkvConv != 0 && k.boundary != 0
	joined := false
	if useQ8 {
		xQ8 := p.flashDecMixedQ8()
		if !p.flashDecMixedValid {
			if err := p.quantizeFlashQ8(p.x, xQ8, n*2560); err != nil {
				return err
			}
		}
		p.flashDecMixedValid = false
		if err := p.flashQ8DualDensePreQ(w.QKV, w.Gate, xQ8, qkv, gate, n); err != nil {
			return err
		}
	} else if useF16Q8 {
		if err := p.flashNarrowF16(p.x, p.halfWorkspace, n, 2560); err != nil {
			return err
		}
		if err := p.flashF16Q8QKVConv(w.QKV, p.halfWorkspace, out, g.conv, qkv, n); err != nil {
			return err
		}
		if err := p.flashF16Q8DensePreF16(w.Gate, p.halfWorkspace, gate, n); err != nil {
			return err
		}
		if err := p.flashF32ABPrefill(p.x, w.Alpha, w.Beta, alpha, beta, n); err != nil {
			return err
		}
		joined = true
	} else {
		if fused {
			var err error
			joined, err = g.flashInput(n, alpha, beta)
			if err != nil {
				return err
			}
			if err := g.flashQKV(n, out, qkv); err != nil {
				return err
			}
			packing = packedDenseWide
		} else if err := project(w.QKV, qkv); err != nil {
			return err
		}
		if err := project(w.Gate, gate); err != nil {
			return err
		}
	}
	if !joined {
		var err error
		if useQ8 {
			joined, err = p.flashDualVec4(w.Alpha, w.Beta, alpha, beta, n)
		} else {
			joined, err = p.flashDual(w.Alpha, w.Beta, alpha, beta, n)
		}
		if err != nil {
			return err
		}
	}
	if !joined {
		if err := project(w.Alpha, alpha); err != nil {
			return err
		}
		if err := project(w.Beta, beta); err != nil {
			return err
		}
	}
	if useF16Q8 {
		if err := p.flashConvBoundary32(out, g.conv, g.history, qkv, reset, n); err != nil {
			return err
		}
		if err := p.flashGDNPrefillF16(qkv, alpha, beta, g.a, g.dt, gate, g.norm, g.state, p.halfWorkspace, out, g.history, reset, n); err != nil {
			return err
		}
		return p.flashF16Q8DensePreF16(w.Out, p.halfWorkspace, p.x, n)
	}
	var clear uintptr
	if reset {
		clear = 1
	}
	if err := p.decodeKernel(k.gates, uint32((n*gdnHeads+31)/32), alpha, beta, g.a, g.dt, coeff, uintptr(n)); err != nil {
		return err
	}
	if g.snap != 0 || g.replay != nil {
		fn := k.verifyConv
		args := [12]uintptr{qkv, g.conv, g.history, clear, uintptr(n)}
		slots := 3
		if n > 4 {
			fn, slots = k.verifyConv8, compute.FlashNextVerifyRows-1
		}
		if g.replay != nil {
			copy(args[5:], g.replay.history[:slots])
		} else {
			for i := range slots {
				args[5+i] = g.snap + 4*gdnMatrix + uintptr(i)*denseStateBytes
			}
		}
		if err := p.decodeKernel(fn, gdnChannels/128, args[:5+slots]...); err != nil {
			return err
		}
		if r := g.replay; r != nil {
			if err := p.decodeKernel(k.deltaTo, gdnValues/4, g.state, qkv, out, clear, coeff, uintptr(n), r.prior); err != nil {
				return err
			}
			g.state, r.prior = r.prior, g.state
			r.reset = clear
		} else if err := p.decodeKernel(k.verifyDelta, gdnValues/4, g.state, qkv, out, clear, coeff, uintptr(n), g.snap); err != nil {
			return err
		}
	} else {
		if useF16Q8 {
			if err := p.flashConvBoundary32(out, g.conv, g.history, qkv, reset, n); err != nil {
				return err
			}
		} else if fused {
			full := n / 128 * 128
			history := g.history
			if err := p.kernelGrid(k.boundary, gdnChannels/128, uint32(full/128), 32, out, g.conv, history, clear, uintptr(full), qkv); err != nil {
				return err
			}
			if full < n {
				// The prefix has already applied reset and saved its last
				// three raw rows. Continue in place from that history.
				tail := qkv + uintptr(full*gdnChannels*4)
				if err := p.decodeKernel(k.conv, gdnChannels/128, tail, g.conv, history, 0, uintptr(n-full)); err != nil {
					return err
				}
			}
		} else if err := p.decodeKernel(k.conv, gdnChannels/128, qkv, g.conv, g.history, clear, uintptr(n)); err != nil {
			return err
		}
		fn, waves := k.delta, uint32(gdnValues/4)
		// Eight rows per wave amortize Q/K loads on long prefills.
		if n >= 3072 && k.tripleRows8 != 0 {
			fn, waves = k.tripleRows8, waves/6
		} else if n >= 256 && k.triple != 0 {
			fn, waves = k.triple, waves/3
		}
		if err := p.decodeKernel(fn, waves, g.state, qkv, out, clear, coeff, uintptr(n)); err != nil {
			return err
		}
	}
	if w.QKV.Cols != denseWidth {
		if useQ8 && w.Out.Kind == 8 {
			subQ8 := p.flashDecSubQ8()
			if err := p.decodeKernel(p.flashDec.gdnHeadQ8, uint32(n*gdnHeads), out, gate, g.norm, subQ8); err != nil {
				return err
			}
			return p.flashQ8DensePreQ(w.Out, subQ8, p.x, n)
		}
		if useF16Q8 && w.Out.Kind == 8 {
			if err := p.flashGDNHeadF16(out, gate, g.norm, p.halfWorkspace, n); err != nil {
				return err
			}
			return p.flashF16Q8DensePreF16(w.Out, p.halfWorkspace, p.x, n)
		}
		// Only long partial batches amortize clearing the last output panel.
		if wide && (n%128 == 0 || n >= 2048) && w.Out.Kind == 8 && k.headPack != 0 {
			if err := p.clearFlashPanelTail(n, gdnValues, 128); err != nil {
				return err
			}
			if err := p.decodeKernel(k.headPack, uint32(n*gdnHeads), out, gate, g.norm, p.halfWorkspace); err != nil {
				return err
			}
			packing = packedDenseWide
			return p.denseWith(w.Out, out, p.x, n, gdnValues, w.Out.Rows, &packing)
		}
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
	return p.check("read dense GDN convolution", p.download(&history[0], g.history, 4*gdnHistory, deviceToHost))
}

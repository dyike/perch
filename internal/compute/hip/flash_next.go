//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// FlashNextExperts evaluates one trunk or MTP token with ten normalized route
// weights. PreparePacked must have uploaded the six packed banks and F32 gate.
func (p *Packed) FlashNextExperts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	return p.flashNextExperts(w, nil, ids, weights, x, y)
}

// FlashNextMoE projects the router, normalizes the ten highest logits and
// evaluates their experts without transferring intermediate scores to the host.
func (p *Packed) FlashNextMoE(w compute.ExpertWeights, router compute.PackedMatrix, x, y []float32) error {
	return p.flashNextExperts(w, &router, nil, nil, x, y)
}

func (p *Packed) flashNextExperts(w compute.ExpertWeights, router *compute.PackedMatrix, ids []int, weights, x, y []float32) error {
	const width, routes = 2560, 10
	if p.mod == 0 || p.flashNextMix == 0 || w.Next != nil || len(x) != width || len(y) != width {
		return errors.New("invalid Flash-Next expert inputs or missing kernels")
	}
	if router != nil {
		if p.flashNextRoute == 0 || router.Kind != 0 || router.Cols != width || router.Rows != 512 || len(router.Data) != width*512*4 || p.cache[&router.Data[0]] == 0 {
			return errors.New("invalid or missing Flash-Next router")
		}
	} else if len(ids) != routes || len(weights) != routes {
		return errors.New("invalid Flash-Next route count")
	}
	for _, id := range ids {
		if id < 0 || id >= 512 {
			return errors.New("Flash-Next expert index out of bounds")
		}
	}
	banks, err := p.flashBanks(w)
	if err != nil {
		return err
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.runFlashExperts(w, router, ids, weights, banks, 0); err != nil {
		return err
	}
	return p.readOutput(p.y+routes*width*4, y)
}

func (p *Packed) flashBanks(w compute.ExpertWeights) (banks [9]uintptr, err error) {
	const width, hidden = 2560, 640
	kind, down := w.Routed.Gate.Kind, w.Routed.Down.Kind
	if w.Routed.Up.Kind != kind || !(kind == 8 && down == 8 || kind == 12 && (down == 7 || down == 8) || kind == 13 && down == 8) {
		return banks, errors.New("invalid Flash-Next routed formats")
	}
	// Each descriptor holds routed base, bytes per expert and shared base.
	// Host-selected routes and device-selected routes use the same layout.
	for j, pair := range [3][2]compute.PackedMatrix{
		{w.Routed.Gate, w.Shared.Gate},
		{w.Routed.Up, w.Shared.Up},
		{w.Routed.Down, w.Shared.Down},
	} {
		cols, rows := width, hidden
		if j == 2 {
			cols, rows = hidden, width
		}
		routed, shared := pair[0], pair[1]
		size := rows * (cols / 32) * 34
		switch routed.Kind {
		case 7:
			size = rows * (cols / 32) * 24
		case 12:
			size = rows * (cols / 256) * 144
		case 13:
			size = rows * (cols / 256) * 176
		}
		if routed.Cols != cols || routed.Rows != rows || len(routed.Data) != size*512 ||
			shared.Kind != 8 || shared.Cols != cols || shared.Rows != rows || len(shared.Data) != rows*(cols/32)*34 {
			return banks, errors.New("invalid Flash-Next expert bank")
		}
		base, common := p.cache[&routed.Data[0]], p.cache[&shared.Data[0]]
		if base == 0 || common == 0 {
			return banks, errors.New("Flash-Next expert bank not resident")
		}
		banks[3*j], banks[3*j+1], banks[3*j+2] = base, uintptr(size), common
	}
	m := w.SharedGate
	if m.Kind != 0 || m.Cols != width || m.Rows != 1 || len(m.Data) != 4*width || p.cache[&m.Data[0]] == 0 {
		return banks, errors.New("invalid or missing Flash-Next shared gate")
	}
	return banks, nil
}

// A resident span supplies all layer descriptors in one upload.
func (p *Packed) runFlashExperts(w compute.ExpertWeights, router *compute.PackedMatrix, ids []int, weights []float32, banks [9]uintptr, desc uintptr) error {
	const width, hidden, routes, slots = 2560, 640, 10, 11
	kind, down := w.Routed.Gate.Kind, w.Routed.Down.Kind
	coeff := p.x + width*4
	var table uintptr
	if router == nil {
		if err := p.writeInput(coeff, weights); err != nil {
			return err
		}
		var ptrs [3 * slots]uintptr
		for j := range 3 {
			for slot, id := range ids {
				ptrs[j*slots+slot] = banks[3*j] + uintptr(id)*banks[3*j+1]
			}
			ptrs[j*slots+routes] = banks[3*j+2]
		}
		var err error
		table, err = p.expertTable(ptrs[:])
		if err != nil {
			return err
		}
	} else {
		if desc == 0 {
			var err error
			desc, err = p.expertTable(banks[:])
			if err != nil {
				return err
			}
		}
		// The projections reuse the score buffer once the route table is ready.
		table = p.scratch + 2*slots*hidden*4
		coeff = table + 3*slots*8
		if err := p.project(*router, nil, p.x, p.scratch, width, 512); err != nil {
			return err
		}
		if err := p.decodeKernel(p.flashNextRoute, 1, p.scratch, desc, table, coeff); err != nil {
			return err
		}
	}
	shared := p.y + routes*width*4
	scalar := shared + width*4
	gate := p.scratch
	up := gate + slots*hidden*4
	if err := p.project(w.SharedGate, nil, p.x, scalar, width, 1); err != nil {
		return err
	}
	projectQ8 := func(fn, addr, in, out uintptr, cols, rows, batch int, perSlot bool) error {
		if fn == 0 || p.SplitDecodeExperts {
			nx := cols
			if perSlot {
				nx *= batch
			}
			return p.launchProjection(addr, in, out, compute.PackedMatrix{Kind: 8, Cols: cols, Rows: rows}, cols/32*34, nx, rows*batch, batch, true)
		}
		args := [3]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&in), unsafe.Pointer(&out)}
		return p.check("Flash-Next Q8 projection", p.launch(fn, uint32(rows/4), uint32(batch), 1, 32, 1, 1, 0, p.stream, &args[0], 0))
	}
	var fused uintptr
	if kind != 8 && !p.SplitDecodeExperts {
		fused = p.flashNextGate[kind-12]
	}
	if fused != 0 {
		if err := p.decodeKernel(fused, slots*hidden, table, p.x, gate); err != nil {
			return err
		}
	} else {
		if kind == 8 {
			if err := projectQ8(p.flashNextGateUp, table, p.x, gate, width, hidden, 2*slots, false); err != nil {
				return err
			}
		} else {
			for j, m := range []compute.PackedMatrix{w.Routed.Gate, w.Routed.Up} {
				out := []uintptr{gate, up}[j]
				stride := len(m.Data) / (512 * hidden)
				if err := p.launchProjection(table+uintptr(j*slots*8), p.x, out, m, stride, width, hidden*routes, routes, true); err != nil {
					return err
				}
				sharedMatrix := []compute.PackedMatrix{w.Shared.Gate, w.Shared.Up}[j]
				if err := p.project(sharedMatrix, nil, p.x, out+routes*hidden*4, width, hidden); err != nil {
					return err
				}
			}
		}
		if err := p.decodeKernel(p.swiglu, slots*hidden/32, gate, up); err != nil {
			return err
		}
	}
	downTable := table + 2*slots*8
	if down == 8 {
		if err := projectQ8(p.flashNextDown, downTable, gate, p.y, hidden, width, slots, true); err != nil {
			return err
		}
	} else if !p.SplitDecodeExperts && p.flashNextDown51 != 0 {
		if err := p.decodeKernel(p.flashNextDown51, slots*width, downTable, gate, p.y); err != nil {
			return err
		}
	} else {
		if err := p.launchProjection(downTable, gate, p.y, w.Routed.Down, hidden/32*24, hidden*routes, width*routes, routes, true); err != nil {
			return err
		}
		if err := p.project(w.Shared.Down, nil, gate+routes*hidden*4, shared, hidden, width); err != nil {
			return err
		}
	}
	if err := p.launchPairMix(p.flashNextMix, width/32, 1, p.y, coeff, shared, scalar); err != nil {
		return err
	}
	return nil
}

// PreparePackedBatch stages mapped GGUF pages through one bounded pinned
// buffer. Direct HIP copies of whole banks can pin large parts of the source
// mappings while the device allocation competes for the same physical RAM.
func (p *Packed) PreparePackedBatch(banks [][]byte) (err error) {
	if p.mod == 0 {
		return errors.New("closed HIP backend")
	}
	const chunk = 32 << 20
	host, _, err := p.allocateMapped(chunk)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, p.check("free weight staging", p.mapped.release(host))) }()
	buf := unsafe.Slice((*byte)(host), chunk)
	for _, w := range banks {
		if len(w) == 0 {
			return errors.New("empty weight bank")
		}
		if p.cache[&w[0]] != 0 {
			continue
		}
		var addr uintptr
		if err := p.check("allocate weight bank", p.malloc(&addr, uintptr(len(w)))); err != nil {
			return err
		}
		for i := 0; i < len(w); i += chunk {
			n := copy(buf, w[i:])
			if err := p.check("upload weight chunk", p.uploadBytes(addr+uintptr(i), &buf[0], uintptr(n), hostToDevice)); err != nil {
				return errors.Join(err, p.check("free weight bank", p.free(addr)))
			}
		}
		p.cache[&w[0]] = addr
	}
	return nil
}

// FlashNextMix returns the 2560-wide mixed input followed by four optional
// injection logits. Verification heads without injection can mix all
// confirmed and speculative rows in one device round trip.
func (p *Packed) FlashNextMix(down, up, inject compute.PackedMatrix, x, y []float32) error {
	const width, wide, rank = 2560, 10240, 320
	n := len(x) / wide
	if p.mod == 0 || p.flashNextHC == 0 || p.flashNextAct == 0 || n < 1 || n > compute.FlashNextVerifyRows || len(x) != n*wide ||
		down.Cols != wide || down.Rows != rank || down.Kind != 8 || up.Cols != rank || up.Rows != wide || up.Kind != 8 ||
		(inject.Rows != 0 && (n != 1 || inject.Cols != wide || inject.Rows != 4 || inject.Kind != 0)) || len(y) != n*width+inject.Rows {
		return errors.New("invalid Flash-Next mixer or missing kernels")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.runFlashMixer(down, up, inject, p.x, p.y, p.y+uintptr(n*width*4), n); err != nil {
		return err
	}
	return p.readOutput(p.y, y)
}

func (p *Packed) flashMixerPanels(down, up compute.PackedMatrix, src uintptr, n int) (uintptr, uintptr) {
	const width, wide, rank = 2560, 10240, 320

	if n >= 128 && n <= compute.FlashNextBatch && p.WMMA && !p.DisableDensePanel && p.stream == 0 && src%16 == 0 &&
		down.Kind == 8 && up.Kind == 8 && len(down.Data) == rank*wide/32*34 && len(up.Data) == rank*wide/32*34 {
		d, u := p.cache[&down.Data[0]], p.cache[&up.Data[0]]
		if d != 0 && u != 0 {
			return d, u
		}
	}
	return 0, 0
}

func (p *Packed) runFlashMixer(down, up, inject compute.PackedMatrix, src, dst, coeff uintptr, n int) error {
	const width, wide, rank = 2560, 10240, 320
	low := p.scratch
	if p.useFlashDecodeQ8(n) {
		return p.runFlashDecodeMixOnly(down, up, inject, src, dst, coeff, n)
	}
	if d, u := p.flashMixerPanels(down, up, src, n); d != 0 {
		return p.flashMixerPrefill(d, u, inject, src, dst, coeff, n, false, false, nil)
	}
	gate := low + uintptr(n*rank*4)
	// Only target blocks have FP32 injection weights. The draft layer
	// uses Q8, and vocabulary mixers have no injection projection.
	fused := false
	if n <= compute.FlashNextVerifyRows && p.flashMixDown != 0 && inject.Rows == 4 && inject.Kind == 0 &&
		len(down.Data) == rank*wide/32*34 && len(inject.Data) == 4*wide*4 {
		d, i := p.cache[&down.Data[0]], p.cache[&inject.Data[0]]
		if d != 0 && i != 0 {
			if err := p.kernelGrid(p.flashMixDown, rank+4, uint32(n), 32, d, i, src, low, coeff); err != nil {
				return err
			}
			fused = true
		}
	}
	if !fused {
		if err := p.dense(down, src, low, n, wide, rank); err != nil {
			return err
		}
		if err := p.decodeKernel(p.flashNextAct, uint32(n*rank/32), low); err != nil {
			return err
		}
	}
	if err := p.dense(up, low, gate, n, rank, wide); err != nil {
		return err
	}
	if !fused && inject.Rows != 0 {
		if err := p.dense(inject, src, coeff, n, wide, 4); err != nil {
			return err
		}
	}
	return p.kernelGrid(p.flashNextHC, width/32, uint32(n), 32, src, gate, dst)
}

func (p *Packed) flashDual(a, b compute.PackedMatrix, ya, yb uintptr, n int) (bool, error) {
	if p.flashDualF32 == 0 || n < 1 || n > 4 ||
		a.Kind != 0 || b.Kind != 0 || a.Cols != 2560 || b.Cols != 2560 ||
		a.Rows < 1 || b.Rows < 1 || len(a.Data) != a.Rows*2560*4 || len(b.Data) != b.Rows*2560*4 {
		return false, nil
	}
	wa, wb := p.cache[&a.Data[0]], p.cache[&b.Data[0]]
	if wa == 0 || wb == 0 {
		return false, nil
	}
	return true, p.decodeKernel(p.flashDualF32, uint32(a.Rows+b.Rows), p.x, wa, wb, ya, yb, uintptr(a.Rows), uintptr(b.Rows), uintptr(n))
}

// Fused writers emit only live rows. Clear the last partial 16-row
// panel and any missing panels up to the consumer's tile boundary.
// pack_half with zero live rows writes zeros without reading the input.
func (p *Packed) clearFlashPanelTail(n, width, tile int) error {
	if n%tile == 0 {
		return nil
	}
	first := n / 16 * 16
	end := (n + tile - 1) / tile * tile
	dst := p.halfWorkspace + uintptr(first*width*2)
	return p.kernelGrid(p.packHalf, uint32(width/32), uint32((end-first)/16), 32, p.x, dst, uintptr(width), uintptr(width), 0)
}

// Compact input keeps the residual at src. The HC and injection kernels
// rebuild normalized values from the same inverse RMS and learned weights.
type flashCompactInput struct {
	rms, weight, inject uintptr
}

// Switch all three kernels together. Small batches and Q8 draft injection
// retain the normalized matrix, as do modules missing either consumer.
func (p *Packed) flashCompactInject(m compute.PackedMatrix, n int) uintptr {
	if n < 2048 || m.Kind != 0 || len(m.Data) != 4*10240*4 ||
		p.flashResCompact == 0 || p.flashHCCompact == 0 || p.flashInjectCompact == 0 {
		return 0
	}
	return p.cache[&m.Data[0]]
}

// flashMixerPrefill keeps the rank-320 intermediate in scratch. At 4096
// tokens even the unfused gate fits below 165 MiB, leaving room for a
// temporary Q8 panel at 192 MiB.
func (p *Packed) flashMixerPrefill(down, up uintptr, inject compute.PackedMatrix, src, dst, coeff uintptr, n int, packedDown, w8a8Down bool, compact *flashCompactInput) error {
	const width, wide, rank = 2560, 10240, 320
	low, panel := p.scratch, p.scratch+(192<<20)
	joined := compact != nil && p.flashHCInject != 0
	tiles := uint32((n + 63) / 64)
	project := func(w, x, y uintptr, cols, rows int, packed bool) error {
		stride := uintptr(cols / 32 * 34)
		if err := p.kernelGrid(p.packQ8, uint32(cols/32), uint32(rows/16), 32, w, panel, stride, uintptr(rows)); err != nil {
			return err
		}
		if !packed {
			if err := p.kernelGrid(p.packHalf, uint32(cols/32), tiles*4, 32, x, p.halfWorkspace, uintptr(cols), uintptr(cols), uintptr(n)); err != nil {
				return err
			}
		}
		if rows == wide && compact != nil {
			if joined {
				// One 32-token tile shares its residual across 160 mixing
				// waves and eight independent four-token injection waves.
				return p.kernelGrid(p.flashHCInject, width/16+32/4, uint32((n+31)/32), 32,
					panel, p.halfWorkspace, src, dst, uintptr(n), compact.rms, compact.weight, compact.inject, coeff)
			}
			return p.kernelGrid(p.flashHCCompact, width/16, uint32((n+31)/32), 32, panel, p.halfWorkspace, src, dst, uintptr(n), compact.rms, compact.weight)
		}
		if rows == wide && p.flashHCMix != 0 {
			return p.kernelGrid(p.flashHCMix, width/16, uint32((n+31)/32), 32, panel, p.halfWorkspace, src, dst, uintptr(n))
		}
		// The 320-row Down projection fits five groups of four waves.
		// Adjacent waves read the same 64-token activation panel.
		fn, groups, threads := p.tileMM[2], rows/16, 32
		if rows == rank && p.group4 != 0 {
			fn, groups, threads = p.group4, rows/64, 128
		}
		return p.kernelGrid(fn, uint32(groups), tiles, uint32(threads), panel, p.halfWorkspace, y, uintptr(cols), stride, uintptr(rows), uintptr(cols), uintptr(n))
	}
	if w8a8Down {
		if err := p.flashW8A8MatMul(down, p.halfWorkspace, low, n, rank, wide); err != nil {
			return err
		}
	} else if err := project(down, src, low, wide, rank, packedDown); err != nil {
		return err
	}
	if p.flashActivatePack != 0 {
		if err := p.kernelGrid(p.flashActivatePack, rank/32, tiles*4, 32, low, p.halfWorkspace, uintptr(n)); err != nil {
			return err
		}
	} else if err := p.decodeKernel(p.flashNextAct, uint32(n*rank/32), low); err != nil {
		return err
	}
	gate := low + uintptr(n*rank*4)
	if err := project(up, low, gate, rank, wide, p.flashActivatePack != 0); err != nil {
		return err
	}
	if compact == nil && p.flashHCMix == 0 {
		if err := p.kernelGrid(p.flashNextHC, width/32, uint32(n), 32, src, gate, dst); err != nil {
			return err
		}
	}
	if joined {
		return nil
	}
	if compact != nil {
		return p.kernelGrid(p.flashInjectCompact, 1, uint32((n+3)/4), 32, compact.inject, src, coeff, compact.rms, compact.weight, uintptr(n))
	}
	if inject.Rows != 0 {
		return p.dense(inject, src, coeff, n, wide, 4)
	}
	return nil
}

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
	const width, hidden, routes, slots = 2560, 640, 10, 11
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
	kind, down := w.Routed.Gate.Kind, w.Routed.Down.Kind
	if w.Routed.Up.Kind != kind || !(kind == 8 && down == 8 || kind == 12 && (down == 7 || down == 8) || kind == 13 && down == 8) {
		return errors.New("invalid Flash-Next routed formats")
	}
	// Each descriptor holds routed base, bytes per expert and shared base.
	// Host-selected routes and device-selected routes use the same layout.
	var banks [9]uintptr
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
			return errors.New("invalid Flash-Next expert bank")
		}
		base, common := p.cache[&routed.Data[0]], p.cache[&shared.Data[0]]
		if base == 0 || common == 0 {
			return errors.New("Flash-Next expert bank not resident")
		}
		banks[3*j], banks[3*j+1], banks[3*j+2] = base, uintptr(size), common
	}
	m := w.SharedGate
	if m.Kind != 0 || m.Cols != width || m.Rows != 1 || len(m.Data) != 4*width || p.cache[&m.Data[0]] == 0 {
		return errors.New("invalid or missing Flash-Next shared gate")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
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
		desc, err := p.expertTable(banks[:])
		if err != nil {
			return err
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
	if err := p.project(m, nil, p.x, scalar, width, 1); err != nil {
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
	return p.readOutput(shared, y)
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// FlashNextExperts evaluates a single MTP token with ten normalized route
// weights. PreparePacked must have uploaded the six Q8_0 banks and F32 gate.
func (p *Packed) FlashNextExperts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	const width, hidden, routes, slots = 2560, 640, 10, 11
	if p.mod == 0 || p.flashNextMix == 0 || w.Next != nil || len(ids) != routes || len(weights) != routes || len(x) != width || len(y) != width {
		return errors.New("invalid Flash-Next expert inputs or missing kernels")
	}
	for _, id := range ids {
		if id < 0 || id >= 512 {
			return errors.New("Flash-Next expert index out of bounds")
		}
	}
	// One device pointer table holds gate, up and down in launch order.
	var ptrs [3 * slots]uintptr
	for i, bank := range []compute.ExpertFFN{w.Routed, w.Shared} {
		count := 512
		if i == 1 {
			count = 1
		}
		for j, m := range []compute.PackedMatrix{bank.Gate, bank.Up, bank.Down} {
			cols, rows := width, hidden
			if j == 2 {
				cols, rows = hidden, width
			}
			size := rows * (cols / 32) * 34
			if m.Kind != 8 || m.Cols != cols || m.Rows != rows || len(m.Data) != size*count {
				return errors.New("invalid Flash-Next expert bank")
			}
			addr := p.cache[&m.Data[0]]
			if addr == 0 {
				return errors.New("Flash-Next expert bank not resident")
			}
			if i == 1 {
				ptrs[j*slots+routes] = addr
				continue
			}
			for slot, id := range ids {
				ptrs[j*slots+slot] = addr + uintptr(id*size)
			}
		}
	}
	m := w.SharedGate
	if m.Kind != 0 || m.Cols != width || m.Rows != 1 || len(m.Data) != 4*width || p.cache[&m.Data[0]] == 0 {
		return errors.New("invalid or missing Flash-Next shared gate")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	coeff := p.x + width*4
	if err := p.writeInput(coeff, weights); err != nil {
		return err
	}
	table, err := p.expertTable(ptrs[:])
	if err != nil {
		return err
	}
	shared := p.y + routes*width*4
	scalar := shared + width*4
	gate := p.scratch
	up := gate + slots*hidden*4
	if err := p.project(m, nil, p.x, scalar, width, 1); err != nil {
		return err
	}
	project := func(fn, addr, in, out uintptr, cols, rows, batch int, perSlot bool) error {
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
	if err := project(p.flashNextGateUp, table, p.x, gate, width, hidden, 2*slots, false); err != nil {
		return err
	}
	if err := p.decodeKernel(p.swiglu, slots*hidden/32, gate, up); err != nil {
		return err
	}
	if err := project(p.flashNextDown, table+2*slots*8, gate, p.y, hidden, width, slots, true); err != nil {
		return err
	}
	if err := p.launchPairMix(p.flashNextMix, width/32, 1, p.y, coeff, shared, scalar); err != nil {
		return err
	}
	return p.readOutput(shared, y)
}

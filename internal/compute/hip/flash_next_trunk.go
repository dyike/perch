//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

type flashBlock struct {
	w                  compute.FlashNextBlock
	g                  *DenseGDN
	keys, values, norm uintptr
}

// NewFlashNextSpan keeps the residual, GDN states and FP32 KV on the GPU.
// Only the embedding and PLE boundaries need host-visible residuals.
func (p *Packed) NewFlashNextSpan(weights []compute.FlashNextBlock, angles []float32) (func(int, []float32) error, error) {
	if p.mod == 0 || p.flashHeads == 0 || p.flashSplit == 0 || p.flashRes == 0 || p.attn27.rotate == 0 || p.mergeAttention == 0 || p.flashNextHC == 0 || p.flashNextAct == 0 || p.flashNextMix == 0 || p.flashNextRoute == 0 {
		return nil, errors.New("missing Flash-Next kernels, run scripts/build-quant")
	}
	const capacity = compute.QwenDenseContext
	if len(weights) < 1 || len(weights) > 48 || len(angles) != 64*capacity {
		return nil, errors.New("invalid Flash-Next span")
	}
	layers := make([]flashBlock, len(weights))
	descriptors := make([]uintptr, 9*len(layers))
	var rope uintptr
	for i, w := range weights {
		b := &layers[i]
		b.w = w
		for _, m := range []compute.FlashNextMixer{w.Input, w.FFN} {
			if len(m.Norm) != 10240*4 ||
				m.Down.Kind != 8 || m.Down.Cols != 10240 || m.Down.Rows != 320 ||
				m.Up.Kind != 8 || m.Up.Cols != 320 || m.Up.Rows != 10240 ||
				m.Inject.Kind != 0 || m.Inject.Cols != 10240 || m.Inject.Rows != 4 {
				return nil, errors.New("invalid Flash-Next mixer")
			}
			if err := p.PreparePacked(m.Norm); err != nil {
				return nil, err
			}
		}
		if w.Router.Kind != 0 || w.Router.Rows != 512 || w.Router.Cols != 2560 || w.Experts.Next != nil || (w.GDN == nil) == (w.Attention == nil) {
			return nil, errors.New("invalid Flash-Next block")
		}
		banks, err := p.flashBanks(w.Experts)
		if err != nil {
			return nil, err
		}
		copy(descriptors[9*i:], banks[:])
		if w.GDN != nil {
			b.g, err = p.newGDN(*w.GDN, 2560)
			if err != nil {
				return nil, err
			}
			continue
		}
		a := w.Attention
		if len(a.Norm) != 512*4 || a.Q.Cols != 2560 || a.Q.Rows != 12288 ||
			a.K.Cols != 2560 || a.K.Rows != 512 || a.V.Cols != 2560 || a.V.Rows != 512 ||
			a.Out.Cols != 6144 || a.Out.Rows != 2560 {
			return nil, errors.New("invalid Flash-Next attention")
		}
		if err := p.PreparePacked(a.Norm); err != nil {
			return nil, err
		}
		b.norm = p.cache[&a.Norm[0]]
		if rope == 0 {
			if err := p.check("allocate Flash-Next angles", p.malloc(&rope, capacity*64*4)); err != nil {
				return nil, err
			}
			p.denseStates = append(p.denseStates, rope)
			if err := p.check("upload Flash-Next angles", p.upload(rope, &angles[0], capacity*64*4, hostToDevice)); err != nil {
				return nil, err
			}
		}
		const size = capacity * 512 * 4
		if err := p.check("allocate Flash-Next KV", p.malloc(&b.keys, 2*size)); err != nil {
			return nil, err
		}
		p.denseStates = append(p.denseStates, b.keys)
		b.values = b.keys + size
	}
	next := 0
	return func(pos int, res []float32) error {
		if p.mod == 0 || pos < 0 || pos >= capacity || pos != 0 && pos != next || len(res) != 10240 {
			return errors.New("invalid Flash-Next span input or history")
		}
		next = -1
		if err := p.beginInput(); err != nil {
			return err
		}
		// Leave x and y available for sublayer projections. Mixer logits
		// must survive until the next residual scatter.
		raw := p.x + 10240*4
		coeff := raw + 10240*4
		if err := p.writeInput(raw, res); err != nil {
			return err
		}
		table, err := p.expertTable(descriptors)
		if err != nil {
			return err
		}
		normalized := coeff + 16
		var delta uintptr
		mix := func(m compute.FlashNextMixer) error {
			if err := p.decodeKernel(p.flashRes, 4, raw, delta, coeff, p.cache[&m.Norm[0]], normalized); err != nil {
				return err
			}
			// The delta in x is still read by all four normalization waves.
			return p.runFlashMixer(m.Down, m.Up, m.Inject, normalized, p.x, coeff)
		}
		for i := range layers {
			b := &layers[i]
			if err := mix(b.w.Input); err != nil {
				return err
			}
			if b.g != nil {
				if err := b.g.run(pos == 0, 1); err != nil {
					return err
				}
			} else if err := p.flashAttention(b, pos, rope); err != nil {
				return err
			}
			delta = p.x
			if err := mix(b.w.FFN); err != nil {
				return err
			}
			if err := p.runFlashExperts(b.w.Experts, &b.w.Router, nil, nil, [9]uintptr{}, table+uintptr(i*9*8)); err != nil {
				return err
			}
			delta = p.y + 10*2560*4
		}
		if err := p.decodeKernel(p.flashRes, 4, raw, delta, coeff, 0, 0); err != nil {
			return err
		}
		if err := p.readOutput(raw, res); err != nil {
			return err
		}
		next = pos + 1
		return nil
	}, nil
}

func (p *Packed) flashAttention(b *flashBlock, pos int, rope uintptr) error {
	a := b.w.Attention
	offset := uintptr(pos * 512 * 4)
	q, k, v := p.y, b.keys+offset, b.values+offset
	out := q + 12288*4
	for _, proj := range [...]struct {
		m   compute.PackedMatrix
		dst uintptr
	}{{a.Q, q}, {a.K, k}, {a.V, v}} {
		if err := p.project(proj.m, nil, p.x, proj.dst, 2560, proj.m.Rows); err != nil {
			return err
		}
	}
	// With one row the 27B rotary kernel needs only the first two K heads.
	if err := p.decodeKernel(p.attn27.rotate, 26, q, k, b.norm, rope+uintptr(pos*64*4)); err != nil {
		return err
	}
	if pos >= 64 {
		if err := p.decodeKernel(p.flashSplit, 24*16, q, b.keys, b.values, p.scratch, uintptr(pos)); err != nil {
			return err
		}
		if err := p.decodeKernel(p.mergeAttention, 24, q, p.scratch, out); err != nil {
			return err
		}
	} else if err := p.decodeKernel(p.flashHeads, 24, q, b.keys, b.values, out, uintptr(pos)); err != nil {
		return err
	}
	return p.project(a.Out, nil, out, p.x, 6144, 2560)
}

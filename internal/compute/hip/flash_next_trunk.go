//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

type flashBlock struct {
	w    compute.FlashNextBlock
	g    *DenseGDN
	bank attentionBank
	norm uintptr
}

// NewFlashNextSpan keeps the residual, GDN states and FP32 KV on the GPU.
// Only the embedding and PLE boundaries need host-visible residuals.
func (p *Packed) NewFlashNextSpan(weights []compute.FlashNextBlock, angles []float32) (func(int, []float32) error, error) {
	if p.mod == 0 || p.flashHeads == 0 || p.flashSplit == 0 || p.flashRes == 0 ||
		p.flashRotate == 0 || p.flashHead == 0 || p.flashBatchMix == 0 ||
		p.flashNextGate[0] == 0 || p.flashNextGate[1] == 0 || p.flashNextDown == 0 ||
		p.flashNextDown51 == 0 || p.mergeAttention == 0 || p.flashNextHC == 0 ||
		p.flashNextAct == 0 || p.flashNextMix == 0 || p.flashNextRoute == 0 {
		return nil, errors.New("missing Flash-Next kernels, run scripts/build-quant")
	}
	capacity := len(angles) / 64
	if len(weights) < 1 || len(weights) > 48 || capacity < compute.QwenDenseContext || capacity > compute.FlashNextContext || capacity%4 != 0 || len(angles) != 64*capacity {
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
		if w.Experts.Routed.Gate.Kind == 8 || w.Experts.Next != nil ||
			w.Router.Kind != 0 || w.Router.Rows != 512 || w.Router.Cols != 2560 ||
			(w.GDN == nil) == (w.Attention == nil) {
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
			if err := p.check("allocate Flash-Next angles", p.malloc(&rope, uintptr(capacity*64*4))); err != nil {
				return nil, err
			}
			p.denseStates = append(p.denseStates, rope)
			if err := p.check("upload Flash-Next angles", p.upload(rope, &angles[0], uintptr(capacity*64*4), hostToDevice)); err != nil {
				return nil, err
			}
		}
		b.bank.rows = capacity
		size := 2 * b.bank.planeBytes()
		if capacity > compute.QwenDenseContext {
			if len(w.Index.Rope) != len(angles) || p.indexNorm == 0 || p.indexScore == 0 || p.indexSelect == 0 {
				return nil, errors.New("missing Flash-Next attention index")
			}
			for _, m := range []compute.PackedMatrix{w.Index.Key, w.Index.Query, w.Index.KNorm, w.Index.QNorm} {
				if len(m.Data) == 0 {
					return nil, errors.New("empty Flash-Next attention index weight")
				}
				if err := p.PreparePacked(m.Data); err != nil {
					return nil, err
				}
			}
			size = b.bank.bytes()
		}
		if err := p.check("allocate Flash-Next KV", p.malloc(&b.bank.ptr, size)); err != nil {
			return nil, err
		}
		p.denseStates = append(p.denseStates, b.bank.ptr)
	}
	next := 0
	return func(pos int, res []float32) error {
		n := len(res) / 10240
		if p.mod == 0 || pos < 0 || pos > capacity-n || pos != 0 && pos != next || n < 1 || n > compute.FlashNextBatch || len(res) != n*10240 {
			return errors.New("invalid Flash-Next span input or history")
		}
		next = -1
		if err := p.beginInput(); err != nil {
			return err
		}
		// Leave x and y available for sublayer projections. Mixer logits
		// must survive until the next residual scatter.
		raw := p.x + uintptr(n*10240*4)
		coeff := raw + uintptr(n*10240*4)
		if err := p.writeInput(raw, res); err != nil {
			return err
		}
		table, err := p.expertTable(descriptors)
		if err != nil {
			return err
		}
		normalized := coeff + uintptr(n*16)
		var delta uintptr
		mix := func(m compute.FlashNextMixer) error {
			if err := p.kernelGrid(p.flashRes, 4, uint32(n), 32, raw, delta, coeff, p.cache[&m.Norm[0]], normalized); err != nil {
				return err
			}
			// The delta in x is still read by all four normalization waves.
			return p.runFlashMixer(m.Down, m.Up, m.Inject, normalized, p.x, coeff, n)
		}
		for i := range layers {
			b := &layers[i]
			if err := mix(b.w.Input); err != nil {
				return err
			}
			if b.g != nil {
				if err := b.g.run(pos == 0, n); err != nil {
					return err
				}
			} else if err := p.flashAttention(b, pos, n, rope); err != nil {
				return err
			}
			delta = p.x
			if err := mix(b.w.FFN); err != nil {
				return err
			}
			desc := table + uintptr(i*9*8)
			if n == 1 {
				if err := p.runFlashExperts(b.w.Experts, &b.w.Router, nil, nil, [9]uintptr{}, desc); err != nil {
					return err
				}
				delta = p.y + 10*2560*4
			} else {
				if err := p.flashBatchExperts(b, desc, n); err != nil {
					return err
				}
				delta = p.x
			}
		}
		if err := p.kernelGrid(p.flashRes, 4, uint32(n), 32, raw, delta, coeff, 0, 0); err != nil {
			return err
		}
		if err := p.readOutput(raw, res); err != nil {
			return err
		}
		next = pos + n
		return nil
	}, nil
}

func (p *Packed) flashAttention(b *flashBlock, pos, n int, rope uintptr) error {
	a := b.w.Attention
	var list uintptr
	angles := rope + uintptr(pos*64*4)
	if b.bank.rows > compute.QwenDenseContext {
		var err error
		list, err = p.indexBlocksWidth(&b.bank, compute.AttentionBatch{Index: b.w.Index, Past: pos}, n, false, angles, p.x, 2560)
		if err != nil {
			return err
		}
	}
	keys, values := b.bank.ptr, b.bank.ptr+b.bank.planeBytes()
	offset := uintptr(pos * 512 * 4)
	q, k, v := p.y, keys+offset, values+offset
	out := q + uintptr(n*12288*4)
	for _, proj := range [...]struct {
		m   compute.PackedMatrix
		dst uintptr
	}{{a.Q, q}, {a.K, k}, {a.V, v}} {
		if err := p.dense(proj.m, p.x, proj.dst, n, 2560, proj.m.Rows); err != nil {
			return err
		}
	}

	if err := p.kernelGrid(p.flashRotate, 26, uint32(n), 32, q, k, b.norm, angles); err != nil {
		return err
	}
	heads := uint32(24 * n)
	if pos >= 64 && n <= 16 {
		if err := p.decodeKernel(p.flashSplit, heads*16, q, keys, values, p.scratch, uintptr(pos), list); err != nil {
			return err
		}
		if err := p.decodeKernel(p.mergeAttention, heads, q, p.scratch, out); err != nil {
			return err
		}
	} else if err := p.decodeKernel(p.flashHeads, heads, q, keys, values, out, uintptr(pos), list); err != nil {
		return err
	}
	return p.dense(a.Out, out, p.x, n, 6144, 2560)
}

// Each position has a separate set of ten expert IDs and one shared slot.
// Reuse the score buffer for the gated activations after selecting routes.
func (p *Packed) flashBatchExperts(b *flashBlock, desc uintptr, n int) error {
	const width, hidden, slots = 2560, 640, 11
	e := b.w.Experts
	gate := p.scratch
	table := gate + uintptr(n*slots*hidden*4)
	weights := table + uintptr(n*3*slots*8)
	scalar := weights + uintptr(n*32*4)
	if err := p.dense(b.w.Router, p.x, gate, n, width, 512); err != nil {
		return err
	}
	if err := p.decodeKernel(p.flashNextRoute, uint32(n), gate, desc, table, weights); err != nil {
		return err
	}
	if err := p.dense(e.SharedGate, p.x, scalar, n, width, 1); err != nil {
		return err
	}
	// Adjacent wavefronts on the same expert reuse weight cache lines.
	// Keep each slot's original destination and final accumulation order.
	order := scalar + uintptr(n*4)
	ordered := n >= 16 && e.Routed.Gate.Kind == 12 && p.flashOrder != 0 && p.flashOrderedGate != 0 && p.flashOrderedDown != 0
	if ordered {
		if err := p.decodeKernel(p.flashOrder, uint32(n*slots), table, order, uintptr(n*slots)); err != nil {
			return err
		}
		if err := p.kernelGrid(p.flashOrderedGate, uint32(n*slots*64), hidden/64, 32, table, p.x, gate, order); err != nil {
			return err
		}
	} else if err := p.kernelGrid(p.flashNextGate[e.Routed.Gate.Kind-12], slots*hidden, uint32(n), 32, table, p.x, gate); err != nil {
		return err
	}
	down := table + 2*slots*8
	if e.Routed.Down.Kind == 8 {
		if err := p.kernelGrid(p.flashNextDown, width/4, uint32(n*slots), 32, down, gate, p.y); err != nil {
			return err
		}
	} else if ordered {
		if err := p.kernelGrid(p.flashOrderedDown, uint32(n*slots*64), width/64, 32, down, gate, p.y, order); err != nil {
			return err
		}
	} else if err := p.kernelGrid(p.flashNextDown51, slots*width, uint32(n), 32, down, gate, p.y); err != nil {
		return err
	}
	return p.launchPairMix(p.flashBatchMix, width/32, n, p.y, weights, p.x, scalar)
}

//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// SetFlashNextGufo selects FP16 storage for routed projections while
// keeping the shared expert in FP32 until the next residual update.
func (p *Packed) SetFlashNextGufo(enabled bool) error {
	if !enabled {
		p.flashGufo = false
		return nil
	}
	if !p.WMMA || p.HalfOutput {
		return errors.New("Flash-Next Gufo prefill requires mixed precision and conflicts with half output")
	}
	if p.flashDownMixed7 == 0 || p.flashDownMixed8 == 0 || p.flashCombineMoe == 0 {
		return errors.New("missing Flash-Next Gufo kernels, run scripts/build-quant")
	}
	p.flashGufo = true
	return nil
}

// The grouped projections in y and these scratch buffers remain live
// until the next mixer or the final residual update.
type flashExpertMix struct{ weights, scalar uintptr }

type flashBlock struct {
	w         compute.FlashNextBlock
	g         *DenseGDN
	bank      attentionBank
	replay    flashReplay
	norm      uintptr
	routerF16 uintptr
	alphaF16  uintptr
	betaF16   uintptr
}

// Run verification into a second matrix. If the target rejects a suffix,
// replay just the accepted prefix from the intact pre-batch matrix using
// the exact normalized QKV and gate coefficients that produced its output.
type flashReplay struct {
	prior, qkv, coeff, reset uintptr
	history                  [compute.FlashNextVerifyRows - 1]uintptr
}

func (p *Packed) prepareFlashReplay(r *flashReplay) error {
	if r.prior != 0 {
		return nil
	}
	const rows = compute.FlashNextVerifyRows
	const size = 4 * (gdnMatrix + (rows-1)*gdnHistory + rows*(gdnChannels+2*gdnHeads))
	var addr uintptr
	if err := p.check("allocate Flash-Next replay", p.malloc(&addr, size)); err != nil {
		return err
	}
	p.denseStates = append(p.denseStates, addr)
	r.prior = addr
	addr += 4 * gdnMatrix
	for i := range r.history {
		r.history[i] = addr
		addr += 4 * gdnHistory
	}
	r.qkv = addr
	r.coeff = addr + rows*4*gdnChannels
	return nil
}

// Keep the raw convolution window by swapping slots. Only the recurrence
// needs replay. Its output rows are discarded, so use device scratch.
func (r *flashReplay) rewind(g *DenseGDN, keep int) error {
	p := g.p
	if err := p.decodeKernel(p.gdn27.delta, gdnValues/4, r.prior, r.qkv, p.scratch, r.reset, r.coeff, uintptr(keep)); err != nil {
		return err
	}
	g.state, r.prior = r.prior, g.state
	g.history, r.history[keep-1] = r.history[keep-1], g.history
	return nil
}

// NewFlashNextSpan keeps the residual, GDN states and KV on the GPU.
// Only the embedding and PLE boundaries need host-visible residuals.
func (p *Packed) NewFlashNextSpan(weights []compute.FlashNextBlock, angles []float32) (func(int, []float32) error, error) {
	return p.FlashNextSpan(weights, angles, nil)
}

// FlashNextSpan optionally enables rollback for the target transformer.
// A standalone Q8 prediction layer needs just the last output row.
func (p *Packed) FlashNextSpan(weights []compute.FlashNextBlock, angles []float32, verify *compute.FlashNextVerify) (func(int, []float32) error, error) {
	if p.mod == 0 || p.flashHeads == 0 || p.flashSplit == 0 || p.flashRes == 0 ||
		p.flashRotate == 0 || p.flashHead == 0 || p.flashBatchMix == 0 ||
		p.flashNextGate[0] == 0 || p.flashNextGate[1] == 0 || p.flashNextDown == 0 ||
		p.flashNextDown51 == 0 || p.mergeAttention == 0 || p.flashNextHC == 0 ||
		p.flashNextAct == 0 || p.flashNextMix == 0 || p.flashNextRoute == 0 {
		return nil, errors.New("missing Flash-Next kernels, run scripts/build-quant")
	}
	if p.halfKV && (p.storeKV16 == 0 || p.flashHeads16 == 0 || p.flashSplit16 == 0 || p.flashNextSparse16 == 0) {
		return nil, errors.New("missing Flash-Next FP16 KV kernels, run scripts/build-quant")
	}
	capacity := len(angles) / 64
	if len(weights) < 1 || len(weights) > 48 || capacity < compute.QwenDenseContext || capacity > compute.FlashNextContext || capacity%4 != 0 || len(angles) != 64*capacity {
		return nil, errors.New("invalid Flash-Next span")
	}
	draft := len(weights) == 1 && weights[0].Experts.Routed.Gate.Kind == 8 && weights[0].Attention != nil
	if draft && p.flashNextGateUp == 0 {
		return nil, errors.New("invalid Flash-Next predictor")
	}
	layers, descriptors, rope, err := p.allocFlashBlocks(weights, angles, draft)
	if err != nil {
		return nil, err
	}
	run, _, _ := p.makeFlashSpan(layers, descriptors, rope, capacity, draft, verify)
	return run, nil
}

func (p *Packed) allocFlashBlocks(weights []compute.FlashNextBlock, angles []float32, draft bool) ([]flashBlock, []uintptr, uintptr, error) {
	capacity := len(angles) / 64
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
				(m.Inject.Kind != 0 && !(draft && m.Inject.Kind == 8)) || m.Inject.Cols != 10240 || m.Inject.Rows != 4 {
				return nil, nil, 0, errors.New("invalid Flash-Next mixer")
			}
			if err := p.PreparePacked(m.Norm); err != nil {
				return nil, nil, 0, err
			}
		}
		if !draft && w.Experts.Routed.Gate.Kind == 8 || w.Experts.Next != nil ||
			w.Router.Kind != 0 || w.Router.Rows != 512 || w.Router.Cols != 2560 ||
			(w.GDN == nil) == (w.Attention == nil) {
			return nil, nil, 0, errors.New("invalid Flash-Next block")
		}
		banks, err := p.flashBanks(w.Experts)
		if err != nil {
			return nil, nil, 0, err
		}
		copy(descriptors[9*i:], banks[:])
		if w.GDN != nil {
			b.g, err = p.newGDN(*w.GDN, 2560)
			if err != nil {
				return nil, nil, 0, err
			}
			continue
		}
		a := w.Attention
		if len(a.Norm) != 512*4 || a.Q.Cols != 2560 || a.Q.Rows != 12288 ||
			a.K.Cols != 2560 || a.K.Rows != 512 || a.V.Cols != 2560 || a.V.Rows != 512 ||
			a.Out.Cols != 6144 || a.Out.Rows != 2560 {
			return nil, nil, 0, errors.New("invalid Flash-Next attention")
		}
		if err := p.PreparePacked(a.Norm); err != nil {
			return nil, nil, 0, err
		}
		b.norm = p.cache[&a.Norm[0]]
		if rope == 0 {
			if err := p.check("allocate Flash-Next angles", p.malloc(&rope, uintptr(capacity*64*4))); err != nil {
				return nil, nil, 0, err
			}
			p.denseStates = append(p.denseStates, rope)
			if err := p.check("upload Flash-Next angles", p.upload(rope, &angles[0], uintptr(capacity*64*4), hostToDevice)); err != nil {
				return nil, nil, 0, err
			}
		}
		b.bank.rows, b.bank.half = capacity, p.halfKV
		size := 2 * b.bank.planeBytes()
		if capacity > compute.QwenDenseContext {
			if len(w.Index.Rope) != len(angles) || p.indexNorm == 0 || p.indexScore == 0 || p.indexSelect == 0 {
				return nil, nil, 0, errors.New("missing Flash-Next attention index")
			}
			for _, m := range []compute.PackedMatrix{w.Index.Key, w.Index.Query, w.Index.KNorm, w.Index.QNorm} {
				if len(m.Data) == 0 {
					return nil, nil, 0, errors.New("empty Flash-Next attention index weight")
				}
				if err := p.PreparePacked(m.Data); err != nil {
					return nil, nil, 0, err
				}
			}
			size = b.bank.bytes()
		}
		if err := p.check("allocate Flash-Next KV", p.malloc(&b.bank.ptr, size)); err != nil {
			return nil, nil, 0, err
		}
		p.denseStates = append(p.denseStates, b.bank.ptr)
	}
	// Pre-narrow unquantized F32 decode weights (router 512x2560 + GDN alpha/beta 48x2560)
	// once into a single contiguous F16 buffer (halves DRAM reads during decode/verify).
	if p.flashW8A8.narrowF16 != 0 {
		const routerBytes = uintptr(512 * 2560 * 2)
		const abBytes = uintptr(48 * 2560 * 2)
		var totalF16 uintptr
		for i := range layers {
			totalF16 += routerBytes
			if layers[i].g != nil {
				totalF16 += 2 * abBytes
			}
		}
		var f16Base uintptr
		if err := p.check("allocate Flash-Next F16 router/ab", p.malloc(&f16Base, totalF16)); err != nil {
			return nil, nil, 0, err
		}
		p.denseStates = append(p.denseStates, f16Base)
		off := f16Base
		for i := range layers {
			b := &layers[i]
			wr := p.cache[&b.w.Router.Data[0]]
			if wr == 0 {
				if err := p.PreparePacked(b.w.Router.Data); err != nil {
					return nil, nil, 0, err
				}
				wr = p.cache[&b.w.Router.Data[0]]
			}
			b.routerF16 = off
			off += routerBytes
			if err := p.flashNarrowF16(wr, b.routerF16, 512, 2560); err != nil {
				return nil, nil, 0, err
			}
			if b.g != nil {
				for j, mat := range []compute.PackedMatrix{b.w.GDN.Alpha, b.w.GDN.Beta} {
					wa := p.cache[&mat.Data[0]]
					if wa == 0 {
						if err := p.PreparePacked(mat.Data); err != nil {
							return nil, nil, 0, err
						}
						wa = p.cache[&mat.Data[0]]
					}
					dst := off
					off += abBytes
					if j == 0 {
						b.alphaF16 = dst
					} else {
						b.betaF16 = dst
					}
					if err := p.flashNarrowF16(wa, dst, 48, 2560); err != nil {
						return nil, nil, 0, err
					}
				}
			}
		}
	}
	return layers, descriptors, rope, nil
}

func (p *Packed) makeFlashSpan(layers []flashBlock, descriptors []uintptr, rope uintptr, capacity int, draft bool, verify *compute.FlashNextVerify) (func(int, []float32) error, *int, *int) {
	next := 0
	verified := 0
	if verify != nil && !draft {
		verify.Rewind = func(keep int) error {
			if keep < 1 || keep >= verified || p.mod == 0 {
				return errors.New("no Flash-Next verification to rewind")
			}
			for i := range layers {
				b := &layers[i]
				if b.g != nil {
					if err := b.replay.rewind(b.g, keep); err != nil {
						return err
					}
				}
			}
			// The next input overwrites the rejected KV suffix.
			next -= verified - keep
			verified = 0
			return nil
		}
	}
	return func(pos int, res []float32) error {
		n := len(res) / 10240
		// Only the predictor may replay speculative rows. Its first row
		// used the confirmed hidden state, so only later drafts need replacing.
		replay := draft && pos < next && next-pos <= compute.FlashNextVerifyRows-2
		if p.mod == 0 || pos < 0 || pos > capacity-n || pos != 0 && pos != next && !replay || n < 1 || n > compute.FlashNextBatch || len(res) != n*10240 {
			return errors.New("invalid Flash-Next span input or history")
		}
		checking := verify != nil && verify.Active
		historyOnly := verify != nil && verify.KVOnly && p.flashKeys != 0 && layers[len(layers)-1].g == nil
		if checking && (draft || verify.KVOnly || n < 2 || n > compute.FlashNextVerifyRows || p.gdn27.verifyConv == 0) {
			return errors.New("invalid Flash-Next verification batch")
		}
		if checking && (p.gdn27.deltaTo == 0 || n > 4 && p.gdn27.verifyConv8 == 0) {
			return errors.New("missing Flash-Next verification kernel, run scripts/build-quant")
		}
		verified = 0
		end := pos + n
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
		useBF16Res := p.useFlashF16Q8(n) && !draft && !checking &&
			p.flashW8A8.f32ToBF16 != 0 && p.flashW8A8.bf16ToF32 != 0 &&
			p.flashW8A8.resBF16Q8T != 0 && p.flashW8A8.combineMoeBF16Q8T != 0 &&
			p.flashW8A8.w8a8HcDown != 0 && p.flashW8A8.hcUpBF16 != 0
		var rawBF16 uintptr
		if useBF16Res {
			rawBF16 = normalized + uintptr(n*16+256)
			if err := p.flashF32ToBF16(raw, rawBF16, n*10240); err != nil {
				return err
			}
		}
		var delta uintptr
		var pending flashExpertMix
		var pendingDecMoe flashExpertMix
		combine := func(norm uintptr) error {
			parts := pending
			pending = flashExpertMix{}
			fn, threads := p.flashCombineMoe, uint32(256)
			if !p.flashGufo {
				if norm == 0 {
					// FP32 without a compact consumer uses the original mixer.
					return p.launchPairMix(p.flashBatchMix, 2560/32, n, p.y, parts.weights, p.x, parts.scalar)
				}
				fn, threads = p.flashCombineExact, 128
			}
			delta = 0
			return p.kernelGrid(fn, uint32(n), 1, threads, p.y, parts.weights, parts.scalar, raw, coeff, norm, normalized, p.halfWorkspace)
		}
		mix := func(m compute.FlashNextMixer) error {
			if pending.weights == 0 && p.useFlashDecodeQ8(n) {
				var moeParts, moeW, moeG uintptr
				if pendingDecMoe.weights != 0 {
					moeParts, moeW, moeG = p.y, pendingDecMoe.weights, pendingDecMoe.scalar
					pendingDecMoe = flashExpertMix{}
					delta = 0
				}
				if err := p.runFlashDecodeMixer(m, raw, delta, coeff, normalized, p.x, moeParts, moeW, moeG, n); err != nil {
					return err
				}
				p.flashDecMixedValid = true
				return nil
			}
			p.flashDecMixedValid = false
			if pendingDecMoe.weights != 0 {
				if err := p.launchPairMix(p.flashBatchMix, 2560/32, n, p.y, pendingDecMoe.weights, p.x, pendingDecMoe.scalar); err != nil {
					return err
				}
				pendingDecMoe = flashExpertMix{}
				delta = p.x
			}
			norm := p.cache[&m.Norm[0]]
			if useBF16Res && m.Down.Kind == 8 && m.Up.Kind == 8 && m.Inject.Kind == 0 && len(m.Inject.Data) == 4*10240*4 {
				d, u, inj := p.cache[&m.Down.Data[0]], p.cache[&m.Up.Data[0]], p.cache[&m.Inject.Data[0]]
				if d != 0 && u != 0 && inj != 0 {
					if pending.weights != 0 {
						parts := pending
						pending = flashExpertMix{}
						delta = 0
						if err := p.flashCombineMoeBF16Q8T(p.y, parts.weights, parts.scalar, rawBF16, coeff, norm, inj, normalized, coeff, p.halfWorkspace, n, p.flashGufo); err != nil {
							return err
						}
					} else {
						if err := p.flashResBF16Q8T(rawBF16, delta, coeff, norm, inj, normalized, coeff, p.halfWorkspace, n); err != nil {
							return err
						}
						delta = 0
					}
					if err := p.flashW8A8HcDown(d, p.halfWorkspace, p.scratch, n); err != nil {
						return err
					}
					return p.flashHcUpBF16(u, p.scratch, rawBF16, normalized, norm, p.x, n)
				}
			}
			var d, u uintptr
			var compact *flashCompactInput
			// Below 512 rows a separate pack is faster than clearing a partial tile.
			if (n%64 == 0 || n >= 512) && p.flashResPack != 0 && p.packHalf != 0 {
				d, u = p.flashMixerPanels(m.Down, m.Up, normalized, n)
				if d != 0 {
					if err := p.clearFlashPanelTail(n, 10240, 64); err != nil {
						return err
					}
					if w := p.flashCompactInject(m.Inject, n); w != 0 {
						compact = &flashCompactInput{rms: normalized, weight: norm, inject: w}
					}
				}
			}
			if pending.weights != 0 {
				if compact != nil {
					if err := combine(norm); err != nil {
						return err
					}
					return p.flashMixerPrefill(d, u, m.Inject, raw, p.x, coeff, n, true, false, compact)
				}
				// The noncompact mixer still needs a full normalized FP32 tensor.
				if err := combine(0); err != nil {
					return err
				}
			}
			if d != 0 {
				fn, src := p.flashResPack, normalized
				if compact != nil {
					fn, src = p.flashResCompact, raw
				}
				if err := p.kernelGrid(fn, 4, uint32(n), 32, raw, delta, coeff, norm, normalized, p.halfWorkspace); err != nil {
					return err
				}
				return p.flashMixerPrefill(d, u, m.Inject, src, p.x, coeff, n, true, false, compact)
			}
			if err := p.kernelGrid(p.flashRes, 4, uint32(n), 32, raw, delta, coeff, norm, normalized); err != nil {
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
				if checking {
					if err := p.prepareFlashReplay(&b.replay); err != nil {
						return err
					}
					b.g.replay = &b.replay
				}
				err := b.g.run(pos == 0, n)
				b.g.replay = nil
				if err != nil {
					return err
				}
			} else {
				last := historyOnly && i == len(layers)-1
				if err := p.flashAttention(b, pos, n, rope, last); err != nil {
					return err
				}
				if last {
					// The next tile consumes KV and index keys, never this
					// layer's queries, attention output or expert residual.
					if err := p.finishMapped(); err != nil {
						return err
					}
					next = end
					return nil
				}
			}
			delta = p.x
			if draft && n > 1 {
				// Earlier inputs only populate the predictor's causal KV.
				last := n - 1
				raw += uintptr(last * 10240 * 4)
				delta += uintptr(last * 2560 * 4)
				coeff += uintptr(last * 4 * 4)
				res = res[last*10240:]
				n = 1
			}
			if err := mix(b.w.FFN); err != nil {
				return err
			}
			desc := table + uintptr(i*9*8)
			if p.useFlashDecodeQ8(n) {
				mw, ms, err := p.runFlashDecodeExperts(b, desc, n)
				if err != nil {
					return err
				}
				p.flashDecMixedValid = false
				pendingDecMoe = flashExpertMix{mw, ms}
				delta = 0
			} else if n == 1 {
				if err := p.runFlashExperts(b.w.Experts, &b.w.Router, nil, nil, [9]uintptr{}, desc); err != nil {
					return err
				}
				delta = p.y + 10*2560*4
			} else {
				if err := p.flashBatchExperts(b, desc, n, checking, &pending); err != nil {
					return err
				}
				delta = p.x
			}
		}
		if pendingDecMoe.weights != 0 {
			if err := p.kernelGrid(p.flashDec.resQ8, 4, uint32(n), 640, raw, 0, coeff, 0, 0, 0, p.y, pendingDecMoe.weights, pendingDecMoe.scalar); err != nil {
				return err
			}
			pendingDecMoe = flashExpertMix{}
			delta = 0
		}
		if pending.weights != 0 {
			if useBF16Res {
				if err := p.flashCombineMoeBF16Q8T(p.y, pending.weights, pending.scalar, rawBF16, coeff, 0, 0, 0, 0, 0, n, p.flashGufo); err != nil {
					return err
				}
				pending = flashExpertMix{}
				delta = 0
			} else if err := combine(0); err != nil {
				return err
			}
		}
		if delta != 0 {
			if useBF16Res {
				if err := p.flashResBF16Q8T(rawBF16, delta, coeff, 0, 0, 0, 0, 0, n); err != nil {
					return err
				}
			} else if err := p.kernelGrid(p.flashRes, 4, uint32(n), 32, raw, delta, coeff, 0, 0); err != nil {
				return err
			}
		}
		if useBF16Res {
			if err := p.flashBF16ToF32(rawBF16, raw, n*10240); err != nil {
				return err
			}
		}
		if err := p.readOutput(raw, res); err != nil {
			return err
		}
		next = end
		if checking {
			verified = end - pos
		}
		return nil
	}, &next, &verified
}

// Each of two KV heads serves 12 query heads per token, 32 rows per group.
func (p *Packed) flashNextGroups(n int) uint32 {
	if p.flashNextLegacyGrid {
		return uint32((n + 3) / 4 * 4)
	}
	return uint32(2 * ((n*12 + 31) / 32))
}

func (p *Packed) flashAttention(b *flashBlock, pos, n int, rope uintptr, kvOnly bool) error {
	a := b.w.Attention
	var list uintptr
	angles := rope + uintptr(pos*64*4)
	if b.bank.rows > compute.QwenDenseContext {
		var err error
		list, err = p.indexBlocksWidth(&b.bank, compute.AttentionBatch{Index: b.w.Index, Past: pos}, n, kvOnly, angles, p.x, 2560)
		if err != nil {
			return err
		}
	}
	keys, values := b.bank.ptr, b.bank.ptr+b.bank.planeBytes()
	offset := uintptr(pos * 512 * 4)
	q, k, v := p.y, keys+offset, values+offset
	out := q + uintptr(n*12288*4)
	single, split, sparse := p.flashHeads, p.flashSplit, p.flashNextSparse
	if b.bank.half {
		// Rotate in FP32. Attention consumes the converted KV before reusing
		// this temporary storage for its 6144-wide output.
		k, v = out, out+uintptr(n*512*4)
		single, split, sparse = p.flashHeads16, p.flashSplit16, p.flashNextSparse16
	}
	var packing densePacking
	useQ8 := p.useFlashDecodeQ8(n) && a.Q.Kind == 8 && a.K.Kind == 8 && a.V.Kind == 8
	useF16Q8 := !useQ8 && p.useFlashF16Q8(n) && a.Q.Kind == 8 && a.K.Kind == 8 && a.V.Kind == 8
	var xQ8 uintptr
	if useQ8 {
		xQ8 = p.flashDecMixedQ8()
		if !p.flashDecMixedValid {
			if err := p.quantizeFlashQ8(p.x, xQ8, n*2560); err != nil {
				return err
			}
		}
		p.flashDecMixedValid = false
	}
	if useQ8 && !kvOnly {
		if err := p.flashQ8TripleDensePreQ(a.Q, a.K, a.V, xQ8, q, k, v, n); err != nil {
			return err
		}
	} else if useF16Q8 {
		if err := p.flashNarrowF16(p.x, p.halfWorkspace, n, 2560); err != nil {
			return err
		}
		if !kvOnly {
			if err := p.flashF16Q8DensePreF16(a.Q, p.halfWorkspace, q, n); err != nil {
				return err
			}
		}
		if err := p.flashF16Q8DensePreF16(a.K, p.halfWorkspace, k, n); err != nil {
			return err
		}
		if err := p.flashF16Q8DensePreF16(a.V, p.halfWorkspace, v, n); err != nil {
			return err
		}
	} else {
		for i, proj := range [...]struct {
			m   compute.PackedMatrix
			dst uintptr
		}{{a.Q, q}, {a.K, k}, {a.V, v}} {
			if kvOnly && i == 0 {
				continue
			}
			if useQ8 {
				if err := p.flashQ8DensePreQ(proj.m, xQ8, proj.dst, n); err != nil {
					return err
				}
				continue
			}
			if err := p.denseWith(proj.m, p.x, proj.dst, n, 2560, proj.m.Rows, &packing); err != nil {
				return err
			}
		}
	}

	if kvOnly {
		if err := p.kernelGrid(p.flashKeys, 2, uint32(n), 32, k, b.norm, angles); err != nil {
			return err
		}
	} else if err := p.kernelGrid(p.flashRotate, 26, uint32(n), 32, q, k, b.norm, angles); err != nil {
		return err
	}
	if b.bank.half {
		// A reset overwrites the prefix. A short append needs
		// the preceding tiles back in row order before attention.
		if pos == 0 {
			b.bank.tiledRows = 0
		}
		tileEnd := (pos + n + 3) &^ 3
		tiled := p.WMMA && !p.DisableLongAttention && p.TiledKV && p.flashNextTiled != 0 && p.transposeKV != 0 &&
			n >= 1024 && list != 0 && pos >= b.bank.tiledRows && tileEnd <= b.bank.rows &&
			(tileEnd == pos+n || p.packHalf != 0)
		if !tiled {
			if err := p.restoreKV(&b.bank); err != nil {
				return err
			}
		}
		if err := p.decodeKernel(p.storeKV16, uint32(n*2), k, v, keys+offset/2, values+offset/2); err != nil {
			return err
		}
		if tiled {
			if err := p.flashTileKV(&b.bank, pos+n, tileEnd); err != nil {
				return err
			}
			sparse = p.flashNextTiled
		}
	}
	if kvOnly {
		return nil
	}
	heads := uint32(24 * n)
	if p.WMMA && !p.DisableLongAttention && sparse != 0 && n >= 64 && pos+n >= 256 {
		if err := p.kernelThreads(sparse, p.flashNextGroups(n), 256, q, keys, values, out, uintptr(pos), uintptr(n), list); err != nil {
			return err
		}
	} else if pos >= 64 && n <= 16 {
		if err := p.decodeKernel(split, heads*16, q, keys, values, p.scratch, uintptr(pos), list); err != nil {
			return err
		}
		if err := p.decodeKernel(p.mergeAttention, heads, q, p.scratch, out); err != nil {
			return err
		}
	} else if n <= 16 && pos+n > 64 {
		// Match serial n=1 decode across the single/split boundary at pos=64.
		k := 64 - pos
		if err := p.decodeKernel(single, uint32(24*k), q, keys, values, out, uintptr(pos), list); err != nil {
			return err
		}
		rem := uint32(24 * (n - k))
		q2, out2 := q+uintptr(k*12288*4), out+uintptr(k*6144*4)
		list2 := list
		if list2 != 0 {
			list2 += uintptr(k * 513 * 4)
		}
		if err := p.decodeKernel(split, rem*16, q2, keys, values, p.scratch, 64, list2); err != nil {
			return err
		}
		if err := p.decodeKernel(p.mergeAttention, rem, q2, p.scratch, out2); err != nil {
			return err
		}
	} else if err := p.decodeKernel(single, heads, q, keys, values, out, uintptr(pos), list); err != nil {
		return err
	}
	if b.bank.tiledRows > pos+n {
		// End a partial batch in row order as before. Deferring the full
		// transpose until the next token stalls the first decode step.
		if err := p.restoreKV(&b.bank); err != nil {
			return err
		}
	}
	if p.useFlashDecodeQ8(n) && a.Out.Kind == 8 {
		subQ8 := p.flashDecSubQ8()
		if err := p.quantizeFlashQ8(out, subQ8, n*6144); err != nil {
			return err
		}
		return p.flashQ8DensePreQ(a.Out, subQ8, p.x, n)
	}
	if p.useFlashF16Q8(n) && a.Out.Kind == 8 {
		if err := p.flashNarrowF16(out, p.halfWorkspace, n, 6144); err != nil {
			return err
		}
		return p.flashF16Q8DensePreF16(a.Out, p.halfWorkspace, p.x, n)
	}
	return p.dense(a.Out, out, p.x, n, 6144, 2560)
}

// Match the zero loads of the row kernel for masked positions. One
// 16x32 half panel clears one 512-element KV row. Keep the true length
// for attention and only round up the physical transpose range.
func (p *Packed) flashTileKV(bank *attentionBank, end, tileEnd int) error {
	if pad := tileEnd - end; pad != 0 {
		dst := bank.ptr + uintptr(end)*1024
		for _, plane := range [...]uintptr{dst, dst + bank.planeBytes()} {
			if err := p.kernelGrid(p.packHalf, 1, uint32(pad), 32, p.x, plane, 32, 32, 0); err != nil {
				return err
			}
		}
	}
	return p.tileKV(bank, tileEnd)
}

// The temporary panels are dead before expert grouping reuses halfWorkspace.
// Screening in FP16 may miss a true winner even after FP32 refinement.
func (p *Packed) flashRouterScores(router compute.PackedMatrix, scores uintptr, n int) error {
	const width, rows = 2560, 512
	if !p.FlashRouterFP16 || n < 512 || !p.WMMA || p.DisableDensePanel ||
		p.packHalf == 0 || p.flashRouterPanel == 0 || p.flashShortlist == 0 || p.flashRouterRefine == 0 ||
		router.Kind != 0 || router.Rows != rows || router.Cols != width || len(router.Data) != rows*width*4 {
		return p.dense(router, p.x, scores, n, width, rows)
	}
	w := p.cache[&router.Data[0]]
	if w == 0 {
		return p.dense(router, p.x, scores, n, width, rows)
	}
	pw := p.halfWorkspace
	px := pw + rows*width*2
	tiles := uint32((n + 63) / 64)
	if err := p.kernelGrid(p.packHalf, width/32, rows/16, 32, w, pw, width, width, rows); err != nil {
		return err
	}
	if err := p.kernelGrid(p.packHalf, width/32, 4*tiles, 32, p.x, px, width, width, uintptr(n)); err != nil {
		return err
	}
	if err := p.kernelGrid(p.flashRouterPanel, rows/16, tiles, 32, pw, px, scores, uintptr(n)); err != nil {
		return err
	}
	// Reuse the weight panel for 16 expert IDs per token.
	if err := p.decodeKernel(p.flashShortlist, uint32(n), scores, pw); err != nil {
		return err
	}
	return p.decodeKernel(p.flashRouterRefine, uint32(n), w, p.x, pw, scores)
}

// Each position has a separate set of ten expert IDs and one shared slot.
// Reuse the score buffer for the gated activations after selecting routes.
func (p *Packed) flashBatchExperts(b *flashBlock, desc uintptr, n int, checking bool, pending *flashExpertMix) error {
	const width, hidden, slots = 2560, 640, 11
	e := b.w.Experts
	gate := p.scratch
	table := gate + uintptr(n*slots*hidden*4)
	weights := table + uintptr(n*3*slots*8)
	scalar := weights + uintptr(n*32*4)
	dual, err := p.flashDual(b.w.Router, e.SharedGate, gate, scalar, n)
	if err != nil {
		return err
	}
	if !dual {
		if err := p.flashRouterScores(b.w.Router, gate, n); err != nil {
			return err
		}
	}
	if err := p.decodeKernel(p.flashNextRoute, uint32(n), gate, desc, table, weights); err != nil {
		return err
	}
	// Fusing Gate, Up and SwiGLU pays for grouping smaller prompts and
	// tails. Older modules keep the original 96-row crossover.
	pair := p.flashPair[e.Routed.Gate.Kind]
	if p.DisableFlashPanel || p.DisableFlashPair {
		pair = 0
	}
	if (n >= 96 || n >= 48 && pair != 0) && p.WMMA && !p.DisableFlashGrouped &&
		p.flashJobs != 0 && p.flashClear != 0 && p.flashScatter != 0 && p.pairInput != 0 && p.swiglu != 0 &&
		p.flashMM[e.Routed.Gate.Kind] != 0 && p.flashMM[e.Routed.Down.Kind] != 0 {
		// The half writer and mixer share a packed even/odd layout. Only
		// select them together when the paired projection will run.
		down, half, mixed := p.flashDown8, p.flashDownHalf8, p.flashDownMixed8
		if e.Routed.Down.Kind == 7 {
			down, half, mixed = p.flashDown7, p.flashDownHalf7, p.flashDownMixed7
		}
		mix, groups := p.flashBatchMix, uint32(width/32)
		deferMix := false
		if !checking && pair != 0 {
			switch {
			case p.HalfOutput:
				if half != 0 && p.flashMixHalf != 0 {
					down, mix, groups = half, p.flashMixHalf, width/(32*16)
				}
			case p.flashGufo:
				if n >= 96 {
					down, deferMix = mixed, true
				}
			default:
				// Only a compact HC consumer benefits from deferring FP32.
				deferMix = (n >= 2048 && p.flashCombineExact != 0 || p.useFlashW8A8(n) && p.flashW8A8.combineExactQ8T != 0) && down != 0
			}
		}
		if err := p.flashGrouped(e, desc, table, gate, scalar, pair, down, n); err != nil {
			return err
		}
		if deferMix {
			*pending = flashExpertMix{weights, scalar}
			return nil
		}
		return p.launchPairMix(mix, groups, n, p.y, weights, p.x, scalar)
	}
	if !dual {
		if err := p.dense(e.SharedGate, p.x, scalar, n, width, 1); err != nil {
			return err
		}
	}
	// Adjacent wavefronts on the same expert reuse weight cache lines.
	// Keep each slot's original destination and final accumulation order.
	order := scalar + uintptr(n*4)
	orderedGate := p.flashOrderedGate
	if e.Routed.Gate.Kind == 13 {
		// Q5_K has a higher setup cost on two-row batches.
		orderedGate = 0
		if n >= 4 {
			orderedGate = p.flashOrderedGateQ5
		}
	}
	ordered := (checking || n >= 16) && p.flashOrder != 0 && orderedGate != 0 && p.flashOrderedDown != 0
	if ordered {
		if err := p.decodeKernel(p.flashOrder, uint32(n*slots), table, order, uintptr(n*slots)); err != nil {
			return err
		}
		if err := p.kernelGrid(orderedGate, uint32(n*slots*64), hidden/64, 32, table, p.x, gate, order); err != nil {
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
		if err := p.kernelGrid(p.flashOrderedDown, uint32(n*slots*64), width/128, 32, down, gate, p.y, order); err != nil {
			return err
		}
	} else if err := p.kernelGrid(p.flashNextDown51, slots*width, uint32(n), 32, down, gate, p.y); err != nil {
		return err
	}
	return p.launchPairMix(p.flashBatchMix, width/32, n, p.y, weights, p.x, scalar)
}

// Grouped batches are too large for flashDual. Accumulate the shared
// gate in FP32 while packing the same input for expert projections.
func (p *Packed) flashGroupInput(g compute.PackedMatrix, packed, scalar uintptr, n int) error {
	const width = 2560
	if p.flashInputGate != 0 && !p.disableInputReuse && g.Kind == 0 && g.Rows == 1 && g.Cols == width && len(g.Data) == width*4 {
		if w := p.cache[&g.Data[0]]; w != 0 {
			return p.decodeKernel(p.flashInputGate, uint32(n), p.x, packed, w, scalar)
		}
	}
	if err := p.dense(g, p.x, scalar, n, width, 1); err != nil {
		return err
	}
	return p.decodeKernel(p.pairInput, uint32(n*width/128), p.x, packed)
}

// A slot belongs to one of 512 routed experts or the shared expert. Each
// expert normally has at most n inputs. The number of partially filled jobs is
// bounded by the expert count, so no device-to-host count transfer is needed.
func (p *Packed) flashGrouped(e compute.ExpertWeights, desc, table, gate, scalar, pair, down uintptr, n int) error {
	const width, hidden, experts = 2560, 640, 513
	const counters = 544 // 513 counts plus job total, rounded to a wave
	// Allow even a non-finite router with duplicate IDs to fit in a row.
	// 513 * 10 * 4096 slots of four bytes fit in the second 128 MiB.
	pitch := uintptr(10 * n)
	total := n * 11
	useJobs128 := pair != 0 && down != 0 && p.flashW8A8.jobs128 != 0
	tiles := (total+63)/64 + experts
	jobsFn := p.flashJobs
	if useJobs128 {
		tiles = (total+127)/128 + experts
		jobsFn = p.flashW8A8.jobs128
	}
	// The first 128 MiB contain gate, weights and routes for <=4096 rows.
	counts := p.scratch + (128 << 20)
	jobs := counts + counters*4
	slots := jobs + uintptr(tiles*8)
	// Up occupies 110 MiB and the packed SwiGLU product 55 MiB.
	up := p.halfWorkspace
	packed := p.halfWorkspace + (128 << 20)
	if err := p.decodeKernel(p.flashClear, counters/32, counts); err != nil {
		return err
	}
	if err := p.decodeKernel(p.flashScatter, uint32(n), table, desc, counts, slots, pitch); err != nil {
		return err
	}
	if err := p.decodeKernel(jobsFn, experts, counts, jobs, pitch); err != nil {
		return err
	}
	mm := func(fn uintptr, offset, rows int, input, out uintptr) error {
		return p.kernelGrid(fn, uint32(rows/16), uint32(tiles), 32, counts, jobs, slots, table+uintptr(offset*11*8), input, out)
	}
	if err := p.flashGroupInput(e.SharedGate, packed, scalar, n); err != nil {
		return err
	}
	// Pair Gate and Up in one WMMA and store packed SwiGLU directly for Down.
	if pair != 0 {
		if err := p.kernelGrid(pair, hidden/64, uint32(tiles), 256, counts, jobs, slots, table, packed, up, pitch); err != nil {
			return err
		}
		if down != 0 {
			return p.kernelGrid(down, width/128, uint32(tiles), 256, counts, jobs, slots, table, up, p.y, pitch)
		}
		return mm(p.flashMM[e.Routed.Down.Kind], 2, width, up, p.y)
	}
	// Gate and Up share the same input. At most 1217 jobs of 64 rows
	// occupy less than 381 MiB of y before Down writes its output there.
	gateFn, upFn, input := p.flashMM[e.Routed.Gate.Kind], p.flashMM[e.Routed.Up.Kind], packed
	if n >= 2048 && !p.DisableFlashPanel && p.flashPackJobs != 0 &&
		p.flashPanel[e.Routed.Gate.Kind] != 0 && p.flashPanel[e.Routed.Up.Kind] != 0 {
		if err := p.kernelGrid(p.flashPackJobs, 2*(width/32), uint32(tiles), 32, counts, jobs, slots, packed, p.y); err != nil {
			return err
		}
		gateFn, upFn, input = p.flashPanel[e.Routed.Gate.Kind], p.flashPanel[e.Routed.Up.Kind], p.y
	}
	if err := mm(gateFn, 0, hidden, input, gate); err != nil {
		return err
	}
	if err := mm(upFn, 1, hidden, input, up); err != nil {
		return err
	}
	if p.flashSwiGLUPack != 0 {
		if err := p.decodeKernel(p.flashSwiGLUPack, uint32(total*hidden/32), gate, up, packed); err != nil {
			return err
		}
	} else {
		if err := p.decodeKernel(p.swiglu, uint32(total*hidden/32), gate, up); err != nil {
			return err
		}
		if err := p.decodeKernel(p.pairInput, uint32(total*hidden/128), gate, packed); err != nil {
			return err
		}
	}
	return mm(p.flashMM[e.Routed.Down.Kind], 2, width, packed, p.y)
}

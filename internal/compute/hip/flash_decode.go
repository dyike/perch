//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

type flashDecodeKernels struct {
	quantQ8     uintptr
	resQ8       uintptr
	gdnHeadQ8   uintptr
	moeGroup    uintptr
	pleGate2560 uintptr
	q8Vec       [8]uintptr
	q8DualVec   [8]uintptr
	q8TripleVec [8]uintptr
	q8Gated     [8]uintptr
	hcDown      [8]uintptr
	hcUp        [8]uintptr
	hcFused     [8]uintptr
	gdnFused    [8]uintptr
	gdnFlush    uintptr
	gdnRewind   uintptr
	routeFused  [8]uintptr
	dualF32     [8]uintptr
	sharedDown  [8]uintptr
	syncBuf     uintptr
	seq0        uint32
	seq1        uint32
	gdnSeq      uint32
	routeSeq    uint32
	moeGUQ4K    [3]uintptr // [0]: n=1 direct, [1]: single-tok, [2]: multi-tok
	moeGUQ5K    [3]uintptr
	moeGUQ80    uintptr
	moeDownQ51  [3]uintptr
	moeDownQ80  [3]uintptr
	embedPrep       uintptr
	lmHeadArgmax    uintptr
	copyF32         uintptr
	storeKVInd      uintptr
	rotStoreKVInd   uintptr
	mergeAttnQ8     uintptr
	gdnConvInd      uintptr
	gdnDeltaInd uintptr
	rotInd      uintptr
	attnSingle     [2]uintptr // [0]=fp32, [1]=fp16
	attnSplit      [2]uintptr // [0]=fp32, [1]=fp16
	mtpEHNormQ8     uintptr
	sketchQ80       uintptr
	sketch2Draft    uintptr
	rescoreQ80Draft uintptr
	ready           bool
	graphReady      bool
	draftReady      bool
}

func (p *Packed) loadFlashDecode(getFunction func(*uintptr, uintptr, string) int32) {
	d := &p.flashDec
	ok := true
	load := func(fn *uintptr, name string) {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
			ok = false
		}
	}
	load(&d.quantQ8, "fn_quant_q8")
	load(&d.resQ8, "fn_res_q8")
	load(&d.gdnHeadQ8, "fn_gdn_head_q8")
	load(&d.moeGroup, "fn_moe_group")
	load(&d.pleGate2560, "fn_ple_gate_2560")
	for i := range 8 {
		n := i + 1
		load(&d.q8Vec[i], fmt.Sprintf("fn_q8_vec_%d", n))
		load(&d.q8DualVec[i], fmt.Sprintf("fn_q8_dual_vec_%d", n))
		load(&d.q8TripleVec[i], fmt.Sprintf("fn_q8_triple_vec_%d", n))
		load(&d.q8Gated[i], fmt.Sprintf("fn_q8_gated_%d", n))
		load(&d.hcDown[i], fmt.Sprintf("fn_hc_down_%d", n))
		load(&d.hcUp[i], fmt.Sprintf("fn_hc_up_%d", n))
		load(&d.hcFused[i], fmt.Sprintf("fn_hc_fused_%d", n))
		load(&d.gdnFused[i], fmt.Sprintf("fn_gdn_banked_%d", n))
		load(&d.routeFused[i], fmt.Sprintf("fn_route_fused_%d", n))
		load(&d.dualF32[i], fmt.Sprintf("fn_dual_f32_%d", n))
		load(&d.sharedDown[i], fmt.Sprintf("fn_shared_down_%d", n))
	}
	load(&d.gdnFlush, "fn_gdn_flush")
	load(&d.gdnRewind, "fn_gdn_rewind_hist")
	load(&d.moeGUQ4K[0], "fn_moe_gu_q4k_1")
	load(&d.moeGUQ4K[1], "fn_moe_gu_q4k_s")
	load(&d.moeGUQ4K[2], "fn_moe_gu_q4k_m")
	load(&d.moeGUQ5K[0], "fn_moe_gu_q5k_1")
	load(&d.moeGUQ5K[1], "fn_moe_gu_q5k_s")
	load(&d.moeGUQ5K[2], "fn_moe_gu_q5k_m")
	load(&d.moeGUQ80, "fn_moe_gu_q80_1")
	load(&d.moeDownQ51[0], "fn_moe_down_q51_1")
	load(&d.moeDownQ51[1], "fn_moe_down_q51_s")
	load(&d.moeDownQ51[2], "fn_moe_down_q51_m")
	load(&d.moeDownQ80[0], "fn_moe_down_q80_1")
	load(&d.moeDownQ80[1], "fn_moe_down_q80_s")
	load(&d.moeDownQ80[2], "fn_moe_down_q80_m")
	d.ready = ok
	gok := ok
	loadG := func(fn *uintptr, name string) {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
			gok = false
		}
	}
	loadG(&d.embedPrep, "fn_flash_embed_prep")
	loadG(&d.lmHeadArgmax, "fn_lm_head_argmax")
	loadG(&d.copyF32, "fn_copy_f32")
	loadG(&d.storeKVInd, "fn_store_kv_ind")
	loadG(&d.rotStoreKVInd, "fn_rot_store_kv_ind")
	loadG(&d.mergeAttnQ8, "fn_merge_attn_q8")
	loadG(&d.gdnConvInd, "flash_gdn_conv_ind")
	loadG(&d.gdnDeltaInd, "flash_gdn_delta_ind")
	loadG(&d.rotInd, "flash_rotate_ind")
	loadG(&d.attnSingle[0], "flash_attn_single_ind")
	loadG(&d.attnSingle[1], "flash_attn_single_f16_ind")
	loadG(&d.attnSplit[0], "flash_attn_split_ind")
	loadG(&d.attnSplit[1], "flash_attn_split_f16_ind")
	d.graphReady = gok
	dok := ok
	loadD := func(fn *uintptr, name string) {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
			dok = false
		}
	}
	loadD(&d.mtpEHNormQ8, "fn_mtp_eh_norm_q8")
	loadD(&d.sketchQ80, "fn_sketch_q80")
	loadD(&d.sketch2Draft, "fn_sketch2_draft")
	loadD(&d.rescoreQ80Draft, "fn_rescore_q80_draft")
	d.draftReady = dok
}

// Non-overlapping scratch regions inside p.halfWorkspace (256 MiB) for n=1..8.
func (p *Packed) flashDecNormQ8() uintptr    { return p.halfWorkspace }
func (p *Packed) flashDecMixedQ8() uintptr   { return p.halfWorkspace + (128 << 10) }
func (p *Packed) flashDecSubQ8() uintptr     { return p.halfWorkspace + (192 << 10) }
func (p *Packed) flashDecSharedAct() uintptr { return p.halfWorkspace + (320 << 10) }
func (p *Packed) flashDecSharedQ8() uintptr  { return p.halfWorkspace + (352 << 10) }
func (p *Packed) flashDecGroupCnt() uintptr   { return p.halfWorkspace + (384 << 10) }
func (p *Packed) flashDecGroups() uintptr     { return p.halfWorkspace + (384 << 10) + 64 }
func (p *Packed) flashDecInjectPart() uintptr { return p.halfWorkspace + (448 << 10) }

func (p *Packed) useFlashDecodeQ8(n int) bool {
	return p.WMMA && !p.DisableFlashQ8 && !p.Generic && p.flashDec.ready &&
		n >= 1 && n <= compute.FlashNextVerifyRows
}

func (p *Packed) quantizeFlashQ8(src, dst uintptr, floats int) error {
	return p.decodeKernel(p.flashDec.quantQ8, uint32(floats/32), src, dst)
}

func (p *Packed) flashQ8DensePreQ(m compute.PackedMatrix, xQ8, out uintptr, n int) error {
	if m.Kind != 8 || m.Cols%128 != 0 {
		return errors.New("unsupported Flash-Next Q8 dense shape")
	}
	w := p.cache[&m.Data[0]]
	if w == 0 {
		return errors.New("Flash-Next Q8 weight not resident")
	}
	cols, rows := uint32(m.Cols), uint32(m.Rows)
	args := [5]unsafe.Pointer{
		unsafe.Pointer(&w), unsafe.Pointer(&xQ8), unsafe.Pointer(&out),
		unsafe.Pointer(&cols), unsafe.Pointer(&rows),
	}
	gridX, threads := rows, uint32(32)
	if n == 1 {
		gridX, threads = (rows+15)/16, 256
	}
	status := p.launch(p.flashDec.q8Vec[n-1], gridX, 1, 1, threads, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("flash Q8 dense", status)
}

func (p *Packed) flashQ8DualDensePreQ(a, b compute.PackedMatrix, xQ8, outA, outB uintptr, n int) error {
	if a.Kind != 8 || b.Kind != 8 || a.Cols != b.Cols || a.Cols%128 != 0 || a.Rows%2 != 0 || b.Rows%2 != 0 {
		return errors.New("unsupported Flash-Next dual Q8 dense shape")
	}
	wa, wb := p.cache[&a.Data[0]], p.cache[&b.Data[0]]
	if wa == 0 || wb == 0 {
		return errors.New("Flash-Next dual Q8 weight not resident")
	}
	cols, rowsA, rowsB := uint32(a.Cols), uint32(a.Rows), uint32(b.Rows)
	args := [8]unsafe.Pointer{
		unsafe.Pointer(&wa), unsafe.Pointer(&wb), unsafe.Pointer(&xQ8),
		unsafe.Pointer(&outA), unsafe.Pointer(&outB),
		unsafe.Pointer(&cols), unsafe.Pointer(&rowsA), unsafe.Pointer(&rowsB),
	}
	status := p.launch(p.flashDec.q8DualVec[n-1], rowsA+rowsB, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("flash dual Q8 dense", status)
}

func (p *Packed) flashQ8TripleDensePreQ(q, k, v compute.PackedMatrix, xQ8, outQ, outK, outV uintptr, n int) error {
	if q.Kind != 8 || k.Kind != 8 || v.Kind != 8 || q.Cols != k.Cols || q.Cols != v.Cols || q.Cols%128 != 0 ||
		q.Rows%2 != 0 || k.Rows%2 != 0 || v.Rows%2 != 0 {
		return errors.New("unsupported Flash-Next triple Q8 dense shape")
	}
	wq, wk, wv := p.cache[&q.Data[0]], p.cache[&k.Data[0]], p.cache[&v.Data[0]]
	if wq == 0 || wk == 0 || wv == 0 {
		return errors.New("Flash-Next triple Q8 weight not resident")
	}
	cols, rowsQ, rowsK, rowsV := uint32(q.Cols), uint32(q.Rows), uint32(k.Rows), uint32(v.Rows)
	args := [11]unsafe.Pointer{
		unsafe.Pointer(&wq), unsafe.Pointer(&wk), unsafe.Pointer(&wv), unsafe.Pointer(&xQ8),
		unsafe.Pointer(&outQ), unsafe.Pointer(&outK), unsafe.Pointer(&outV),
		unsafe.Pointer(&cols), unsafe.Pointer(&rowsQ), unsafe.Pointer(&rowsK), unsafe.Pointer(&rowsV),
	}
	status := p.launch(p.flashDec.q8TripleVec[n-1], rowsQ+rowsK+rowsV, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("flash triple Q8 dense", status)
}

func (p *Packed) flashDualVec4(a, b compute.PackedMatrix, ya, yb uintptr, n int) (bool, error) {
	if !p.useFlashDecodeQ8(n) ||
		a.Kind != 0 || b.Kind != 0 || a.Cols != 2560 || b.Cols != 2560 ||
		a.Rows < 1 || b.Rows < 1 || len(a.Data) != a.Rows*2560*4 || len(b.Data) != b.Rows*2560*4 {
		return false, nil
	}
	wa, wb := p.cache[&a.Data[0]], p.cache[&b.Data[0]]
	if wa == 0 || wb == 0 {
		return false, nil
	}
	na, nb := uint32(a.Rows), uint32(b.Rows)
	args := [7]unsafe.Pointer{
		unsafe.Pointer(&p.x), unsafe.Pointer(&wa), unsafe.Pointer(&wb),
		unsafe.Pointer(&ya), unsafe.Pointer(&yb),
		unsafe.Pointer(&na), unsafe.Pointer(&nb),
	}
	status := p.launch(p.flashDec.dualF32[n-1], na+nb, 1, 1, 128, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return true, p.check("flash dual f32", status)
}

func (p *Packed) ensureFlashDecSync() error {
	if p.flashDec.syncBuf != 0 {
		return nil
	}
	var addr uintptr
	if err := p.check("allocate Flash-Next sync buffer", p.malloc(&addr, 64)); err != nil {
		return err
	}
	p.denseStates = append(p.denseStates, addr)
	var zero [16]float32
	if err := p.check("zero Flash-Next sync buffer", p.upload(addr, &zero[0], 64, hostToDevice)); err != nil {
		return err
	}
	p.flashDec.syncBuf = addr
	p.flashDec.seq0 = 0
	p.flashDec.seq1 = 0
	return nil
}

// launchFlashHCFused runs the 1-launch cooperative fused HC mixer:
// Res (+ delta or MoE mix) + optional saveResDst + RMSNorm (F32+Q8) + F32 Inject + Down + Up + Mix (F32+Q8).
func (p *Packed) launchFlashHCFused(
	resBase, delta, coeffBase, normW, downW, upW, injectW,
	normF32, normQ8, lowBuf, injectPartials, mixedF32, mixedQ8,
	moeParts, moeWeights, moeGate, saveResDst uintptr, n int,
) error {
	if err := p.ensureFlashDecSync(); err != nil {
		return err
	}
	p.flashDec.seq0 += uint32(4 * n)
	p.flashDec.seq1 += 40
	t0, t1 := p.flashDec.seq0, p.flashDec.seq1
	syncBuf := p.flashDec.syncBuf
	args := [20]unsafe.Pointer{
		unsafe.Pointer(&resBase), unsafe.Pointer(&delta), unsafe.Pointer(&coeffBase),
		unsafe.Pointer(&normW), unsafe.Pointer(&downW), unsafe.Pointer(&upW),
		unsafe.Pointer(&injectW), unsafe.Pointer(&normF32), unsafe.Pointer(&normQ8),
		unsafe.Pointer(&lowBuf), unsafe.Pointer(&injectPartials),
		unsafe.Pointer(&mixedF32), unsafe.Pointer(&mixedQ8),
		unsafe.Pointer(&moeParts), unsafe.Pointer(&moeWeights), unsafe.Pointer(&moeGate),
		unsafe.Pointer(&saveResDst), unsafe.Pointer(&syncBuf),
		unsafe.Pointer(&t0), unsafe.Pointer(&t1),
	}
	gridX := uint32(4*n + 120)
	if n == 1 {
		gridX = 80
	}
	status := p.launch(p.flashDec.hcFused[n-1], gridX, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("flash hc fused", status)
}

// runFlashDecodeMixer executes Residual(+optional MoE mix)+RMSNorm(F32+Q8)+Down+Inject+Up+Mix(F32+Q8)
// in ONE cooperative kernel launch for n = 1..8!
func (p *Packed) runFlashDecodeMixer(m compute.FlashNextMixer, raw, delta, coeff, normalized, dst, moeParts, moeWeights, moeGate uintptr, n int) error {
	norm := p.cache[&m.Norm[0]]
	down := p.cache[&m.Down.Data[0]]
	up := p.cache[&m.Up.Data[0]]
	if norm == 0 || down == 0 || up == 0 {
		return errors.New("Flash-Next mixer weights not resident")
	}
	normQ8 := p.flashDecNormQ8()
	low := p.scratch
	var inject, injectPart uintptr
	if m.Inject.Rows == 4 && m.Inject.Kind == 0 {
		inject = p.cache[&m.Inject.Data[0]]
		injectPart = p.flashDecInjectPart()
	}
	if err := p.launchFlashHCFused(
		raw, delta, coeff, norm, down, up, inject,
		normalized, normQ8, low, injectPart, dst, p.flashDecMixedQ8(),
		moeParts, moeWeights, moeGate, 0, n,
	); err != nil {
		return err
	}
	if m.Inject.Rows == 4 && m.Inject.Kind == 8 {
		return p.flashQ8DensePreQ(m.Inject, normQ8, coeff, n)
	}
	return nil
}

// runFlashDecodeMixOnly runs HC Down + Up + Mix on already-normalized FP32 input
// (used by output_hc and blk.48.nextn.hc_head).
func (p *Packed) runFlashDecodeMixOnly(down, up, inject compute.PackedMatrix, src, dst, coeff uintptr, n int) error {
	dw := p.cache[&down.Data[0]]
	uw := p.cache[&up.Data[0]]
	if dw == 0 || uw == 0 {
		return errors.New("Flash-Next mixer weights not resident")
	}
	normQ8 := p.flashDecNormQ8()
	if err := p.quantizeFlashQ8(src, normQ8, n*10240); err != nil {
		return err
	}
	var iw, injectPart uintptr
	if inject.Rows == 4 && inject.Kind == 0 {
		iw = p.cache[&inject.Data[0]]
		injectPart = p.flashDecInjectPart()
	}
	low := p.scratch
	if err := p.kernelGrid(p.flashDec.hcDown[n-1], 224, 1, 128, dw, iw, src, normQ8, low, injectPart); err != nil {
		return err
	}
	if inject.Rows == 4 && inject.Kind == 8 {
		if err := p.flashQ8DensePreQ(inject, normQ8, coeff, n); err != nil {
			return err
		}
	}
	return p.kernelGrid(p.flashDec.hcUp[n-1], 80, 1, 256, uw, low, src, dst, 0, injectPart, coeff)
}

// runFlashDecodeExperts evaluates 1..8 tokens of Flash-Next MoE using Q8_1 + dp4a.
// Returns (weights, scalar) so the caller can fuse the MoE mix straight into
// the next layer's fn_res_q8 (or finish at the span end).
func (p *Packed) runFlashDecodeExperts(b *flashBlock, desc uintptr, n int) (weights, scalar uintptr, err error) {
	const width, hidden, slots = 2560, 640, 11
	e := b.w.Experts
	gate := p.scratch
	table := gate + uintptr(n*slots*hidden*4)
	weights = table + uintptr(n*3*slots*8)
	scalar = weights + uintptr(n*32*4)

	cnt := p.flashDecGroupCnt()
	groups := p.flashDecGroups()
	fusedRouted := false
	if b.w.Router.Kind == 0 && e.SharedGate.Kind == 0 && b.routerF16 != 0 && p.flashDec.routeFused[n-1] != 0 {
		wr := b.routerF16
		ws := p.cache[&e.SharedGate.Data[0]]
		if wr != 0 && ws != 0 {
			if err := p.ensureFlashDecSync(); err != nil {
				return 0, 0, err
			}
			syncPtr := p.flashDec.syncBuf + 12 // syncBuf[3] dedicated to routeFused!
			targetLast := p.flashDec.routeSeq + 128
			p.flashDec.routeSeq += 129
			args := [12]unsafe.Pointer{
				unsafe.Pointer(&p.x), unsafe.Pointer(&wr), unsafe.Pointer(&ws),
				unsafe.Pointer(&desc), unsafe.Pointer(&gate), unsafe.Pointer(&scalar),
				unsafe.Pointer(&table), unsafe.Pointer(&weights),
				unsafe.Pointer(&cnt), unsafe.Pointer(&groups),
				unsafe.Pointer(&syncPtr), unsafe.Pointer(&targetLast),
			}
			status := p.launch(p.flashDec.routeFused[n-1], 129, 1, 1, 128, 1, 1, 0, p.stream, &args[0], 0)
			runtime.KeepAlive(args)
			if err := p.check("flash route fused", status); err != nil {
				return 0, 0, err
			}
			fusedRouted = true
		}
	}
	if !fusedRouted {
		dual, err := p.flashDualVec4(b.w.Router, e.SharedGate, gate, scalar, n)
		if err != nil {
			return 0, 0, err
		}
		if !dual {
			if err := p.dense(b.w.Router, p.x, gate, n, width, 512); err != nil {
				return 0, 0, err
			}
			if err := p.dense(e.SharedGate, p.x, scalar, n, width, 1); err != nil {
				return 0, 0, err
			}
		}
		if err := p.decodeKernel(p.flashNextRoute, uint32(n), gate, desc, table, weights); err != nil {
			return 0, 0, err
		}
	}

	xQ8 := p.flashDecMixedQ8()
	if !p.flashDecMixedValid {
		if err := p.quantizeFlashQ8(p.x, xQ8, n*width); err != nil {
			return 0, 0, err
		}
	}

	actQ8 := p.flashDecSubQ8()
	if n == 1 && (e.Routed.Gate.Kind == 12 || e.Routed.Gate.Kind == 13) {
		// Direct n=1: Q4_K/Q5_K fuse BOTH routed (0..9) + Q8_0 shared (slot 10)
		// Gate+Up+SwiGLU+Q8_1 emit AND Down (0..10), eliminating 144 launches!
		if e.Routed.Gate.Kind == 12 {
			if err := p.kernelGrid(p.flashDec.moeGUQ4K[0], hidden/32, 11, 512, table, xQ8, actQ8); err != nil {
				return 0, 0, err
			}
		} else {
			if err := p.kernelGrid(p.flashDec.moeGUQ5K[0], hidden/32, 11, 512, table, xQ8, actQ8); err != nil {
				return 0, 0, err
			}
		}
		if e.Routed.Down.Kind == 7 {
			if err := p.kernelGrid(p.flashDec.moeDownQ51[0], width/4, 11, 32, table, actQ8, p.y); err != nil {
				return 0, 0, err
			}
		} else {
			if err := p.kernelGrid(p.flashDec.moeDownQ80[0], width/4, 11, 32, table, actQ8, p.y); err != nil {
				return 0, 0, err
			}
		}
		return weights, scalar, nil
	}

	// Shared expert Gate+Up+SwiGLU (split 2-wave Q8_0 dp4a) -> quantize -> Shared Down (slot 10).
	sGate := p.cache[&e.Shared.Gate.Data[0]]
	sUp := p.cache[&e.Shared.Up.Data[0]]
	sDown := p.cache[&e.Shared.Down.Data[0]]
	sAct := p.flashDecSharedAct()
	sQ8 := p.flashDecSharedQ8()
	{
		cols, rows := uint32(width), uint32(hidden)
		args := [6]unsafe.Pointer{
			unsafe.Pointer(&sUp), unsafe.Pointer(&sGate), unsafe.Pointer(&xQ8),
			unsafe.Pointer(&sAct), unsafe.Pointer(&cols), unsafe.Pointer(&rows),
		}
		status := p.launch(p.flashDec.q8Gated[n-1], rows, 1, 1, 64, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("flash shared gate/up", status); err != nil {
			return 0, 0, err
		}
	}
	if err := p.quantizeFlashQ8(sAct, sQ8, n*hidden); err != nil {
		return 0, 0, err
	}
	if err := p.kernelGrid(p.flashDec.sharedDown[n-1], width/4, 1, 32, sDown, sQ8, p.y); err != nil {
		return 0, 0, err
	}

	if n == 1 {
		// Q8_0 MTP predictor (layer 48)
		if e.Routed.Gate.Kind != 8 {
			return 0, 0, errors.New("unsupported Flash-Next routed gate kind")
		}
		if err := p.kernelGrid(p.flashDec.moeGUQ80, hidden/2, 10, 64, table, xQ8, gate); err != nil {
			return 0, 0, err
		}
		if err := p.quantizeFlashQ8(gate, actQ8, 10*hidden); err != nil {
			return 0, 0, err
		}
		if err := p.kernelGrid(p.flashDec.moeDownQ80[0], width/4, 10, 32, table, actQ8, p.y); err != nil {
			return 0, 0, err
		}
		return weights, scalar, nil
	}

	// n = 2..8: split into ntok==1 (low VGPR 37) and ntok>=2 (single-wave Gate+Up)!
	if !fusedRouted {
		if err := p.kernelGrid(p.flashDec.moeGroup, 1, 1, 128, table, desc, cnt, groups, uintptr(n)); err != nil {
			return 0, 0, err
		}
	}
	rGate := p.cache[&e.Routed.Gate.Data[0]]
	rUp := p.cache[&e.Routed.Up.Data[0]]
	rDown := p.cache[&e.Routed.Down.Data[0]]
	var guSingle, guMulti uintptr
	switch e.Routed.Gate.Kind {
	case 12:
		guSingle, guMulti = p.flashDec.moeGUQ4K[1], p.flashDec.moeGUQ4K[2]
	case 13:
		guSingle, guMulti = p.flashDec.moeGUQ5K[1], p.flashDec.moeGUQ5K[2]
	default:
		return 0, 0, errors.New("unsupported Flash-Next routed gate kind")
	}
	maxSingle := uint32(min(n*10, 48))
	maxMulti := uint32(min(max(1, n*10/2), 36)) // ntok >= 2!
	multiCnt := cnt + 4
	multiGroups := groups + 80*72 // 80 * sizeof(MoeGroup) = 80 * 72
	if err := p.kernelGrid(guSingle, hidden/2, maxSingle, 64, rGate, rUp, xQ8, cnt, groups, gate); err != nil {
		return 0, 0, err
	}
	if err := p.kernelGrid(guMulti, hidden, maxMulti, 32, rGate, rUp, xQ8, multiCnt, multiGroups, gate); err != nil {
		return 0, 0, err
	}
	if err := p.quantizeFlashQ8(gate, actQ8, n*slots*hidden); err != nil {
		return 0, 0, err
	}
	if e.Routed.Down.Kind == 7 {
		if err := p.kernelGrid(p.flashDec.moeDownQ51[1], width/16, maxSingle, 128, rDown, actQ8, cnt, groups, p.y); err != nil {
			return 0, 0, err
		}
		if err := p.kernelGrid(p.flashDec.moeDownQ51[2], width/16, maxMulti, 128, rDown, actQ8, multiCnt, multiGroups, p.y); err != nil {
			return 0, 0, err
		}
	} else {
		if err := p.kernelGrid(p.flashDec.moeDownQ80[1], width/16, maxSingle, 128, rDown, actQ8, cnt, groups, p.y); err != nil {
			return 0, 0, err
		}
		if err := p.kernelGrid(p.flashDec.moeDownQ80[2], width/16, maxMulti, 128, rDown, actQ8, multiCnt, multiGroups, p.y); err != nil {
			return 0, 0, err
		}
	}
	return weights, scalar, nil
}

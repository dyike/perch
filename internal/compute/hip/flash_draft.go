//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const (
	flashSketchFastRows = compute.FlashNextFastRows   // English/Code fast prefix (~71 MiB read, ~0.32 ms!)
	flashSketchRows     = compute.FlashNextSketchRows // Full common CJK+English prefix (~95 MiB read, ~0.43 ms!)
	flashSketchMargin   = float32(10.0)
)

// A separator or a code fragment can have a low ID even in text that
// needs the upper part of the sketch. Use only confirmed output as context.
func flashSketchWidth(anchor int, recent []int) uint32 {
	if anchor >= flashSketchFastRows || compute.FlashNextWideDraft(recent) {
		return flashSketchRows
	}
	return flashSketchFastRows
}

type flashSketchHead struct {
	ready     bool
	srcKey    *byte
	wQ8       uintptr // already-resident output.weight (0 extra bytes!)
	codes     uintptr // 131072 * 80 * 8 bytes (~83.9 MiB)
	scales    uintptr // 131072 * 80 bytes (~10.5 MiB)
	rowScales uintptr // 131072 * 4 bytes (~0.52 MiB)
	counters  uintptr // 2 * uint32 (maxWord, exited), zero-initialized
}

type flashDraftState struct {
	block       *flashBlock
	expertDesc  uintptr
	rope        uintptr
	capacity    int
	ehProj      compute.PackedMatrix
	eNorm       uintptr
	hNorm       uintptr
	headNorm    uintptr
	headDown    compute.PackedMatrix
	headUp      compute.PackedMatrix
	outHead     compute.PackedMatrix
	draftHidden uintptr // 10240 * 4 bytes in VRAM (latest speculative draft residual)
	ehQ8        uintptr // 8 * 4 * 160 * 40 bytes (~200 KiB) in VRAM
	spanNext    *int
}

// PrepareFlashSketch exposes load-time 2-bit sketch construction for testing.
func (p *Packed) PrepareFlashSketch(head compute.PackedMatrix) error {
	return p.prepareFlashSketch(head)
}

// prepareFlashSketch builds the load-time 2-bit sketch directly from the
// already-resident Q8_0 output.weight (~5 ms once, 95 MiB total, 0 Q4_K bytes!).
func (p *Packed) prepareFlashSketch(head compute.PackedMatrix) error {
	if !p.flashDec.draftReady || head.Kind != 8 || head.Cols != 2560 || head.Rows < flashSketchRows {
		return nil
	}
	if p.flashSketch.ready && p.flashSketch.srcKey == &head.Data[0] {
		return nil
	}
	src := p.cache[&head.Data[0]]
	if src == 0 {
		return errors.New("Flash-Next output head not resident for sketch")
	}
	const (
		groups     = 2560 / 32
		codeBytes  = uintptr(flashSketchRows*groups) * 8
		scaleBytes = uintptr(flashSketchRows * groups)
		rowSBytes  = uintptr(flashSketchRows) * 4
		cntBytes   = uintptr(64)
	)
	align := func(v uintptr) uintptr { return (v + 255) &^ 255 }
	total := align(codeBytes) + align(scaleBytes) + align(rowSBytes) + cntBytes
	var base uintptr
	if err := p.check("allocate Flash-Next draft sketch", p.malloc(&base, total)); err != nil {
		return err
	}
	p.denseStates = append(p.denseStates, base)
	s := &p.flashSketch
	s.wQ8 = src
	s.codes = base
	off := align(codeBytes)
	s.scales = base + off
	off += align(scaleBytes)
	s.rowScales = base + off
	off += align(rowSBytes)
	s.counters = base + off

	// Zero counters {maxWord, exited}.
	var zero [16]float32
	if err := p.check("zero sketch counters", p.upload(s.counters, &zero[0], cntBytes, hostToDevice)); err != nil {
		return err
	}
	// Build 2-bit sketch directly from Q8_0 on GPU.
	{
		g := uint32(groups)
		args := [5]unsafe.Pointer{
			unsafe.Pointer(&src), unsafe.Pointer(&s.codes),
			unsafe.Pointer(&s.scales), unsafe.Pointer(&s.rowScales), unsafe.Pointer(&g),
		}
		status := p.launch(p.flashDec.sketchQ80, flashSketchRows, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("sketch draft head", status); err != nil {
			return err
		}
	}
	if err := p.check("sync draft sketch build", p.mapped.sync(p.stream)); err != nil {
		return err
	}
	s.srcKey = &head.Data[0]
	s.ready = true
	return nil
}

// flashSketchProject evaluates `rows` (98,304 or 131,072) draft head rows
// using 2-bit sketch GEMV + exact Q8_0 rescore within margin 10.0 of max logit.
func (p *Packed) flashSketchProject(xQ8, logits uintptr, rows uint32) error {
	s := &p.flashSketch
	groups := uint32(2560 / 32)
	numBlocks := (rows + 31) / 32
	maxWord := s.counters
	exited := s.counters + 4
	{
		args := [8]unsafe.Pointer{
			unsafe.Pointer(&s.codes), unsafe.Pointer(&s.scales), unsafe.Pointer(&s.rowScales),
			unsafe.Pointer(&xQ8), unsafe.Pointer(&logits), unsafe.Pointer(&maxWord),
			unsafe.Pointer(&groups), unsafe.Pointer(&rows),
		}
		status := p.launch(p.flashDec.sketch2Draft, numBlocks, 1, 1, 512, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("flash sketch2 draft", status); err != nil {
			return err
		}
	}
	{
		margin := flashSketchMargin
		args := [8]unsafe.Pointer{
			unsafe.Pointer(&s.wQ8), unsafe.Pointer(&xQ8), unsafe.Pointer(&logits),
			unsafe.Pointer(&maxWord), unsafe.Pointer(&exited),
			unsafe.Pointer(&rows), unsafe.Pointer(&numBlocks), unsafe.Pointer(&margin),
		}
		status := p.launch(p.flashDec.rescoreQ80Draft, numBlocks, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("flash rescore q80 draft", status)
	}
}

func (e *flashEngine) EnableDraft(cfg compute.FlashNextDraftConfig, verify *compute.FlashNextVerify) (func(int, []float32) error, error) {
	p := e.p
	if !p.flashDec.draftReady || cfg.Block.Attention == nil || cfg.EHProj.Kind != 8 ||
		len(cfg.ENorm) != 2560*4 || len(cfg.HNorm) != 10240*4 || len(cfg.HeadNorm) != 10240*4 {
		return nil, errors.New("invalid Flash-Next draft engine config")
	}
	for _, b := range [][]byte{cfg.ENorm, cfg.HNorm, cfg.HeadNorm} {
		if err := p.PreparePacked(b); err != nil {
			return nil, err
		}
	}
	layers, descriptors, rope, err := p.allocFlashBlocks([]compute.FlashNextBlock{cfg.Block}, cfg.Angles, true)
	if err != nil {
		return nil, err
	}
	if err := p.prepareFlashSketch(cfg.OutputHead); err != nil {
		return nil, err
	}
	const (
		descBytes = uintptr(9 * 8)
		hidBytes  = uintptr(10240 * 4)
		ehQ8Bytes = uintptr(8 * 4 * 160 * 40)
	)
	total := ((descBytes + 255) &^ 255) + hidBytes + ehQ8Bytes
	var base uintptr
	if err := p.check("allocate Flash-Next draft buffers", p.malloc(&base, total)); err != nil {
		return nil, err
	}
	p.denseStates = append(p.denseStates, base)
	off := (descBytes + 255) &^ 255
	capLen := len(cfg.Angles) / 64
	spanFn, spanNext, _ := p.makeFlashSpan(layers, descriptors, rope, capLen, true, verify)
	d := &flashDraftState{
		block:       &layers[0],
		expertDesc:  base,
		rope:        rope,
		capacity:    capLen,
		ehProj:      cfg.EHProj,
		eNorm:       p.cache[&cfg.ENorm[0]],
		hNorm:       p.cache[&cfg.HNorm[0]],
		headNorm:    p.cache[&cfg.HeadNorm[0]],
		headDown:    cfg.HeadDown,
		headUp:      cfg.HeadUp,
		outHead:     cfg.OutputHead,
		draftHidden: base + off,
		ehQ8:        base + off + hidBytes,
		spanNext:    spanNext,
	}
	if err := p.check("upload draft descriptors", p.upload(d.expertDesc, (*float32)(unsafe.Pointer(&descriptors[0])), descBytes, hostToDevice)); err != nil {
		return nil, err
	}
	e.draft = d
	return spanFn, nil
}

func (e *flashEngine) CanDraft(pos, n int) bool {
	p := e.p
	d := e.draft
	if d == nil || !p.useFlashDecodeQ8(n) || !p.flashDec.draftReady || !p.mapped.active || p.DisableFlashGraph {
		return false
	}
	if pos < 0 || pos+n > d.capacity {
		return false
	}
	if d.capacity > compute.QwenDenseContext && pos+n > 2048 {
		return false
	}
	if d.block.bank.tiledRows > 0 {
		return false
	}
	return true
}

// DraftStep executes the complete MTP draft step (enorm+hnorm+eh_proj -> blk.48
// -> hc_head -> 2-bit sketch/Q4_K draft head -> argmax+prob) in ONE single GPU
// stream submission and ONE sync, reading trunk/draft hidden rows straight from VRAM!
func (e *flashEngine) DraftStep(pos int, useTrunk, kvOnly bool, anchor int, recent []int, embIn []float32, fullHead bool) (int, float32, error) {
	p := e.p
	d := e.draft
	n := len(embIn) / 2560
	if !e.CanDraft(pos, n) || len(embIn) != n*2560 || (!useTrunk && n != 1) {
		return 0, 0, errors.New("invalid Flash-Next draft step")
	}
	if err := p.finishMapped(); err != nil {
		return 0, 0, err
	}
	// KV-only drafts return asynchronously. Verification may immediately
	// populate the target embedding buffer while the GPU still reads this one.
	copy(unsafe.Slice((*float32)(unsafe.Add(e.ctrlHost, flashDraftEmbOff)), 8*2560), embIn)

	savedX, savedY := p.x, p.y
	p.x, p.y = e.devX, e.devY
	defer func() { p.x, p.y = savedX, savedY }()
	p.stream = 0

	raw := p.x + uintptr(n*10240*4)
	coeff := raw + uintptr(n*10240*4)
	normalized := coeff + uintptr(n*16)

	// 1. Fused GPU enorm(emb) + hnorm(h) + 4-stream concat + Q8_1 quantization!
	hSrc := d.draftHidden
	if useTrunk {
		hSrc = e.trunkHidden
	}
	embDev := e.ctrlDev + flashDraftEmbOff
	if err := p.kernelGrid(p.flashDec.mtpEHNormQ8, uint32(n), 1, 256, embDev, hSrc, d.eNorm, d.hNorm, d.ehQ8); err != nil {
		return 0, 0, err
	}

	// 2. eh_proj (2560 x 5120 Q8_0) over 4*n rows -> writes raw[n * 10240] directly!
	for r := 0; r < 4*n; {
		chunk := min(4*n-r, 8)
		xQ8 := d.ehQ8 + uintptr(r*160*40)
		dst := raw + uintptr(r*2560*4)
		if err := p.flashQ8DensePreQ(d.ehProj, xQ8, dst, chunk); err != nil {
			return 0, 0, err
		}
		r += chunk
	}

	// 3. blk.48 Input HC Mixer.
	b := d.block
	if err := p.runFlashDecodeMixer(b.w.Input, raw, 0, coeff, normalized, p.x, 0, 0, 0, n); err != nil {
		return 0, 0, err
	}
	p.flashDecMixedValid = true

	// 4. blk.48 Attention (if kvOnly, stop right after storing KV!).
	a := b.w.Attention
	keys, values := b.bank.ptr, b.bank.ptr+b.bank.planeBytes()
	offset := uintptr(pos * 512 * 4)
	angles := d.rope + uintptr(pos*64*4)
	q, k, v := p.y, keys+offset, values+offset
	out := q + uintptr(n*12288*4)
	singleFn, splitFn := p.flashHeads, p.flashSplit
	if b.bank.half {
		k, v = out, out+uintptr(n*512*4)
		singleFn, splitFn = p.flashHeads16, p.flashSplit16
	}
	xQ8 := p.flashDecMixedQ8()
	p.flashDecMixedValid = false
	if kvOnly {
		if err := p.flashQ8DualDensePreQ(a.K, a.V, xQ8, k, v, n); err != nil {
			return 0, 0, err
		}
		if err := p.kernelGrid(p.flashKeys, 2, uint32(n), 32, k, b.norm, angles); err != nil {
			return 0, 0, err
		}
		if b.bank.half {
			if err := p.decodeKernel(p.storeKV16, uint32(n*2), k, v, keys+offset/2, values+offset/2); err != nil {
				return 0, 0, err
			}
		}
		// Stay async on stream 0 (no sync needed for kvOnly!).
		*d.spanNext = pos + n
		return 0, 0, nil
	}
	if err := p.flashQ8TripleDensePreQ(a.Q, a.K, a.V, xQ8, q, k, v, n); err != nil {
		return 0, 0, err
	}
	if err := p.kernelGrid(p.flashRotate, 26, uint32(n), 32, q, k, b.norm, angles); err != nil {
		return 0, 0, err
	}
	if b.bank.half {
		if err := p.decodeKernel(p.storeKV16, uint32(n*2), k, v, keys+offset/2, values+offset/2); err != nil {
			return 0, 0, err
		}
	}
	heads := uint32(24 * n)
	if pos >= 64 {
		if err := p.decodeKernel(splitFn, heads*16, q, keys, values, p.scratch, uintptr(pos), 0); err != nil {
			return 0, 0, err
		}
		if err := p.decodeKernel(p.mergeAttention, heads, q, p.scratch, out); err != nil {
			return 0, 0, err
		}
	} else {
		if err := p.decodeKernel(singleFn, heads, q, keys, values, out, uintptr(pos), 0); err != nil {
			return 0, 0, err
		}
	}
	subQ8 := p.flashDecSubQ8()
	if err := p.quantizeFlashQ8(out, subQ8, n*6144); err != nil {
		return 0, 0, err
	}
	if err := p.flashQ8DensePreQ(a.Out, subQ8, p.x, n); err != nil {
		return 0, 0, err
	}

	// Only the last token needs FFN + MoE + hc_head + Draft Head!
	delta := p.x
	if n > 1 {
		last := n - 1
		raw += uintptr(last * 10240 * 4)
		delta += uintptr(last * 2560 * 4)
		coeff += uintptr(last * 4 * 4)
	}
	// 5. blk.48 FFN HC Mixer (n=1).
	if err := p.runFlashDecodeMixer(b.w.FFN, raw, delta, coeff, normalized, p.x, 0, 0, 0, 1); err != nil {
		return 0, 0, err
	}
	p.flashDecMixedValid = true
	// 6. blk.48 MoE Experts (n=1, Q8_0 routed Gate/Up & Down).
	mw, ms, err := p.runFlashDecodeExperts(b, d.expertDesc, 1)
	if err != nil {
		return 0, 0, err
	}
	p.flashDecMixedValid = false

	// 7+8. Layer-48 MoE scatter + save draftHidden + hc_head (Norm + Down + Up + mixedQ8) in ONE launch!
	normQ8 := p.flashDecNormQ8()
	mixedQ8 := p.flashDecMixedQ8()
	low := p.scratch
	hdW := p.cache[&d.headDown.Data[0]]
	huW := p.cache[&d.headUp.Data[0]]
	if err := p.launchFlashHCFused(
		raw, 0, coeff, d.headNorm, hdW, huW, 0,
		normalized, normQ8, low, 0, p.x, mixedQ8,
		p.y, mw, ms, d.draftHidden, 1,
	); err != nil {
		return 0, 0, err
	}

	// 9. Draft Head: 2-bit Sketch + Exact Q8_0 Rescore (~0.32 ms for <98K, ~0.43 ms for <131K).
	rows := uint32(maxFloats)
	if !fullHead && anchor >= 0 && anchor < flashSketchRows && !p.SplitDraft && p.flashSketch.ready {
		rows = flashSketchWidth(anchor, recent)
		if err := p.flashSketchProject(mixedQ8, p.scratch, rows); err != nil {
			return 0, 0, err
		}
	} else {
		w := d.outHead
		if !fullHead && anchor >= 0 && anchor < 131072 && !p.SplitDraft {
			w.Rows = 131072
			rows = 131072
		}
		if err := p.flashQ8DensePreQ(w, mixedQ8, p.scratch, 1); err != nil {
			return 0, 0, err
		}
	}

	// 10. Single-sync argmax (+ softmax probability if !fullHead).
	// selectRows uses p.y (device VRAM!) and reads back 8 bytes via p.readOutput!
	var prob float32
	var probPtr *float32
	if !fullHead {
		probPtr = &prob
	}
	// Restore mapped p.y? Wait: selectRows calls p.readOutput(result, ...) which uses
	// mapped memory when p.mapped.active! So restore p.y to savedY (mapped) before selectRows!
	p.x, p.y = savedX, savedY
	*d.spanNext = pos + n
	p.mapped.pending = true
	id, err := p.selectRows(rows, probPtr)
	return id, prob, err
}

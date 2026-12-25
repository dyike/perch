//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// flashGraphCtrl sits at the start of the mapped control buffer.
type flashGraphCtrl struct {
	pos           int32
	reset         uint32 // gdnCtrl[0]: convReset
	gdnChainReset uint32 // gdnCtrl[1]: chainReset
	gdnChainLen   uint32 // gdnCtrl[2]: chainLen
	gdnFlushState uint32 // gdnCtrl[3]: flushState
	chainRead     uint32 // gdnCtrl[4]: read offset in floats
	chainWrite    uint32 // gdnCtrl[5]: append offset in floats
	pad2          uint32
	outTokens     [8]int32
}

const (
	flashCtrlOff     = 0
	flashEmbInOff    = 256
	flashPleInOff    = flashEmbInOff + 8*2560*4 // 80 KiB
	flashDraftEmbOff = flashPleInOff + 8*2560*4 // + 80 KiB
	flashMappedBytes = flashDraftEmbOff + 8*2560*4
)

type flashEngine struct {
	p           *Packed
	layers      []flashBlock
	descriptors []uintptr
	expertDesc  uintptr // device copy of descriptors (48*9*8 bytes)
	rope        uintptr
	capacity    int
	ple         compute.PLEBatch
	pleWeights  uintptr // 7 * 10240 * 4 bytes (KeyNorm, QueryNorm, ConvNorm, Conv)
	pleHist     uintptr // 17 * 10240 * 4 bytes (9 history + 8 new norm rows)
	pleSaved    uintptr // 7 * 10240 * 4 bytes (backup for verify rewind)
	pleTmp      uintptr // 9 * 10240 * 4 bytes (temp for non-overlapping shift/restore)
	trunkHidden uintptr // 8 * 10240 * 4 bytes (final Layer-47 residual on GPU)
	devX        uintptr // L2-cached device VRAM workspace for x/raw/coeff/normalized (4 MiB)
	devY        uintptr // L2-cached device VRAM workspace for y/qkv/q/moeParts (16 MiB)
	initialGDN  [48]struct{ state, history uintptr }
	outNorm     uintptr
	outDown     compute.PackedMatrix
	outUp       compute.PackedMatrix
	outHead     compute.PackedMatrix
	ctrlHost    unsafe.Pointer
	ctrlDev     uintptr
	span0       func(int, []float32) error
	span1       func(int, []float32) error
	span0Next   *int
	span1Next   *int
	span0Ver    *int
	span1Ver    *int
	verifiedN   int
	tag         uintptr
	draft       *flashDraftState
	// Rank-1 GDN state chaining across all 36 GDN layers (replaces 156 MiB flashReplay!).
	gdnIdx         [48]int
	chainOffset    uint32
	gdnChainBuf    uintptr // 36 layers, two banks of 12 rank-1 updates each
	gdnHistSnap    uintptr // 36 * 7 * 3 * 10240 * 4 bytes (~31.0 MiB, lazy on verify)
	gdnHistDstDev  uintptr // 36 * 8 bytes
	gdnSnapBaseDev uintptr // 36 * 8 bytes
	gdnChainLen    [36]uint32
	gdnChainReset  [36]bool
	graphEndSeq    map[graphKey][4]uint32
}

const (
	gdnChainSlots  = 12
	gdnBankFloats  = gdnChainSlots * gdnChainStride
	gdnLayerBytes  = 2 * gdnBankFloats * 4
	gdnCommitBatch = 1
	gdnCommitPrior = 2
	gdnARFlush     = 12
	gdnChainStride = 2048 + 48 + 6144 // 8240 floats per slot
)

// NewFlashNextEngine initializes all 48 trunk layers once and shares their
// KV/GDN states between prefill spans and single-sync HIP Graph decode.
func (p *Packed) NewFlashNextEngine(cfg compute.FlashNextEngineConfig) (compute.FlashNextEngine, error) {
	if len(cfg.Blocks) != 48 || p.mod == 0 || cfg.Verify == nil {
		return nil, errors.New("invalid Flash-Next engine config")
	}
	if !p.flashDec.graphReady || p.pleGate2560 == 0 || p.pleConv2560 == 0 || p.argmax == 0 {
		return nil, errors.New("missing Flash-Next graph kernels, run scripts/build-quant")
	}
	capacity := len(cfg.Angles) / 64
	if capacity < compute.QwenDenseContext || capacity > compute.FlashNextContext || capacity%4 != 0 || len(cfg.Angles) != 64*capacity {
		return nil, errors.New("invalid Flash-Next engine RoPE angles")
	}
	if len(cfg.OutputNorm) != 10240*4 || cfg.OutputDown.Kind != 8 || cfg.OutputUp.Kind != 8 || cfg.OutputHead.Kind != 8 {
		return nil, errors.New("invalid Flash-Next engine output head")
	}
	if err := p.PreparePacked(cfg.OutputNorm); err != nil {
		return nil, err
	}
	layers, descriptors, rope, err := p.allocFlashBlocks(cfg.Blocks, cfg.Angles, false)
	if err != nil {
		return nil, err
	}
	// Lazy GDN replay allocation (only allocated on first verify==true, saving 156 MiB during AR!).
	e := &flashEngine{
		p:           p,
		layers:      layers,
		descriptors: descriptors,
		rope:        rope,
		capacity:    capacity,
		ple:         cfg.PLE,
		outNorm:     p.cache[&cfg.OutputNorm[0]],
		outDown:     cfg.OutputDown,
		outUp:       cfg.OutputUp,
		outHead:     cfg.OutputHead,
		graphEndSeq: make(map[graphKey][4]uint32),
	}
	e.tag = uintptr(unsafe.Pointer(e))

	// Allocate mapped control + input + GDN pointer table.
	host, dev, err := p.allocateMapped(flashMappedBytes)
	if err != nil {
		return nil, err
	}
	clear(unsafe.Slice((*byte)(host), flashMappedBytes))
	e.ctrlHost, e.ctrlDev = host, dev
	p.flashMapped = append(p.flashMapped, host)

	// Device buffers for expert descriptors, PLE weights/history, trunkHidden, and GDN rank-1 chain ring.
	const wideBytes = 10240 * 4
	descBytes := uintptr(len(descriptors) * 8)
	pleWBytes := uintptr(7 * wideBytes)
	pleHBytes := uintptr(17 * wideBytes)
	pleSBytes := uintptr(7 * wideBytes)
	pleTBytes := uintptr(9 * wideBytes)
	hidBytes := uintptr(8 * wideBytes)
	chainBytes := uintptr(36 * gdnLayerBytes)
	totalDev := ((descBytes + 255) &^ 255) + pleWBytes + pleHBytes + pleSBytes + pleTBytes + hidBytes + chainBytes
	var base uintptr
	if err := p.check("allocate Flash-Next engine buffers", p.malloc(&base, totalDev)); err != nil {
		return nil, err
	}
	p.denseStates = append(p.denseStates, base)
	e.expertDesc = base
	off := (descBytes + 255) &^ 255
	e.pleWeights = base + off
	off += pleWBytes
	e.pleHist = base + off
	off += pleHBytes
	e.pleSaved = base + off
	off += pleSBytes
	e.pleTmp = base + off
	off += pleTBytes
	e.trunkHidden = base + off
	off += hidBytes
	e.gdnChainBuf = base + off
	gi := 0
	for i := range e.layers {
		if e.layers[i].g != nil {
			e.initialGDN[i].state = e.layers[i].g.state
			e.initialGDN[i].history = e.layers[i].g.history
			e.gdnIdx[i] = gi
			gi++
		} else {
			e.gdnIdx[i] = -1
		}
	}
	// Reuse pre-allocated 256 MiB p.halfWorkspace (offset +1 MiB) for L2-cached VRAM devX/devY
	// (0 extra hipMalloc bytes, avoids memory pressure on 109 GiB unified RAM!).
	e.devX = p.halfWorkspace + (1 << 20)
	e.devY = p.halfWorkspace + (5 << 20)

	if err := p.check("upload Flash-Next descriptors", p.upload(e.expertDesc, (*float32)(unsafe.Pointer(&descriptors[0])), descBytes, hostToDevice)); err != nil {
		return nil, err
	}
	for i, v := range [][]float32{cfg.PLE.KeyNorm, cfg.PLE.QueryNorm, cfg.PLE.ConvNorm, cfg.PLE.Conv} {
		if err := p.check("upload Flash-Next PLE weights", p.upload(e.pleWeights+uintptr(i*wideBytes), &v[0], uintptr(len(v)*4), hostToDevice)); err != nil {
			return nil, err
		}
	}

	// Build Span0 (layer 0) and Span1 (layers 1..47) sharing the exact same layers slice!
	e.span0, e.span0Next, e.span0Ver = p.makeFlashSpan(layers[:1], descriptors[:9], rope, capacity, false, &cfg.Verify[0])
	e.span1, e.span1Next, e.span1Ver = p.makeFlashSpan(layers[1:], descriptors[9:], rope, capacity, false, &cfg.Verify[1])
	return e, nil
}

func (e *flashEngine) ctrl() *flashGraphCtrl {
	return (*flashGraphCtrl)(unsafe.Add(e.ctrlHost, flashCtrlOff))
}

func (e *flashEngine) embInHost() []float32 {
	return unsafe.Slice((*float32)(unsafe.Add(e.ctrlHost, flashEmbInOff)), 8*2560)
}

func (e *flashEngine) pleInHost() []float32 {
	return unsafe.Slice((*float32)(unsafe.Add(e.ctrlHost, flashPleInOff)), 8*2560)
}

// Span verification swaps the live state and convolution history with
// replay slots. Captured kernels and the graph rewind table retain the
// original addresses. On a fresh prompt the contents can be discarded,
// but each displaced allocation must go back into a distinct replay slot.
func (e *flashEngine) resetGDN() {
	e.chainOffset = 0
	e.gdnChainLen = [36]uint32{}
	e.gdnChainReset = [36]bool{}
	for i := range e.layers {
		b := &e.layers[i]
		if b.g == nil {
			continue
		}
		orig := e.initialGDN[i]
		if b.g.state != orig.state {
			b.g.state, b.replay.prior = b.replay.prior, b.g.state
		}
		if b.g.history != orig.history {
			for j, ptr := range b.replay.history {
				if ptr == orig.history {
					b.g.history, b.replay.history[j] = ptr, b.g.history
					break
				}
			}
		}
	}
}

func (e *flashEngine) flushGDNChains() error {
	for i := range e.layers {
		gi := e.gdnIdx[i]
		if gi < 0 || (e.gdnChainLen[gi] == 0 && !e.gdnChainReset[gi]) {
			continue
		}
		if err := e.flushGDNLayer(i, gi); err != nil {
			return err
		}
	}
	return nil
}

func (e *flashEngine) flushGDNLayer(layer, gi int) error {
	p := e.p
	state := e.layers[layer].g.state
	chain := e.gdnChainBuf + uintptr(e.chainOffset)*4 + uintptr(gi*gdnLayerBytes)
	var reset uint32
	if e.gdnChainReset[gi] {
		reset = 1
	}
	clen := e.gdnChainLen[gi]
	args := [4]unsafe.Pointer{
		unsafe.Pointer(&state), unsafe.Pointer(&chain),
		unsafe.Pointer(&reset), unsafe.Pointer(&clen),
	}
	status := p.launch(p.flashDec.gdnFlush, 48, 1, 1, 512, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("flash gdn flush", status); err != nil {
		return err
	}
	e.gdnChainLen[gi] = 0
	e.gdnChainReset[gi] = false
	return nil
}

func (e *flashEngine) ensureGDNHistSnap() error {
	if e.gdnHistSnap != 0 {
		return nil
	}
	p := e.p
	const snapPerLayer = 7 * 3 * gdnChannels * 4
	const totalSnap = uintptr(36 * snapPerLayer)
	const ptrBytes = uintptr(36 * 8)
	var base uintptr
	if err := p.check("allocate GDN conv snapshots", p.malloc(&base, totalSnap+2*ptrBytes)); err != nil {
		return err
	}
	p.denseStates = append(p.denseStates, base)
	e.gdnHistSnap = base
	e.gdnHistDstDev = base + totalSnap
	e.gdnSnapBaseDev = e.gdnHistDstDev + ptrBytes
	var dsts, srcs [36]uintptr
	for i := range e.layers {
		gi := e.gdnIdx[i]
		if gi < 0 {
			continue
		}
		dsts[gi] = e.layers[i].g.history
		srcs[gi] = e.gdnHistSnap + uintptr(gi*snapPerLayer)
	}
	if err := p.check("upload GDN hist dsts", p.upload(e.gdnHistDstDev, (*float32)(unsafe.Pointer(&dsts[0])), ptrBytes, hostToDevice)); err != nil {
		return err
	}
	return p.check("upload GDN hist srcs", p.upload(e.gdnSnapBaseDev, (*float32)(unsafe.Pointer(&srcs[0])), ptrBytes, hostToDevice))
}

func (e *flashEngine) Span0(pos int, res []float32) error {
	if err := e.p.syncGraphStream(); err != nil {
		return err
	}
	if pos == 0 {
		e.resetGDN()
	} else if err := e.flushGDNChains(); err != nil {
		return err
	}
	return e.span0(pos, res)
}

func (e *flashEngine) Span1(pos int, res []float32) error {
	if err := e.p.syncGraphStream(); err != nil {
		return err
	}
	if pos == 0 {
		e.resetGDN()
	} else if err := e.flushGDNChains(); err != nil {
		return err
	}
	return e.span1(pos, res)
}

func (p *Packed) syncGraphStream() error {
	if p.graph.stream == 0 {
		return nil
	}
	return p.check("sync graph stream", p.mapped.sync(p.graph.stream))
}

func (e *flashEngine) CanGraph(pos, n int) bool {
	p := e.p
	if !p.useFlashDecodeQ8(n) || !p.flashDec.graphReady || !p.mapped.active || p.DisableFlashGraph {
		return false
	}
	if pos < 0 || pos+n > e.capacity {
		return false
	}
	// Long-context sparse indexer runs when capacity > 4096 and pos+n > 2048.
	if e.capacity > compute.QwenDenseContext && pos+n > 2048 {
		return false
	}
	// If any KV bank has tiled rows from long prefill, restore on fallback path first.
	for i := range e.layers {
		if e.layers[i].bank.tiledRows > 0 {
			return false
		}
	}
	return true
}

func (e *flashEngine) SyncPLEFromHost(hist []float32) {
	if len(hist) != 9*10240 {
		return
	}
	_ = e.p.syncGraphStream()
	_ = e.p.upload(e.pleHist, &hist[0], uintptr(len(hist)*4), hostToDevice)
}

func (e *flashEngine) SyncPLEToHost(hist []float32) error {
	if len(hist) != 9*10240 {
		return errors.New("invalid Flash-Next PLE history length")
	}
	if err := e.p.syncGraphStream(); err != nil {
		return err
	}
	return e.p.check("download Flash-Next PLE history", e.p.download(&hist[0], e.pleHist, uintptr(len(hist)*4), deviceToHost))
}

func (e *flashEngine) ReadTrunkHidden(dst []float32) error {
	if len(dst) == 0 || len(dst) > 8*10240 {
		return errors.New("invalid trunk hidden read length")
	}
	if err := e.p.syncGraphStream(); err != nil {
		return err
	}
	return e.p.check("download trunk hidden", e.p.download(&dst[0], e.trunkHidden, uintptr(len(dst)*4), deviceToHost))
}

// The 36 layers replay the same number of updates. On overflow, commit
// only the prior chain and append the unverified batch to the other bank.
// Heads share keys, so one block must not overwrite a slot while another
// block is still replaying it. Offsets are in floats relative to each layer.
func (e *flashEngine) planGDN(c *flashGraphCtrl, n uint32, verify bool) {
	c.gdnChainReset = 0
	if e.gdnChainReset[0] {
		c.gdnChainReset = 1
	}
	c.gdnChainLen = e.gdnChainLen[0]
	c.chainRead = e.chainOffset
	c.chainWrite = e.chainOffset + c.gdnChainLen*gdnChainStride
	c.gdnFlushState = 0
	if verify && c.gdnChainLen+n > gdnChainSlots {
		c.gdnFlushState = gdnCommitPrior
		c.chainWrite = gdnBankFloats - e.chainOffset
	} else if !verify && c.gdnChainLen+n >= gdnARFlush {
		c.gdnFlushState = gdnCommitBatch
	}
}

func (e *flashEngine) finishGDN(c *flashGraphCtrl, n uint32) {
	next := c.gdnChainLen + n
	switch c.gdnFlushState {
	case gdnCommitPrior:
		e.chainOffset = c.chainWrite
		e.gdnChainReset = [36]bool{}
		next = n
	case gdnCommitBatch:
		e.gdnChainReset = [36]bool{}
		next = 0
	}
	for i := range e.gdnChainLen {
		e.gdnChainLen[i] = next
	}
}

func (e *flashEngine) DecodeGraph(pos int, verify bool, embIn, pleIn []float32, outIDs []int) error {
	p := e.p
	n := len(outIDs)
	if !e.CanGraph(pos, n) || len(embIn) != n*2560 || len(pleIn) != n*2560 {
		return errors.New("invalid Flash-Next graph decode call")
	}
	if err := p.finishMapped(); err != nil {
		return err
	}
	if err := p.ensureFlashDecSync(); err != nil {
		return err
	}
	copy(e.embInHost()[:len(embIn)], embIn)
	copy(e.pleInHost()[:len(pleIn)], pleIn)
	c := e.ctrl()
	c.pos = int32(pos)
	if pos == 0 {
		c.reset = 1
		e.resetGDN()
		for gi := range e.gdnChainReset {
			e.gdnChainReset[gi] = true
		}
	} else {
		c.reset = 0
	}
	// Lazily allocate compact 31 MiB GDN conv snapshots on first verify (replaces 156 MiB flashReplay!).
	if verify {
		if err := e.ensureGDNHistSnap(); err != nil {
			return err
		}
	}
	e.planGDN(c, uint32(n), verify)

	// Capture HIP Graph for n == 1 (steady-state AR decode, amortizes 1 capture over
	// hundreds of tokens). Variable verify widths (n = 2..8) run on direct stream with
	// fused Attention/GDN/HC/Route kernels to avoid 50ms+ per-width hipGraphInstantiate stalls!
	canCapture := !p.FlashDirectStream && n == 1 && !verify && (pos >= 64 || pos+n <= 64)
	if canCapture {
		key := graphKey{
			whole:       true,
			verify:      verify,
			tokens:      n,
			flashTag:    e.tag,
			flashSplit:  pos >= 64,
			flashHalfKV: p.halfKV,
		}
		err := p.replay(key, func() error {
			p.flashDec.seq0 = 0
			p.flashDec.seq1 = 0
			p.flashDec.gdnSeq = 0
			p.flashDec.routeSeq = 0
			if err := e.recordDirectPass(pos, n, verify, true); err != nil {
				return err
			}
			e.graphEndSeq[key] = [4]uint32{
				p.flashDec.seq0, p.flashDec.seq1, p.flashDec.gdnSeq, p.flashDec.routeSeq,
			}
			return nil
		})
		syncStream := p.stream
		p.stream = 0
		if err != nil {
			return err
		}
		if err := p.check("sync flash graph pass", p.mapped.sync(syncStream)); err != nil {
			return err
		}
		endSeq := e.graphEndSeq[key]
		p.flashDec.seq0, p.flashDec.seq1, p.flashDec.gdnSeq, p.flashDec.routeSeq = endSeq[0], endSeq[1], endSeq[2], endSeq[3]
	} else {
		p.stream = 0
		p.flashDec.seq0 = 0
		p.flashDec.seq1 = 0
		p.flashDec.gdnSeq = 0
		p.flashDec.routeSeq = 0
		if err := e.recordDirectPass(pos, n, verify, false); err != nil {
			return err
		}
		if err := p.check("sync direct flash pass", p.mapped.sync(0)); err != nil {
			return err
		}
	}
	e.finishGDN(c, uint32(n))
	for i := range n {
		id := int(c.outTokens[i])
		if id < 0 || id >= maxFloats {
			return fmt.Errorf("invalid Flash-Next graph token %d at row %d", id, i)
		}
		outIDs[i] = id
	}
	if verify {
		e.verifiedN = n
	} else {
		e.verifiedN = 0
	}
	// Keep Span0/Span1 position trackers coherent if caller ever falls back.
	*e.span0Next = pos + n
	*e.span1Next = pos + n
	*e.span0Ver = 0
	*e.span1Ver = 0
	return nil
}

func (e *flashEngine) RewindGraph(keep int) error {
	p := e.p
	n := e.verifiedN
	if keep < 1 || keep >= n || p.mod == 0 {
		return errors.New("no Flash-Next graph verification to rewind")
	}
	// Instant rank-1 GDN state rewind (0 delta kernels!) + 1-launch conv history restore!
	prevStream := p.stream
	p.stream = 0
	defer func() { p.stream = prevStream }()

	drop := n - keep
	for gi := range e.gdnChainLen {
		e.gdnChainLen[gi] -= uint32(drop)
	}
	snapSlot := uint32(keep - 1)
	args := [3]unsafe.Pointer{
		unsafe.Pointer(&e.gdnHistDstDev), unsafe.Pointer(&e.gdnSnapBaseDev),
		unsafe.Pointer(&snapSlot),
	}
	status := p.launch(p.flashDec.gdnRewind, 30, 36, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("flash gdn rewind hist", status); err != nil {
		return err
	}
	// Restore GPU pleHist: drop = n - keep rows come from pleSaved[(keep-1)*row .. (n-1)*row].
	const rowFloats4 = 10240 / 4
	const rowBytes = 10240 * 4
	survive := 9 - drop
	if err := e.copyF32(e.pleHist, e.pleTmp, uint32(survive*rowFloats4)); err != nil {
		return err
	}
	if err := e.copyF32(e.pleSaved+uintptr((keep-1)*rowBytes), e.pleHist, uint32(drop*rowFloats4)); err != nil {
		return err
	}
	if err := e.copyF32(e.pleTmp, e.pleHist+uintptr(drop*rowBytes), uint32(survive*rowFloats4)); err != nil {
		return err
	}
	*e.span0Next -= drop
	*e.span1Next -= drop
	e.verifiedN = 0
	return nil
}

func (e *flashEngine) copyF32(src, dst uintptr, count4 uint32) error {
	p := e.p
	groups := (count4 + 255) / 256
	args := [3]unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&count4),
	}
	status := p.launch(p.flashDec.copyF32, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("flash copy f32", status)
}

// recordDirectPass emits the entire 48-layer + PLE + output_hc + lm_head + argmax
// pass onto p.stream with L2-cached device VRAM activations. When graphMode is true,
// attention uses indirect ctrl->pos kernels so the entire pass replays via 1 hipGraphLaunch!
func (e *flashEngine) recordDirectPass(pos, n int, verify, graphMode bool) error {
	p := e.p
	savedX, savedY := p.x, p.y
	p.x, p.y = e.devX, e.devY
	defer func() { p.x, p.y = savedX, savedY }()

	raw := p.x + uintptr(n*10240*4)
	coeff := raw + uintptr(n*10240*4)
	normalized := coeff + uintptr(n*16)

	// 1. Broadcast n x 2560 embeddings from mapped embIn directly into VRAM raw[n x 10240],
	// zero syncBuf[0..3], and mirror ctrl[0..7] into L2-cached VRAM syncBuf[4..11]!
	{
		embDev := e.ctrlDev + flashEmbInOff
		ctrlIn := e.ctrlDev + flashCtrlOff
		un := uint32(n)
		syncBuf := p.flashDec.syncBuf
		groups := (un*640 + 255) / 256
		args := [5]unsafe.Pointer{
			unsafe.Pointer(&embDev), unsafe.Pointer(&raw), unsafe.Pointer(&un),
			unsafe.Pointer(&syncBuf), unsafe.Pointer(&ctrlIn),
		}
		status := p.launch(p.flashDec.embedPrep, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("flash embed prep", status); err != nil {
			return err
		}
	}

	var delta uintptr
	var pendingDecMoe flashExpertMix

	runLayer := func(i int) error {
		b := &e.layers[i]
		// Input HC mixer (fuses previous layer's MoE mix when pendingDecMoe != 0).
		{
			var moeParts, moeW, moeG uintptr
			if pendingDecMoe.weights != 0 {
				moeParts, moeW, moeG = p.y, pendingDecMoe.weights, pendingDecMoe.scalar
				pendingDecMoe = flashExpertMix{}
				delta = 0
			}
			if err := p.runFlashDecodeMixer(b.w.Input, raw, delta, coeff, normalized, p.x, moeParts, moeW, moeG, n); err != nil {
				return err
			}
			p.flashDecMixedValid = true
		}

		// Sublayer: GDN or Attention!
		if b.g != nil {
			if err := e.recordDirectGDN(i, n, verify); err != nil {
				return err
			}
		} else {
			if err := e.recordDirectAttention(i, pos, n, graphMode); err != nil {
				return err
			}
		}
		delta = p.x

		// FFN HC mixer.
		if err := p.runFlashDecodeMixer(b.w.FFN, raw, delta, coeff, normalized, p.x, 0, 0, 0, n); err != nil {
			return err
		}
		p.flashDecMixedValid = true

		// MoE experts (defers weighted sum into next layer's Input HC or output_hc!).
		desc := e.expertDesc + uintptr(i*9*8)
		mw, ms, err := p.runFlashDecodeExperts(b, desc, n)
		if err != nil {
			return err
		}
		p.flashDecMixedValid = false
		pendingDecMoe = flashExpertMix{mw, ms}
		delta = 0
		return nil
	}

	// Layer 0.
	if err := runLayer(0); err != nil {
		return err
	}
	// Flush Layer 0 MoE into raw BEFORE PLE.
	if pendingDecMoe.weights != 0 {
		if err := p.kernelGrid(p.flashDec.resQ8, 4, uint32(n), 640, raw, 0, coeff, 0, 0, 0, p.y, pendingDecMoe.weights, pendingDecMoe.scalar); err != nil {
			return err
		}
		pendingDecMoe = flashExpertMix{}
		delta = 0
	}

	// GPU PLE between Layer 0 and Layer 1.
	if err := e.recordPLE(raw, n, verify, e.ctrlDev+flashPleInOff); err != nil {
		return err
	}

	// Layers 1..47.
	for i := 1; i < 48; i++ {
		if err := runLayer(i); err != nil {
			return err
		}
	}

	// Final Layer 47 MoE scatter + save trunkHidden + output_hc (Norm + Down + Up + mixedQ8) in ONE launch!
	normQ8 := p.flashDecNormQ8()
	mixedQ8 := p.flashDecMixedQ8()
	low := p.scratch
	outDownW := p.cache[&e.outDown.Data[0]]
	outUpW := p.cache[&e.outUp.Data[0]]
	if err := p.launchFlashHCFused(
		raw, 0, coeff, e.outNorm, outDownW, outUpW, 0,
		normalized, normQ8, low, 0, p.x, mixedQ8,
		p.y, pendingDecMoe.weights, pendingDecMoe.scalar, e.trunkHidden, n,
	); err != nil {
		return err
	}
	outTokDev := e.ctrlDev + unsafe.Offsetof(flashGraphCtrl{}.outTokens)
	if n == 1 && p.flashDec.lmHeadArgmax != 0 && e.outHead.Kind == 8 && e.outHead.Cols == 2560 {
		hw := p.cache[&e.outHead.Data[0]]
		if hw == 0 {
			return errors.New("Flash-Next lm_head weight not resident")
		}
		rows := uint32(e.outHead.Rows)
		gridX := (rows + 15) / 16
		bestPair := p.flashDec.syncBuf + 48
		exitCnt := p.flashDec.syncBuf + 56
		args := [7]unsafe.Pointer{
			unsafe.Pointer(&hw), unsafe.Pointer(&mixedQ8), unsafe.Pointer(&rows),
			unsafe.Pointer(&bestPair), unsafe.Pointer(&exitCnt),
			unsafe.Pointer(&outTokDev), unsafe.Pointer(&gridX),
		}
		status := p.launch(p.flashDec.lmHeadArgmax, gridX, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("flash lm_head argmax", status)
	}
	// lm_head (248320 x 2560 Q8_0) + argmax directly into ctrl->outTokens[0..n-1]!
	if err := p.flashQ8DensePreQ(e.outHead, mixedQ8, p.scratch, n); err != nil {
		return err
	}
	return p.argmaxBatch(maxFloats, uint32(n), outTokDev)
}

func (e *flashEngine) recordDirectGDN(layer, n int, verify bool) error {
	p := e.p
	b := &e.layers[layer]
	g := b.g
	w := &g.w
	gi := e.gdnIdx[layer]

	qkv := p.y
	gate := qkv + uintptr(n*gdnChannels*4)
	coeff := gate + uintptr(n*gdnValues*4)

	xQ8 := p.flashDecMixedQ8()
	p.flashDecMixedValid = false
	if err := p.flashQ8DualDensePreQ(w.QKV, w.Gate, xQ8, qkv, gate, n); err != nil {
		return err
	}
	wAlpha := b.alphaF16
	wBeta := b.betaF16
	chainBuf := e.gdnChainBuf + uintptr(gi*gdnLayerBytes)
	var histSnap uintptr
	if verify && n > 1 {
		histSnap = e.gdnHistSnap + uintptr(gi*7*3*gdnChannels*4)
	}
	subQ8 := p.flashDecSubQ8()
	syncPtr := p.flashDec.syncBuf + 8 // syncBuf[2] dedicated to GDN Stage 0!
	p.flashDec.gdnSeq += 11           // 6 AB+Gates blocks + 5 Conv+Norm blocks = 11 blocks!
	target0 := p.flashDec.gdnSeq
	gdnCtrl := p.flashDec.syncBuf + 16 + unsafe.Offsetof(flashGraphCtrl{}.reset)
	args := [18]unsafe.Pointer{
		unsafe.Pointer(&p.x), unsafe.Pointer(&wAlpha), unsafe.Pointer(&wBeta),
		unsafe.Pointer(&g.a), unsafe.Pointer(&g.dt),
		unsafe.Pointer(&qkv), unsafe.Pointer(&gate), unsafe.Pointer(&g.conv),
		unsafe.Pointer(&g.history), unsafe.Pointer(&histSnap), unsafe.Pointer(&g.state),
		unsafe.Pointer(&chainBuf), unsafe.Pointer(&coeff), unsafe.Pointer(&g.norm),
		unsafe.Pointer(&subQ8), unsafe.Pointer(&syncPtr), unsafe.Pointer(&target0),
		unsafe.Pointer(&gdnCtrl),
	}
	status := p.launch(p.flashDec.gdnFused[n-1], 59, 1, 1, 512, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("flash gdn fused", status); err != nil {
		return err
	}
	return p.flashQ8DensePreQ(w.Out, subQ8, p.x, n)
}

func (e *flashEngine) recordDirectAttention(layer, pos, n int, graphMode bool) error {
	p := e.p
	b := &e.layers[layer]
	a := b.w.Attention
	keys, values := b.bank.ptr, b.bank.ptr+b.bank.planeBytes()
	q := p.y
	out := q + uintptr(n*12288*4)
	heads := uint32(24 * n)
	xQ8 := p.flashDecMixedQ8()
	p.flashDecMixedValid = false

	if graphMode {
		k, v := out, out+uintptr(n*512*4)
		if err := p.flashQ8TripleDensePreQ(a.Q, a.K, a.V, xQ8, q, k, v, n); err != nil {
			return err
		}
		ctrlDev := p.flashDec.syncBuf + 16
		var halfKV uint32
		if b.bank.half {
			halfKV = 1
		}
		rotArgs := [9]unsafe.Pointer{
			unsafe.Pointer(&q), unsafe.Pointer(&k), unsafe.Pointer(&v),
			unsafe.Pointer(&b.norm), unsafe.Pointer(&e.rope),
			unsafe.Pointer(&keys), unsafe.Pointer(&values),
			unsafe.Pointer(&ctrlDev), unsafe.Pointer(&halfKV),
		}
		status := p.launch(p.flashDec.rotStoreKVInd, 26, uint32(n), 1, 32, 1, 1, 0, p.stream, &rotArgs[0], 0)
		runtime.KeepAlive(rotArgs)
		if err := p.check("flash rot store kv ind", status); err != nil {
			return err
		}
		halfIdx := 0
		if b.bank.half {
			halfIdx = 1
		}
		subQ8 := p.flashDecSubQ8()
		if pos >= 64 {
			if err := p.decodeKernel(p.flashDec.attnSplit[halfIdx], heads*16, q, keys, values, p.scratch, ctrlDev, 0); err != nil {
				return err
			}
			if err := p.kernelGrid(p.flashDec.mergeAttnQ8, heads, 1, 256, q, p.scratch, subQ8); err != nil {
				return err
			}
		} else {
			if err := p.decodeKernel(p.flashDec.attnSingle[halfIdx], heads, q, keys, values, out, ctrlDev, 0); err != nil {
				return err
			}
			if err := p.quantizeFlashQ8(out, subQ8, n*6144); err != nil {
				return err
			}
		}
		return p.flashQ8DensePreQ(a.Out, subQ8, p.x, n)
	}

	// Non-graph boundary crossing (pos < 64 && pos + n > 64):
	// Use the exact same fn_rot_store_kv_ind and fn_merge_attn_q8 kernels as graphMode
	// so crossing pos==64 stays 100% bit-identical with serial AR!
	k, v := out, out+uintptr(n*512*4)
	singleFn, splitFn := p.flashHeads, p.flashSplit
	if b.bank.half {
		singleFn, splitFn = p.flashHeads16, p.flashSplit16
	}
	if err := p.flashQ8TripleDensePreQ(a.Q, a.K, a.V, xQ8, q, k, v, n); err != nil {
		return err
	}
	ctrlDev := p.flashDec.syncBuf + 16
	var halfKV uint32
	if b.bank.half {
		halfKV = 1
	}
	rotArgs := [9]unsafe.Pointer{
		unsafe.Pointer(&q), unsafe.Pointer(&k), unsafe.Pointer(&v),
		unsafe.Pointer(&b.norm), unsafe.Pointer(&e.rope),
		unsafe.Pointer(&keys), unsafe.Pointer(&values),
		unsafe.Pointer(&ctrlDev), unsafe.Pointer(&halfKV),
	}
	status := p.launch(p.flashDec.rotStoreKVInd, 26, uint32(n), 1, 32, 1, 1, 0, p.stream, &rotArgs[0], 0)
	runtime.KeepAlive(rotArgs)
	if err := p.check("flash rot store kv ind", status); err != nil {
		return err
	}
	subQ8 := p.flashDecSubQ8()
	if pos >= 64 {
		if err := p.decodeKernel(splitFn, heads*16, q, keys, values, p.scratch, uintptr(pos), 0); err != nil {
			return err
		}
		if err := p.kernelGrid(p.flashDec.mergeAttnQ8, heads, 1, 256, q, p.scratch, subQ8); err != nil {
			return err
		}
	} else if pos+n > 64 {
		kRows := 64 - pos
		if err := p.decodeKernel(singleFn, uint32(24*kRows), q, keys, values, out, uintptr(pos), 0); err != nil {
			return err
		}
		if err := p.quantizeFlashQ8(out, subQ8, kRows*6144); err != nil {
			return err
		}
		rem := uint32(24 * (n - kRows))
		q2 := q + uintptr(kRows*12288*4)
		subQ8Rem := subQ8 + uintptr(kRows*192*40)
		if err := p.decodeKernel(splitFn, rem*16, q2, keys, values, p.scratch, 64, 0); err != nil {
			return err
		}
		if err := p.kernelGrid(p.flashDec.mergeAttnQ8, rem, 1, 256, q2, p.scratch, subQ8Rem); err != nil {
			return err
		}
	} else {
		if err := p.decodeKernel(singleFn, heads, q, keys, values, out, uintptr(pos), 0); err != nil {
			return err
		}
		if err := p.quantizeFlashQ8(out, subQ8, n*6144); err != nil {
			return err
		}
	}
	return p.flashQ8DensePreQ(a.Out, subQ8, p.x, n)
}

func (e *flashEngine) recordPLE(raw uintptr, n int, verify bool, pleInDev uintptr) error {
	p := e.p
	const width, wide = 2560, 10240
	const rowBytes = wide * 4
	const rowFloats4 = wide / 4

	pleInQ8 := p.flashDecMixedQ8()
	if err := p.quantizeFlashQ8(pleInDev, pleInQ8, n*width); err != nil {
		return err
	}
	keys := p.y
	values := keys + uintptr(n*rowBytes)
	if err := p.flashQ8DualDensePreQ(e.ple.Key, e.ple.Value, pleInQ8, keys, values, n); err != nil {
		return err
	}
	normDst := e.pleHist + uintptr(9*rowBytes)
	if err := p.kernelGrid(p.flashDec.pleGate2560, uint32(n*4), 1, 640, keys, values, raw, e.pleWeights, normDst); err != nil {
		return err
	}
	if err := p.decodeKernel(p.pleConv2560, uint32(n*wide/32), e.pleHist, e.pleWeights+uintptr(3*rowBytes), keys, raw); err != nil {
		return err
	}
	if verify && n > 1 {
		if err := e.copyF32(e.pleHist+uintptr(rowBytes), e.pleSaved, uint32((n-1)*rowFloats4)); err != nil {
			return err
		}
	}
	if err := e.copyF32(e.pleHist+uintptr(n*rowBytes), e.pleTmp, uint32(9*rowFloats4)); err != nil {
		return err
	}
	return e.copyF32(e.pleTmp, e.pleHist, uint32(9*rowFloats4))
}

func (e *flashEngine) SetVisionAngles(angles []float32) error {
	if len(angles) != e.capacity*64 {
		return errors.New("invalid Flash-Next vision angles")
	}
	if e.draft != nil {
		if err := e.p.check("upload multimodal draft positions", e.p.upload(e.draft.rope, &angles[0], uintptr(len(angles)*4), hostToDevice)); err != nil {
			return err
		}
	}
	return e.p.check("upload multimodal positions", e.p.upload(e.rope, &angles[0], uintptr(len(angles)*4), hostToDevice))
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

type denseAttentionKernels struct {
	rotate, heads, split     uintptr
	rotateKeys, splitTrio    uintptr
	flash, packV             uintptr
	flashPair, packVPair     uintptr
	flashSingle, packVSingle uintptr
	angles                   uintptr
	rows                     int
}

// DenseAttention owns an append-only FP16 KV cache for one layer and sequence.
// Reset discards the prefix. Packed.Close frees all device allocations.
type DenseAttention struct {
	p             *Packed
	w             compute.DenseAttentionWeights
	keys, values  uintptr
	pos, capacity int
}

func (p *Packed) NewDenseAttention(w compute.DenseAttentionWeights) (*DenseAttention, error) {
	k := &p.attn27
	if p.mod == 0 || k.rotate == 0 || k.heads == 0 || k.split == 0 || p.storeKV16 == 0 || p.mergeAttention == 0 || p.gdn27.rms == 0 || p.gdn27.add == 0 {
		return nil, errors.New("missing dense attention kernels, run scripts/build-quant")
	}
	rows := len(w.Angles) / 64
	if rows < 1 || rows > 262144 || len(w.Angles) != 64*rows ||
		w.Q.Cols != denseWidth || w.Q.Rows != 12288 || w.K.Cols != denseWidth || w.K.Rows != 1024 ||
		w.V.Cols != denseWidth || w.V.Rows != 1024 || w.Out.Cols != 6144 || w.Out.Rows != denseWidth ||
		len(w.Norm) != 512*4 || len(w.Before) != denseWidth*4 || len(w.After) != denseWidth*4 {
		return nil, errors.New("invalid dense attention weights")
	}
	for _, b := range [][]byte{w.Q.Data, w.K.Data, w.V.Data, w.Out.Data, w.Norm, w.Before, w.After} {
		if err := p.PreparePacked(b); err != nil {
			return nil, err
		}
	}
	// All 16 layers use the same text position table.
	if rows > k.rows {
		var addr uintptr
		size := uintptr(rows * 64 * 4)
		if err := p.check("allocate dense angles", p.malloc(&addr, size)); err != nil {
			return nil, err
		}
		if err := p.check("upload dense angles", p.upload(addr, &w.Angles[0], size, hostToDevice)); err != nil {
			p.free(addr)
			return nil, err
		}
		if k.angles != 0 {
			if err := p.check("free dense angles", p.free(k.angles)); err != nil {
				p.free(addr)
				return nil, err
			}
		}
		k.angles, k.rows = addr, rows
	}
	a := &DenseAttention{p: p, w: w, capacity: rows, pos: -1}
	size := uintptr(rows * 1024 * 2)
	if err := p.check("allocate dense KV", p.malloc(&a.keys, 2*size)); err != nil {
		return nil, err
	}
	a.values = a.keys + size
	p.denseStates = append(p.denseStates, a.keys)
	return a, nil
}

// Forward consumes normalized rows and returns the gated output projection.
func (a *DenseAttention) Forward(reset bool, x, y []float32) error {
	return a.forward(reset, nil, x, y)
}

// Block includes both residual updates and the feed-forward network.
func (a *DenseAttention) Block(reset bool, f compute.ExpertFFN, x, y []float32) error {
	if !validDenseFFN(f) {
		return errors.New("invalid attention block FFN")
	}
	return a.forward(reset, &f, x, y)
}

func (a *DenseAttention) forward(reset bool, f *compute.ExpertFFN, x, y []float32) error {
	p := a.p
	n := len(x) / denseWidth
	start := a.pos
	if reset {
		start = 0
	}
	if p == nil || p.mod == 0 || start < 0 || n < 1 || n > maxTokens || start+n > a.capacity || len(x) != denseWidth*n || len(y) != len(x) {
		return errors.New("invalid dense attention input or prefix")
	}
	if err := p.denseBlock(reset, f, x, y, p.cache[&a.w.Before[0]], p.cache[&a.w.After[0]], a.run); err != nil {
		a.pos = -1
		return err
	}
	a.pos = start + n
	return nil
}

func (a *DenseAttention) run(reset bool, n int) error {
	return a.runQueries(reset, n, false)
}

// The prediction layer needs KV for the whole batch but only one output.
// The target trunk always requests all queries.
func (a *DenseAttention) runQueries(reset bool, n int, lastOnly bool) error {
	p, w := a.p, &a.w
	past := a.pos
	if reset {
		past = 0
	}
	q := p.y
	k := q + uintptr(n*12288*4)
	v := k + uintptr(n*1024*4)
	out := v + uintptr(n*1024*4)
	var packing densePacking
	mode := denseAll
	if lastOnly && n >= 256 && p.attn27.rotateKeys != 0 && p.widePanel27(w.Q, n, q) != 0 {
		mode = denseLastPanel
	}
	if err := p.denseProjection(w.Q, p.x, q, n, denseWidth, w.Q.Rows, &packing, mode); err != nil {
		return err
	}
	for _, proj := range [...]struct {
		m   compute.PackedMatrix
		dst uintptr
	}{{w.K, k}, {w.V, v}} {
		if err := p.denseWith(proj.m, p.x, proj.dst, n, denseWidth, proj.m.Rows, &packing); err != nil {
			return err
		}
	}
	norm, angles := p.cache[&w.Norm[0]], p.attn27.angles+uintptr(past*64*4)
	rotateQ, rotateK, count := q, k, n
	if mode == denseLastPanel {
		keys := [3]unsafe.Pointer{unsafe.Pointer(&k), unsafe.Pointer(&norm), unsafe.Pointer(&angles)}
		if err := p.check("dense key RoPE", p.launch(p.attn27.rotateKeys, 4, uint32(n-1), 1, 32, 1, 1, 0, p.stream, &keys[0], 0)); err != nil {
			return err
		}
		rotateQ += uintptr((n - 1) * 12288 * 4)
		rotateK += uintptr((n - 1) * 1024 * 4)
		angles += uintptr((n - 1) * 64 * 4)
		count = 1
	}
	args := [4]unsafe.Pointer{unsafe.Pointer(&rotateQ), unsafe.Pointer(&rotateK), unsafe.Pointer(&norm), unsafe.Pointer(&angles)}
	if err := p.check("dense RoPE", p.launch(p.attn27.rotate, 28, uint32(count), 1, 32, 1, 1, 0, p.stream, &args[0], 0)); err != nil {
		return err
	}
	offset := uintptr(past * 1024 * 2)
	if err := p.decodeKernel(p.storeKV16, uint32(n*4), k, v, a.keys+offset, a.values+offset); err != nil {
		return err
	}
	if lastOnly {
		q += uintptr((n - 1) * 12288 * 4)
		past += n - 1
		n = 1
	}
	heads := uint32(n * 24)
	// Split each short decode query across 16 non-empty segments. Each
	// partial holds 256 values and softmax statistics padded to 264 floats.
	if past >= 64 && n <= 8 {
		if p.attn27.splitTrio != 0 && (n >= 3 && past >= 8192 || n == 2 && past >= 32768) {
			// Two trios per KV head per query. Keep the same partial layout
			// and the same 16 causal segments as the single-head kernel.
			args := [5]unsafe.Pointer{unsafe.Pointer(&q), unsafe.Pointer(&a.keys), unsafe.Pointer(&a.values), unsafe.Pointer(&p.scratch), unsafe.Pointer(&past)}
			if err := p.check("dense shared KV", p.launch(p.attn27.splitTrio, uint32(2*n), 4*16, 1, 32, 1, 1, 0, p.stream, &args[0], 0)); err != nil {
				return err
			}
		} else if err := p.decodeKernel(p.attn27.split, heads*16, q, a.keys, a.values, p.scratch, uintptr(past)); err != nil {
			return err
		}
		if err := p.decodeKernel(p.mergeAttention, heads, q, p.scratch, out); err != nil {
			return err
		}
	} else if err := a.prefillHeads(q, out, past, n); err != nil {
		return err
	}
	return p.dense(w.Out, out, p.x, n, 6144, denseWidth)
}

// Keep each dispatch bounded as the history grows. Flash consumes complete
// 16-row panels. The scalar path also handles arbitrary unaligned prefixes.
func (a *DenseAttention) prefillHeads(q, out uintptr, past, n int) error {
	p := a.p
	const qBytes = 12288 * 4
	const outBytes = 6144 * 4
	rows := n &^ 15
	history := past + rows
	// Batching is over KV heads. Every query sees its full causal history.
	heads, flash, packV := 4, p.attn27.flash, p.attn27.packV
	// Full query panels can fill the GPU with one KV head alone.
	// Stream its K/V contiguously across 1024 queries before switching.
	if rows >= 1024 && p.attn27.flashSingle != 0 && p.attn27.packVSingle != 0 {
		heads, flash, packV = 1, p.attn27.flashSingle, p.attn27.packVSingle
	} else if history*1024*2 > scratchSize || flash == 0 || packV == 0 {
		heads, flash, packV = 2, p.attn27.flashPair, p.attn27.packVPair
	}
	kvCols := heads * 256
	kvBytes := history * kvCols * 2
	flashReady := p.WMMA && !p.DisablePairedHeads && flash != 0 && packV != 0 && p.pack16 != 0 && p.packHalf != 0
	if flashReady && past%16 == 0 && rows >= 64 && history >= 256 && kvBytes <= scratchSize &&
		rows*qBytes/2+kvBytes <= (workspace-n*denseWidth)*4 {
		keys := p.scratch
		values := p.x + uintptr(rows*qBytes/2)
		pack := func(fn, src, dst uintptr, width, pitch, count uint32) error {
			args := [5]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&width), unsafe.Pointer(&pitch), unsafe.Pointer(&count)}
			return p.check("pack dense attention", p.launch(fn, width/32, count/16, 1, 32, 1, 1, 0, p.stream, &args[0], 0))
		}
		if err := pack(p.packHalf, q, p.x, 12288, 12288, uint32(rows)); err != nil {
			return err
		}
		// Two waves share a workgroup in the single-head kernel.
		limit, waves := 240, 1
		if heads == 1 {
			limit, waves = 1024, 2
		} else if history > 32768 {
			limit = 192 * 4 / heads
		}
		for first := 0; first < 4; first += heads {
			off := uintptr(first * 256 * 2)
			if err := pack(p.pack16, a.keys+off, keys, uint32(kvCols), 1024, uint32(history)); err != nil {
				return err
			}
			if err := p.decodeKernel(packV, uint32(history/16*kvCols/32), a.values+off, values); err != nil {
				return err
			}
			// Each KV head serves six query heads. Packed Q stores 16 rows
			// per head, raw Q includes gates, and output has 256 columns.
			for i := 0; i < rows; i += limit {
				size := min(limit, rows-i)
				packedQ := p.x + uintptr(i*qBytes/2+first*6*512*16*2)
				raw := q + uintptr(i*qBytes+first*6*512*4)
				dst := out + uintptr(i*outBytes+first*6*256*4)
				pos := past + i
				args := [6]unsafe.Pointer{unsafe.Pointer(&packedQ), unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&dst), unsafe.Pointer(&pos), unsafe.Pointer(&raw)}
				if err := p.check("dense flash", p.launch(flash, uint32(size/16*6/waves), uint32(heads), 1, uint32(waves*32), 1, 1, 0, p.stream, &args[0], 0)); err != nil {
					return err
				}
			}
		}
		past += rows
		n -= rows
		q += uintptr(rows * qBytes)
		out += uintptr(rows * outBytes)
	}
	// Limit scalar launches to roughly two million query/key pairs per head.
	for n > 0 {
		size := min(n, max(16, (1<<21)/(past+n)))
		if err := p.decodeKernel(p.attn27.heads, uint32(size*24), q, a.keys, a.values, out, uintptr(past)); err != nil {
			return err
		}
		past += size
		n -= size
		q += uintptr(size * qBytes)
		out += uintptr(size * outBytes)
	}
	return nil
}

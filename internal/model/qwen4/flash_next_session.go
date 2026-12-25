package qwen4

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/dyike/perch/internal/compute"
)

const flashWidth = 2560

type FlashNextBackend interface {
	Accelerator
	PreparePackedBatch([][]byte) error
	FlashNextMix(compute.PackedMatrix, compute.PackedMatrix, compute.PackedMatrix, []float32, []float32) error
	NewFlashNextGDN(compute.DenseGDNWeights) (func(bool, []float32, []float32) error, error)
	FlashNextMoE(compute.ExpertWeights, compute.PackedMatrix, []float32, []float32) error
}

// FlashNextSession holds one greedy text sequence. The backend owns GPU
// allocations. Keep it and the GGUF mappings alive until inference ends.
type FlashNextSession struct {
	w        *FlashNextWeights
	gpu      FlashNextBackend
	seq      *session
	capacity int
	attn     [12]state
	verify   [2]compute.FlashNextVerify
	draft    *flashPredictor
	engine   compute.FlashNextEngine
	pleOnGPU bool
	embBuf   vector
	pleBuf   vector
	spans    [2]func(int, []float32) error
	gdn      [48]func(bool, []float32, []float32) error
}

// NewSession uploads the trunk once, leaving the large PLE table mapped
// on the host. Each token reads just sixteen rows from that table.
func (w *FlashNextWeights) NewSession(gpu FlashNextBackend) (*FlashNextSession, error) {
	return w.NewSessionWithContext(gpu, compute.QwenDenseContext)
}

// NewSessionWithContext reserves KV for the requested prompt and output.
// Only the device backend supports sparse attention beyond the dense prefix.
func (w *FlashNextWeights) NewSessionWithContext(gpu FlashNextBackend, capacity int) (*FlashNextSession, error) {
	if capacity < 1 || capacity > compute.FlashNextContext {
		return nil, errors.New("invalid Flash-Next context")
	}
	requested := capacity
	capacity = max(compute.QwenDenseContext, (capacity+3)&^3)
	m := w.file
	if m == nil || gpu == nil {
		return nil, errors.New("closed Flash-Next weights or missing backend")
	}
	s := &FlashNextSession{w: w, gpu: gpu, capacity: requested}
	s.seq = &session{Model: &Model{gpu: gpu, tensors: m.tensors, mult: m.mult, mod: m.mod, offset: m.offset}}
	var names []string
	for name, t := range m.tensors {
		// Lookup tables stay on the host. Each GDN or device span
		// prepares its own convolution and normalization parameters.
		if name == "token_embd.weight" || name == "per_layer_token_embd.weight" || capacity <= compute.QwenDenseContext && strings.Contains(name, ".indexer.") {
			continue
		}
		if t.cols == 4 || t.rows == 1 && !strings.HasSuffix(name, ".ffn_gate_inp_shexp.weight") {
			continue
		}
		names = append(names, name)
	}
	slices.Sort(names)
	buffers := make([][]byte, len(names))
	for i, name := range names {
		buffers[i] = m.tensors[name].data
	}
	if err := gpu.PreparePackedBatch(buffers); err != nil {
		return nil, err
	}
	if device, ok := gpu.(flashNextDevice); ok {
		angles := ropeTable(capacity)[:capacity*64]
		blocks := make([]compute.FlashNextBlock, 48)
		for i := range blocks {
			blocks[i] = flashBlockWeights(m, i)
			if blocks[i].Attention != nil && capacity > compute.QwenDenseContext {
				blocks[i].Index = m.attentionIndexWeights(fmt.Sprintf("blk.%d.", i), angles)
			}
		}
		if engDev, ok := gpu.(interface {
			NewFlashNextEngine(compute.FlashNextEngineConfig) (compute.FlashNextEngine, error)
		}); ok {
			const prefix = "blk.1.ple_"
			ple := compute.PLEBatch{
				Key:       m.matrix(prefix + "key"),
				Value:     m.matrix(prefix + "value"),
				KeyNorm:   m.tensors[prefix+"norm_key.weight"].values(),
				QueryNorm: m.tensors[prefix+"norm_query.weight"].values(),
				ConvNorm:  m.tensors[prefix+"norm_conv.weight"].values(),
				Conv:      m.tensors[prefix+"conv1d.weight"].values(),
			}
			eng, err := engDev.NewFlashNextEngine(compute.FlashNextEngineConfig{
				Blocks:     blocks,
				Angles:     angles,
				PLE:        ple,
				OutputNorm: m.tensors["output_hc_norm.weight"].data,
				OutputDown: m.matrix("output_hc_down"),
				OutputUp:   m.matrix("output_hc_up"),
				OutputHead: m.matrix("output"),
				Verify:     &s.verify,
			})
			if err != nil {
				return nil, err
			}
			s.engine = eng
			s.spans[0] = eng.Span0
			s.spans[1] = eng.Span1
			return s, nil
		}
		for i, layers := range [][]compute.FlashNextBlock{blocks[:1], blocks[1:]} {
			span, err := device.FlashNextSpan(layers, angles, &s.verify[i])
			if err != nil {
				return nil, err
			}
			s.spans[i] = span
		}
		return s, nil
	}
	if capacity > compute.QwenDenseContext {
		return nil, errors.New("Flash-Next sparse attention requires device spans")
	}
	for i := range s.gdn {
		if i%4 == 3 {
			continue
		}
		p := fmt.Sprintf("blk.%d.", i)
		weights := flashGDNWeights(m, p)
		g, err := gpu.NewFlashNextGDN(weights)
		if err != nil {
			return nil, fmt.Errorf("GDN %d: %w", i, err)
		}
		s.gdn[i] = g
	}
	return s, nil
}

func flashBlockWeights(m *Model, i int) compute.FlashNextBlock {
	p := fmt.Sprintf("blk.%d.", i)
	mix := func(name string) compute.FlashNextMixer {
		base := p + "hc_" + name
		return compute.FlashNextMixer{Norm: m.tensors[base+"_norm.weight"].data, Down: m.matrix(base + "_down"), Up: m.matrix(base + "_up"), Inject: m.matrix(base + "_inject")}
	}
	b := compute.FlashNextBlock{Input: mix("attn"), FFN: mix("ffn"), Router: m.matrix(p + "ffn_gate_inp"), Experts: m.expertWeights(p)}
	if i%4 == 3 || i == 48 {
		norms := make([]byte, 0, 512*4)
		for _, name := range []string{"attn_q_norm", "attn_k_norm"} {
			norms = append(norms, m.matrix(p+name).Data...)
		}
		b.Attention = &compute.DenseAttentionWeights{Q: m.matrix(p + "attn_q"), K: m.matrix(p + "attn_k"), V: m.matrix(p + "attn_v"), Out: m.matrix(p + "attn_output"), Norm: norms}
	} else {
		g := flashGDNWeights(m, p)
		b.GDN = &g
	}
	return b
}

func flashGDNWeights(m *Model, p string) compute.DenseGDNWeights {
	return compute.DenseGDNWeights{
		QKV: m.matrix(p + "attn_qkv"), Gate: m.matrix(p + "attn_gate"),
		Alpha: m.matrix(p + "ssm_alpha"), Beta: m.matrix(p + "ssm_beta"),
		Out: m.matrix(p + "ssm_out"), Conv: m.tensors[p+"ssm_conv1d.weight"].data,
		Norm: m.tensors[p+"ssm_norm.weight"].data, A: m.tensors[p+"ssm_a"].data, DT: m.tensors[p+"ssm_dt.bias"].data,
	}
}

func (w *FlashNextWeights) UserPrompt(text string) ([]int, error) {
	if w.file == nil || text == "" {
		return nil, errors.New("closed Flash-Next weights or empty prompt")
	}
	return w.file.userPromptNoThinking(text)
}

func (w *FlashNextWeights) Decode(ids []int) string { return w.file.Decode(ids) }

func (s *FlashNextSession) mix(name string, res vector) (vector, vector) {
	q := s.seq
	x := groupedWidth(res, q.values(name+"_norm"), flashWidth)
	var inject compute.PackedMatrix
	if name != "output_hc" && name != "blk.48.nextn.hc_head" {
		inject = q.matrix(name + "_inject")
	}
	size := len(res) / 4
	out := make(vector, size+inject.Rows)
	if q.err == nil {
		q.err = s.gpu.FlashNextMix(q.matrix(name+"_down"), q.matrix(name+"_up"), inject, x, out)
	}
	return out[:size], out[size:]
}

// Next consumes a nonempty prompt or continuation.
func (s *FlashNextSession) Next(reset bool, ids []int) (int, error) {
	q := s.seq
	if s.w.file == nil || (s.draft != nil && s.draft.w.file == nil) || len(ids) == 0 {
		return 0, errors.New("closed Flash-Next weights or empty input")
	}
	pos := q.pos
	if reset {
		pos = 0
	}
	if len(ids) > s.capacity-pos {
		return 0, errors.New("Flash-Next context exceeded")
	}
	for _, id := range ids {
		if id < 0 || id >= len(s.w.file.tokens) {
			return 0, fmt.Errorf("invalid token %d", id)
		}
	}
	if reset || q.pos == 0 && q.err == nil {
		q.pos, q.err = 0, nil
		q.prev = [2]uint64{248044, 248044}
		clear(q.pleHistory)
		s.pleOnGPU = false
		for i := range s.attn {
			a := &s.attn[i]
			a.k, a.v = a.k[:0], a.v[:0]
		}
	}
	if q.err != nil {
		return 0, q.err
	}
	if s.draft != nil {
		s.draft.ids = nil
		s.draft.hiddenGPU = false
		s.draft.draftInGPU = false
		if reset {
			s.draft.pos = 0
			s.draft.resetDepth()
			s.draft.resetHistory(ids)
		}
	}
	// Fast path: single-token decode via unified 48-layer HIP Graph (1 launch + 1 sync!).
	if len(ids) == 1 && s.engine != nil && s.engine.CanGraph(q.pos, 1) {
		emb, ple := s.prepGraphInputs(ids)
		s.syncPLEToGPU()
		var out [1]int
		if err := s.engine.DecodeGraph(q.pos, false, emb, ple, out[:]); err != nil {
			q.err = err
			return 0, err
		}
		q.pos++
		first := out[0]
		if reset && s.draft != nil {
			s.draft.hiddenGPU = true
			s.draft.hidden = nil
			s.draft.ids = append(s.draft.ids, first)
			s.draft.history = append(s.draft.history, first)
		}
		return first, nil
	}
	if err := s.syncPLEToHost(); err != nil {
		q.err = err
		return 0, err
	}
	var res vector
	for len(ids) > 0 {
		n := 1
		if s.spans[0] != nil && !q.SerialPrefill {
			n = min(len(ids), compute.FlashNextBatch)
		}
		// MTP needs every target hidden row for shifted draft embeddings.
		s.verify[1].KVOnly = n < len(ids) && s.draft == nil
		res = s.step(ids[:n])
		s.verify[1].KVOnly = false
		if q.err != nil {
			return 0, q.err
		}
		q.pos += n
		if d := s.draft; reset && d != nil {
			// Consume shifted embeddings while this tile is resident. Only
			// its last row needs the first token from the following tile.
			d.hidden = res
			if n < len(ids) {
				d.ids = ids[1 : n+1]
				_, q.err = s.forecast(true)
				d.ids = nil
				if q.err != nil {
					return 0, q.err
				}
			} else {
				d.ids = append([]int(nil), ids[1:]...)
			}
		}
		ids = ids[n:]
	}
	x, _ := s.mix("output_hc", res[len(res)-streams*flashWidth:])
	if q.err != nil {
		return 0, q.err
	}
	first, err := s.gpu.Greedy(q.matrix("output"), x)
	if err == nil && reset && s.draft != nil {
		s.draft.ids = append(s.draft.ids, first)
		s.draft.history = append(s.draft.history, first)
	}
	return first, err
}

// Flash-Next PLE lookups are independent of the first transformer layer.
// Each worker starts with the same two IDs it would see in a serial scan.
func (s *FlashNextSession) prepGraphInputs(ids []int) (emb, ple vector) {
	q := s.seq
	n := len(ids)
	if cap(s.embBuf) < n*flashWidth {
		s.embBuf = make(vector, compute.FlashNextVerifyRows*flashWidth)
		s.pleBuf = make(vector, compute.FlashNextVerifyRows*flashWidth)
	}
	emb = s.embBuf[:n*flashWidth]
	ple = s.pleBuf[:n*flashWidth]
	table := q.tensors["token_embd.weight"]
	for t, id := range ids {
		unpack(table.kind, table.data[id*table.stride:(id+1)*table.stride], emb[t*flashWidth:(t+1)*flashWidth])
	}
	q.prev = q.gatherPLE(ids, ple, nil, q.prev)
	return emb, ple
}

func (s *FlashNextSession) syncPLEToGPU() {
	if s.pleOnGPU || s.engine == nil {
		return
	}
	const wide = streams * flashWidth
	if len(s.seq.pleHistory) != 9*wide {
		s.seq.pleHistory = make(vector, 9*wide)
	}
	s.engine.SyncPLEFromHost(s.seq.pleHistory)
	s.pleOnGPU = true
}

func (s *FlashNextSession) syncPLEToHost() error {
	if !s.pleOnGPU || s.engine == nil {
		return nil
	}
	const wide = streams * flashWidth
	if len(s.seq.pleHistory) != 9*wide {
		s.seq.pleHistory = make(vector, 9*wide)
	}
	if err := s.engine.SyncPLEToHost(s.seq.pleHistory); err != nil {
		return err
	}
	s.pleOnGPU = false
	return nil
}

func (q *session) flashPLEInput(ids []int, dst vector) [2]uint64 {
	workers := min(8, runtime.GOMAXPROCS(0), len(ids)/64)
	if workers < 2 {
		return q.gatherPLE(ids, dst, nil, q.prev)
	}
	var wg sync.WaitGroup
	var last [2]uint64
	for i := range workers {
		lo, hi := i*len(ids)/workers, (i+1)*len(ids)/workers
		prev := q.prev
		if lo != 0 {
			prev = pleNext(pleNext(prev, ids[lo-2]), ids[lo-1])
		}
		wg.Go(func() {
			end := q.gatherPLE(ids[lo:hi], dst[lo*flashWidth:hi*flashWidth], nil, prev)
			if hi == len(ids) {
				last = end
			}
		})
	}
	wg.Wait()
	return last
}

func (s *FlashNextSession) step(ids []int) vector {
	q := s.seq
	const wide = streams * flashWidth
	var res vector
	if len(ids) >= 64 && s.spans[0] != nil {
		if device, ok := s.gpu.(interface{ FlashNextResidual(int) ([]float32, error) }); ok {
			res, q.err = device.FlashNextResidual(len(ids))
			if q.err != nil {
				return nil
			}
		}
	}
	borrowed := res != nil
	if !borrowed {
		res = make(vector, len(ids)*wide)
	}
	table := q.tensors["token_embd.weight"]
	for t, id := range ids {
		row := res[t*wide : (t+1)*wide]
		if q.vision != nil && q.vision.embeddings[q.pos+t] != nil {
			copy(row[:flashWidth], q.vision.embeddings[q.pos+t])
		} else {
			unpack(table.kind, table.data[id*table.stride:(id+1)*table.stride], row[:flashWidth])
		}
		for i := 1; i < streams; i++ {
			copy(row[i*flashWidth:], row[:flashWidth])
		}
	}
	if s.spans[0] != nil {
		if len(ids) >= 128 && q.peers == nil && !q.recording {
			x := batchBuffer(&q.buffers.ple, len(ids)*flashWidth)
			var prev [2]uint64
			var wg sync.WaitGroup
			wg.Go(func() { prev = q.flashPLEInput(ids, x) })
			q.err = s.spans[0](q.pos, res)
			wg.Wait()
			if q.err != nil {
				return nil
			}
			q.prev = prev
			q.applyPLE(ids, res, nil, flashWidth, x, nil)
		} else {
			if q.err = s.spans[0](q.pos, res); q.err != nil {
				return nil
			}
			q.pleWidth(ids, res, nil, flashWidth)
		}
		if q.err == nil {
			q.err = s.spans[1](q.pos, res)
			// Draft projections reuse the workspace before all target
			// hidden rows have been consumed, even across prompt tiles.
			if borrowed && s.draft != nil && q.err == nil {
				hidden := batchBuffer(&q.buffers.embedding, len(res))
				copy(hidden, res)
				return hidden
			}
		}
		return res
	}
	for i := range s.gdn {
		if i == 1 {
			q.pleWidth(ids, res, nil, flashWidth)
		}
		if err := s.hostBlock(i, res); err != nil {
			q.err = err
			return nil
		}
	}
	return res
}

func (s *FlashNextSession) hostBlock(i int, res vector) error {
	q := s.seq
	p := fmt.Sprintf("blk.%d.", i)
	g := s.gdn[i]
	y := make(vector, flashWidth)
	x, inject := s.mix(p+"hc_attn", res)
	if q.err != nil {
		return q.err
	}
	if g != nil {
		q.err = g(q.pos == 0, x, y)
	} else {
		y = q.hostAttention(p, &s.attn[i/4], x, q.values(p+"attn_q_norm"), q.values(p+"attn_k_norm"), 1, 24)
	}
	if q.err != nil {
		return q.err
	}
	combineWidth(res, y, inject, flashWidth)
	x, inject = s.mix(p+"hc_ffn", res)
	if q.err != nil {
		return q.err
	}
	q.err = s.gpu.FlashNextMoE(q.expertWeights(p), q.matrix(p+"ffn_gate_inp"), x, y)
	if q.err != nil {
		return q.err
	}
	combineWidth(res, y, inject, flashWidth)
	return nil
}

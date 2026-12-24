package qwen4

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

type flashNextDevice interface {
	DraftToken(compute.PackedMatrix, []float32, int, []int) (int, float32, error)
	GreedyBatch(compute.PackedMatrix, []float32) ([]int, error)
	FlashNextSpan([]compute.FlashNextBlock, []float32, *compute.FlashNextVerify) (func(int, []float32) error, error)
}

type flashPredictor struct {
	w          *FlashNextMTP
	layer      *FlashNextSession
	device     flashNextDevice
	en, hn     vector
	pos        int
	ids        []int
	hidden     vector
	confidence float32
	proposed   int
	depth      int
	adaptive   bool
	full       bool
	history    []int // prompt followed by target-confirmed predictions
	lookup     gufoPolicy
}

// SetMTPDepth sets the candidate limit after EnableMTP. Zero selects
// adaptive depth. Neural drafts grow after two saturated, fully accepted
// rounds. Known continuations can use all remaining verification rows.
func (s *FlashNextSession) SetMTPDepth(depth int) error {
	d := s.draft
	if d == nil || depth < 0 || depth >= compute.FlashNextVerifyRows {
		return errors.New("Flash-Next MTP requires an active predictor and depth 0..7")
	}
	d.adaptive = depth == 0
	d.depth = depth
	d.resetDepth()
	return nil
}

func (d *flashPredictor) resetDepth() {
	d.full = false
	if d.adaptive {
		d.depth = 3
	}
}

func (d *flashPredictor) observe(accepted int) {
	if !d.adaptive {
		return
	}
	if accepted != d.proposed {
		d.resetDepth()
		return
	}
	if accepted != d.depth {
		d.full = false
		return
	}
	if d.full {
		d.depth = min(d.depth+2, compute.FlashNextVerifyRows-1)
		d.full = false
	} else {
		d.full = true
	}
}

// EnableMTP attaches the shared-head predictor before a fresh prompt.
// Its retained hidden rows and the draft KV have separate lifetimes.
func (s *FlashNextSession) EnableMTP(w *FlashNextMTP) error {
	device, ok := s.gpu.(flashNextDevice)
	if !ok || s.spans[0] == nil || s.draft != nil || w == nil || w.file == nil || s.w.file == nil {
		return errors.New("Flash-Next MTP requires a device session and open weights")
	}
	m := w.file
	var data [][]byte
	for _, v := range m.tensors {
		data = append(data, v.data)
	}
	if err := s.gpu.PreparePackedBatch(data); err != nil {
		return err
	}
	capacity := max(compute.QwenDenseContext, (s.capacity+3)&^3)
	angles := ropeTable(capacity)[:capacity*64]
	block := flashBlockWeights(m, 48)
	if capacity > compute.QwenDenseContext {
		block.Index = m.attentionIndexWeights("blk.48.", angles)
	}
	seq := &FlashNextSession{gpu: s.gpu, seq: &session{Model: &Model{gpu: s.gpu, tensors: m.tensors}}}
	run, err := device.FlashNextSpan([]compute.FlashNextBlock{block}, angles, &seq.verify[0])
	if err != nil {
		return err
	}
	seq.spans[0] = run
	s.draft = &flashPredictor{
		w: w, layer: seq, device: device, depth: 3,
		en: m.tensors["blk.48.nextn.enorm.weight"].values(),
		hn: m.tensors["blk.48.nextn.hnorm.weight"].values(),
	}
	return nil
}

// Pair a target hidden row with the following token's embedding. The
// last input of a prompt tile comes from the next tile or the target head.
func (s *FlashNextSession) forecast(kvOnly bool) (int, error) {
	d := s.draft
	const wide = 4 * flashWidth
	n := len(d.ids)
	if n == 0 || len(d.hidden) != n*wide {
		return 0, errors.New("missing Flash-Next prediction history")
	}
	q := d.layer.seq
	if d.pos == 0 {
		q.err = nil
	}
	embeddings := s.w.file.tensors["token_embd.weight"]
	var res vector
	for start := 0; start < n; {
		count := min(n-start, compute.MaxPrefillBatch/4)
		input := make(vector, 2*wide*count)
		for j, id := range d.ids[start : start+count] {
			emb := embeddings.row(id)
			norm(emb, d.en)
			h := d.hidden[(start+j)*wide : (start+j+1)*wide]
			norm(h, d.hn)
			for i := range 4 {
				off := (j*4 + i) * 2 * flashWidth
				copy(input[off:], emb)
				copy(input[off+flashWidth:], h[i*flashWidth:(i+1)*flashWidth])
			}
		}
		res = q.mat("blk.48.nextn.eh_proj", input)
		if q.err != nil {
			return 0, q.err
		}
		d.layer.verify[0].KVOnly = kvOnly || start+count < n
		err := d.layer.spans[0](d.pos, res)
		d.layer.verify[0].KVOnly = false
		if err != nil {
			return 0, err
		}
		d.pos += count
		start += count
	}
	if kvOnly {
		return 0, nil
	}
	x, _ := d.layer.mix("blk.48.nextn.hc_head", res[len(res)-wide:])
	if q.err != nil {
		return 0, q.err
	}
	d.hidden = res[len(res)-wide:]
	if d.depth == 1 {
		return s.gpu.Greedy(s.seq.matrix("output"), x)
	}
	id, prob, err := d.device.DraftToken(s.seq.matrix("output"), x, d.ids[n-1], nil)
	d.confidence = prob
	return id, err
}

func (d *flashPredictor) resetHistory(prompt []int) {
	d.history = append(d.history[:0], prompt...)
	d.lookup = gufoPolicy{requestStart: len(prompt)}
}

// Prefer a continuation from the prompt or confirmed output. Numbered
// fields can continue even when their digits have never appeared together.
func (d *flashPredictor) continuation(limit int, vocab []string) []int {
	d.lookup.copyStart = 0 // Numeric continuations have no history source.
	if limit < 3 || len(d.history) == 0 {
		return nil
	}
	answer := d.history[d.lookup.requestStart:]
	if ids := sequenceDraft(answer, limit, vocab); len(ids) != 0 {
		return ids
	}
	return d.lookup.lookup043(d.history, d.history[len(d.history)-1:], limit, 3)
}

// Manual limits apply to the whole chain. In adaptive mode a copied
// suffix needs no additional predictor passes.
func (d *flashPredictor) draftLimits(room int) (neural, copied int) {
	neural = min(d.depth, room)
	if d.adaptive {
		return neural, min(compute.FlashNextVerifyRows-1, room)
	}
	return neural, neural
}

// A neural guess can complete a match that was too short at the anchor.
// Only the confirmed history is indexed. The chain includes the anchor.
func (d *flashPredictor) extendDraft(chain []int, limit int) []int {
	last := chain[len(chain)-1]
	if last == 248044 || last == 248046 {
		return nil
	}
	return d.lookup.lookup043(d.history, chain, limit+1-len(chain), 1)
}

// StepMTP returns up to eight target-confirmed predictions. If the draft
// misses, discard its KV row and restore all 36 GDNs plus the PLE history.
func (s *FlashNextSession) StepMTP() ([]int, error) {
	d, q := s.draft, s.seq
	if d == nil || d.w.file == nil || s.w.file == nil || len(d.ids) == 0 || q.pos >= s.capacity || q.err != nil {
		return nil, errors.New("inactive or exhausted Flash-Next predictor")
	}
	d.proposed = 0
	token := d.ids[len(d.ids)-1]
	if q.pos+1 == s.capacity {
		next, err := s.Next(false, []int{token})
		if err != nil {
			return nil, err
		}
		return []int{next}, nil
	}
	if d.pos+len(d.ids) != q.pos {
		return nil, errors.New("misaligned prediction history")
	}
	limit, copyLimit := d.draftLimits(s.capacity - q.pos - 1)
	chain := []int{token}
	tail := d.continuation(copyLimit, s.w.file.tokens)
	if len(tail) != 0 {
		// The next neural prediction still needs the confirmed draft KV.
		// Skip the draft output projection and all speculative draft rows.
		if _, err := s.forecast(true); err != nil {
			return nil, err
		}
		chain = append(chain, tail...)
	}
	// A low-confidence guess still gets verified, but do not condition
	// further predictions on it. Always verify with the full target head.
	for len(tail) == 0 && len(chain) <= limit {
		guess, err := s.forecast(false)
		d.ids = nil
		if err != nil {
			return nil, err
		}
		chain = append(chain, guess)
		if tail = d.extendDraft(chain, copyLimit); len(tail) != 0 {
			chain = append(chain, tail...)
			break
		}
		if d.confidence < 0.90 || guess == 248044 || guess == 248046 {
			break
		}
		d.ids = []int{guess}
	}
	d.proposed = len(chain) - 1
	// Discard speculative predictor KV. Replay the confirmed hidden rows
	// from the target on the next call.
	d.pos = q.pos
	ids, err := s.verifyPrediction(chain...)
	if err == nil {
		accepted := len(ids) - 1
		if d.lookup.copyStart != 0 {
			// A rejection before the copied suffix accepts none of it.
			neural := d.proposed - len(tail)
			d.lookup.observeCopy(len(tail), max(0, accepted-neural))
		}
		d.observe(accepted)
	}
	return ids, err
}

func (s *FlashNextSession) verifyPrediction(chain ...int) ([]int, error) {
	const wide = 4 * flashWidth
	q, d := s.seq, s.draft
	n := len(chain)
	prev := q.prev
	// Keep displaced rows for any shorter prefix.
	saved := append(vector(nil), q.pleHistory[wide:n*wide]...)
	for i := range s.verify {
		s.verify[i].Active = true
	}
	res := s.step(chain)
	for i := range s.verify {
		s.verify[i].Active = false
	}
	if q.err != nil {
		return nil, q.err
	}
	rows, _ := s.mix("output_hc", res)
	if q.err != nil {
		return nil, q.err
	}
	ids, err := d.device.GreedyBatch(q.matrix("output"), rows)
	if err != nil {
		q.err = err
		return nil, err
	}
	keep := 1
	for keep < n && ids[keep-1] == chain[keep] {
		keep++
	}
	if keep < n {
		ids = ids[:keep]
		for j := range s.verify {
			if err := s.verify[j].Rewind(keep); err != nil {
				q.err = err
				return nil, err
			}
		}
		q.restoreFlashPLE(saved, prev, chain[:keep])
	}
	q.pos += len(ids)
	d.hidden = res[:len(ids)*wide]
	d.ids = append(d.ids[:0], ids...)
	d.history = append(d.history, ids...)
	return ids, nil
}

// Each input shifts out one row. The first is always consumed, so saved
// contains old rows 1..n-1. Put back only the rows displaced by rejected
// inputs and replay the confirmed token IDs for the next hash lookup.
func (q *session) restoreFlashPLE(saved vector, prev [2]uint64, kept []int) {
	const wide = 4 * flashWidth
	restore := saved[(len(kept)-1)*wide:]
	copy(q.pleHistory[len(restore):], q.pleHistory)
	copy(q.pleHistory, restore)
	q.prev = prev
	for _, token := range kept {
		q.prev = [2]uint64{uint64(token), q.prev[0]}
		if token == 248044 {
			q.prev[1] = 248044
		}
	}
}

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

// For wide-vocabulary drafts at depth seven, allow a moderate first
// guess but limit the uncertainty accumulated over the entire chain.
func (d *flashPredictor) cumulativeDraft() bool {
	return d.depth == compute.FlashNextVerifyRows-1 && !d.adaptive &&
		compute.FlashNextWideDraft(d.history[d.lookup.requestStart:])
}

func continueFlashDraft(cumulative bool, prob, product float32) bool {
	if cumulative {
		return product >= 0.65
	}
	return prob >= 0.75
}

// Relative cycle costs for 0..7 drafted tokens on single-session decode
// (31.5 ms base + ~4.4 ms/draft+verify token, calibrated to measured depth=1..7).
var flashMtpCycleCosts = [8]float32{
	31.5, 36.2, 40.9, 45.6, 50.3, 55.0, 59.5, 63.8,
}

type flashMtpController struct {
	successes  [7]float32
	failures   [7]float32
	explored   int
	probeDepth int
	probeDelay int
	failedMask uint32
}

func (c *flashMtpController) reset() {
	for i := range c.successes {
		c.successes[i] = 1.5
		c.failures[i] = 0.5
	}
	c.explored = 0
	c.probeDepth = 0
	c.probeDelay = 0
	c.failedMask = 0
}

func (c *flashMtpController) prob(depth int) float32 {
	return c.successes[depth] / (c.successes[depth] + c.failures[depth])
}

func (c *flashMtpController) bestLength(cap int) int {
	survival := float32(1.0)
	expected := float32(1.0)
	bestScore := float32(1.0)
	best := 0
	for length := 1; length <= cap; length++ {
		survival *= c.prob(length - 1)
		expected += survival
		cost := flashMtpCycleCosts[length] / flashMtpCycleCosts[0]
		if score := expected / cost; score > bestScore {
			bestScore = score
			best = length
		}
	}
	return best
}

func (c *flashMtpController) choose(cap int) int {
	if cap <= 0 {
		return 0
	}
	if cap > 7 {
		cap = 7
	}
	return min(cap, max(1, max(c.bestLength(cap), c.probeDepth)))
}

func (c *flashMtpController) observe(accepted, drafted int) {
	if drafted <= 0 {
		return
	}
	if drafted > 7 {
		drafted = 7
	}
	if accepted > drafted {
		accepted = drafted
	}
	observed := accepted
	if accepted < drafted {
		observed++
	}
	for d := 0; d < observed; d++ {
		sInc, fInc := float32(0), float32(0)
		if d < accepted {
			sInc = 1
		}
		if d == accepted {
			fInc = 1
		}
		c.successes[d] = 0.75*c.successes[d] + sInc
		c.failures[d] = 0.75*c.failures[d] + fInc
	}
	// Gently revert unobserved deeper slots toward the prior on early rejection
	// so regime shifts narrow depth promptly instead of staying pinned at 7.
	for d := observed; d < 7; d++ {
		c.successes[d] = 0.85*c.successes[d] + 0.15*1.5
		c.failures[d] = 0.85*c.failures[d] + 0.15*0.5
	}
	c.probeDepth = 0
	if accepted == drafted && drafted < 7 {
		if drafted >= c.explored || c.probeDelay == 0 {
			c.probeDepth = min(2*drafted, 7)
			c.probeDelay = 16
		} else {
			c.probeDelay--
		}
	}
	if observed > c.explored {
		c.explored = observed
	}
	if accepted < drafted {
		c.failedMask |= 1 << accepted
	}
}

type flashPredictor struct {
	w          *FlashNextMTP
	layer      *FlashNextSession
	device     flashNextDevice
	en, hn     vector
	pos        int
	ids        []int
	hidden     vector
	hiddenGPU  bool
	draftInGPU bool
	embBuf     vector
	confidence float32
	proposed   int
	depth      int
	adaptive   bool
	ctrl       flashMtpController
	history    []int // prompt followed by target-confirmed predictions
	lookup     gufoPolicy
}

// SetMTPDepth sets the candidate limit after EnableMTP. Zero selects
// cost-aware adaptive depth up to 7.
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
	d.ctrl.reset()
	if d.adaptive {
		d.depth = d.ctrl.choose(compute.FlashNextVerifyRows - 1)
	}
}

func (d *flashPredictor) observe(accepted, neuralDrafted int) {
	if !d.adaptive {
		return
	}
	d.ctrl.observe(accepted, neuralDrafted)
	d.depth = d.ctrl.choose(compute.FlashNextVerifyRows - 1)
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
	var run func(int, []float32) error
	var err error
	if s.engine != nil {
		run, err = s.engine.EnableDraft(compute.FlashNextDraftConfig{
			Block:      block,
			Angles:     angles,
			EHProj:     m.matrix("blk.48.nextn.eh_proj"),
			ENorm:      m.tensors["blk.48.nextn.enorm.weight"].data,
			HNorm:      m.tensors["blk.48.nextn.hnorm.weight"].data,
			HeadNorm:   m.tensors["blk.48.nextn.hc_head_norm.weight"].data,
			HeadDown:   m.matrix("blk.48.nextn.hc_head_down"),
			HeadUp:     m.matrix("blk.48.nextn.hc_head_up"),
			OutputHead: s.seq.matrix("output"),
		}, &seq.verify[0])
	} else {
		run, err = device.FlashNextSpan([]compute.FlashNextBlock{block}, angles, &seq.verify[0])
	}
	if err != nil {
		return err
	}
	seq.spans[0] = run
	s.draft = &flashPredictor{
		w: w, layer: seq, device: device, depth: 3,
		en: m.tensors["blk.48.nextn.enorm.weight"].values(),
		hn: m.tensors["blk.48.nextn.hnorm.weight"].values(),
	}
	s.draft.ctrl.reset()
	return nil
}

// Pair a target hidden row with the following token's embedding. The
// last input of a prompt tile comes from the next tile or the target head.
func (s *FlashNextSession) forecast(kvOnly bool) (int, error) {
	d := s.draft
	const wide = 4 * flashWidth
	n := len(d.ids)
	if n == 0 {
		return 0, errors.New("missing Flash-Next prediction history")
	}
	recent := d.history[d.lookup.requestStart:]
	// Fast path: single-sync GPU draft reading trunkHidden/draftHidden directly from VRAM
	// and scoring via 2-bit sketch + Q4_K rescore (~0.95 ms/draft vs ~3.5 ms)!
	if s.engine != nil && any(d.device) == any(s.gpu) && (d.hiddenGPU || d.draftInGPU) && s.engine.CanDraft(d.pos, n) {
		if cap(d.embBuf) < n*flashWidth {
			d.embBuf = make(vector, compute.FlashNextVerifyRows*flashWidth)
		}
		emb := d.embBuf[:n*flashWidth]
		table := s.w.file.tensors["token_embd.weight"]
		for j, id := range d.ids {
			unpack(table.kind, table.data[id*table.stride:(id+1)*table.stride], emb[j*flashWidth:(j+1)*flashWidth])
			s.seq.draftEmbedding(d.pos+j, emb[j*flashWidth:])
		}
		useTrunk := d.hiddenGPU
		fullHead := !kvOnly && d.depth == 1 && !d.adaptive
		id, prob, err := s.engine.DraftStep(d.pos, useTrunk, kvOnly, d.ids[n-1], recent, emb, fullHead)
		if err != nil {
			return 0, err
		}
		d.pos += n
		d.hiddenGPU = false
		d.draftInGPU = !kvOnly
		if !kvOnly && !fullHead {
			d.confidence = prob
		}
		return id, nil
	}
	if d.hiddenGPU && s.engine != nil {
		if cap(d.hidden) < n*wide {
			d.hidden = make(vector, compute.FlashNextVerifyRows*wide)
		}
		d.hidden = d.hidden[:n*wide]
		if err := s.engine.ReadTrunkHidden(d.hidden); err != nil {
			return 0, err
		}
		d.hiddenGPU = false
	}
	d.draftInGPU = false
	if len(d.hidden) != n*wide {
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
			s.seq.draftEmbedding(d.pos+j, emb)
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
	id, prob, err := d.device.DraftToken(s.seq.matrix("output"), x, d.ids[n-1], recent)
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
	cumulative := d.cumulativeDraft()
	product := float32(1)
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
		product *= d.confidence
		if !continueFlashDraft(cumulative, d.confidence, product) || guess == 248044 || guess == 248046 {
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
		neural := d.proposed - len(tail)
		if d.lookup.copyStart != 0 {
			// A rejection before the copied suffix accepts none of it.
			d.lookup.observeCopy(len(tail), max(0, accepted-neural))
		}
		d.observe(min(accepted, neural), neural)
	}
	return ids, err
}

func (s *FlashNextSession) verifyPrediction(chain ...int) ([]int, error) {
	const wide = 4 * flashWidth
	q, d := s.seq, s.draft
	n := len(chain)
	prev := q.prev
	if s.engine != nil && s.engine.CanGraph(q.pos, n) {
		emb, ple := s.prepGraphInputs(chain)
		s.syncPLEToGPU()
		ids := make([]int, n)
		if err := s.engine.DecodeGraph(q.pos, true, emb, ple, ids); err != nil {
			q.err = err
			return nil, err
		}
		keep := 1
		for keep < n && ids[keep-1] == chain[keep] {
			keep++
		}
		if keep < n {
			ids = ids[:keep]
			if err := s.engine.RewindGraph(keep); err != nil {
				q.err = err
				return nil, err
			}
			q.prev = prev
			for _, token := range chain[:keep] {
				q.prev = [2]uint64{uint64(token), q.prev[0]}
				if token == 248044 {
					q.prev[1] = 248044
				}
			}
		}
		q.pos += len(ids)
		d.hiddenGPU = true
		d.draftInGPU = false
		d.ids = append(d.ids[:0], ids...)
		d.history = append(d.history, ids...)
		return ids, nil
	}
	if err := s.syncPLEToHost(); err != nil {
		q.err = err
		return nil, err
	}
	d.hiddenGPU = false
	d.draftInGPU = false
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

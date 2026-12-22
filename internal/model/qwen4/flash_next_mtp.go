package qwen4

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

type flashNextDevice interface {
	GreedyBatch(compute.PackedMatrix, []float32) ([]int, error)
	FlashNextSpan([]compute.FlashNextBlock, []float32, *compute.FlashNextVerify) (func(int, []float32) error, error)
}

type flashPredictor struct {
	w      *FlashNextMTP
	layer  *FlashNextSession
	device flashNextDevice
	en, hn vector
	pos    int
	ids    []int
	hidden vector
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
	run, err := device.FlashNextSpan([]compute.FlashNextBlock{block}, angles, nil)
	if err != nil {
		return err
	}
	seq := &FlashNextSession{gpu: s.gpu, seq: &session{Model: &Model{gpu: s.gpu, tensors: m.tensors}}}
	seq.spans[0] = run
	s.draft = &flashPredictor{
		w: w, layer: seq, device: device,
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
	if n == 0 || len(d.hidden) != n*wide || d.pos+n != s.seq.pos {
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
		if err := d.layer.spans[0](d.pos, res); err != nil {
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
	return s.gpu.Greedy(s.seq.matrix("output"), x)
}

// StepMTP returns one or two target-confirmed predictions. If the draft
// misses, discard its KV row and restore all 36 GDNs plus the PLE history.
func (s *FlashNextSession) StepMTP() ([]int, error) {
	d, q := s.draft, s.seq
	if d == nil || d.w.file == nil || s.w.file == nil || len(d.ids) == 0 || q.pos >= s.capacity || q.err != nil {
		return nil, errors.New("inactive or exhausted Flash-Next predictor")
	}
	token := d.ids[len(d.ids)-1]
	if q.pos+1 == s.capacity {
		next, err := s.Next(false, []int{token})
		if err != nil {
			return nil, err
		}
		return []int{next}, nil
	}
	guess, err := s.forecast(false)
	d.ids = nil
	if err != nil {
		return nil, err
	}
	return s.verifyPrediction(token, guess)
}

func (s *FlashNextSession) verifyPrediction(token, guess int) ([]int, error) {
	const wide = 4 * flashWidth
	q, d := s.seq, s.draft
	prev := q.prev
	// Two appended rows displace two old rows. Keep the second displaced
	// row to reconstruct the nine-row window after a rejection.
	saved := append(vector(nil), q.pleHistory[wide:2*wide]...)
	for i := range s.verify {
		s.verify[i].Pair = true
	}
	res := s.step([]int{token, guess})
	for i := range s.verify {
		s.verify[i].Pair = false
	}
	if q.err != nil {
		return nil, q.err
	}
	rows := make(vector, 0, 2*flashWidth)
	for i := range 2 {
		x, _ := s.mix("output_hc", res[i*wide:(i+1)*wide])
		if q.err != nil {
			return nil, q.err
		}
		rows = append(rows, x...)
	}
	ids, err := d.device.GreedyBatch(q.matrix("output"), rows)
	if err != nil {
		q.err = err
		return nil, err
	}
	if ids[0] != guess {
		ids = ids[:1]
		for j := range s.verify {
			if err := s.verify[j].Rewind(); err != nil {
				q.err = err
				return nil, err
			}
		}
		copy(q.pleHistory[wide:], q.pleHistory)
		copy(q.pleHistory, saved)
		q.prev = [2]uint64{uint64(token), prev[0]}
		if token == 248044 {
			q.prev[1] = 248044
		}
	}
	q.pos += len(ids)
	d.hidden = res[:len(ids)*wide]
	d.ids = append(d.ids[:0], ids...)
	return ids, nil
}

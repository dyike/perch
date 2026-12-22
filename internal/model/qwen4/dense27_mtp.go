package qwen4

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

const dense27Width = 5120

type denseDraft struct {
	gpu    compute.Dense27MTP
	en, hn []float32
	hidden []float32
	ids    []int
	pos    int
}

// PrefillMTP resets the sequence and returns the first target token.
// The predictor uses shifted tokens paired with pre-final-norm target states.
func (s *Dense27Session) PrefillMTP(ids []int) (int, error) {
	if len(ids) == 0 || len(ids) > s.capacity {
		return 0, fmt.Errorf("invalid dense prompt")
	}
	if s.draft == nil {
		gpu, ok := s.trunk.(compute.Dense27MTP)
		if !ok {
			return 0, fmt.Errorf("backend lacks dense MTP")
		}
		w := s.w
		f, err := w.FFN(64)
		if err != nil {
			return 0, err
		}
		const key = "blk.64.nextn."
		m := w.file
		if err := gpu.PrepareMTP(w.attentionWeights(64, s.capacity), f, m.matrix(key+"eh_proj"), m.tensors[key+"shared_head_norm.weight"].data); err != nil {
			return 0, err
		}
		s.draft = &denseDraft{gpu: gpu, en: m.tensors[key+"enorm.weight"].values(), hn: m.tensors[key+"hnorm.weight"].values()}
	}
	d := s.draft
	d.ids = nil
	// Shift across chunk boundaries with the real next prompt token.
	// Only the final chunk needs the target prediction as its last input.
	for pos := 0; ; pos += compute.MaxPrefillBatch {
		end := min(pos+compute.MaxPrefillBatch, len(ids))
		if err := s.embed(ids[pos:end]); err != nil {
			return 0, err
		}
		if cap(d.hidden) < len(s.buf) {
			d.hidden = make([]float32, len(s.buf))
		}
		d.hidden = d.hidden[:len(s.buf)]
		id, err := d.gpu.GreedyHidden(pos == 0, s.buf, d.hidden)
		if err != nil {
			return 0, err
		}
		if end == len(ids) {
			d.ids = append(append(make([]int, 0, end-pos), ids[pos+1:]...), id)
			d.pos = pos
			return id, nil
		}
		if _, _, err := s.predict(pos, ids[pos+1:end+1], d.hidden); err != nil {
			return 0, err
		}
	}
}

func (s *Dense27Session) predict(pos int, ids []int, hidden []float32) (int, []float32, error) {
	d := s.draft
	if err := s.embed(ids); err != nil {
		return 0, nil, err
	}
	mix := make([]float32, len(hidden)*2)
	for i := range ids {
		off := i * dense27Width
		row := mix[2*off : 2*off+2*dense27Width]
		copy(row, s.buf[off:off+dense27Width])
		copy(row[dense27Width:], hidden[off:off+dense27Width])
		norm(row[:dense27Width], d.en)
		norm(row[dense27Width:], d.hn)
	}
	h := make([]float32, dense27Width)
	id, err := d.gpu.Draft(pos, mix, h)
	return id, h, err
}

// StepMTP returns the target-confirmed prefix plus one target prediction.
// The caller stops at EOS. Input depth is the maximum number of guesses.
func (s *Dense27Session) StepMTP(depth int) ([]int, error) {
	d := s.draft
	if d == nil || len(d.ids) == 0 || depth < 1 || depth > 3 {
		return nil, fmt.Errorf("invalid dense MTP state or depth")
	}
	past := d.pos + len(d.ids)
	depth = min(depth, s.capacity-past-1)
	if depth == 0 {
		id, err := s.Next(false, d.ids[len(d.ids)-1:])
		if err != nil {
			return nil, err
		}
		return []int{id}, nil
	}
	if depth < 0 {
		return nil, fmt.Errorf("dense MTP context exhausted")
	}
	ids, h, pos := d.ids, d.hidden, d.pos
	d.ids = nil
	chain := []int{ids[len(ids)-1]}
	for range depth {
		id, next, err := s.predict(pos, ids, h)
		if err != nil {
			return nil, err
		}
		chain = append(chain, id)
		pos += len(ids)
		ids, h = []int{id}, next
	}
	if err := s.embed(chain); err != nil {
		return nil, err
	}
	hidden := make([]float32, len(s.buf))
	out, err := d.gpu.Verify(s.buf, hidden, chain[1:])
	if err != nil {
		return nil, err
	}
	d.pos = past
	d.ids = append([]int(nil), out...)
	d.hidden = hidden[:len(out)*dense27Width]
	return out, nil
}

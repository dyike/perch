package qwen4

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"

	"github.com/dyike/perch/internal/compute"
)

type Dense27Backend interface {
	NewDenseTrunk(compute.Dense27Source, int, []byte, compute.PackedMatrix) (compute.Dense27Trunk, error)
}

// Dense27Session runs greedy text inference. Keep the weights and backend
// alive until the last call. The backend releases the sequence on Close.
type Dense27Session struct {
	w         *Dense27Weights
	capacity  int
	draft     *denseDraft
	trunk     compute.Dense27Trunk
	embedding compute.PackedMatrix
	buf       []float32
}

func (w *Dense27Weights) NewSession(p Dense27Backend, capacity int) (*Dense27Session, error) {
	if w.file == nil {
		return nil, errors.New("closed dense weights")
	}
	m := w.file
	trunk, err := p.NewDenseTrunk(w, capacity, m.tensors["output_norm.weight"].data, m.matrix("output"))
	if err != nil {
		return nil, err
	}
	return &Dense27Session{w: w, capacity: capacity, trunk: trunk, embedding: m.matrix("token_embd")}, nil
}

// Next consumes one batch of at most MaxPrefillBatch tokens.
func (s *Dense27Session) Next(reset bool, ids []int) (int, error) {
	if s.draft != nil {
		s.draft.ids = nil
	}
	if err := s.embed(ids); err != nil {
		return 0, err
	}
	return s.trunk.Greedy(reset, s.buf)
}

func (s *Dense27Session) embed(ids []int) error {
	return s.prepareInput(ids, nil)
}

// A draft row concatenates the normalized embedding and target state.
// Write both directly into the session buffer, preserving per-row arithmetic.
func (s *Dense27Session) prepareInput(ids []int, hidden []float32) error {
	if len(ids) == 0 || len(ids) > compute.MaxPrefillBatch {
		return errors.New("invalid token batch")
	}
	e := s.embedding
	width := e.Cols
	if hidden != nil {
		if len(hidden) != len(ids)*width || s.draft == nil {
			return errors.New("invalid draft input")
		}
		width *= 2
	}
	for _, id := range ids {
		if id < 0 || id >= e.Rows {
			return fmt.Errorf("invalid token %d", id)
		}
	}
	size := len(ids) * width
	if cap(s.buf) < size {
		s.buf = make([]float32, size)
	}
	s.buf = s.buf[:size]
	stride := rowBytes(e.Kind, e.Cols)
	fill := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := s.buf[i*width : (i+1)*width]
			unpack(e.Kind, e.Data[ids[i]*stride:], row[:e.Cols])
			if hidden != nil {
				copy(row[e.Cols:], hidden[i*e.Cols:(i+1)*e.Cols])
				norm(row[:e.Cols], s.draft.en)
				norm(row[e.Cols:], s.draft.hn)
			}
		}
	}
	workers := min(12, runtime.GOMAXPROCS(0), len(ids)/64)
	if workers < 2 {
		fill(0, len(ids))
		return nil
	}
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() { fill(i*len(ids)/workers, (i+1)*len(ids)/workers) })
	}
	wg.Wait()
	return nil
}

// UserPrompt formats a single user turn with thinking disabled.
func (w *Dense27Weights) UserPrompt(text string) ([]int, error) {
	if w.file == nil || text == "" {
		return nil, errors.New("closed dense weights or empty prompt")
	}
	return w.file.userPromptNoThinking(text)
}

func (m *Model) userPromptNoThinking(text string) ([]int, error) {
	user, err := m.Encode("user\n" + text)
	if err != nil {
		return nil, err
	}
	nl, err := m.Prompt("\n")
	if err != nil {
		return nil, err
	}
	blank, err := m.Prompt("\n\n")
	if err != nil {
		return nil, err
	}
	assistant, err := m.Encode("assistant\n")
	if err != nil {
		return nil, err
	}
	start, end := slices.Index(m.tokens, "<|im_start|>"), slices.Index(m.tokens, "<|im_end|>")
	think, done := slices.Index(m.tokens, "<think>"), slices.Index(m.tokens, "</think>")
	if min(start, end, think, done) < 0 {
		return nil, errors.New("missing dense chat control tokens")
	}
	ids := append([]int{start}, user...)
	ids = append(ids, end, nl, start)
	ids = append(ids, assistant...)
	return append(ids, think, blank, done, blank), nil
}

func (w *Dense27Weights) Decode(ids []int) string { return w.file.Decode(ids) }

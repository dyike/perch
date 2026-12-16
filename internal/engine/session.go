// Package engine owns the generation loop and its per-request state.
package engine

import (
	"fmt"

	"github.com/dyike/perch/internal/model"
	"github.com/dyike/perch/internal/tokenizer"
)

type Session struct {
	model  model.Predictor
	cached *model.Transformer
	cache  model.KVCache
	vocab  tokenizer.Vocabulary
	prefix []int
	logits []float32
}

func NewSession(m model.Predictor, vocab tokenizer.Vocabulary, prompt string, useKVCache bool) (*Session, error) {
	if prompt == "" {
		return nil, fmt.Errorf("prompt must contain at least one character")
	}
	var prefix []int
	for _, r := range prompt {
		id, ok := vocab.ID(r)
		if !ok {
			return nil, fmt.Errorf("character %q is outside the model vocabulary %q", r, vocab)
		}
		prefix = append(prefix, id)
	}
	s := &Session{model: m, prefix: prefix, vocab: vocab, logits: make([]float32, len(vocab))}
	if t, ok := m.(model.Transformer); ok && useKVCache {
		s.cached = &t
	}
	return s, nil
}

func (s *Session) Next() (byte, []float32, error) {
	if s.cached != nil {
		if err := s.cached.ForwardCached(&s.cache, s.prefix, s.logits); err != nil {
			return 0, nil, err
		}
		s.prefix = s.prefix[:0]
	} else {
		if err := s.model.Forward(s.prefix, s.logits); err != nil {
			return 0, nil, err
		}
	}
	best := 0
	for i, score := range s.logits {
		if score > s.logits[best] {
			best = i
		}
	}
	s.prefix = append(s.prefix, best)
	return s.vocab[best], s.logits, nil
}

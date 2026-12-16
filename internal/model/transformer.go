package model

import (
	"math"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/weights"
)

// Transformer is a teaching decoder with one attention head, residuals and
// a ReLU feed-forward block. All hidden vectors have two components.
type Transformer struct {
	Weights *weights.Transformer
	Backend compute.Backend
}

// Forward computes only the final position. In a single layer its keys and
// values depend directly on token embeddings, so earlier outputs aren't needed.
func (m Transformer) Forward(prefix []int, logits []float32) error {
	var scratch KVCache
	return m.ForwardCached(&scratch, prefix, logits)
}

// KVCache stores projected keys and values in sequence order for one session.
type KVCache struct{ entries []kvPair }
type kvPair struct{ key, value [weights.Width]float32 }

// ForwardCached appends a nonempty suffix and computes logits for its final token.
// The first call takes the prompt; subsequent calls take only newly added tokens.
func (m Transformer) ForwardCached(cache *KVCache, suffix []int, logits []float32) error {
	// Commit appended entries only after all projections succeed.
	pending := *cache
	const d = weights.Width
	w := m.Weights
	var last []float32
	for _, id := range suffix {
		last = w.Embedding[id*d : (id+1)*d]
		var pair kvPair
		if err := m.Backend.MatVec(pair.key[:], w.Key, last); err != nil {
			return err
		}
		if err := m.Backend.MatVec(pair.value[:], w.Value, last); err != nil {
			return err
		}
		pending.entries = append(pending.entries, pair)
	}
	var query, hidden, up, down [d]float32
	if err := m.Backend.MatVec(query[:], w.Query, last); err != nil {
		return err
	}
	scores := make([]float64, len(pending.entries))
	peak := math.Inf(-1)
	for pos, pair := range pending.entries {
		var dot float64
		for j := range query {
			dot += float64(query[j]) * float64(pair.key[j])
		}
		scores[pos] = dot / math.Sqrt(d)
		peak = max(peak, scores[pos])
	}
	var total float64
	for i, s := range scores {
		scores[i] = math.Exp(s - peak)
		total += scores[i]
	}
	copy(hidden[:], last)
	for pos, pair := range pending.entries {
		for j := range hidden {
			hidden[j] += float32(scores[pos]/total) * pair.value[j]
		}
	}

	if err := m.Backend.MatVec(up[:], w.Up, hidden[:]); err != nil {
		return err
	}
	for j := range up {
		up[j] = max(0, up[j])
	}
	if err := m.Backend.MatVec(down[:], w.Down, up[:]); err != nil {
		return err
	}
	for j := range hidden {
		hidden[j] += down[j]
	}
	if err := m.Backend.MatVec(logits, w.Output, hidden[:]); err != nil {
		return err
	}
	*cache = pending
	return nil
}

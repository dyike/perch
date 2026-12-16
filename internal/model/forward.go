// Package model implements the demo bigram model. Each column holds the
// next-token logits for one input token, in vocabulary order.
package model

import (
	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/weights"
)

type Predictor interface {
	Forward(prefix []int, logits []float32) error
}

type Bigram struct {
	Weights *weights.File
	Backend compute.Backend
}

func (m Bigram) Forward(prefix []int, logits []float32) error {
	input := make([]float32, len(logits))
	id := prefix[len(prefix)-1]
	input[id] = 1
	return m.Backend.MatVec(logits, m.Weights.Matrix, input)
}

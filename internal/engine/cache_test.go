package engine

import (
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
	"github.com/dyike/perch/internal/model"
	"github.com/dyike/perch/internal/weights"
)

type countingCPU struct {
	cpu.Backend
	weights      *weights.Transformer
	keys, values int
}

func (b *countingCPU) MatVec(dst, matrix, vector []float32) error {
	switch &matrix[0] {
	case &b.weights.Key[0]:
		b.keys++
	case &b.weights.Value[0]:
		b.values++
	}
	return b.Backend.MatVec(dst, matrix, vector)
}

func TestKVCache(t *testing.T) {
	f, err := weights.Load("../../examples/attention/model.json")
	if err != nil {
		t.Fatal(err)
	}
	backend := &countingCPU{weights: f.Transformer}
	m := model.Transformer{Weights: f.Transformer, Backend: backend}
	// Interleave two sessions sharing model weights; each history is private.
	var cached, reference []*Session
	for _, prompt := range []string{"ac", "bc"} {
		for _, enabled := range []bool{true, false} {
			s, err := NewSession(m, f.Vocabulary, prompt, enabled)
			if err != nil {
				t.Fatal(err)
			}
			if enabled {
				cached = append(cached, s)
			} else {
				reference = append(reference, s)
			}
		}
	}
	for step := range 3 {
		for i, s := range cached {
			backend.keys, backend.values = 0, 0
			token, scores, err := s.Next()
			if err != nil {
				t.Fatal(err)
			}
			want := 1
			if step == 0 {
				want = 2
			}
			if backend.keys != want || backend.values != want {
				t.Fatalf("step %d cached K/V counts %d/%d, want %d each", step, backend.keys, backend.values, want)
			}
			backend.keys, backend.values = 0, 0
			other, expected, err := reference[i].Next()
			if err != nil {
				t.Fatal(err)
			}
			if backend.keys != 2+step || backend.values != 2+step {
				t.Fatal("unexpected full-prefix projection count")
			}
			if token != other || !slices.Equal(scores, expected) {
				t.Fatalf("step %d: got %c %v, reference %c %v", step, token, scores, other, expected)
			}
			if i == 0 {
				t.Logf("step %d: projected positions cached=%d full=%d; logits=%v", step+1, want, backend.keys, scores)
			}
		}
	}
}

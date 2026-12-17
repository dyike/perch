package qwen4

import (
	"fmt"
	"math"
	"time"
)

type Result struct {
	IDs           []int
	Text          string
	First, Decode time.Duration
}

func (m *Model) Run(prompt, count int) (Result, error) {
	if m.gpu == nil || count < 1 || count > MaxContext || prompt < 0 || prompt >= len(m.tokens) {
		return Result{}, fmt.Errorf("invalid prompt, length or missing GPU")
	}
	start := time.Now()
	s := m.newSession()
	id := prompt
	var result Result
	var first time.Time
	for i := range count {
		logits := s.step(id)
		if s.err != nil {
			return Result{}, s.err
		}
		id = 0
		for j, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return Result{}, fmt.Errorf("invalid logit %d", j)
			}
			if v > logits[id] {
				id = j
			}
		}
		result.IDs = append(result.IDs, id)
		if i == 0 {
			first = time.Now()
			result.First = first.Sub(start)
		}
		if id == 248046 || id == 248044 {
			break
		}
	}
	result.Decode = time.Since(first)
	result.Text = m.Decode(result.IDs)
	return result, nil
}

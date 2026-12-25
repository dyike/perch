package qwen4

import (
	"errors"
	"time"
)

func (s *FlashNextSession) ChatIDs(messages []Message) ([]int, error) {
	if s.w.file == nil {
		return nil, errors.New("closed Flash-Next weights")
	}
	return s.w.file.chatNoThinking(messages)
}

// Each turn starts from its supplied history. Only target-verified tokens
// reach the caller, even when a verification batch crosses the output limit.
func (s *FlashNextSession) Generate(prompt []int, n int, emit func(string) error) (Result, error) {
	var r Result
	if n < 1 || n > s.capacity-len(prompt) {
		return r, errors.New("invalid Flash-Next generation length")
	}
	start := time.Now()
	first, err := s.Next(true, prompt)
	if err != nil {
		return r, err
	}
	decode := time.Now()
	r.First = decode.Sub(start)
	batch := []int{first}
	for {
		for _, id := range batch {
			if id == 248044 || id == 248046 {
				r.Stopped = true
				r.Decode = time.Since(decode)
				return r, nil
			}
			r.IDs = append(r.IDs, id)
			if emit != nil {
				if err := emit(s.w.Decode([]int{id})); err != nil {
					return r, err
				}
			}
			if len(r.IDs) == n {
				r.Decode = time.Since(decode)
				return r, nil
			}
		}
		if s.draft != nil {
			batch, err = s.StepMTP()
			if err == nil {
				r.Draft += s.draft.proposed
				r.Accepted += len(batch) - 1
			}
		} else {
			var id int
			id, err = s.Next(false, r.IDs[len(r.IDs)-1:])
			batch = []int{id}
		}
		if err != nil {
			return r, err
		}
	}
}

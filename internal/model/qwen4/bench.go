package qwen4

import (
	"fmt"
	"math"
	"time"

	"github.com/dyike/perch/internal/compute"
)

type Result struct {
	Stopped                bool
	IDs                    []int
	Text                   string
	Prefill, First, Decode time.Duration
	ServerDecode           time.Duration // 仅 Gufo 提供，包含首个 token 的选择。
	Draft, Accepted        int
}

func (m *Model) Run(prompt, count int) (Result, error) {
	return m.RunIDs([]int{prompt}, count)
}

// RunIDs 分批消费输入 token，同一会话接着生成。首次选词与输出投影在 GPU 上联合执行。
func (m *Model) RunIDs(prompt []int, count int) (Result, error) {
	return m.Generate(prompt, count, nil)
}

// Generate 每选出一个普通 token 就通知调用方。返回错误可提前中断解码。
func (m *Model) Generate(prompt []int, count int, emit func(string) error) (Result, error) {
	if m.gpu == nil || len(prompt) == 0 || len(prompt) > MaxContext || count < 1 || count > MaxContext-len(prompt)+1 {
		return Result{}, fmt.Errorf("invalid input/output length or missing GPU")
	}
	for _, id := range prompt {
		if id < 0 || id >= len(m.tokens) {
			return Result{}, fmt.Errorf("invalid token ID %d", id)
		}
	}
	start := time.Now()
	s := m.newSession()
	x := s.prefill(prompt)
	var id int
	var result Result
	var first time.Time
	for i := range count {
		if i > 0 {
			x = s.hidden(id)
		}
		if s.err != nil {
			return Result{}, s.err
		}
		var err error
		if m.ReadLogits {
			logits := s.mat("output", x)
			if s.err != nil {
				return Result{}, s.err
			}
			id, err = bestToken(logits)
		} else {
			id, err = m.gpu.Greedy(m.matrix("output"), x)
		}
		if err != nil {
			return Result{}, err
		}
		if i == 0 {
			result.Prefill = time.Since(start)
		}
		result.IDs = append(result.IDs, id)
		piece := m.Decode([]int{id})
		result.Text += piece
		if i == 0 {
			first = time.Now()
			result.First = first.Sub(start)
		}
		if id == 248046 || id == 248044 {
			result.Stopped = true
			break
		}
		if emit != nil {
			if err := emit(piece); err != nil {
				return Result{}, err
			}
		}
	}
	if len(result.IDs) > 1 {
		result.Decode = time.Since(first)
	}
	return result, nil
}

func bestToken(logits vector) (int, error) {
	id := 0
	for j, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, fmt.Errorf("invalid logit %d", j)
		}
		if v > logits[id] {
			id = j
		}
	}
	return id, nil
}

// Scores 固定输入 ID，逐步重放历史。只在最后一个位置读回完整词表，供数值诊断。
func (m *Model) Scores(prefix []int) ([]float32, error) {
	if m.gpu == nil || len(prefix) == 0 || len(prefix) > MaxContext {
		return nil, fmt.Errorf("invalid prefix or missing GPU")
	}
	s := m.newSession()
	var x vector
	for _, id := range prefix {
		if id < 0 || id >= len(m.tokens) {
			return nil, fmt.Errorf("invalid token ID %d", id)
		}
		x = s.hidden(id)
		if s.err != nil {
			return nil, s.err
		}
	}
	logits := s.mat("output", x)
	if s.err != nil {
		return nil, s.err
	}
	id, err := bestToken(logits)
	if err != nil {
		return nil, err
	}
	gpuID, err := m.gpu.Greedy(m.matrix("output"), x)
	if err != nil {
		return nil, err
	}
	if id != gpuID {
		return nil, fmt.Errorf("argmax mismatch: GPU %d, full scores %d", gpuID, id)
	}
	return logits, nil
}

func (s *session) prefill(ids []int) vector {
	batch := compute.MaxPrefillBatch
	if s.PrefillBatch > 0 {
		batch = min(batch, s.PrefillBatch)
	}
	if s.SerialPrefill || s.SplitMix || s.SplitDelta || s.SplitMoE {
		batch = 1
	}
	var res vector
	for len(ids) > 0 {
		n := min(len(ids), batch)
		res = s.trunk(ids[:n]...)
		if s.err != nil {
			return nil
		}
		ids = ids[n:]
	}
	x, _ := s.mix("output_hc", res)
	return x
}

package qwen4

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/dyike/perch/internal/compute"
)

type Result struct {
	SSDLoad, SSDSave                   time.Duration
	SSDError                           error
	DFlash                             bool
	Cached                             int
	Stopped                            bool
	IDs                                []int
	Text                               string
	Prefill, First, Decode             time.Duration
	ServerDecode                       time.Duration // 仅 Gufo 提供，包含首个 token 的选择。
	Draft, Accepted, Skipped, Copied   int
	VerifyBatches, Restores            int
	Widths                             [compute.MaxCopyRows]int // 各候选长度的验证轮数。
	DraftTime, VerifyTime, RestoreTime time.Duration            // 草稿、主干批量验证及选词、拒绝后的状态恢复。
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
	if m.MTP {
		if m.MTPDepth < 0 || m.MTPDepth > 3 || m.GufoMTP && m.MTPDepth != 0 || m.decoder != nil {
			return Result{}, fmt.Errorf("invalid MTP depth or graph mode")
		}
		if _, ok := m.gpu.(checkpointer); !ok || !m.DeviceDecode || !m.gpu.DevicePrefill() || m.HostMix || m.SplitMix || m.SplitDelta || m.SplitMoE || m.ReadLogits {
			return Result{}, fmt.Errorf("MTP requires device decode with fused layers")
		}
	}
	// 在上下文可容纳时，最后一个输出也可以来自已验证的候选。
	verifyLast := m.MTP && m.Gufo043 && m.GufoMTP && m.flash == nil && len(prompt)+count <= MaxContext
	positions := len(prompt) + count - 1
	if verifyLast {
		positions++
	}
	if err := m.configureIndex(positions); err != nil {
		return Result{}, err
	}
	start := time.Now()
	result := Result{DFlash: m.flash != nil && m.MTP}
	streak := 0
	var policy gufoPolicy
	var vocab interface{ SyncDraftHistory([]int) }
	if m.Gufo043 && m.MTP && m.GufoMTP && m.flash == nil && !m.fixedDraftVocab {
		vocab, _ = m.gpu.(interface{ SyncDraftHistory([]int) })
		if vocab != nil {
			defer vocab.SyncDraftHistory(nil)
		}
	}
	s, x := m.prefillPrompt(prompt, &result)
	if s.err != nil {
		return Result{}, s.err
	}
	var id int
	var first time.Time
	var graphSteps int
	var text strings.Builder
	var history []int
	if m.MTP && m.MTPDepth != 1 {
		history = make([]int, len(prompt), len(prompt)+min(count, 1024))
		copy(history, prompt)
	}
	for len(result.IDs) < count {
		i := len(result.IDs)
		if i > 0 && m.decoder == nil {
			var err error
			if history != nil {
				history = append(history, result.IDs[len(history)-len(prompt):]...)
			}
			if vocab != nil {
				vocab.SyncDraftHistory(history)
			}
			before := result.Restores
			budget := count - i
			if verifyLast {
				budget++
			} // step 的预算包含本轮锚点。
			x, err = s.step(id, budget, history, streak, &policy, &result)
			if before == result.Restores && len(result.IDs) > i {
				streak += len(result.IDs) - i
			} else {
				streak = 0
			}
			if err != nil {
				return Result{}, err
			}
			for _, accepted := range result.IDs[i:] {
				piece := m.Decode([]int{accepted})
				text.WriteString(piece)
				if emit != nil {
					if err := emit(piece); err != nil {
						return Result{}, err
					}
				}
			}
		}
		if s.err != nil {
			return Result{}, s.err
		}
		var err error
		if len(result.IDs) == count {
			break
		}
		if i > 0 && m.decoder != nil {
			var initial vector
			if graphSteps == 0 {
				initial = s.pleHistory
			}
			next, e := m.decoder.DecodeStep(id, s.pos, s.prev, initial, m.recordDecode)
			if e != nil {
				return Result{}, e
			}
			s.prev = [2]uint64{uint64(id), s.prev[0]}
			s.pos++
			graphSteps++
			id = next
		} else if x == nil && s.draft != nil {
			id = s.verified
		} else if m.ReadLogits {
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
		text.WriteString(piece)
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
	if m.ReusePrefix {
		if graphSteps > 0 {
			m.decoder.DecodeHistory(s.pleHistory)
		}
		// 只缓存主干实际消费的位置。末词可能已经验证，也可能仅由输出头选出。
		m.prefix = append(slices.Clone(prompt), result.IDs[:s.pos-len(prompt)]...)
		m.cached = s
	}
	result.Text = text.String()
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

func (m *Model) configureIndex(length int) error {
	supported := m.DeviceDecode && m.decoder == nil && !m.SplitMix && !m.SplitMoE && !m.HostMix && m.gpu.DevicePrefill()
	if length > compute.QwenDenseContext && !supported {
		return fmt.Errorf("contexts above %d require fused GPU decode without the full-step graph", compute.QwenDenseContext)
	}
	indexed := supported && (m.ReusePrefix || length > compute.QwenDenseContext)
	if indexed != m.indexed {
		m.ClearPrefix()
	}
	m.indexed = indexed
	return nil
}

// Scores 固定输入 ID，逐步重放历史。只在最后一个位置读回完整词表，供数值诊断。
func (m *Model) Scores(prefix []int) ([]float32, error) {
	if m.gpu == nil || len(prefix) == 0 || len(prefix) > MaxContext {
		return nil, fmt.Errorf("invalid prefix or missing GPU")
	}
	if err := m.configureIndex(len(prefix)); err != nil {
		return nil, err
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

func (s *session) prefillLimit() int {
	batch := compute.MaxPrefillBatch
	if s.PrefillBatch > 0 {
		batch = min(batch, s.PrefillBatch)
	}
	if s.SerialPrefill || s.SplitMix || s.SplitDelta || s.SplitMoE {
		batch = 1
	}
	return batch
}

func (s *session) prefill(ids []int) vector {
	batch := s.prefillLimit()
	if s.indexed && len(ids) > batch {
		if r, ok := s.gpu.(interface{ ReserveContext(int, int, int, bool) error }); ok {
			draftPos := 0
			if s.draft != nil {
				draftPos = s.draft.pos
			}
			if s.err = r.ReserveContext(s.pos, draftPos, s.pos+len(ids), s.draft != nil); s.err != nil {
				return nil
			}
		}
	}
	var res vector
	for len(ids) > 0 {
		n := min(len(ids), batch)
		res = s.consume(ids[:n])
		if s.err != nil {
			return nil
		}
		ids = ids[n:]
	}
	if s.ssdPath != "" && !s.MTP {
		s.rows = res
	}
	x, _ := s.mix("output_hc", res)
	return x
}

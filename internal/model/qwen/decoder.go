package qwen

import (
	"fmt"
	"math"
	"slices"

	"github.com/dyike/perch/internal/compute"
)

// Decoder 的只读权重由多个会话共享。调用方在所有会话结束后关闭设备。
type Decoder struct {
	c                config
	d                compute.Backend
	layers           []layer
	embedding, scale []float32
	output           linear
}

// Load 按配置中的层数加载整个模型，每层使用自己的参数。
func Load(d compute.Device, dir string) (*Decoder, error) {
	c, f, err := openCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if c.Layers <= 0 || c.MaxPositions <= 0 {
		return nil, fmt.Errorf("invalid layer count or context size")
	}
	m := &Decoder{c: c, d: d}
	m.scale, err = f.Read("model.norm.weight", c.Width)
	if err != nil {
		return nil, err
	}
	m.embedding, err = f.Read("model.embed_tokens.weight", c.Vocab, c.Width)
	if err != nil {
		return nil, err
	}
	// 权重共享：输入时按 ID 取一行，输出时用同一张表的每一行给候选打分。
	m.output.weight = m.embedding
	if !c.Tied {
		m.output.weight, err = f.Read("lm_head.weight", c.Vocab, c.Width)
		if err != nil {
			return nil, err
		}
	}
	if err := d.Prepare(m.output.weight); err != nil {
		return nil, err
	}
	for i := range c.Layers {
		p := &projections{c: c, file: f, prefix: fmt.Sprintf("model.layers.%d.", i)}
		if err := p.load(d); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		l, err := p.block(d)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		p.file = nil // 前向计算只访问已加载的参数。
		m.layers = append(m.layers, l)
	}
	return m, nil
}

// Session 的 KV 缓存按层分开，只属于这一段对话。
type Session struct {
	m       *Decoder
	history [][]kv
}

func (m *Decoder) NewSession() *Session {
	return &Session{m: m, history: make([][]kv, len(m.layers))}
}

// Advance 首次接收整段提示词，随后只传新增的 ID。返回末位置的词表原始分数。
func (s *Session) Advance(ids []int) ([]float32, error) {
	m := s.m
	if len(ids) == 0 {
		return nil, fmt.Errorf("expected at least one token")
	}
	if len(ids) > m.c.MaxPositions-len(s.history[0]) {
		return nil, fmt.Errorf("sequence length exceeds context size %d", m.c.MaxPositions)
	}
	for _, id := range ids {
		if id < 0 || id >= m.c.Vocab {
			return nil, fmt.Errorf("token %d outside [0,%d)", id, m.c.Vocab)
		}
	}
	// 暂存每层的切片长度，只有全部计算成功才推进会话。
	pending := slices.Clone(s.history)
	var x []float32
	for _, id := range ids {
		start := id * m.c.Width
		x = slices.Clone(m.embedding[start : start+m.c.Width])
		for i, l := range m.layers {
			var err error
			x, err = l.forward(m.d, x, &pending[i])
			if err != nil {
				return nil, fmt.Errorf("layer %d: %w", i, err)
			}
		}
	}
	// 只对末位置计算最终归一化和词表投影，避免为前文生成无用分数。
	rmsNorm(x, m.scale, m.c.Epsilon)
	logits, err := m.output.apply(m.d, x)
	if err != nil {
		return nil, err
	}
	s.history = pending
	return logits, nil
}

func (m *Decoder) EndToken() int { return m.c.EOS }

// Greedy 贪心选择得分最高的 ID。相同分数时取编号小的一个。
func Greedy(scores []float32) (int, error) {
	if len(scores) == 0 {
		return 0, fmt.Errorf("empty vocabulary")
	}
	best := 0
	for id, v := range scores {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, fmt.Errorf("non-finite score at token %d", id)
		}
		if v > scores[best] {
			best = id
		}
	}
	return best, nil
}

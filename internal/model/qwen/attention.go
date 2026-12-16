package qwen

import (
	"fmt"
	"math"
	"slices"

	"github.com/dyike/perch/internal/compute"
)

// rotate applies split-half RoPE to each full head. Q and K use the same
// frequencies. V remains in the original coordinate system.
func rotate(x []float32, dim, pos int, theta float64) {
	if pos == 0 || len(x) == 0 {
		return
	}
	// RoPE 用位置决定旋转角度。每个 64 维头内配对 (0,32)、(1,33)…(31,63)。
	half := dim / 2
	for i := range half {
		angle := float64(pos) * math.Pow(theta, -float64(i)/float64(half))
		sin, cos := math.Sincos(angle)
		for j := i; j < len(x); j += dim {
			a, b := float64(x[j]), float64(x[j+half])
			x[j], x[j+half] = float32(a*cos-b*sin), float32(a*sin+b*cos)
		}
	}
}

type kv struct{ k, v []float32 }

// groupedAttention uses only the visible prefix, including the current token.
// Return the selected head's probabilities for the learning CLI.
func groupedAttention(q []float32, history []kv, c config, head int) ([]float32, []float64) {
	dim, group := c.Width/c.Heads, c.Heads/c.KVHeads
	scale := 1 / math.Sqrt(float64(dim))
	scores := make([]float64, len(history))
	context := make([]float32, c.Width)
	var trace []float64
	for h := range c.Heads {
		// GQA 分组共享 K、V。14 个查询头分成两组，头 0～6 读第一组，7～13 读第二组。
		start := h / group * dim
		query := q[h*dim : (h+1)*dim]
		// 1. 用当前位置的 Q 与各位置的 K 做点积，得到每个位置的匹配分数。
		peak := math.Inf(-1)
		for t, pair := range history {
			var dot float64
			for i, x := range query {
				dot += float64(x) * float64(pair.k[start+i])
			}
			scores[t] = dot * scale
			peak = max(peak, scores[t])
		}
		// 2. softmax 把分数转为总和为 1 的比例。先减最大值可避免指数溢出。
		var sum float64
		for t, s := range scores {
			scores[t] = math.Exp(s - peak)
			sum += scores[t]
		}
		for t := range scores {
			scores[t] /= sum
		}
		if h == head {
			trace = slices.Clone(scores)
		}
		// 3. 按上面的比例混合各位置的 V。一个头的所有维度共用这组比例。
		for i := range dim {
			var value float64
			for t, pair := range history {
				value += scores[t] * float64(pair.v[start+i])
			}
			context[h*dim+i] = float32(value)
		}
	}
	return context, trace
}

// AttentionResult describes the last position after the layer-0 attention
// output projection and residual addition, before the MLP.
type AttentionResult struct {
	KVHead int
	Scores []float64
	Hidden []float32
}

func Attention(d compute.Device, dir string, tokens []int, head int) (AttentionResult, error) {
	if len(tokens) == 0 {
		return AttentionResult{}, fmt.Errorf("expected at least one token")
	}
	p, err := loadProjections(d, dir)
	if err != nil {
		return AttentionResult{}, err
	}
	defer p.file.Close()
	if head < 0 || head >= p.c.Heads {
		return AttentionResult{}, fmt.Errorf("query head %d outside [0,%d)", head, p.c.Heads)
	}
	hidden, scores, err := p.attend(d, tokens, len(tokens)-1, head)
	if err != nil {
		return AttentionResult{}, err
	}
	return AttentionResult{KVHead: head / (p.c.Heads / p.c.KVHeads), Scores: scores, Hidden: hidden[0]}, nil
}

// 从 firstQuery 开始计算输出。观察末位置时可以跳过前文的 Q，
// 完整层则从位置 0 开始，为下一层保留每个位置的结果。
func (p *projections) attend(d compute.Device, tokens []int, firstQuery, head int) ([][]float32, []float64, error) {
	c := p.c
	dim := c.Width / c.Heads
	if dim%2 != 0 || c.Theta <= 0 || len(c.RopeScaling) > 0 && string(c.RopeScaling) != "null" {
		return nil, nil, fmt.Errorf("expected an even head width and unscaled RoPE with positive theta")
	}
	if len(tokens) > c.MaxPositions {
		return nil, nil, fmt.Errorf("sequence length exceeds context size %d", c.MaxPositions)
	}
	w, err := p.file.Read("model.layers.0.self_attn.o_proj.weight", c.Width, c.Width)
	if err != nil {
		return nil, nil, err
	}
	if err := d.Prepare(w); err != nil {
		return nil, nil, err
	}
	history := make([]kv, 0, len(tokens))

	hidden := make([][]float32, 0, len(tokens)-firstQuery)
	var scores []float64
	for pos, id := range tokens {
		x, err := p.file.Row("model.embed_tokens.weight", id, c.Vocab, c.Width)
		if err != nil {
			return nil, nil, err
		}
		query := pos >= firstQuery
		var residual []float32
		if query {
			residual = slices.Clone(x)
		}
		projected, err := p.project(d, x, query)
		if err != nil {
			return nil, nil, err
		}
		rotate(projected.K, dim, pos, c.Theta)
		// 先加入当前位置，再计算注意力。历史里还没有未来位置，避免提前读到后文。
		history = append(history, kv{projected.K, projected.V})
		if !query {
			continue
		}
		rotate(projected.Q, dim, pos, c.Theta)
		context, trace := groupedAttention(projected.Q, history, c, head)
		scores = trace
		y, err := (linear{weight: w}).apply(d, context)
		if err != nil {
			return nil, nil, err
		}
		for i := range y {
			y[i] += residual[i]
		} // 第一次残差相加，保留输入嵌入。
		hidden = append(hidden, y)
	}
	return hidden, scores, nil
}

package qwen

import (
	"fmt"
	"math"
	"slices"

	"github.com/dyike/perch/internal/compute"
)

// 前馈网络逐个位置处理。gate 和 up 把向量扩宽，down 把它变回原来的宽度。
type feedForward struct {
	scale          []float32
	gate, up, down linear
	epsilon        float64
}

func (p *projections) loadFFN(d compute.Device) (feedForward, error) {
	c := p.c
	if c.Intermediate <= 0 || c.Activation != "silu" {
		return feedForward{}, fmt.Errorf("expected positive intermediate_size and hidden_act=silu")
	}
	const prefix = "model.layers.0."
	scale, err := p.file.Read(prefix+"post_attention_layernorm.weight", c.Width)
	if err != nil {
		return feedForward{}, err
	}
	f := feedForward{scale: scale, epsilon: c.Epsilon}
	for _, item := range []struct {
		name       string
		rows, cols int
		dst        *linear
	}{
		{"gate", c.Intermediate, c.Width, &f.gate},
		{"up", c.Intermediate, c.Width, &f.up},
		{"down", c.Width, c.Intermediate, &f.down},
	} {
		w, err := p.file.Read(prefix+"mlp."+item.name+"_proj.weight", item.rows, item.cols)
		if err != nil {
			return feedForward{}, err
		}
		item.dst.weight = w
	}
	return f, d.Prepare(f.gate.weight, f.up.weight, f.down.weight)
}

// SwiGLU 用 SiLU(gate) 逐项调节 up。结果写回 up，省去第三个中间向量。
func swiglu(gate, up []float32) {
	for i, g := range gate {
		x := float64(g)
		up[i] *= float32(x / (1 + math.Exp(-x)))
	}
}

func (f feedForward) apply(d compute.Backend, hidden []float32) ([]float32, error) {
	// 只对副本做 RMSNorm，第二次残差相加需要原来的注意力输出。
	x := slices.Clone(hidden)
	rmsNorm(x, f.scale, f.epsilon)
	gate, err := f.gate.apply(d, x)
	if err != nil {
		return nil, err
	}
	up, err := f.up.apply(d, x)
	if err != nil {
		return nil, err
	}
	swiglu(gate, up)
	y, err := f.down.apply(d, up)
	if err != nil {
		return nil, err
	}
	for i := range y {
		y[i] += hidden[i]
	}
	return y, nil
}

// Block 返回第 0 层所有输入位置的隐藏状态，每一行对应一个 token。
func Block(d compute.Device, dir string, tokens []int) ([][]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("expected at least one token")
	}
	p, err := loadProjections(d, dir)
	if err != nil {
		return nil, err
	}
	defer p.file.Close()
	// 从第一个位置开始计算。-1 表示不复制任何头的注意力权重用于展示。
	hidden, _, err := p.attend(d, tokens, 0, -1)
	if err != nil {
		return nil, err
	}
	f, err := p.loadFFN(d)
	if err != nil {
		return nil, err
	}
	for pos, h := range hidden {
		hidden[pos], err = f.apply(d, h)
		if err != nil {
			return nil, err
		}
	}
	return hidden, nil
}

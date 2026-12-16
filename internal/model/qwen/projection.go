// Package qwen implements a dense Qwen2 decoder.
package qwen

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/weights/safetensors"
)

type config struct {
	Layers  int  `json:"num_hidden_layers"`
	Tied    bool `json:"tie_word_embeddings"`
	EOS     int  `json:"eos_token_id"`
	Sliding bool `json:"use_sliding_window"`

	Intermediate int             `json:"intermediate_size"`
	Activation   string          `json:"hidden_act"`
	Theta        float64         `json:"rope_theta"`
	MaxPositions int             `json:"max_position_embeddings"`
	RopeScaling  json.RawMessage `json:"rope_scaling"`

	Model   string  `json:"model_type"`
	Width   int     `json:"hidden_size"`
	Vocab   int     `json:"vocab_size"`
	Heads   int     `json:"num_attention_heads"`
	KVHeads int     `json:"num_key_value_heads"`
	Epsilon float64 `json:"rms_norm_eps"`
}

// Q 是查询，K 用于匹配查询，V 是匹配后按比例读取的内容。
type QKV struct{ Q, K, V []float32 }

type linear struct{ weight, bias []float32 }

func (l linear) apply(d compute.Backend, x []float32) ([]float32, error) {
	y := make([]float32, len(l.weight)/len(x))
	if err := d.MatVec(y, l.weight, x); err != nil {
		return nil, err
	}
	for i, b := range l.bias {
		y[i] += b
	}
	return y, nil
}

type projections struct {
	prefix  string
	c       config
	file    *safetensors.File
	scale   []float32
	q, k, v linear
}

func openCheckpoint(dir string) (config, *safetensors.File, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return config{}, nil, err
	}
	var c config
	if err := json.Unmarshal(data, &c); err != nil {
		return config{}, nil, err
	}
	if c.Model != "qwen2" || c.Width <= 0 || c.Heads <= 0 || c.KVHeads <= 0 || c.Width%c.Heads != 0 || c.Heads%c.KVHeads != 0 || c.Vocab <= 0 || c.Epsilon <= 0 {
		return config{}, nil, fmt.Errorf("invalid or unsupported Qwen2 configuration")
	}
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return config{}, nil, err
	}

	return c, f, nil
}

func loadProjections(d compute.Device, dir string) (*projections, error) {
	c, f, err := openCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	p := &projections{c: c, file: f, prefix: "model.layers.0."}
	if err := p.load(d); err != nil {
		f.Close()
		return nil, err
	}
	return p, nil
}

func (p *projections) load(d compute.Device) error {
	c := p.c
	scale, err := p.file.Read(p.prefix+"input_layernorm.weight", c.Width)
	if err != nil {
		return err
	}
	p.scale = scale
	kvWidth := c.Width / c.Heads * c.KVHeads
	for _, item := range []struct {
		name string
		rows int
		dst  *linear
	}{
		{"q", c.Width, &p.q}, {"k", kvWidth, &p.k}, {"v", kvWidth, &p.v},
	} {
		prefix := p.prefix + "self_attn." + item.name + "_proj"
		w, err := p.file.Read(prefix+".weight", item.rows, c.Width)
		if err != nil {
			return err
		}
		bias, err := p.file.Read(prefix+".bias", item.rows)
		if err != nil {
			return err
		}
		*item.dst = linear{w, bias}
	}
	return d.Prepare(p.q.weight, p.k.weight, p.v.weight)
}

func (p *projections) project(d compute.Backend, x []float32, query bool) (QKV, error) {
	rmsNorm(x, p.scale, p.c.Epsilon)
	var out QKV
	var err error
	if query {
		out.Q, err = p.q.apply(d, x)
		if err != nil {
			return QKV{}, err
		}
	}
	out.K, err = p.k.apply(d, x)
	if err != nil {
		return QKV{}, err
	}
	out.V, err = p.v.apply(d, x)
	return out, err
}

// Project computes layer 0's query, key and value before rotary embeddings.
func Project(d compute.Device, dir string, token int) (QKV, error) {
	p, err := loadProjections(d, dir)
	if err != nil {
		return QKV{}, err
	}
	defer p.file.Close()
	x, err := p.file.Row("model.embed_tokens.weight", token, p.c.Vocab, p.c.Width)
	if err != nil {
		return QKV{}, err
	}
	return p.project(d, x, true)
}

// RMSNorm 先按均方根调整整串数字的大小，再乘每一维学到的缩放系数。
func rmsNorm(x, scale []float32, epsilon float64) {
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(sum/float64(len(x))+epsilon))
	for i := range x {
		x[i] = x[i] * inv * scale[i]
	}
}

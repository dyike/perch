// Package qwen implements the first projection stage of a Qwen2 decoder.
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
	Model   string  `json:"model_type"`
	Width   int     `json:"hidden_size"`
	Vocab   int     `json:"vocab_size"`
	Heads   int     `json:"num_attention_heads"`
	KVHeads int     `json:"num_key_value_heads"`
	Epsilon float64 `json:"rms_norm_eps"`
}

type QKV struct{ Q, K, V []float32 }

// Project computes layer 0's query, key and value before rotary embeddings.
func Project(d compute.Device, dir string, token int) (QKV, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return QKV{}, err
	}
	var c config
	if err := json.Unmarshal(data, &c); err != nil {
		return QKV{}, err
	}
	if c.Model != "qwen2" || c.Width <= 0 || c.Heads <= 0 || c.KVHeads <= 0 || c.Width%c.Heads != 0 || c.Heads%c.KVHeads != 0 || c.Vocab <= 0 || c.Epsilon <= 0 {
		return QKV{}, fmt.Errorf("invalid or unsupported Qwen2 configuration")
	}
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return QKV{}, err
	}
	defer f.Close()
	x, err := f.Row("model.embed_tokens.weight", token, c.Vocab, c.Width)
	if err != nil {
		return QKV{}, err
	}
	scale, err := f.Read("model.layers.0.input_layernorm.weight", c.Width)
	if err != nil {
		return QKV{}, err
	}
	rmsNorm(x, scale, c.Epsilon)
	kvWidth := c.Width / c.Heads * c.KVHeads
	var out QKV
	for _, p := range []struct {
		name string
		rows int
		dst  *[]float32
	}{
		{"q", c.Width, &out.Q}, {"k", kvWidth, &out.K}, {"v", kvWidth, &out.V},
	} {
		prefix := "model.layers.0.self_attn." + p.name + "_proj"
		w, err := f.Read(prefix+".weight", p.rows, c.Width)
		if err != nil {
			return QKV{}, err
		}
		bias, err := f.Read(prefix+".bias", p.rows)
		if err != nil {
			return QKV{}, err
		}
		if err := d.Prepare(w); err != nil {
			return QKV{}, err
		}
		y := make([]float32, p.rows)
		if err := d.MatVec(y, w, x); err != nil {
			return QKV{}, err
		}
		for i := range y {
			y[i] += bias[i]
		}
		*p.dst = y
	}
	return out, nil
}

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

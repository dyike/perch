package qwen

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/cpu"
)

func TestProject(t *testing.T) {
	dir := t.TempDir()
	cfg := `{"model_type":"qwen2","hidden_size":2,"vocab_size":2,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":2}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		t.Fatal(err)
	}
	header := map[string]any{}
	var data []byte
	add := func(name string, shape []int, values ...float32) {
		start := len(data)
		for _, v := range values {
			data = binary.LittleEndian.AppendUint16(data, uint16(math.Float32bits(v)>>16))
		}
		header[name] = map[string]any{"dtype": "BF16", "shape": shape, "data_offsets": []int{start, len(data)}}
	}
	add("model.embed_tokens.weight", []int{2, 2}, 0, 0, 2, 0)
	add("model.layers.0.input_layernorm.weight", []int{2}, 3, 1)
	const p = "model.layers.0.self_attn."
	add(p+"q_proj.weight", []int{2, 2}, 1, 0, 2, 0)
	add(p+"q_proj.bias", []int{2}, 1, -1)
	add(p+"k_proj.weight", []int{1, 2}, -1, 1)
	add(p+"k_proj.bias", []int{1}, 1)
	add(p+"v_proj.weight", []int{1, 2}, 0.5, 2)
	add(p+"v_proj.bias", []int{1}, 2)
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	file := append(binary.LittleEndian.AppendUint64(nil, uint64(len(h))), h...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), append(file, data...), 0600); err != nil {
		t.Fatal(err)
	}
	// Token 1 normalizes to [3,0] before the three affine projections.
	v, err := Project(cpu.Backend{}, dir, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(v.Q, []float32{4, 5}) || !slices.Equal(v.K, []float32{-2}) || !slices.Equal(v.V, []float32{3.5}) {
		t.Fatalf("got %+v", v)
	}
	if _, err := Project(cpu.Backend{}, dir, 2); err == nil {
		t.Fatal("accepted out-of-range token")
	}
}

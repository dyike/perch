package qwen4

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

// Dense27Weights exposes Qwen3.8-27B's trunk and feed-forward blocks.
// Its weights must not enter the 35B routed model's inference path.
type Dense27Weights struct {
	file *Model
}

// OpenDense27 maps the single-file UD-Q4_K_XL checkpoint. The header
// identifies both tensor layouts and offsets, not the data checksum.
func OpenDense27(path string) (*Dense27Weights, error) {
	m := &Model{tensors: make(map[string]*tensor)}
	if err := m.mapFile(path, 17659407264, 10996640, "e937400256e4fb1930e10ebcb76194ebb63c459bcf491395a79a4132f4e48542"); err != nil {
		m.Close()
		return nil, err
	}
	return &Dense27Weights{file: m}, nil
}

// FFN returns views valid until Close. Block 64 belongs to the prediction head.
func (w *Dense27Weights) FFN(block int) (compute.ExpertFFN, error) {
	if w.file == nil || block < 0 || block > 64 {
		return compute.ExpertFFN{}, fmt.Errorf("unavailable dense block %d", block)
	}
	p := fmt.Sprintf("blk.%d.ffn_", block)
	return compute.ExpertFFN{Gate: w.file.matrix(p + "gate"), Up: w.file.matrix(p + "up"), Down: w.file.matrix(p + "down")}, nil
}

func (w *Dense27Weights) Close() error {
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	w.file = nil
	return err
}

// GDN returns the projections and FP32 parameters for one recurrent layer.
// Every fourth trunk block uses attention. Block 64 is the prediction head.
func (w *Dense27Weights) GDN(block int) (compute.DenseGDNWeights, error) {
	if w.file == nil || block < 0 || block >= 64 || block%4 == 3 {
		return compute.DenseGDNWeights{}, fmt.Errorf("unavailable recurrent block %d", block)
	}
	p := fmt.Sprintf("blk.%d.", block)
	m := w.file
	return compute.DenseGDNWeights{
		QKV: m.matrix(p + "attn_qkv"), Gate: m.matrix(p + "attn_gate"),
		Alpha: m.matrix(p + "ssm_alpha"), Beta: m.matrix(p + "ssm_beta"), Out: m.matrix(p + "ssm_out"),
		Conv: m.tensors[p+"ssm_conv1d.weight"].data, Norm: m.tensors[p+"ssm_norm.weight"].data,
		A: m.tensors[p+"ssm_a"].data, DT: m.tensors[p+"ssm_dt.bias"].data,
		Before: m.tensors[p+"attn_norm.weight"].data, After: m.tensors[p+"post_attention_norm.weight"].data,
	}, nil
}

// Attention returns one full attention layer with text RoPE for the requested context.
func (w *Dense27Weights) Attention(block, capacity int) (compute.DenseAttentionWeights, error) {
	if w.file == nil || block < 0 || block >= 64 || block%4 != 3 || capacity < 1 || capacity > 262144 {
		return compute.DenseAttentionWeights{}, fmt.Errorf("unavailable attention block %d or capacity %d", block, capacity)
	}
	return w.attentionWeights(block, capacity), nil
}

func (w *Dense27Weights) attentionWeights(block, capacity int) compute.DenseAttentionWeights {
	m := w.file
	p := fmt.Sprintf("blk.%d.", block)
	scales := make([]byte, 0, 512*4)
	for _, name := range []string{"attn_q_norm", "attn_k_norm"} {
		scales = append(scales, m.tensors[p+name+".weight"].data...)
	}
	return compute.DenseAttentionWeights{
		Q: m.matrix(p + "attn_q"), K: m.matrix(p + "attn_k"), V: m.matrix(p + "attn_v"), Out: m.matrix(p + "attn_output"),
		Norm: scales, Before: m.tensors[p+"attn_norm.weight"].data, After: m.tensors[p+"post_attention_norm.weight"].data,
		Angles: ropeTable(capacity)[:capacity*64],
	}
}

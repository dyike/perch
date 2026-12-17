package qwen4

import (
	"fmt"
	"math"
	"slices"

	"github.com/dyike/perch/internal/compute"
)

const (
	width      = 2048
	streams    = 4
	wide       = streams * width
	layers     = 40   // 第 41 块用于 MTP 辅助预测，不属于主干。
	MaxContext = 2048 // 此长度内稀疏注意力仍可见全部历史。
)

type vector = []float32
type state struct{ conv, k, v vector }
type session struct {
	err error
	*Model
	blocks     [layers]state
	prev       [2]uint64
	pleHistory vector
	pos        int
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
func silu(x float32) float32    { return x * sigmoid(x) }
func norm(x, w vector) {
	s := dot(x, x)
	if w != nil {
		s /= float32(len(x))
	}
	inv := float32(1 / math.Sqrt(float64(s+1e-6)))
	for i := range x {
		x[i] *= inv
		if w != nil {
			x[i] *= w[i]
		}
	}
}
func grouped(x, w vector) vector {
	y := slices.Clone(x)
	for i := 0; i < len(y); i += width {
		norm(y[i:i+width], w[i%len(w):i%len(w)+width])
	}
	return y
}

func (s *session) mat(name string, x vector) vector {
	m := s.matrix(name)
	if len(x) <= m.Cols {
		return s.batch(name, x, nil)
	}
	y := make(vector, len(x)/m.Cols*m.Rows)
	if s.err == nil {
		if err := s.gpu.Dense(m, x, y); err != nil {
			s.err = fmt.Errorf("%s: %w", name, err)
		}
	}
	return y
}
func (s *session) batch(name string, x vector, ids []int) vector {
	t := s.tensors[name+".weight"]
	out := make(vector, t.rows*max(1, len(ids)))
	if s.err == nil {
		if err := s.gpu.Mul(t.data, t.kind, t.cols, t.rows, ids, x, out); err != nil {
			s.err = fmt.Errorf("%s: %w", name, err)
		}
	}
	return out
}
func (s *session) values(name string) vector { return s.tensors[name+".weight"].values() }

// 四条残差流先混合成一个宽度 2048 的输入，再将子层的输出按不同系数写回。
func (s *session) mix(name string, res vector) (vector, vector) {
	x := grouped(res, s.values(name+"_norm"))
	down := name + "_down"
	if name != "output_hc" {
		down += "_inject"
	}
	if !s.SplitMix {
		n := len(res) / wide
		out := make(vector, n*(width+streams))
		if name == "output_hc" {
			out = out[:width]
		}
		if s.err == nil {
			s.err = s.gpu.MixStreams(s.matrix(down), s.matrix(name+"_up"), x, out)
		}
		if n == 1 {
			return out[:width], out[width:]
		}
		inject := make(vector, n*streams)
		// 每行的四个写回系数移出后，原地压紧主向量。
		for t := range n {
			row := out[t*(width+streams):]
			copy(inject[t*streams:], row[width:width+streams])
			copy(out[t*width:], row[:width])
		}
		return out[:n*width], inject
	}
	z := s.mat(down, x)
	for i := range 256 {
		z[i] = silu(z[i] / streams)
	}
	gate := s.mat(name+"_up", z[:256])
	y := make(vector, width)
	for i, v := range x {
		y[i%width] += v * sigmoid(gate[i]) / streams
	}
	return y, z[256:]
}
func combine(res, y, inject vector) {
	for t := range len(res) / wide {
		for h, g := range inject[t*streams : (t+1)*streams] {
			a := 2 * sigmoid(g/streams)
			for j, v := range y[t*width : (t+1)*width] {
				res[t*wide+h*width+j] += a * v
			}
		}
	}
}

// PLE 用最近两、三个 token 的散列值在第二个 GGUF 分片中查表。
func (s *session) ple(id int, res vector) {
	const prefix = "blk.1.ple_"
	const eos = 248044
	x := make(vector, 0, width)
	hash := uint64(id) * s.mult[0]
	for i, t := range s.prev {
		hash ^= t * s.mult[i+1]
		for h := i * 8; h < (i+1)*8; h++ {
			row := hash%s.mod[h] + s.offset[h]
			x = append(x, s.tensors["per_layer_token_embd.weight"].row(int(row))...)
		}
	}
	s.prev = [2]uint64{uint64(id), s.prev[0]}
	if id == eos {
		s.prev[1] = eos
	}
	key := grouped(s.mat(prefix+"key", x), s.values(prefix+"norm_key"))
	query := grouped(res, s.values(prefix+"norm_query"))
	value := s.mat(prefix+"value", x)
	gated := make(vector, wide)
	for i := 0; i < wide; i += width {
		a := dot(key[i:i+width], query[i:i+width]) / float32(math.Sqrt(width))
		if a != 0 {
			a = float32(math.Copysign(math.Sqrt(max(1e-6, math.Abs(float64(a)))), float64(a)))
		}
		g := sigmoid(a)
		for j, v := range value {
			gated[i+j] = v * g
		}
	}
	normalized := grouped(gated, s.values(prefix+"norm_conv"))
	conv := convolve(&s.pleHistory, normalized, s.values(prefix+"conv1d"), 3)
	for i := range res {
		res[i] += gated[i] + conv[i]
	}
}

// 每个通道独立做四点因果卷积，dilation 表示相邻两次采样相隔几个位置。
func convolve(history *vector, x, w vector, dilation int) vector {
	n := len(x)
	if *history == nil {
		*history = make(vector, 3*dilation*n)
	}
	h := *history
	out := make(vector, n)
	for i, v := range x {
		a := v * w[4*i+3]
		for j := range 3 {
			a += h[j*dilation*n+i] * w[4*i+j]
		}
		out[i] = silu(a)
	}
	copy(h, h[n:])
	copy(h[len(h)-n:], x)
	return out
}

// 每四层中的前三层用门控 DeltaNet。历史压缩成每个值头一个 128×128 的状态。
func (s *session) recurrent(layer int, p string, b *state, x vector) vector {
	ab := s.mat(p+"ssm_beta_alpha", x)
	a, dt := s.tensors[p+"ssm_a"].values(), s.tensors[p+"ssm_dt.bias"].values()
	for t := range len(x) / width {
		ab := ab[t*64 : (t+1)*64]
		for h := range 32 {
			alpha := float64(ab[32+h] + dt[h])
			ab[32+h] = sigmoid(ab[h])
			ab[h] = float32(math.Exp(float64(a[h]) * (max(alpha, 0) + math.Log1p(math.Exp(-math.Abs(alpha))))))
		}
	}
	if !s.SplitDelta {
		weights := compute.RecurrentWeights{QKV: s.matrix(p + "attn_qkv_gate"), Out: s.matrix(p + "ssm_out"), Conv: s.tensors[p+"ssm_conv1d.weight"].data, Norm: s.tensors[p+"ssm_norm.weight"].data}
		out := make(vector, len(x))
		if s.err == nil {
			s.err = s.gpu.Recurrent(layer, s.pos == 0, weights, x, ab, out)
		}
		return out
	}
	fused := s.mat(p+"attn_qkv_gate", x)
	w := s.values(p + "ssm_norm")
	out := make(vector, 4096)
	conv := convolve(&b.conv, fused[:8192], s.values(p+"ssm_conv1d"), 1)
	q, k := conv[:2048], conv[2048:4096]
	for j := 0; j < 2048; j += 128 {
		norm(q[j:j+128], nil)
		norm(k[j:j+128], nil)
	}
	// 首个 token 从零开始，后续 token 直接读写 GPU 上的历史。
	if s.err == nil {
		s.err = s.gpu.Delta(layer, s.pos == 0, append(conv, ab...), out)
	}
	for h := range 32 {
		y := out[h*128 : h*128+128]
		for i := range y {
			y[i] /= float32(math.Sqrt(128))
		}
		norm(y, w)
		for i := range y {
			y[i] *= sigmoid(fused[8192+h*128+i])
		}
	}
	return s.mat(p+"ssm_out", out)
}

func rotate(x, w vector, pos int) {
	norm(x, w)
	for i := range 32 {
		sn, cs := math.Sincos(float64(pos) * math.Pow(1e7, -float64(i)/32))
		a, b := x[i], x[i+32]
		x[i] = a*float32(cs) - b*float32(sn)
		x[i+32] = a*float32(sn) + b*float32(cs)
	}
}
func softmax(x vector) {
	peak := slices.Max(x)
	var total float64
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - peak)))
		total += float64(x[i])
	}
	for i := range x {
		x[i] = float32(float64(x[i]) / total)
	}
}

// 第四层使用带输出门的分组注意力。Q 和 gate 在每个头内相邻排列。
func (s *session) attention(p string, b *state, x vector) vector {
	qg, k, v := s.mat(p+"attn_q", x), s.mat(p+"attn_k", x), s.mat(p+"attn_v", x)
	qw, kw := s.values(p+"attn_q_norm"), s.values(p+"attn_k_norm")
	n := len(x) / width
	out := make(vector, n*4096)
	// K/V 按位置追加，确保当前查询只能看到自己和更早的位置。
	for t := range n {
		pos := s.pos + t
		qg, k, v := qg[t*8192:(t+1)*8192], k[t*512:(t+1)*512], v[t*512:(t+1)*512]
		out := out[t*4096 : (t+1)*4096]
		for j := 0; j < 512; j += 256 {
			rotate(k[j:j+256], kw, pos)
		}
		b.k = append(b.k, k...)
		b.v = append(b.v, v...)
		scores := make(vector, pos+1)
		for h := range 16 {
			q := qg[h*512 : h*512+256]
			rotate(q, qw, pos)
			for t := range scores {
				i := t*512 + h/8*256
				scores[t] = dot(q, b.k[i:i+256]) / 16
			}
			softmax(scores)
			y := out[h*256 : h*256+256]
			for t, a := range scores {
				i := t*512 + h/8*256
				for j := range y {
					y[j] += a * b.v[i+j]
				}
			}
			for j := range y {
				y[j] *= sigmoid(qg[h*512+256+j])
			}
		}
	}
	return s.mat(p+"attn_output", out)
}

func (m *Model) matrix(name string) compute.PackedMatrix {
	t := m.tensors[name+".weight"]
	return compute.PackedMatrix{Data: t.data, Kind: t.kind, Cols: t.cols, Rows: t.rows}
}

func (m *Model) expertWeights(p string) compute.ExpertWeights {
	matrix := func(name string) compute.PackedMatrix { return m.matrix(p + "ffn_" + name) }
	ffn := func(suffix string) compute.ExpertFFN {
		return compute.ExpertFFN{Gate: matrix("gate_" + suffix), Up: matrix("up_" + suffix), Down: matrix("down_" + suffix)}
	}
	return compute.ExpertWeights{Routed: ffn("exps"), Shared: ffn("shexp"), SharedGate: matrix("gate_inp_shexp")}
}

func (s *session) moe(p string, x vector) vector {
	scores := s.mat(p+"ffn_gate_inp", x)
	n := len(x) / width
	ids := make([]int, n*8)
	weight := make(vector, n*8)
	// 每个位置从自己的 256 个分数里选出 8 个专家，分别归一化。
	for t := range n {
		scores := scores[t*256 : (t+1)*256]
		ids, weight := ids[t*8:(t+1)*8], weight[t*8:(t+1)*8]
		for i := range ids {
			best := 0
			for j, v := range scores {
				if v > scores[best] {
					best = j
				}
			}
			ids[i], weight[i] = best, scores[best]
			scores[best] = float32(math.Inf(-1))
		}
		softmax(weight)
	}
	if !s.SplitMoE {
		y := make(vector, len(x))
		if s.err == nil {
			s.err = s.gpu.Experts(s.expertWeights(p), ids, weight, x, y)
		}
		return y
	}
	return s.splitExperts(p, x, ids, weight)
}

func (s *session) splitExperts(p string, x vector, ids []int, weight vector) vector {
	// 每个投影一次提交 8 个专家。gate 和 up 共享输入，down 每个专家独立输入。
	gate := s.batch(p+"ffn_gate_exps", x, ids[:])
	up := s.batch(p+"ffn_up_exps", x, ids[:])
	for i := range gate {
		gate[i] = silu(gate[i]) * up[i]
	}
	parts := s.batch(p+"ffn_down_exps", gate, ids[:])
	g, u := s.mat(p+"ffn_gate_shexp", x), s.mat(p+"ffn_up_shexp", x)
	for i := range g {
		g[i] = silu(g[i]) * u[i]
	}
	y := s.mat(p+"ffn_down_shexp", g)
	sg := sigmoid(s.mat(p+"ffn_gate_inp_shexp", x)[0])
	for i := range y {
		var total float32
		for j, a := range weight {
			total += a * parts[j*width+i]
		}
		y[i] = total + sg*y[i]
	}
	return y
}

func (m *Model) newSession() *session { return &session{Model: m, prev: [2]uint64{248044, 248044}} }

// 每个输入位置都要更新状态，但只有最后一个位置需要词表投影。
func (s *session) hidden(id int) vector {
	res := s.trunk(id)
	if s.err != nil {
		return nil
	}
	x, _ := s.mix("output_hc", res)
	return x
}

// trunk 按层处理一批连续位置。调用方只取最后一个位置做词表预测。
func (s *session) trunk(ids ...int) vector {
	res := make(vector, len(ids)*wide)
	for t, id := range ids {
		emb := s.tensors["token_embd.weight"].row(id)
		for i := range streams {
			copy(res[t*wide+i*width:], emb)
		}
	}
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		if i == 1 {
			for t, id := range ids {
				s.ple(id, res[t*wide:(t+1)*wide])
			}
		}
		x, inject := s.mix(p+"hc_attn", res)
		var y vector
		if i%4 == 3 {
			y = s.attention(p, &s.blocks[i], x)
		} else {
			y = s.recurrent(i-i/4, p, &s.blocks[i], x)
		}
		combine(res, y, inject)
		x, inject = s.mix(p+"hc_ffn", res)
		combine(res, s.moe(p, x), inject)
		if s.err != nil {
			return nil
		}
	}
	s.pos += len(ids)
	return res[len(res)-wide:]
}

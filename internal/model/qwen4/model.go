package qwen4

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/dyike/perch/internal/compute"
)

const (
	RoutedExpertCount = 256 // 每层可选的专家总数，每个位置只激活其中 8 个。
	width             = 2048
	streams           = 4
	wide              = streams * width
	layers            = 40 // 第 41 块用于 MTP 辅助预测，不属于主干。
	MaxContext        = compute.QwenContext
)

type vector = []float32
type state struct {
	slot       int
	conv, k, v vector
}
type session struct {
	chunks     []prefixChunk
	peers      []*session // 合批时每行对应独立会话。
	recording  bool
	confidence float32 // 草稿层选中词在候选词表内的概率。
	verified   int     // 主干在最后一个有效位置选出的下一个 token。
	draft      *session
	rows       vector // 推测时保留当前批的完整主干输出，供错位输入与多位置验证使用。
	err        error
	*Model
	blocks     [layers]state
	prev       [2]uint64
	pleHistory vector
	// 每层依次消费混合输入和子层增量，跨层复用。单位置路径的返回值可被调用方保留。
	mixBuf, deltaBuf vector
	// 短批由会话持有。上一次混合的写回系数要保留到下一次混合消费完毕。
	shortMix             [2]vector
	shortIndex           int
	shortDelta, rollback vector
	pos                  int
}

func resizeShort(buf *vector, n int) vector {
	if cap(*buf) < n {
		*buf = make(vector, n)
	}
	return (*buf)[:n]
}

func (s *session) reuseShort(state *compute.ResidualBatch, n int) bool {
	return state != nil && n <= 8 && s.DeviceDecode && !s.recording && s.peers == nil && !s.disableShortBuffers
}

// 上一子层的增量已由中间的残差混合读完，输出区可以直接覆盖。
func (s *session) deltaOutput(state *compute.ResidualBatch, n int) vector {
	if s.reuseShort(state, n) {
		return resizeShort(&s.shortDelta, n*width)
	}
	return batchBuffer(&s.deltaBuf, n*width)
}

func packedBuffer(buf *[]byte, n int) []byte {
	if cap(*buf) < n {
		*buf = make([]byte, n)
	}
	*buf = (*buf)[:n]
	return *buf
}

func batchBuffer(buf *vector, n int) vector {
	if n <= 8*width {
		return make(vector, n)
	}
	if cap(*buf) < n {
		*buf = make(vector, n)
	}
	return (*buf)[:n]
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
	return groupedWidth(x, w, width)
}
func groupedWidth(x, w vector, width int) vector {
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
	x, inject, _ := s.mixRoute(name, res, compute.PackedMatrix{}, nil, false)
	return x, inject
}

// 主向量留在设备时只取回写回系数和门控参数或路由分数。
func (s *session) mixRoute(name string, res vector, router compute.PackedMatrix, state *compute.ResidualBatch, attention bool) (vector, vector, vector) {
	x := res
	if state == nil {
		x = grouped(res, s.values(name+"_norm"))
	} else {
		t := s.tensors[name+"_norm.weight"]
		if t.kind == f32 {
			state.NormBytes = t.data
			state.Norm = nil
		} else {
			state.NormBytes = nil
			state.Norm = t.values()
		}
		state.KeepInput = !s.HostMix && (router.Rows != 0 || attention)
	}
	down := name + "_down"
	head := name == "output_hc" || name == "blk.40.nextn.hc_head"
	if !head {
		down += "_inject"
	}
	if !s.SplitMix {
		n := len(res) / wide
		keep := state != nil && state.KeepInput
		projected := compute.MixProjectionSize(router.Rows, keep)
		size := n * (width + streams + projected)
		var out vector
		if s.reuseShort(state, n) {
			s.shortIndex ^= 1
			out = resizeShort(&s.shortMix[s.shortIndex], size)
		} else if n > 8 {
			out = batchBuffer(&s.mixBuf, size)
		} else {
			out = make(vector, size)
		}
		if head {
			out = out[:n*width]
		}
		if s.err == nil {
			s.err = s.gpu.MixStreams(s.matrix(down), s.matrix(name+"_up"), router, x, out, state)
		}
		cut := len(out) - n*projected
		if keep {
			return nil, out[n*width : cut], out[cut:]
		}
		return out[:n*width], out[n*width : cut], out[cut:]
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
	return y, z[256:], nil
}
func combine(res, y, inject vector) {
	combineWidth(res, y, inject, width)
}
func combineWidth(res, y, inject vector, width int) {
	wide := streams * width
	for t := range len(res) / wide {
		for h, g := range inject[t*streams : (t+1)*streams] {
			a := 2 * sigmoid(g/streams)
			start := t*wide + h*width
			dst := res[start : start+width]
			for j, v := range y[t*width : (t+1)*width] {
				dst[j] += a * v
			}
		}
	}
}

// PLE 用最近两、三个 token 的散列值在第二个 GGUF 分片中查表。
func (s *session) ple(ids []int, res vector, state *compute.ResidualBatch) {
	s.pleWidth(ids, res, state, width)
}

func (s *session) pleWidth(ids []int, res vector, state *compute.ResidualBatch, width int) {
	x := batchBuffer(&s.buffers.ple, len(ids)*width)
	var packed []byte
	if !s.recording {
		emb := s.tensors["per_layer_token_embd.weight"]
		if state != nil && len(s.buffers.tokensIQ4) > 0 && emb.kind == iq4 && emb.stride == 72 && emb.cols == 128 {
			packed = packedBuffer(&s.buffers.pleIQ4, len(ids)*16*72)
		}
		s.prev = s.gatherPLE(ids, x, packed, s.prev)
	}
	s.applyPLE(ids, res, state, width, x, packed)
}

func pleNext(prev [2]uint64, id int) [2]uint64 {
	const eos = 248044
	if id == eos {
		return [2]uint64{eos, eos}
	}
	return [2]uint64{uint64(id), prev[0]}
}

// gatherPLE reads only the token table and the two preceding IDs for a
// single sequence. Batched decode instead advances each peer separately.
func (s *session) gatherPLE(ids []int, x vector, packed []byte, prev [2]uint64) [2]uint64 {
	emb := s.tensors["per_layer_token_embd.weight"]
	dst := x
	for j, id := range ids {
		if s.peers != nil {
			prev = s.peers[j].prev
		}
		hash := uint64(id) * s.mult[0]
		for i, t := range prev {
			hash ^= t * s.mult[i+1]
			for h := i * 8; h < (i+1)*8; h++ {
				row := hash%s.mod[h] + s.offset[h]
				offset := int(row) * emb.stride
				if packed != nil {
					copy(packed[(j*16+h)*72:], emb.data[offset:offset+72])
				} else {
					unpack(emb.kind, emb.data[offset:offset+emb.stride], dst[:emb.cols])
				}
				dst = dst[emb.cols:]
			}
		}
		prev = pleNext(prev, id)
		if s.peers != nil {
			s.peers[j].prev = prev
		}
	}
	return prev
}

func (s *session) applyPLE(ids []int, res vector, state *compute.ResidualBatch, width int, x vector, packed []byte) {
	wide := streams * width
	const prefix = "blk.1.ple_"
	if (len(ids) > 8 || state != nil) && s.err == nil {
		if s.pleHistory == nil {
			s.pleHistory = make(vector, 9*wide)
		}
		w := compute.PLEBatch{
			PackedIQ4: packed,
			State:     state,
			Key:       s.matrix(prefix + "key"), Value: s.matrix(prefix + "value"),
			KeyNorm: s.values(prefix + "norm_key"), QueryNorm: s.values(prefix + "norm_query"),
			ConvNorm: s.values(prefix + "norm_conv"), Conv: s.values(prefix + "conv1d"),
		}
		if s.peers != nil {
			s.pleHistory = make(vector, 10*wide*len(ids))
			for i, peer := range s.peers {
				copy(s.pleHistory[i*10*wide:], peer.pleHistory)
			}
		}
		used, err := s.gpu.PLE(w, x, res, s.pleHistory)
		if s.peers != nil && used && err == nil {
			for i, peer := range s.peers {
				copy(peer.pleHistory, s.pleHistory[(i*10+1)*wide:])
			}
		}
		if err != nil || used {
			s.err = err
			return
		}
	}
	if state != nil {
		if s.err == nil {
			s.err = fmt.Errorf("device PLE unavailable with pending residual")
		}
		return
	}
	key := groupedWidth(s.mat(prefix+"key", x), s.values(prefix+"norm_key"), width)
	query := groupedWidth(res, s.values(prefix+"norm_query"), width)
	value := s.mat(prefix+"value", x)
	gated := make(vector, len(res))
	for i := 0; i < len(res); i += width {
		a := dot(key[i:i+width], query[i:i+width]) / float32(math.Sqrt(float64(width)))
		if a != 0 {
			a = float32(math.Copysign(math.Sqrt(max(1e-6, math.Abs(float64(a)))), float64(a)))
		}
		g := sigmoid(a)
		offset := i / wide * width
		for j, v := range value[offset : offset+width] {
			gated[i+j] = v * g
		}
	}
	normalized := groupedWidth(gated, s.values(prefix+"norm_conv"), width)
	w := s.values(prefix + "conv1d")
	for t := range ids {
		start := t * wide
		conv := convolve(&s.pleHistory, normalized[start:start+wide], w, 3)
		for j, c := range conv {
			res[start+j] += gated[start+j] + c
		}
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
func (s *session) recurrent(layer int, p string, b *state, x, ab vector, next *compute.ResidualBatch) vector {
	if len(ab) == 0 {
		ab = s.mat(p+"ssm_beta_alpha", x)
	}
	tokens := len(ab) / 64
	deviceGates := next != nil && next.DeviceGates
	if !deviceGates {
		a, dt := s.tensors[p+"ssm_a"].values(), s.tensors[p+"ssm_dt.bias"].values()
		for t := range tokens {
			ab := ab[t*64 : (t+1)*64]
			for h := range 32 {
				alpha := float64(ab[32+h] + dt[h])
				ab[32+h] = sigmoid(ab[h])
				ab[h] = float32(math.Exp(float64(a[h]) * (max(alpha, 0) + math.Log1p(math.Exp(-math.Abs(alpha))))))
			}
		}
	}
	if !s.SplitDelta {
		weights := compute.RecurrentWeights{Next: next, QKV: s.matrix(p + "attn_qkv_gate"), Out: s.matrix(p + "ssm_out"), Conv: s.tensors[p+"ssm_conv1d.weight"].data, Norm: s.tensors[p+"ssm_norm.weight"].data}
		if deviceGates {
			at, dtt := s.tensors[p+"ssm_a"], s.tensors[p+"ssm_dt.bias"]
			if at.kind == f32 && dtt.kind == f32 {
				weights.ABytes, weights.DTBytes = at.data, dtt.data
			} else {
				weights.A, weights.DT = at.values(), dtt.values()
			}
		}
		out := s.deltaOutput(next, tokens)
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

// 同一位置所有层、所有注意力头使用相同的旋转角度。
var ropeCache struct {
	sync.Mutex
	table []float32
}

// 按实际访问的位置扩容，不因模型声明了百万词元窗口就在启动时计算整张表。
// 已发布的切片只读，别的会话扩容时老切片仍然有效。
func ropeTable(end int) []float32 {
	ropeCache.Lock()
	defer ropeCache.Unlock()
	old := ropeCache.table
	if len(old) >= end*64 {
		return old
	}
	rows := compute.QwenDenseContext
	for rows < end {
		rows *= 2
	}
	table := make([]float32, rows*64)
	copy(table, old)
	for i := range 32 {
		freq := math.Pow(1e7, -float64(i)/32)
		for pos := len(old) / 64; pos < rows; pos++ {
			sn, cs := math.Sincos(float64(pos) * freq)
			table[pos*64+i], table[pos*64+i+32] = float32(sn), float32(cs)
		}
	}
	ropeCache.table = table
	return table
}

func rotate(x, w vector, pos int) {
	norm(x, w)
	angles := ropeTable(pos + 1)
	for i := range 32 {
		a, b := x[i], x[i+32]
		sn, cs := angles[pos*64+i], angles[pos*64+i+32]
		x[i], x[i+32] = a*cs-b*sn, a*sn+b*cs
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
func (s *session) attentionIndex(prefix string, angles []float32) compute.AttentionIndex {
	if !s.indexed {
		return compute.AttentionIndex{}
	}
	return s.attentionIndexWeights(prefix, angles)
}

func (m *Model) attentionIndexWeights(prefix string, angles []float32) compute.AttentionIndex {
	return compute.AttentionIndex{Rope: angles, Query: m.matrix(prefix + "indexer.q_proj"), Key: m.matrix(prefix + "indexer.k_proj"), QNorm: m.matrix(prefix + "indexer.q_norm"), KNorm: m.matrix(prefix + "indexer.k_norm")}
}

func (s *session) attention(p string, b *state, x vector, next *compute.ResidualBatch) vector {
	n := len(x) / width
	if next != nil {
		n = len(next.Delta) / width
	}
	qw, kw := s.values(p+"attn_q_norm"), s.values(p+"attn_k_norm")
	if (n > 8 || next != nil) && s.err == nil {
		total := len(b.k) + n*512
		end := s.pos + n
		if len(s.peers) > 0 {
			end = 0
			for _, peer := range s.peers {
				end = max(end, peer.pos+1)
			}
		}
		angles := ropeTable(end)
		if s.vision != nil {
			angles = s.vision.angles
		}
		batch := compute.AttentionBatch{
			Next:  next,
			Query: s.matrix(p + "attn_q"), Key: s.matrix(p + "attn_k"), Value: s.matrix(p + "attn_v"), Output: s.matrix(p + "attn_output"),
			QNorm: qw, KNorm: kw,
		}
		if len(s.peers) == 0 {
			batch.Angles = angles[s.pos*64 : (s.pos+n)*64]
		} else {
			batch.Angles = make(vector, 64*n)
			for i, peer := range s.peers {
				copy(batch.Angles[i*64:], angles[peer.pos*64:(peer.pos+1)*64])
			}
		}
		if b.slot != 0 && next != nil {
			batch.Index = s.attentionIndex(p, angles)
			batch.Slot = b.slot
			batch.Past = s.pos
		} else {
			batch.K = slices.Grow(b.k, n*512)[:total]
			batch.V = slices.Grow(b.v, n*512)[:total]
		}
		y := s.deltaOutput(next, n)
		used, err := s.gpu.Attention(batch, x, y)
		if err != nil || used {
			s.err = err
			b.k, b.v = batch.K, batch.V
			return y
		}
	}
	if next != nil {
		if s.err == nil {
			s.err = fmt.Errorf("device attention unavailable with pending input")
		}
		return nil
	}
	return s.hostAttention(p, b, x, qw, kw, n, 16)
}

// Both trunks use two KV heads and interleave each 256-wide query with its gate.
func (s *session) hostAttention(p string, b *state, x, qw, kw vector, n, heads int) vector {
	qg, k, v := s.mat(p+"attn_q", x), s.mat(p+"attn_k", x), s.mat(p+"attn_v", x)
	// 整批旋转后追加历史。每次查询的可见上限仍是自己的绝对位置。
	for t := range n {
		pos := s.pos + t
		for j := t * 512; j < (t+1)*512; j += 256 {
			rotate(k[j:j+256], kw, pos)
		}
		for j := t * (heads * 512); j < (t+1)*(heads*512); j += 512 {
			rotate(qg[j:j+256], qw, pos)
		}
	}
	b.k = append(b.k, k...)
	b.v = append(b.v, v...)
	out := make(vector, n*(heads*256))
	for t := range n {
		pos := s.pos + t
		qg := qg[t*(heads*512) : (t+1)*(heads*512)]
		out := out[t*(heads*256) : (t+1)*(heads*256)]
		scores := make(vector, pos+1)
		for h := range heads {
			q := qg[h*512 : h*512+256]
			for t := range scores {
				i := t*512 + h/(heads/2)*256
				scores[t] = dot(q, b.k[i:i+256]) / 16
			}
			softmax(scores)
			y := out[h*256 : h*256+256]
			for t, a := range scores {
				i := t*512 + h/(heads/2)*256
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

func (s *session) moe(p string, x, scores vector, next *compute.ResidualBatch) vector {
	if len(scores) == 0 {
		scores = s.mat(p+"ffn_gate_inp", x)
	}
	// 设备保留主向量时，路由内核已按分数降序选出八个专家。
	compact := x == nil
	n := len(scores) / compute.MixProjectionSize(256, compact)
	ids := make([]int, n*8)
	weight := make(vector, n*8)
	// 每个位置从自己的 256 个分数里选出 8 个专家，分别归一化。
	for t := range n {
		if next != nil && next.DeviceRoute {
			break
		}
		ids, weight := ids[t*8:(t+1)*8], weight[t*8:(t+1)*8]
		if compact {
			row := scores[t*16 : (t+1)*16]
			for i := range ids {
				ids[i] = int(row[i])
			}
			copy(weight, row[8:])
			softmax(weight)
			continue
		}
		scores := scores[t*256 : (t+1)*256]
		// 只扫描一遍，保留降序前八名。同分时先遇到的较小 ID 优先。
		for j, v := range scores {
			if j >= 8 && v <= weight[7] {
				continue
			}
			i := min(j, 7)
			for i > 0 && v > weight[i-1] {
				ids[i], weight[i] = ids[i-1], weight[i-1]
				i--
			}
			ids[i], weight[i] = j, v
		}
		softmax(weight)
	}
	if !s.SplitMoE {
		y := s.deltaOutput(next, n)
		if s.err == nil {
			w := s.expertWeights(p)
			w.Next = next
			s.err = s.gpu.Experts(w, ids, weight, x, y)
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

// ClearPrefix 让下次输入从位置零开始，重置 GPU 上的历史状态。
func (m *Model) ClearPrefix() {
	m.cached = nil
	m.prefix = nil
}

func (m *Model) newSession() *session {
	m.ClearPrefix()
	return &session{Model: m, prev: [2]uint64{248044, 248044}}
}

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
	return s.trunkRows(ids, nil)
}

func (s *session) trunkRows(ids []int, draftReady *bool) vector {
	var res vector
	device := (len(ids) > 8 || s.DeviceDecode) && !s.SplitMix && !s.SplitMoE && !s.HostMix && s.gpu.DevicePrefill()
	s.buffers.tokensIQ4 = s.buffers.tokensIQ4[:0]
	table := s.tensors["token_embd.weight"]
	gpu, canPack := s.gpu.(interface{ UsePackedEmbedding() bool })
	if s.vision == nil && device && len(ids) >= 96 && s.peers == nil && !s.recording && s.flash == nil &&
		(!s.MTP || draftReady != nil) && table.kind == iq4 && table.stride == 64*18 &&
		canPack && gpu.UsePackedEmbedding() {
		packed := packedBuffer(&s.buffers.tokensIQ4, len(ids)*table.stride)
		for i, id := range ids {
			copy(packed[i*table.stride:], table.data[id*table.stride:(id+1)*table.stride])
		}
	}
	// 设备草稿预填充只保留最后一行。推测验证和合批的完整输出不能复用。
	if len(ids) > 8 && (!s.MTP || len(s.buffers.tokensIQ4) > 0) && s.peers == nil && !s.recording {
		res = batchBuffer(&s.buffers.embedding, len(ids)*wide)
	} else {
		res = make(vector, len(ids)*wide)
	}
	if len(ids) > 8 && s.DeviceDecode {
		s.mixBuf, s.deltaBuf = s.buffers.mix, s.buffers.delta
		defer func() {
			s.buffers.mix, s.buffers.delta = s.mixBuf, s.deltaBuf
			s.mixBuf, s.deltaBuf = nil, nil
		}()
	}
	if !s.recording && len(s.buffers.tokensIQ4) == 0 {
		for t, id := range ids {
			emb := res[t*wide : t*wide+width]
			if s.vision != nil && s.vision.embeddings[s.pos+t] != nil {
				copy(emb, s.vision.embeddings[s.pos+t])
			} else {
				unpack(table.kind, table.data[id*table.stride:(id+1)*table.stride], emb)
			}
			for i := 1; i < streams; i++ {
				copy(res[t*wide+i*width:], emb)
			}
		}
	}
	var state *compute.ResidualBatch
	// 连续路径从首层开始保留残差。其他后端可在 PLE 之后再切换。
	startResidual := func() *compute.ResidualBatch {
		return &compute.ResidualBatch{
			PackedIQ4: s.buffers.tokensIQ4, Initial: res,
			Delta: batchBuffer(&s.buffers.initial, len(ids)*width),
			Scale: make(vector, len(ids)*streams),
		}
	}
	if device {
		state = startResidual()
	}
	update := func(y, inject vector, final bool) {
		if state == nil {
			combine(res, y, inject)
			return
		}
		if final && (state.DeviceRoute || state.DeviceFinal) {
			return
		}
		if final && (s.MTP || s.peers != nil) {
			combine(res, y, inject)
			return
		}
		if final {
			combine(res[len(res)-wide:], y[len(y)-width:], inject[len(inject)-streams:])
			return
		}
		if !state.DeviceScale {
			for i, g := range inject {
				inject[i] = 2 * sigmoid(g/streams)
			}
		}
		state.Initial = nil
		state.Delta, state.Scale = y, inject
	}
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		if i == 1 {
			if len(ids) <= 8 && !device {
				for j := range ids {
					s.ple(ids[j:j+1], res[j*wide:(j+1)*wide], nil)
				}
			} else {
				s.ple(ids, res, state)
			}
			if state == nil && len(ids) > 8 && !s.SplitMix {
				state = startResidual()
			}
		}
		// 循环层可在设备上直接消费每个位置的 64 个门控参数。
		var params compute.PackedMatrix
		if i%4 != 3 && state != nil && !s.HostMix && !s.SplitDelta {
			params = s.matrix(p + "ssm_beta_alpha")
		}
		var attn *compute.ResidualBatch
		if device && i%4 == 3 {
			attn = state
			if s.DeviceDecode {
				s.blocks[i].slot = i/4 + 1
			}
		}
		x, inject, ab := s.mixRoute(p+"hc_attn", res, params, state, attn != nil)
		if s.err == nil && s.MTP && s.flash != nil && i >= 20 && i%4 == 0 {
			s.err = s.flash.gpu.CaptureFlash((i-20)/4, len(ids))
		}
		if s.err != nil {
			return nil
		}
		var y vector
		if i%4 == 3 {
			y = s.attention(p, &s.blocks[i], x, attn)
		} else {
			y = s.recurrent(i-i/4, p, &s.blocks[i], x, ab, state)
		}
		update(y, inject, false)
		if state != nil && i == layers-1 {
			state.KeepDraft = draftReady != nil
			state.Last = res[len(res)-wide:]
			if s.MTP || s.peers != nil {
				state.Last = res
			}
		}
		var router compute.PackedMatrix
		if !s.SplitRouter && !s.SplitMix && !s.SplitMoE {
			router = s.matrix(p + "ffn_gate_inp")
		}
		if state != nil {
			state.NextMixer = i > 0 && i < layers-1
			state.DeviceRoute = s.DeviceDecode && router.Rows == 256
		}
		x, inject, scores := s.mixRoute(p+"hc_ffn", res, router, state, false)
		if s.err != nil {
			return nil
		}
		next := state
		if i == layers-1 && state != nil && state.DeviceFinal {
			// 路由仍由主机选择，最后一次残差相加直接使用 GPU 上的专家结果。
			for j, v := range inject {
				inject[j] = 2 * sigmoid(v/streams)
			}
			state.Scale = inject
		} else if i == layers-1 && (state == nil || !state.DeviceRoute) {
			next = nil
		}
		update(s.moe(p, x, scores, next), inject, i == layers-1)
		if s.err != nil {
			return nil
		}
	}
	if draftReady != nil && state != nil {
		*draftReady = state.DraftReady
	}
	if s.MTP || s.peers != nil {
		s.rows = res
	}
	if s.MTP && s.flash != nil {
		if err := s.flash.gpu.CommitFlash(s.pos, len(ids)); err != nil {
			s.err = err
			return nil
		}
	}
	s.pos += len(ids)
	return res[len(res)-wide:]
}

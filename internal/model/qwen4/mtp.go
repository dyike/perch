package qwen4

import (
	"fmt"
	"slices"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// 单请求自动模式下，置信度较低的候选很少抵消额外一行主干验证的开销。
const autoDraftThreshold = 0.35

func (m *Model) draftFloor() float32 {
	if m.GufoMTP {
		return 0
	}
	if m.draftThreshold != 0 {
		return m.draftThreshold
	}
	if m.MTPDepth != 0 || m.legacyDraftPolicy {
		return .20
	}
	return autoDraftThreshold
}

// MTP 的第 i 行由主干第 i 行残差与第 i+1 个 token 组成。
// 两者先分别归一化，四条流共用同一个词嵌入，隐藏向量按整行归一化。
func (s *session) predict(hidden vector, ids []int, kvOnly bool, recent ...int) (int, error) {
	return s.predictRows(hidden, ids, kvOnly, false, recent...)
}

func (s *session) predictRows(hidden vector, ids []int, kvOnly, device bool, recent ...int) (int, error) {
	const p = "blk.40."
	n := len(ids)
	if n < 1 || n > compute.MaxPrefillBatch || !device && (n > compute.MaxPrefillBatch/streams || len(hidden) != n*wide) || device && !kvOnly || !kvOnly && n != 1 {
		return 0, fmt.Errorf("invalid draft batch %d", n)
	}
	res, x, g, err := s.draftInput(hidden, ids, kvOnly, device)
	if err != nil {
		return 0, err
	}
	// 草稿有自己的注意力历史。补齐历史时不投影查询，也不运行专家。
	angles := ropeTable(s.pos + n)
	if s.vision != nil {
		angles = s.vision.angles
	}
	batch := compute.AttentionBatch{Index: s.attentionIndex(p, angles), Draft: true, Past: s.pos,
		Query: s.matrix(p + "attn_q"), Key: s.matrix(p + "attn_k"), Value: s.matrix(p + "attn_v"), Output: s.matrix(p + "attn_output"),
		QNorm: s.values(p + "attn_q_norm"), KNorm: s.values(p + "attn_k_norm"), Angles: angles[s.pos*64 : (s.pos+n)*64],
	}
	if device {
		batch.DraftRows = n
	}
	var y vector
	if !kvOnly {
		y = make(vector, width)
	}
	used, err := s.gpu.Attention(batch, x, y)
	if err != nil {
		return 0, err
	}
	if !used {
		return 0, fmt.Errorf("MTP requires device draft attention")
	}
	s.pos += n
	if kvOnly {
		return 0, nil
	}
	combine(res, y, g)
	x, g = s.mix(p+"hc_ffn", res)
	y = s.moe(p, x, nil, nil)
	if s.err != nil {
		return 0, s.err
	}
	combine(res, y, g)
	s.rows = res // 继续猜下一个词时，主干还没验证，先使用草稿层自己的残差。
	s.confidence = 0
	x, _ = s.mix(p+"nextn.hc_head", res)
	if s.err != nil {
		return 0, s.err
	}
	// 常用低编号 token 使用词表前缀，汉字可追加专用词表，其余高编号词保留完整投影。
	if gpu, ok := s.gpu.(interface {
		DraftToken(compute.PackedMatrix, []float32, int, []int) (int, float32, error)
	}); ok {
		id, prob, err := gpu.DraftToken(s.matrix("output"), x, ids[0], recent)
		s.confidence = prob
		if err == nil && prob < s.draftFloor() {
			return -1, nil
		}
		return id, err
	}
	return s.gpu.Greedy(s.matrix("output"), x)
}

// 消费输入，补齐草稿层历史。首行没有前一个隐藏向量。
func (s *session) consume(ids []int) vector {
	prev := s.rows
	var ready bool
	var request *bool
	if gpu, ok := s.gpu.(interface{ UseDraftMix() bool }); ok && len(ids) >= 96 && s.draft != nil && s.flash == nil && s.peers == nil && s.DeviceDecode && gpu.UseDraftMix() && s.tensors["blk.40.nextn.eh_proj.weight"].kind == q5k {
		request = &ready
		// 当前批可能复用主干输入缓冲区，先保留跨批的一行。
		if len(prev) > 0 {
			prev = slices.Clone(prev[len(prev)-wide:])
		}
	}
	res := s.trunkRows(ids, request)
	if s.flash != nil || s.draft == nil || s.err != nil {
		return res
	}
	// 四条流各占一行。首行跨批次时从上次主干末尾取隐藏向量。
	start := 0
	if len(prev) == 0 {
		start = 1
	}
	if ready {
		// 末层残差仍在 GPU，上一批的末行连接当前批的首个词元。
		_, s.err = s.draft.predictRows(prev, ids[start:], true, true)
		s.rows = res
		return res
	}
	for start < len(ids) {
		end := min(len(ids), start+compute.MaxPrefillBatch/streams)
		var h vector
		if start == 0 {
			h = make(vector, end*wide)
			copy(h, prev[len(prev)-wide:])
			copy(h[wide:], s.rows[:(end-1)*wide])
		} else {
			h = s.rows[(start-1)*wide : (end-1)*wide]
		}
		if _, err := s.draft.predict(h, ids[start:end], true); err != nil {
			s.err = err
			return nil
		}
		start = end
	}
	return res
}

type checkpointer interface {
	BeginVerify(rows int) error
	EndVerify(keep int) error
	GreedyBatch(compute.PackedMatrix, []float32) ([]int, error)
}

// step 最后一个输出留给 Generate 统一处理停止标记和流式回调。
func (s *session) step(id, remaining int, history []int, streak int, policy *gufoPolicy, r *Result) (vector, error) {
	if s.draft == nil {
		return s.hidden(id), s.err
	}
	if remaining == 1 {
		h := s.consume([]int{id})
		if s.err != nil {
			return nil, s.err
		}
		x, _ := s.mix("output_hc", h)
		return x, s.err
	}
	if s.flash != nil {
		return s.flashStep(id, remaining, r)
	}
	if s.draft.pos != s.pos-1 {
		return nil, fmt.Errorf("MTP position mismatch: %d vs %d", s.draft.pos, s.pos)
	}
	if s.GufoMTP {
		return s.gufoStep(id, remaining, history, policy, r)
	}
	start := time.Now()
	chain := []int{id}
	hidden := s.rows[len(s.rows)-wide:]
	limit := min(remaining-1, 3)
	if s.MTPDepth > 0 {
		limit = min(limit, s.MTPDepth)
	}
	// 命中率低时验证多行的代价难以摊平。只在长片段复现时继续批量复制。
	conservative := !s.legacyDraftPolicy && s.MTPDepth == 0 && r.Draft >= 4 && 3*r.Accepted < 2*r.Draft
	if copied, matched := lookupDraft(history, limit); len(copied) > 0 {
		// 从本次请求中找到重复片段，只需为已确认的 id 追加草稿 KV。
		if conservative && matched < 8 {
			copied = copied[:1]
		}
		if _, err := s.draft.predict(hidden, chain, true); err != nil {
			return nil, err
		}
		r.Copied += len(copied)
		r.Draft += len(copied)
		r.DraftTime += time.Since(start)
		return s.verify(append(chain, copied...), r)
	}
	// 自动策略优先复用原文。连续两次命中后才延长神经网络预测，
	// 一旦跳过或部分拒绝，下一轮重新从单个候选开始。
	gate := float32(0.90)
	if s.MTPDepth == 0 {
		gate = 0.95
		if conservative {
			limit = 1
		} else {
			limit = min(limit, 1+streak/2)
		}
	}
	for len(chain) <= limit {
		candidate, err := s.draft.predict(hidden, chain[len(chain)-1:], false, history[max(0, len(history)-4):]...)
		if err != nil {
			return nil, err
		}
		r.Draft++
		if candidate < 0 || candidate == 248044 || candidate == 248046 || len(chain) > 1 && s.draft.confidence < 0.50 {
			r.Skipped++
			break
		}
		chain = append(chain, candidate)
		if s.draft.confidence < gate {
			break
		}
		hidden = s.draft.rows
	}
	r.DraftTime += time.Since(start)
	// 只有首个输入用的是真实主干残差。后续草稿 KV 必须由验证后的行重建。
	s.draft.pos = s.pos
	if len(chain) == 1 {
		return s.hidden(id), s.err
	}
	return s.verify(chain, r)
}

type wideCopier interface {
	CanVerifyCopy() bool
	BeginCopy(int) error
	EndCopy(bool) error
}

// verify 只提交连续命中的前缀。chain[0] 是上一轮已发出、尚未经过主干的词。
func (s *session) verify(chain []int, r *Result) (vector, error) {
	start := time.Now()
	cp := s.gpu.(checkpointer)
	origin, prev := s.pos, s.prev
	var history vector
	var copyGPU wideCopier
	if len(chain) > 8 {
		var ok bool
		copyGPU, ok = s.gpu.(wideCopier)
		if !ok || !copyGPU.CanVerifyCopy() {
			return nil, fmt.Errorf("unsupported wide verification")
		}
		if err := copyGPU.BeginCopy(len(chain)); err != nil {
			return nil, err
		}
		history = resizeShort(&s.rollback, len(s.pleHistory))
		copy(history, s.pleHistory)
	} else {
		if err := cp.BeginVerify(len(chain)); err != nil {
			return nil, err
		}
		history = resizeShort(&s.rollback, (len(chain)-1)*wide)
		copy(history, s.pleHistory[wide:len(chain)*wide])
	}
	finish := func(keep int) error {
		if copyGPU != nil {
			return copyGPU.EndCopy(keep == len(chain))
		}
		return cp.EndVerify(keep)
	}
	s.trunk(chain...)
	// 一次混合全部候选的四路残差，避免逐行往返 GPU。
	var heads vector
	if s.err == nil {
		heads, _ = s.mix("output_hc", s.rows[:len(chain)*wide])
	}
	if s.err != nil {
		finish(len(chain))
		return nil, s.err
	}
	actual, err := cp.GreedyBatch(s.matrix("output"), heads)
	if err != nil {
		finish(len(chain))
		return nil, err
	}
	keep := 1
	for keep < len(chain) && actual[keep-1] == chain[keep] {
		keep++
	}
	s.verified = actual[keep-1]
	r.VerifyTime += time.Since(start)
	r.VerifyBatches++
	r.Widths[len(chain)-1]++
	start = time.Now()
	if err := finish(keep); err != nil {
		return nil, err
	}
	if drop := len(chain) - keep; drop > 0 {
		if copyGPU != nil {
			// 宽批只保存起点。拒绝后按短批重放正确前缀，恢复 PLE、循环状态和草稿所需的隐藏行。
			s.pos, s.prev = origin, prev
			copy(s.pleHistory, history)
			kept := s.rows[:keep*wide]
			for off := 0; off < keep; off += 8 {
				s.trunk(chain[off:min(keep, off+8)]...)
				if s.err != nil {
					return nil, s.err
				}
				copy(kept[off*wide:], s.rows)
			}
			s.rows = kept
		} else {
			s.pos -= drop
			if keep > 1 {
				prev[0] = uint64(chain[keep-2])
			}
			s.prev = [2]uint64{uint64(chain[keep-1]), prev[0]}
			// 将当前九行历史向右移 drop 行，用原历史中从 keep 开始的行补齐。
			copy(s.pleHistory[drop*wide:], s.pleHistory)
			copy(s.pleHistory, history[(keep-1)*wide:])
			s.rows = s.rows[:keep*wide]
		}
		r.Restores++
		r.RestoreTime += time.Since(start)
	}
	if keep > 1 {
		if s.flash == nil {
			if _, err := s.draft.predict(s.rows[:(keep-1)*wide], chain[1:keep], true); err != nil {
				return nil, err
			}
		}
		r.Accepted += keep - 1
		r.IDs = append(r.IDs, chain[1:keep]...)
	}
	return nil, nil
}

// lookupDraft 在本次请求的已确认 token 中查找最长相同后缀，同长取最近一处。
// 至少四个词连续匹配才尝试复制，周期短于候选数时允许循环。主干仍逐词确认。
func lookupDraft(history []int, limit int) ([]int, int) {
	n := len(history)
	if n < 5 || limit <= 0 {
		return nil, 0
	}
	longest, end := 3, 0
	for j := n - 1; j > longest; j-- {
		matched := 0
		for matched < j && matched < 32 && history[j-1-matched] == history[n-1-matched] {
			matched++
		}
		if matched > longest {
			longest, end = matched, j
		}
		if longest == 32 {
			break
		}
	}
	if end == 0 {
		return nil, 0
	}
	var out []int
	for i := 0; i < limit; i++ {
		token := history[end+i%(n-end)]
		if token >= 248044 {
			break
		}
		out = append(out, token)
	}
	return out, longest
}

func (s *session) draftInput(hidden vector, ids []int, kvOnly, device bool) (vector, vector, vector, error) {
	const p = "blk.40."
	n := len(ids)
	if gpu, ok := s.gpu.(interface {
		UseDraftMix() bool
		DraftMix(compute.DraftBatch, []float32, []float32, []float32) error
	}); kvOnly && n >= 8 && ok && gpu.UseDraftMix() && s.tensors[p+"nextn.eh_proj.weight"].kind == q5k {
		b := compute.DraftBatch{
			EH:    s.matrix(p + "nextn.eh_proj"),
			Down:  s.matrix(p + "hc_attn_down_inject"),
			Up:    s.matrix(p + "hc_attn_up"),
			ENorm: s.values(p + "nextn.enorm"), HNorm: s.values(p + "nextn.hnorm"),
			MixNorm: s.values(p + "hc_attn_norm"),
		}
		if device && len(s.buffers.tokensIQ4) > 0 {
			// 首批跳过第一个词元，跨批时使用整批。两者都是主干输入的后缀。
			packed := s.buffers.tokensIQ4
			b.PackedIQ4 = packed[len(packed)-n*64*18:]
			b.DeviceHidden, b.Previous = true, hidden
			return nil, nil, nil, gpu.DraftMix(b, nil, nil, nil)
		}
		embeddings := make(vector, n*width)
		t := s.tensors["token_embd.weight"]
		for i, id := range ids {
			unpack(t.kind, t.data[id*t.stride:(id+1)*t.stride], embeddings[i*width:(i+1)*width])
			s.draftEmbedding(s.pos+i, embeddings[i*width:])
		}
		if device {
			b.DeviceHidden, b.Previous = true, hidden
			return nil, nil, nil, gpu.DraftMix(b, nil, embeddings, nil)
		}
		out := make(vector, n*(width+streams))
		err := gpu.DraftMix(b, hidden, embeddings, out)
		return nil, out[:n*width], out[n*width:], err
	}
	if device {
		return nil, nil, nil, fmt.Errorf("missing device draft input")
	}
	ew, hw := s.values(p+"nextn.enorm"), s.values(p+"nextn.hnorm")
	input := make(vector, n*wide*2)
	h := make(vector, wide)
	for t, id := range ids {
		emb := s.tensors["token_embd.weight"].row(id)
		s.draftEmbedding(s.pos+t, emb)
		norm(emb, ew)
		copy(h, hidden[t*wide:(t+1)*wide])
		norm(h, hw)
		for i := range streams {
			offset := (t*streams + i) * 2 * width
			copy(input[offset:], emb)
			copy(input[offset+width:], h[i*width:(i+1)*width])
		}
	}
	res := s.mat(p+"nextn.eh_proj", input)
	x, g := s.mix(p+"hc_attn", res)
	if s.err != nil {
		return nil, nil, nil, s.err
	}
	return res, x, g, nil
}

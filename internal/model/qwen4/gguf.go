// Package qwen4 implements GPU inference for the pinned
// Qwen4-35B-A3B UD-Q4_K_XL checkpoint. See docs/learn_17.md.
package qwen4

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/tokenizer/qwen"
	mmap "github.com/edsrzf/mmap-go"
)

// 仅接受已核对过的两个 GGUF 头。形状、类型、偏移、分词表和网络结构均由头固定。
// 摘要不覆盖权重数据，不能用于检查数据区的磁盘损坏。
var shards = []struct {
	size   int64
	header int
	digest string
}{
	{24719106144, 11006560, "db8a39671d084224d8d1e4228f4d8a6e7854e4ace016ca15304a86b9f7ff20be"},
	{11520258240, 192, "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad"},
}

type tensor struct {
	data                              []byte
	cols, rows, experts, kind, stride int
}

// Accelerator accepts GGUF byte blocks without converting entire matrices.
type Accelerator interface {
	DevicePrefill() bool
	PLE(w compute.PLEBatch, x, res, history []float32) (bool, error)
	Attention(b compute.AttentionBatch, x, out []float32) (bool, error)
	Dense(compute.PackedMatrix, []float32, []float32) error
	Greedy(compute.PackedMatrix, []float32) (int, error)
	Recurrent(layer int, reset bool, w compute.RecurrentWeights, x, ab, out []float32) error
	MixStreams(down, up, router compute.PackedMatrix, x, out []float32, state *compute.ResidualBatch) error
	Experts(compute.ExpertWeights, []int, []float32, []float32, []float32) error
	Delta(layer int, reset bool, input, output []float32) error
	PreparePacked([]byte) error
	Mul([]byte, int, int, int, []int, []float32, []float32) error
}

type prefillBuffers struct {
	embedding, ple, initial, mix, delta vector
	tokensIQ4, pleIQ4                   []byte
}

type Model struct {
	vision              *visionInput
	ssdTokens           int
	ssdPath             string
	ssdLimit            int64
	artifact            string
	disableShortBuffers bool // 仅用于固定验证轨迹的基准对照。
	fixedDraftVocab     bool // 对照固定前缀和最近四词的汉字回退。
	// 同一模型的 GPU 工作区串行使用。只复用单次 trunk 内消费完的临时向量。
	buffers prefillBuffers

	flash             *flashDraft
	indexed           bool    // 需要跨 2048 的稀疏注意力或保留能继续增长的前缀。
	draftThreshold    float32 // 仅供对照测试，零值沿用默认策略。
	adaptiveMTP       bool    // 混合精度下按近期命中情况调整 Gufo 的单请求门槛。
	legacyDraftPolicy bool    // 对照测试时仅按连续命中次数扩展候选。
	decoder           stepDecoder
	MTP               bool // 加载第 41 层并启用推测解码。
	GufoMTP           bool // 使用 Gufo 单请求贪心候选策略。
	Gufo043           bool // 固定使用 0.43.0 的单请求阈值。
	MTPDepth          int  // 一轮最多提出 1 到 3 个候选，零值按命中情况和历史匹配自动选择。
	ReusePrefix       bool // 单个活跃对话。只有输入完整包含已计算的 token 序列才命中。
	cached            *session
	prefix            []int

	DeviceDecode  bool // 短批也使用设备残差及常驻 KV。
	tokenizer     *qwen.Qwen4Text
	merges        []string
	HostMix       bool // 对照实验，逐层回传主向量。
	SplitRouter   bool // 单独提交路由投影，作为同步次数和数值的对照。
	PrefillBatch  int  // 0 使用后端支持的最大批次。
	SerialPrefill bool // 逐位置执行，作为批处理的数值和性能基准。
	ReadLogits    bool // 第 20 步的对照路径，读回全部词表分数。
	SplitDelta    bool // 保留主机卷积和归一化作为对照。
	SplitMix      bool // 保留逐投影的残差混合作为对照。
	// SplitMoE 用于复现第 17 步的逐投影 GPU 基准。
	SplitMoE          bool
	gpu               Accelerator
	files             []mmap.MMap
	tensors           map[string]*tensor
	tokens            []string
	mult, offset, mod []uint64
}

func Open(dir string) (*Model, error) {
	m := &Model{tensors: make(map[string]*tensor)}
	for i, s := range shards {
		name := fmt.Sprintf("Qwen4-35B-A3B-UD-Q4_K_XL-%05d-of-00002.gguf", i+1)
		if err := m.mapFile(filepath.Join(dir, name), s.size, s.header, s.digest); err != nil {
			m.Close()
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return m, nil
}

func (m *Model) Close() error {
	var err error
	for _, file := range m.files {
		err = errors.Join(err, file.Unmap())
	}
	m.files = nil
	m.buffers = prefillBuffers{}
	return err
}

func (m *Model) mapFile(path string, size int64, header int, digest string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if info.Size() != size {
		return fmt.Errorf("expected %d bytes, got %d", size, info.Size())
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	m.artifact += fmt.Sprintf("%s/%d/%d/%s;", absolute, size, info.ModTime().UnixNano(), digest)
	data, err := mmap.Map(f, mmap.RDONLY, 0)
	if err != nil {
		return err
	}
	m.files = append(m.files, data)
	if fmt.Sprintf("%x", sha256.Sum256(data[:header])) != digest {
		return errors.New("unsupported GGUF header")
	}
	// 从这里开始只解析固定摘要的头，避免把任意文件的偏移当成合法地址。
	r := cursor(data[8:header])
	nt, nk := r.u64(), r.u64()
	for range nk {
		name, kind := r.str(), r.u32()
		count := 1
		if kind == 9 {
			kind, count = r.u32(), r.u64()
		}
		switch name {
		case "qwen4exp.ple.layer_multipliers":
			m.mult = r.ints(kind, count)
		case "qwen4exp.ple.head_offsets":
			m.offset = r.ints(kind, count)
		case "qwen4exp.ple.head_vocab_sizes":
			m.mod = r.ints(kind, count)
		case "tokenizer.ggml.merges":
			m.merges = make([]string, count)
			for i := range m.merges {
				m.merges[i] = r.str()
			}
		case "tokenizer.ggml.tokens":
			m.tokens = make([]string, count)
			for i := range m.tokens {
				m.tokens[i] = r.str()
			}
		default:
			if kind == 8 {
				for range count {
					r.skip(r.u64())
				}
			} else {
				r.skip(count * widths[kind])
			}
		}
	}
	for range nt {
		name, rank := r.str(), r.u32()
		dims := [3]int{1, 1, 1}
		for j := range rank {
			dims[j] = r.u64()
		}
		kind, begin := r.u32(), header+r.u64()
		t := &tensor{cols: dims[0], rows: dims[1], experts: dims[2], kind: kind}
		t.stride = rowBytes(kind, t.cols)
		end := begin + t.stride*t.rows*t.experts
		if t.stride == 0 || end > len(data) {
			return fmt.Errorf("unsupported tensor %s", name)
		}
		t.data = data[begin:end]
		m.tensors[name] = t
	}
	return nil
}

var widths = [...]int{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}

type cursor []byte

func (r *cursor) skip(n int)  { *r = (*r)[n:] }
func (r *cursor) u64() int    { v := binary.LittleEndian.Uint64(*r); r.skip(8); return int(v) }
func (r *cursor) u32() int    { v := binary.LittleEndian.Uint32(*r); r.skip(4); return int(v) }
func (r *cursor) str() string { n := r.u64(); s := string((*r)[:n]); r.skip(n); return s }
func (r *cursor) ints(kind, n int) []uint64 {
	out := make([]uint64, n)
	for i := range out {
		if widths[kind] == 8 {
			out[i] = uint64(r.u64())
		} else {
			out[i] = uint64(r.u32())
		}
	}
	return out
}

// Encode 首次调用时从固定 GGUF 构建合并表。基准在计时前完成初始化。
func (m *Model) Encode(text string) ([]int, error) {
	if text == "" || strings.Contains(text, "<|") {
		return nil, errors.New("expected nonempty plain text without control markers")
	}
	if m.tokenizer == nil {
		t, err := qwen.NewQwen4Text(m.tokens, m.merges)
		if err != nil {
			return nil, err
		}
		m.tokenizer = t
		m.merges = nil
	}
	ids := m.tokenizer.Encode(text)
	if m.Decode(ids) != text {
		return nil, errors.New("Qwen4 prompt round-trip failed")
	}
	return ids, nil
}

func (m *Model) Prompt(word string) (int, error) {
	ids, err := m.Encode(word)
	if err != nil {
		return 0, err
	}
	if len(ids) != 1 {
		return 0, fmt.Errorf("%q is not a single token", word)
	}
	return ids[0], nil
}

func (m *Model) Decode(ids []int) string {
	var out strings.Builder
	for _, id := range ids {
		for _, r := range m.tokens[id] {
			switch {
			case r >= 256 && r <= 288:
				r -= 256
			case r >= 289 && r <= 322:
				r -= 289 - 127
			case r == 323:
				r = 173
			}
			if r <= 255 {
				out.WriteByte(byte(r))
			} else {
				out.WriteRune(r)
			}
		}
	}
	return out.String()
}

// DenseQ8 列出预填充所需的主干稠密 Q8 投影，顺序与加载顺序无关。
func (m *Model) DenseQ8() []compute.PackedMatrix {
	var out []compute.PackedMatrix
	for name, t := range m.tensors {
		if t.kind == q8 && t.rows >= 256 && t.experts == 1 && !strings.HasPrefix(name, "blk.40.") && !strings.Contains(name, "indexer.") {
			out = append(out, compute.PackedMatrix{Data: t.data, Kind: t.kind, Cols: t.cols, Rows: t.rows})
		}
	}
	return out
}

// Prepare 上传主干和可选预测层的稠密矩阵。专家和嵌入表按需读取。
func (m *Model) Prepare(gpu Accelerator) error {
	var narrow []compute.PackedMatrix
	for name, t := range m.tensors {
		draft := strings.HasPrefix(name, "blk.40.")
		if t.experts != 1 || t.kind == iq4 || (draft && !m.MTP) {
			continue
		}
		if strings.Contains(name, "indexer.") || name == "output_hc_norm.weight" || (draft && t.kind == q5k) || t.kind == q8 || t.kind == q6k || t.kind == bf16 || t.kind == f32 && (strings.Contains(name, "ffn_gate_inp") || strings.HasSuffix(name, ".ssm_conv1d.weight") || strings.HasSuffix(name, ".ssm_norm.weight") || strings.HasSuffix(name, ".hc_attn_norm.weight") || strings.HasSuffix(name, ".hc_ffn_norm.weight") || strings.HasSuffix(name, ".ssm_a") || strings.HasSuffix(name, ".ssm_dt.bias")) {
			if t.cols == 2048 && (t.kind == bf16 || t.kind == f32 && t.rows == 256) {
				narrow = append(narrow, compute.PackedMatrix{Data: t.data, Kind: t.kind, Cols: t.cols, Rows: t.rows})
			}
			if err := gpu.PreparePacked(t.data); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
	}
	if g, ok := gpu.(interface {
		PrepareNarrow([]compute.PackedMatrix) error
	}); ok {
		if err := g.PrepareNarrow(narrow); err != nil {
			return err
		}
	}
	if g, ok := gpu.(interface{ SetDraftHan([]int) error }); ok && m.MTP {
		var ids []int
		for id := 32768; id < len(m.tokens); id++ {
			if strings.IndexFunc(m.Decode([]int{id}), func(r rune) bool { return unicode.Is(unicode.Han, r) }) >= 0 {
				ids = append(ids, id)
			}
		}
		if err := g.SetDraftHan(ids); err != nil {
			return err
		}
	}
	m.gpu = gpu
	return nil
}

// RoutedMatrices 返回主干和可选预测层的路由专家。共享专家已由 Prepare 加载。
func (m *Model) RoutedMatrices() []compute.PackedMatrix {
	out := make([]compute.PackedMatrix, 0, layers*3)
	n := layers
	if m.MTP {
		n++
	}
	for i := range n {
		w := m.expertWeights(fmt.Sprintf("blk.%d.", i)).Routed
		out = append(out, w.Gate, w.Up, w.Down)
	}
	return out
}

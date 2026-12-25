package compute

// MaxPrefillBatch 是当前 Qwen4 投影和专家工作区能容纳的最大连续位置数。
const MaxPrefillBatch = 4096

// MaxCopyRows 仅用于连续命中的历史复制，神经草稿仍最多七个候选。
const MaxCopyRows = 64

// Qwen4 的历史以四个词元为一组，从完整组中选择 2048 个位置。
const (
	QwenContext       = 1 << 20 // Qwen4-35B-A3B GGUF 的 qwen4exp.context_length
	QwenDFlashContext = 16384   // 独立草稿模型的固定缓存
	QwenDenseContext  = 2048
	FlashNextContext  = 1 << 18 // Flash-Next GGUF context_length
)

type AttentionIndex struct {
	Rope                     []float32
	Query, Key, QNorm, KNorm PackedMatrix
}

// PackedMatrix 描述 GGUF 中按行存储的矩阵，Kind 是 GGUF 量化类型编号。
type PackedMatrix struct {
	Data             []byte
	Kind, Cols, Rows int
}

// ExpertFFN 先计算 SiLU(Gate*x) 与 Up*x 的逐元素乘积，再做 Down 投影。
type ExpertFFN struct{ Gate, Up, Down PackedMatrix }

type ExpertWeights struct {
	Routed, Shared ExpertFFN
	SharedGate     PackedMatrix
	Next           *ResidualBatch
}

// RecurrentWeights 是 DeltaNet 输入输出投影、四点卷积和归一化所需权重。
type RecurrentWeights struct {
	QKV, Out   PackedMatrix
	Conv, Norm []byte
	// DeviceGates 为真时，由后端用这两组参数计算衰减和写入比例。
	A, DT           []float32
	ABytes, DTBytes []byte
	Next            *ResidualBatch
}

// ResidualBatch 由首层传入初值，后续子层只传增量和四路系数。
// 最后一次写回仅需最后一个位置的残差。
type ResidualBatch struct {
	PackedIQ4                         []byte // 预填充时按词元连续排列的 2048 维 IQ4_NL 输入。
	NextMixer                         bool   // 下一步直接进入残差混合，无 PLE 插入。
	PendingMix                        bool   // GPU 暂存分专家结果，交给下一次归一化合并。
	Deferred                          bool   // 上一次子层增量暂存在设备，留给下一次专家归一化一并写回。
	KeepDraft                         bool   // 请求保留全部末层残差供紧接着的草稿预填充使用。
	DraftReady                        bool   // 后端已保留全部残差，Last 仅回传最后一行。
	BF16                              bool   // 上次专家增量写到设备 BF16 缓冲区，下一次归一化读回。
	DeviceFinal                       bool   // Experts 在设备合并末层增量后写回 Last，主机仍提供路由与 Scale。
	DeviceRoute                       bool   // 请求设备生成专家地址和权重，MixStreams 可回退到主机。
	Initial, Delta, Scale, Norm, Last []float32
	NormBytes                         []byte
	// 后端可将增量留在工作区，紧接着的 MixStreams 消费后重置。
	Source DeltaSource
	// KeepInput 让 MixStreams 把主向量留给紧接着的 Experts 或 Recurrent。
	// 调用方传 nil 输入，仅取回写回系数和小矩阵的投影结果。
	KeepInput bool
	// MixStreams 将 64 项原始门控投影留在设备，紧接的 Recurrent 消费。
	DeviceGates bool
	// DeviceScale 表示下次残差更新使用设备上的四路系数。
	DeviceScale bool
}

// AttentionBatch 的 K、V 包含历史前缀，并给这批新位置预留了尾部。
type AttentionBatch struct {
	DraftRows int // 直接消费设备上的草稿混合输出，省略主机输入。
	Index     AttentionIndex
	// Slot 为 1..10 时，在设备上按层保存历史，Past 是已写位置数。
	Slot, Past int
	Draft      bool // 使用独立的 MTP 设备历史。输出为空时仅追加 K/V。
	// Next 非空时直接消费混合向量，投影留给下一次残差更新。
	Next                      *ResidualBatch
	Query, Key, Value, Output PackedMatrix
	QNorm, KNorm, Angles      []float32
	K, V                      []float32
}

type DeltaSource uint8

const (
	HostDelta DeltaSource = iota
	RecurrentDelta
	ExpertDelta
	SavedDelta
)

// PLEBatch 是首层按 token 引入额外信息时使用的投影、归一化和卷积权重。
type PLEBatch struct {
	PackedIQ4 []byte // 预填充时按词元连续排列的 2048 维 IQ4_NL 输入。
	// State 非空时先合并首层专家增量，卷积结果保留在同一设备残差区。
	State                              *ResidualBatch
	Key, Value                         PackedMatrix
	KeyNorm, QueryNorm, ConvNorm, Conv []float32
}

// MixProjectionSize 返回每个位置预留的投影长度。设备保留主向量时，
// 256 路专家分数只回传前八名的 ID 和对应分数。循环层预留 64 项，DeviceGates 为真时跳过这部分读回。
func MixProjectionSize(rows int, keep bool) int {
	if keep && rows == 256 {
		return 16
	}
	return rows
}

// DraftBatch 是 MTP 预测层在注意力之前使用的投影和归一化权重。
type DraftBatch struct {
	PackedIQ4             []byte // 预填充时按词元连续排列的 2048 维 IQ4_NL 输入。
	DeviceHidden          bool
	Previous              []float32 // 跨批次时上一批最后一行
	EH, Down, Up          PackedMatrix
	ENorm, HNorm, MixNorm []float32
}

const QwenDraftPrefix = 98304

// DraftScripts 的触发条件与归属分开存储。一个词可触发多组，但仅占一行。
type DraftScripts struct {
	Trigger, Group []uint16
	IDs            [12][]float32
	Special        []float32
}

// DenseGDNWeights describes a Qwen3.8-27B recurrent block. Unlike the
// routed model it stores QKV, the output gate, alpha and beta separately.
type DenseGDNWeights struct {
	QKV, Gate, Alpha, Beta, Out PackedMatrix
	Conv, Norm, A, DT           []byte // FP32
	Before, After               []byte // FP32 RMSNorm weights before GDN and FFN
}

// DenseAttentionWeights uses interleaved query/gate heads and separate K and V.
type DenseAttentionWeights struct {
	Q, K, V, Out        PackedMatrix
	Norm, Before, After []byte    // FP32, query and key scales concatenated in Norm
	Angles              []float32 // 32 sine and 32 cosine values per text position
}

type Dense27Source interface {
	FFN(int) (ExpertFFN, error)
	GDN(int) (DenseGDNWeights, error)
	Attention(int, int) (DenseAttentionWeights, error)
}

type Dense27Trunk interface {
	Greedy(reset bool, x []float32) (int, error)
}

// Dense27MTP is the optional prediction and verification path for dense sessions.
type Dense27MTP interface {
	PrepareMTP(DenseAttentionWeights, ExpertFFN, PackedMatrix, []byte) error
	GreedyHidden(reset bool, x, hidden []float32) (int, error)
	Draft(pos int, input, hidden []float32) (int, error)
	Verify(x, hidden []float32, drafts []int) ([]int, error)
}

// FlashNextMixer combines four residual streams and projects injection logits.
type FlashNextMixer struct {
	Norm             []byte
	Down, Up, Inject PackedMatrix
}

// FlashNextBlock contains one recurrent or attention sublayer and one MoE.
type FlashNextBlock struct {
	Index      AttentionIndex
	Input, FFN FlashNextMixer
	GDN        *DenseGDNWeights
	Attention  *DenseAttentionWeights
	Experts    ExpertWeights
	Router     PackedMatrix
}

// FlashNextBatch bounds the working set of one causal prefill tile.
const FlashNextBatch = 4096

// FlashNextVerifyRows includes one confirmed token and up to seven drafts.
const FlashNextVerifyRows = 8

// Row limits for the two Flash-Next draft sketches. The target always
// verifies against the complete vocabulary.
const (
	FlashNextFastRows   = 98304
	FlashNextSketchRows = 131072
)

// FlashNextWideDraft reports whether the last 16 confirmed output tokens
// used the additional rows of the larger sketch.
func FlashNextWideDraft(output []int) bool {
	for _, id := range output[max(0, len(output)-16):] {
		if id >= FlashNextFastRows && id < FlashNextSketchRows {
			return true
		}
	}
	return false
}

// FlashNextVerify checkpoints a target batch. On rejection the
// caller retains the accepted prefix and rewinds the recurrent state.
type FlashNextVerify struct {
	// KVOnly discards the final attention output on intermediate prompt
	// tiles. All persistent history must still advance. Exclusive with Active.
	KVOnly bool
	Active bool
	Rewind func(keep int) error
}

// FlashNextEngineConfig describes the complete 48-layer trunk, PLE, and
// output head so the backend can share KV/GDN state between prefill spans
// and single-sync HIP Graph decode/verification.
type FlashNextEngineConfig struct {
	Blocks     []FlashNextBlock
	Angles     []float32
	PLE        PLEBatch
	OutputNorm []byte
	OutputDown PackedMatrix
	OutputUp   PackedMatrix
	OutputHead PackedMatrix
	Verify     *[2]FlashNextVerify
}

// FlashNextDraftConfig configures the single-sync GPU MTP predictor layer
// (blk.48 + eh_proj + hc_head + 2-bit sketch/Q4_K draft head).
type FlashNextDraftConfig struct {
	Block      FlashNextBlock
	Angles     []float32
	EHProj     PackedMatrix
	ENorm      []byte
	HNorm      []byte
	HeadNorm   []byte
	HeadDown   PackedMatrix
	HeadUp     PackedMatrix
	OutputHead PackedMatrix
}

// FlashNextEngine unifies prefill spans with single-sync GPU decode and MTP draft.
type FlashNextEngine interface {
	Span0(pos int, res []float32) error
	Span1(pos int, res []float32) error
	CanGraph(pos, n int) bool
	SyncPLEFromHost(hist []float32)
	SyncPLEToHost(hist []float32) error
	DecodeGraph(pos int, verify bool, embIn, pleIn []float32, outIDs []int) error
	ReadTrunkHidden(dst []float32) error
	RewindGraph(keep int) error
	EnableDraft(cfg FlashNextDraftConfig, verify *FlashNextVerify) (func(int, []float32) error, error)
	CanDraft(pos, n int) bool
	DraftStep(pos int, useTrunk, kvOnly bool, anchor int, recent []int, embIn []float32, fullHead bool) (int, float32, error)
}

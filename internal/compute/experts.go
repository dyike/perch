package compute

// MaxPrefillBatch 是当前 Qwen4 投影和专家工作区能容纳的最大连续位置数。
const MaxPrefillBatch = 8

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
}

// RecurrentWeights 是 DeltaNet 输入输出投影、四点卷积和归一化所需权重。
type RecurrentWeights struct {
	QKV, Out   PackedMatrix
	Conv, Norm []byte
}

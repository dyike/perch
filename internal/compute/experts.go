package compute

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

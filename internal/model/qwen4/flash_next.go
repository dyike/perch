package qwen4

import "github.com/dyike/perch/internal/compute"

// FlashNextMTP maps the standalone shared Q8_0 prediction block. It does
// not contain the 48-layer trunk, tokenizer embeddings or output head.
type FlashNextMTP struct {
	file    *Model
	Experts compute.ExpertWeights
	Router  compute.PackedMatrix
}

// OpenFlashNextMTP checks the size and the GGUF header (not the payload)
// before exposing the block 48 tensor views. Close invalidates all views.
func OpenFlashNextMTP(path string) (*FlashNextMTP, error) {
	m := &Model{tensors: make(map[string]*tensor)}
	if err := m.mapFile(path, 2786568256, 10946624, "85b40be410e28e9e07bad48062b9fb8db0e3d837658a4bfd999f7f20e58836a6"); err != nil {
		m.Close()
		return nil, err
	}
	return &FlashNextMTP{file: m, Experts: m.expertWeights("blk.48."), Router: m.matrix("blk.48.ffn_gate_inp")}, nil
}

func (w *FlashNextMTP) Close() error {
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	*w = FlashNextMTP{}
	return err
}

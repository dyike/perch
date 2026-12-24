package qwen4

import (
	"fmt"
	"path/filepath"

	"github.com/dyike/perch/internal/compute"
)

// FlashNextWeights owns the four UD-Q4_K_XL trunk mappings. Keep them
// separate from the 35B model, whose layer count and routing differ.
type FlashNextWeights struct{ file *Model }

// OpenFlashNext checks each GGUF header before reading its tensor offsets.
// Shard one has metadata only. Shard four holds the IQ4_NL embedding table.
func OpenFlashNext(dir string) (*FlashNextWeights, error) {
	files := [...]struct {
		size   int64
		header int
		digest string
	}{
		{10946618, 10946618, "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858"},
		{49720539552, 46112, "aa81e20d04e5e9ed5091ac941f1ade07f0bfbfaa1eece53ce1aa84bbf2ad5b99"},
		{32803030176, 31776, "a134a7847713a00ba66a693dce9ea8f7d98b61b536b8a031909300f89215dee8"},
		{28800138432, 192, "a9ca7e7e12e50f3d6912166b165da52cf2da97e50933cb6e28bc64f9c4069744"},
	}
	m := &Model{tensors: make(map[string]*tensor)}
	for i, f := range files {
		name := fmt.Sprintf("Qwen3.8-Flash-Next-UD-Q4_K_XL-%05d-of-00004.gguf", i+1)
		if err := m.mapFile(filepath.Join(dir, name), f.size, f.header, f.digest); err != nil {
			m.Close()
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return &FlashNextWeights{file: m}, nil
}

// Experts returns the FFN and router for one trunk layer, valid until Close.
func (w *FlashNextWeights) Experts(layer int) (compute.ExpertWeights, compute.PackedMatrix, error) {
	if w.file == nil || layer < 0 || layer >= 48 {
		return compute.ExpertWeights{}, compute.PackedMatrix{}, fmt.Errorf("unavailable Flash-Next layer %d", layer)
	}
	prefix := fmt.Sprintf("blk.%d.", layer)
	return w.file.expertWeights(prefix), w.file.matrix(prefix + "ffn_gate_inp"), nil
}

func (w *FlashNextWeights) Close() error {
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	w.file = nil
	return err
}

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

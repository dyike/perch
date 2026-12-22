package qwen4

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

// Dense27Weights exposes only Qwen3.8-27B's dense feed-forward blocks.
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

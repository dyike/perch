//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// ActivationProbe 仅用于分离舍入误差。位标志选择要模拟 Q8_1 的投影。
type ActivationProbe uint8

const (
	ProbeHead ActivationProbe = 1 << iota
	ProbeDense
	ProbeMix
	ProbeExperts
	ProbeWide
	ProbeInteger // 对选中的 Q8_0 和 Q6_K 投影使用整数点积。
	ProbeFour    // 预填充每四行共用权重。
	ProbeShape   // 宽批次保留 Gufo DenseF16Route 对应的半精度投影。
)

func (p *Packed) probeInput(x *uintptr, n, cols, pitch int) error {
	return p.packProjection(p.probeQ8, x, n, cols, pitch)
}

func (p *Packed) probeMatrix(w uintptr, x *uintptr, y uintptr, n, cols, pitch, rows, kind int) (bool, error) {
	stage := ProbeDense
	switch {
	case (kind == 14 || kind == 12) && rows >= 32768:
		stage = ProbeHead
	case kind != 8 && kind != 13:
		return false, nil
	case n > 8:
		if p.Probe&ProbeShape != 0 && kind == 8 && useHalfProjection(rows, cols) {
			return false, nil
		}
		stage = ProbeWide
	case cols == 8192 || cols == 256:
		stage = ProbeMix
	}
	if p.Probe&stage == 0 {
		return false, nil
	}
	if p.Probe&ProbeInteger != 0 && (kind == 8 || kind == 14) {
		return true, p.integerProjection(w, *x, y, n, cols, pitch, rows, kind, p.Probe&ProbeFour != 0)
	}
	return false, p.probeInput(x, n, cols, pitch)
}

// ProbeDraftPrefix 使用实验用的连续草稿词表，主干词表保持原样。
func (p *Packed) ProbeDraftPrefix(w compute.PackedMatrix, x []float32) (int, float32, error) {
	if p.mod == 0 || w.Rows < 32768 || w.Rows > maxFloats || w.Cols != 2048 || len(x) != 2048 || (w.Kind != 12 && w.Kind != 14) {
		return 0, 0, errors.New("invalid probe head")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return 0, 0, err
	}
	if err := p.project(w, nil, p.x, p.scratch, len(x), w.Rows); err != nil {
		return 0, 0, err
	}
	var prob float32
	id, err := p.selectRows(uint32(w.Rows), &prob)
	return id, prob, err
}

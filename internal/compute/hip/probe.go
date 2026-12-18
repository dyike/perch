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
)

func (p *Packed) probeInput(x *uintptr, n, cols, pitch int) error {
	if p.probeQ8 == 0 {
		return errors.New("missing probe_q8: run scripts/build-quant")
	}
	if n < 1 || n > maxTokens || cols <= 0 || cols%32 != 0 || pitch < cols || pitch > 8192 || p.Graphs || p.step.recording {
		return errors.New("invalid activation probe")
	}
	if p.probeBuffer == 0 {
		if err := p.check("probe buffer", p.malloc(&p.probeBuffer, 2*maxTokens*8192*4)); err != nil {
			return err
		}
	}
	// 默认流和共享专家流可能并发执行，分别使用独立的暂存区。
	dst := p.probeBuffer
	if p.stream != 0 {
		dst += maxTokens * 8192 * 4
	}
	if err := p.decodeKernel(p.probeQ8, uint32(n*cols/32), *x, dst, uintptr(cols), uintptr(pitch)); err != nil {
		return err
	}
	*x = dst
	return nil
}

func (p *Packed) probeMatrix(x *uintptr, n, cols, pitch, rows, kind int) error {
	stage := ProbeDense
	switch {
	case (kind == 14 || kind == 12) && rows >= 32768:
		stage = ProbeHead
	case kind != 8 && kind != 13:
		return nil
	case n > 8:
		stage = ProbeWide
	case cols == 8192 || cols == 256:
		stage = ProbeMix
	}
	if p.Probe&stage == 0 {
		return nil
	}
	return p.probeInput(x, n, cols, pitch)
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

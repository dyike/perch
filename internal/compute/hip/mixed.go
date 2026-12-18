//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// EnableMixed 在模型加载时完成所有分配。旧内核包仍可运行 legacy 配置。
func (p *Packed) EnableMixed(prefix compute.PackedMatrix) error {
	if p.mod == 0 || p.packInt8 == 0 || p.dotInt8 == 0 || p.fourInt8 == 0 {
		return errors.New("missing mixed precision kernels: run scripts/build-quant")
	}
	if p.Graphs || p.step.recording || p.mixed {
		return errors.New("invalid mixed precision setup")
	}
	if err := p.allocateProjectionBuffer(); err != nil {
		return err
	}
	if prefix.Rows != 0 {
		if prefix.Kind != 12 || prefix.Rows != 32768 || prefix.Cols != 2048 || len(prefix.Data) != prefix.Rows*1152 {
			return errors.New("invalid Q4_K draft prefix")
		}
		if err := p.PreparePacked(prefix.Data); err != nil {
			return err
		}
	}
	p.draftQ4 = prefix
	p.mixed = true
	return nil
}

func useHalfProjection(rows, cols int) bool { return rows >= 2048 && cols <= 2560 }

func (p *Packed) allocateProjectionBuffer() error {
	if p.projectionBuffer != 0 {
		return nil
	}
	return p.check("projection buffer", p.malloc(&p.projectionBuffer, 2*maxTokens*8192*4))
}

// 每四个输入位置共用一份权重。尾部不足四行时，沿用相同累加顺序的单行内核。
func (p *Packed) integerProjection(w, x, y uintptr, n, cols, pitch, rows, kind int, four bool) error {
	if err := p.packProjection(p.packInt8, &x, n, cols, pitch); err != nil {
		return err
	}
	if four && kind == 8 && n >= 4 && p.fourInt8 != 0 {
		aligned := n / 4 * 4
		if err := p.decodeKernel(p.fourInt8, uint32(rows*aligned/4), w, x, y, uintptr(cols), uintptr(rows)); err != nil {
			return err
		}
		n -= aligned
		if n == 0 {
			return nil
		}
		x += uintptr(aligned * (cols / 32) * 36)
		y += uintptr(aligned * rows * 4)
	}
	return p.decodeKernel(p.dotInt8, uint32(rows*n), w, x, y, uintptr(cols), uintptr(rows), uintptr(kind))
}

func (p *Packed) packProjection(fn uintptr, x *uintptr, n, cols, pitch int) error {
	if fn == 0 {
		return errors.New("missing projection kernel: run scripts/build-quant")
	}
	if n < 1 || n > maxTokens || cols <= 0 || cols%32 != 0 || pitch < cols || pitch > 8192 || p.Graphs || p.step.recording {
		return errors.New("invalid projection input")
	}
	if err := p.allocateProjectionBuffer(); err != nil {
		return err
	}
	// 默认流和共享专家流可能并发执行，分别使用独立的暂存区。
	dst := p.projectionBuffer
	if p.stream != 0 {
		dst += maxTokens * 8192 * 4
	}
	if err := p.decodeKernel(fn, uint32(n*cols/32), *x, dst, uintptr(cols), uintptr(pitch)); err != nil {
		return err
	}
	*x = dst
	return nil
}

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
		if prefix.Kind != 12 || (prefix.Rows != 32768 && prefix.Rows != compute.QwenDraftPrefix) || prefix.Cols != 2048 || len(prefix.Data) != prefix.Rows*1152 {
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

func (p *Packed) useHalfOut(rows, cols, n int) bool {
	if useHalfProjection(rows, cols) {
		return true
	}
	return p.GufoPrefill && p.wideQKV != 0 && p.WMMA && p.stream == 0 && rows == 2048 && cols == 4096 && n >= 512 && n%128 == 0
}

func (p *Packed) allocateProjectionBuffer() error {
	if p.projectionBuffer != 0 {
		return nil
	}
	return p.check("projection buffer", p.malloc(&p.projectionBuffer, 2*maxTokens*8192*4))
}

// 每个波前计算 8 个位置和 4 行权重，余下位置依次走四行和单行内核。
// 所有路径保持相同的 8 元素点积和浮点累加顺序。
func (p *Packed) integerProjection(w, x, y uintptr, n, cols, pitch, rows, kind int, grouped bool) error {
	if err := p.packProjection(p.packInt8, &x, n, cols, pitch); err != nil {
		return err
	}
	if grouped && kind == 8 && n >= 4 && p.fourInt8 != 0 {
		advance := func(count int) {
			n -= count
			x += uintptr(count * (cols / 32) * 36)
			y += uintptr(count * rows * 4)
		}
		if !p.DisableInt8Tile && p.tileInt8 != 0 && rows%4 == 0 && n >= 8 {
			aligned := n / 8 * 8
			if err := p.decodeKernel(p.tileInt8, uint32(rows*aligned/32), w, x, y, uintptr(cols), uintptr(rows)); err != nil {
				return err
			}
			advance(aligned)
		}
		if n >= 4 {
			aligned := n / 4 * 4
			if err := p.decodeKernel(p.fourInt8, uint32(rows*aligned/4), w, x, y, uintptr(cols), uintptr(rows)); err != nil {
				return err
			}
			advance(aligned)
		}
		if n == 0 {
			return nil
		}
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

// 每个波前用 WMMA 算 16 行权重和 32 个位置。尾块填充最后一行，写回只取有效范围。
func (p *Packed) wideInt8(panel, x, y uintptr, n, cols, pitch, rows int, reuse bool) error {
	if err := p.allocateProjectionBuffer(); err != nil {
		return err
	}
	dst := p.projectionBuffer
	if p.stream != 0 {
		dst += maxTokens * 8192 * 4
	}
	if p.hcW8A8Dst == dst {
		if !reuse && !p.disableInputReuse && cols == 2048 && pitch == 2048 && p.hcW8A8X == x && p.hcW8A8N == n && (p.stream == 0 || p.stream == p.side.stream) {
			reuse = true
		}
		p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	}
	tiles := (n + 31) / 32
	if !reuse {
		if err := p.decodeKernel(p.packW8A8, uint32(tiles*32*cols/128), x, dst, uintptr(cols), uintptr(pitch), uintptr(n)); err != nil {
			return err
		}
	}
	return p.projectInt8(p.w8a8, panel, dst, y, n, cols, rows)
}

// 短输入沿用原点积顺序，避免矩阵指令改变短提示的草稿命中率。
func (p *Packed) useWideInt8(n int) bool {
	return p.mixed && !p.DisableW8A8 && p.w8a8 != 0 && n >= 96
}

// 4 个独立波前分担 128×64 的输出块，零屏障重用 2×4 分块并合并 128B 写回。
func (p *Packed) projectInt8(fn, w, x, y uintptr, n, cols, rows int) error {
	if p.WideInt8 && p.w8wide != 0 && fn == p.w8a8 && n >= 64 && n%64 == 0 && rows >= 512 && rows%128 == 0 && p.stream == 0 {
		groups := (n / 64) * ((rows + 127) / 128)
		return p.kernelThreads(p.w8wide, uint32(groups), 128, w, x, y, uintptr(cols), uintptr(rows), uintptr(n))
	}
	return p.decodeKernel(fn, uint32((n+31)/32*((rows+15)/16)), w, x, y, uintptr(cols), uintptr(rows), uintptr(n))
}

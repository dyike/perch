//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

func (p *Packed) DevicePrefill() bool { return p.WMMA && !p.HostPLE }

// PLE 将四路残差的门控、归一化和因果卷积放在同一条 GPU 队列。
func (p *Packed) PLE(w compute.PLEBatch, x, res, history []float32) (bool, error) {
	width := w.Key.Cols
	gate, conv := p.pleGate, p.pleConv
	if width == 2560 {
		gate, conv = p.pleGate2560, p.pleConv2560
		if w.State != nil || len(p.active) > 1 || p.step.recording || len(w.PackedIQ4) > 0 || gate == 0 || conv == 0 {
			return false, nil
		}
	} else if width != 2048 {
		return false, errors.New("invalid PLE width")
	}
	wide := 4 * width
	n := len(x) / width
	if !p.WMMA || p.HostPLE || (n <= 8 && w.State == nil) || n < 1 {
		return false, nil
	}
	histSize := 9 * wide
	if len(p.active) > 1 {
		histSize = n * 10 * wide
	}
	if p.mod == 0 || n > maxTokens || len(x) != n*width || len(res) != n*wide || len(history) != histSize ||
		w.Key.Cols != width || w.Value.Cols != width || w.Key.Rows != wide || w.Value.Rows != width ||
		len(w.KeyNorm) != wide || len(w.QueryNorm) != wide || len(w.ConvNorm) != wide || len(w.Conv) != 4*wide {
		return false, errors.New("invalid PLE shape")
	}
	weights := p.x + uintptr(4*len(x))
	residual := p.x + 2*workspace
	keys := p.y
	values := keys + uintptr(4*len(res))
	// 九行历史与本批归一化结果相邻，卷积只读这段连续内存。
	// 短批的九行历史可能覆盖尚未消费的专家输出，放到增量尾部之后。
	past := p.y + uintptr(n*9*width*4)
	// Flash-Next has no pending expert delta. Keep history next to values
	// so the 4096-row normalized output fits in the 512 MiB workspace.
	if width == 2560 {
		past = values + uintptr(4*len(x))
		// Match the two Flash-Next spans. At 64 rows and above the
		// embedding and seven weight vectors fit entirely below this offset.
		if n >= 64 {
			residual = p.x + uintptr(4*len(res))
		}
	}
	norm := past + uintptr(4*len(history))
	if p.step.recording {
		d := &p.step
		if err := p.decodeKernel(d.pleFn, 64, d.control, d.params, d.ple, p.x); err != nil {
			return false, err
		}
		var err error
		weights, err = d.constants(w.KeyNorm, w.QueryNorm, w.ConvNorm, w.Conv)
		if err != nil {
			return false, err
		}
		past = d.control + pleOffset
		norm = past + 9*pleRow
	} else {
		if len(w.PackedIQ4) != 0 {
			if err := p.beginInput(); err != nil {
				return false, err
			}
			p.mixedTokens, p.mixedRows = 0, 0
			p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
			if err := p.expandIQ4(w.PackedIQ4, p.x, n, 1); err != nil {
				return false, err
			}
		} else if err := p.writeInput(p.x, x); err != nil {
			return false, err
		}
		for i, v := range [][]float32{w.KeyNorm, w.QueryNorm, w.ConvNorm, w.Conv} {
			if err := p.writeInput(weights+uintptr(i*4*wide), v); err != nil {
				return false, err
			}
		}
	}
	if b := w.State; b != nil {
		if b.Source != compute.ExpertDelta || len(b.Scale) != 4*n {
			return false, errors.New("missing PLE expert delta")
		}
		delta := p.y + uintptr(n*8*width*4)
		scale := weights + uintptr(7*wide*4)
		if b.DeviceScale {
			scale = p.deviceCoefficients()
			b.DeviceScale = false
		} else if err := p.writeInput(scale, b.Scale); err != nil {
			return false, err
		}
		args := [3]unsafe.Pointer{unsafe.Pointer(&residual), unsafe.Pointer(&delta), unsafe.Pointer(&scale)}
		status := p.launch(p.addDelta, uint32(len(res)/32), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("PLE residual", status); err != nil {
			return false, err
		}
		// 下一次归一化从卷积结果开始，不再重复加首层的增量。
		b.Source = compute.HostDelta
		clear(b.Delta)
		clear(b.Scale)
	} else if err := p.writeInput(residual, res); err != nil {
		return false, err
	}
	if !p.step.recording {
		if err := p.writeInput(past, history); err != nil {
			return false, err
		}
	}
	if width == 2560 && p.useFlashF16Q8(n) && w.Key.Kind == 8 && w.Value.Kind == 8 {
		if err := p.flashNarrowF16(p.x, p.halfWorkspace, n, width); err != nil {
			return false, err
		}
		if err := p.flashF16Q8DensePreF16(w.Key, p.halfWorkspace, keys, n); err != nil {
			return false, err
		}
		if err := p.flashF16Q8DensePreF16(w.Value, p.halfWorkspace, values, n); err != nil {
			return false, err
		}
	} else {
		if err := p.dense(w.Key, p.x, keys, n, width, wide); err != nil {
			return false, err
		}
		if err := p.dense(w.Value, p.x, values, n, width, width); err != nil {
			return false, err
		}
	}
	launch := func(fn uintptr, groups int, values ...uintptr) error {
		var args [5]unsafe.Pointer
		for i := range values {
			args[i] = unsafe.Pointer(&values[i])
		}
		status := p.launch(fn, uint32(groups), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("PLE", status)
	}
	if len(p.active) > 1 {
		// 每个槽的九行历史后留一行写入当前归一化值，卷积无法越界读到邻居。
		for i := range n {
			row := uintptr(i * wide * 4)
			h := past + row*10
			if err := launch(gate, 4, keys+row, values+uintptr(i*width*4), residual+row, weights, h+uintptr(9*wide*4)); err != nil {
				return false, err
			}
			if err := launch(conv, wide/32, h, weights+uintptr(3*4*wide), keys+row, residual+row); err != nil {
				return false, err
			}
		}
		return true, p.readOutput(past, history)
	}
	if err := launch(gate, n*4, keys, values, residual, weights, norm); err != nil {
		return false, err
	}
	if err := launch(conv, len(res)/32, past, weights+uintptr(3*4*wide), keys, residual); err != nil {
		return false, err
	}
	if p.step.recording {
		return true, p.decodeKernel(p.step.shiftFn, 256, past)
	}
	if err := p.readOutput(past+uintptr(4*len(res)), history); err != nil {
		return false, err
	}
	if w.State != nil {
		return true, nil
	}
	return true, p.readOutput(residual, res)
}

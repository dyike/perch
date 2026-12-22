//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const maxTokens = compute.MaxPrefillBatch

// EnableNarrowProjections 对齐 Gufo 的路由和索引投影精度。输入舍入可能改变
// 专家选择或稀疏注意力选中的键，由调用方按推理配置启用。
func (p *Packed) EnableNarrowProjections() error {
	if p.projectRouter == 0 || p.projectIndex == 0 || p.packBF16 == 0 {
		return errors.New("missing narrow projection kernels, run scripts/build-quant")
	}
	p.narrowProjections = true
	return nil
}

// 两个区域在主流上顺序复用，不覆盖共享专家流的临时区。权重最多
// 8192×2048 个 16 位值，输入按每组 64 个词元补零。
func (p *Packed) packNarrow(src, dst uintptr, rows int, bf16, weight bool) error {
	cols, count, raw := uint32(2048), uint32(rows), uint32(0)
	tiles := (count + 63) / 64 * 4
	if weight {
		tiles = count / 16
		raw = 1
	}
	fn := p.packHalf
	if bf16 {
		fn = p.packBF16
	}
	args := [6]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&cols), unsafe.Pointer(&cols), unsafe.Pointer(&count), unsafe.Pointer(&raw)}
	status := p.launch(fn, 64, tiles, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("pack narrow projection", status)
}

// Dense 以 token 为行计算 X Wᵀ。单个 token 继续使用解码时的矩阵向量内核。
func (p *Packed) Dense(m compute.PackedMatrix, x, y []float32) error {
	if p.mod == 0 || m.Cols < 1 || m.Rows < 1 || len(x) == 0 || len(x) > workspace || len(y) > workspace || len(x)%m.Cols != 0 {
		return errors.New("invalid dense buffers")
	}
	n := len(x) / m.Cols
	if n > maxTokens || m.Rows > workspace || len(y) != n*m.Rows {
		return errors.New("invalid dense batch")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	if err := p.dense(m, p.x, p.y, n, m.Cols, m.Rows); err != nil {
		return err
	}
	return p.readOutput(p.y, y)
}

// pitch 是输入相邻两行的间距。残差降维的 260 项中，升维只读前 256 项。
func (p *Packed) dense(m compute.PackedMatrix, x, y uintptr, n, pitch, rows int) error {
	return p.denseWith(m, x, y, n, pitch, rows, nil)
}

// 只在同一条流、同一份输入的连续投影之间传递。FP16 和 W8A8 使用不同布局。
type densePacking uint8

const (
	unpackedInput densePacking = iota
	packedDenseWide
	packedDenseProduct // FP16 SwiGLU panels at x instead of halfWorkspace
	packedFP16
	packedW8A8
	packedBF16
)

// Qwen3.8-27B 的稠密 FFN 下投影有 17408 列。专家投影和带填充输入仍沿用原上限。
func validProjectionWidth(m compute.PackedMatrix, pitch int, routed bool) bool {
	return pitch >= m.Cols && (pitch <= 10240 || !routed && pitch == m.Cols && dense27Shape(m.Kind, m.Cols, m.Rows))
}

func dense27Shape(kind, cols, rows int) bool {
	if !(kind >= 12 && kind <= 14 || extraDenseKind(kind)) {
		return false
	}
	return cols == denseWidth && (rows == 17408 || rows == gdnChannels || rows == gdnValues || rows == 12288 || rows == 1024) ||
		rows == denseWidth && (cols == 17408 || cols == gdnValues || cols == 2*denseWidth)
}

// The fused SwiGLU producer must use exactly the same layout as its
// consumer. Fall back to the ordinary FP32 activation if a kernel is missing.
func (p *Packed) widePanel27(m compute.PackedMatrix, n int, y uintptr) uintptr {
	if n < 128 || (n < 256 && m.Kind != 11) || !p.WMMA || p.DisableDensePanel || p.packHalf == 0 || p.stream != 0 ||
		m.Rows%512 != 0 || y%16 != 0 || !dense27Shape(m.Kind, m.Cols, m.Rows) {
		return 0
	}
	return p.denseWide[m.Kind]
}

func extraDenseKind(kind int) bool { return kind == 11 || kind == 20 || kind == 23 }

type denseOutput uint8

const (
	denseAll denseOutput = iota
	denseLastPanel
	denseSwiGLU
)

func (p *Packed) denseWith(m compute.PackedMatrix, x, y uintptr, n, pitch, rows int, packing *densePacking) error {
	return p.denseProjection(m, x, y, n, pitch, rows, packing, denseAll)
}

func (p *Packed) denseProjection(m compute.PackedMatrix, x, y uintptr, n, pitch, rows int, packing *densePacking, output denseOutput) error {
	if n < 1 || n > maxTokens || m.Rows != rows || rows <= 0 || rows > workspace/n || m.Cols <= 0 || m.Cols%32 != 0 || !validProjectionWidth(m, pitch, false) {
		return errors.New("invalid dense projection")
	}
	previous := unpackedInput
	if packing != nil {
		previous, *packing = *packing, unpackedInput
	}
	if n == 1 && !extraDenseKind(m.Kind) {
		return p.project(m, nil, x, y, m.Cols, rows)
	}
	// 四行分组的尾批单独提交，避免重复计算最后一个位置。
	if n >= 5 && n <= 7 && !p.DisableShortMM && pitch == m.Cols && dense27Shape(m.Kind, m.Cols, rows) {
		if err := p.dense(m, x, y, 4, pitch, rows); err != nil {
			return err
		}
		return p.dense(m, x+uintptr(4*pitch*4), y+uintptr(4*rows*4), n-4, pitch, rows)
	}
	var fn uintptr
	var stride int
	switch m.Kind {
	case 0:
		fn, stride = p.mmF32, m.Cols*4
	case 8:
		fn, stride = p.mmQ8, m.Cols/32*34
		if n == 2 {
			fn = p.mmQ8Pair
		}
	case 11, 20, 23:
		if m.Cols != pitch || (m.Kind != 20 && m.Cols%256 != 0) {
			return errors.New("invalid dense quantized layout")
		}
		fn = p.denseQuant[m.Kind][0]
		if n == 1 || (n < 4 && !p.DisableShortMM) {
			fn = p.denseQuant[m.Kind][n]
		}
		// Both kernels consume eight groups per iteration. IQ4_NL can also
		// have a shorter final group of blocks, which stays on the scalar path.
		if n == 1 && !p.DisableIQ4MV && m.Cols%256 == 0 {
			switch {
			case m.Kind == 23 && p.denseMVXS != 0:
				fn = p.denseMVXS
			case m.Kind == 20 && p.denseMVNL != 0:
				fn = p.denseMVNL
			}
		}
		if fn == 0 {
			return errors.New("missing dense quantization kernel, run scripts/build-quant")
		}
		switch m.Kind {
		case 11:
			stride = m.Cols / 256 * 110
		case 20:
			stride = m.Cols / 32 * 18
		case 23:
			stride = m.Cols / 256 * 136
		}
		if rows*stride > 1<<31-1 {
			return errors.New("dense quantized matrix exceeds 32-bit kernel offsets")
		}
	case 12, 13, 14:
		// 草稿层的 eh_proj 复用一次解量化的权重计算四条流。
		// 混合层升维按 pitch=260 跳过每行末尾的四个写回系数。
		if m.Cols%256 != 0 {
			return errors.New("invalid K projection width")
		}
		fn, stride = p.mmK[m.Kind-12], m.Cols/256*[...]int{144, 176, 210}[m.Kind-12]
		if m.Kind == 14 && n == 2 {
			fn = p.mmQ6Pair
		}
	case 30:
		fn, stride = p.mmBF16, m.Cols*2
	default:
		return fmt.Errorf("unsupported GEMM format %d", m.Kind)
	}
	if len(m.Data) < rows*stride {
		return errors.New("short GEMM weight")
	}
	addr := p.cache[&m.Data[0]]
	if addr == 0 {
		return errors.New("GEMM weight not resident")
	}
	if p.verifyRows == 0 && p.mixed && n > 8 && m.Kind == 8 && !p.useHalfOut(rows, m.Cols, n) {
		if panel := p.tiles.weights[tileKey{addr, rows, m.Cols}]; panel != 0 && p.useWideInt8(n) && m.Cols%128 == 0 {
			if err := p.wideInt8(panel, x, y, n, m.Cols, pitch, rows, previous == packedW8A8 && !p.disableInputReuse); err != nil {
				return err
			}
			if packing != nil {
				*packing = packedW8A8
			}
			return nil
		}
		return p.integerProjection(addr, x, y, n, m.Cols, pitch, rows, m.Kind, true)
	}
	if p.Probe != 0 {
		if done, err := p.probeMatrix(addr, &x, y, n, m.Cols, pitch, rows, m.Kind); done || err != nil {
			return err
		}
	}
	dims := [5]uint32{uint32(m.Cols), uint32(stride), uint32(rows), uint32(pitch), uint32(n)}
	args := [8]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	gz := 1
	threads := uint32(32)
	gx, gy := rows, (n+3)/4

	if pitch == m.Cols {
		fn = p.shortProjection(fn, m.Kind, m.Cols, rows, n)
		if p.WMMA && n >= 16 && m.Kind >= 12 && m.Kind <= 14 && dense27Shape(m.Kind, m.Cols, rows) && p.denseWMMA[m.Kind-12] != 0 {
			fn, gx, gy = p.denseWMMA[m.Kind-12], rows/16, (n+15)/16
		}
		if p.WMMA && !p.DisableDensePanel && n >= 3 && dense27Shape(m.Kind, m.Cols, rows) && p.packHalf != 0 && p.stream == 0 {
			index := 0
			if n > 32 {
				index = 2
			} else if n > 16 {
				index = 1
			}
			panel, tiles := p.densePanel[m.Kind][index], 1<<index
			// Eight waves share a 128-token input tile via LDS. Pack all
			// eight subtiles, including zero padding for a partial final tile.
			if wide := p.widePanel27(m, n, y); wide != 0 {
				panel, tiles = wide, 8
			}
			if panel != 0 {
				fn, gx, gy = panel, rows/16, (n+16*tiles-1)/(16*tiles)
				tmp := p.halfWorkspace
				if previous == packedDenseProduct {
					tmp = x
				} else if tiles != 8 || previous != packedDenseWide {
					pack := [5]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&tmp), unsafe.Pointer(&dims[0]), unsafe.Pointer(&dims[3]), unsafe.Pointer(&dims[4])}
					if err := p.check("pack dense input", p.launch(p.packHalf, uint32(m.Cols/32), uint32(gy*tiles), 1, 32, 1, 1, 0, p.stream, &pack[0], 0)); err != nil {
						return err
					}
				}
				x = tmp
				if tiles == 8 {
					gx, gz, threads = 2, rows/512, 256
					if packing != nil && !p.disableInputReuse {
						*packing = packedDenseWide
					}
					// Each wide workgroup otherwise decodes the same weights
					// again for every 128 tokens. Expand once in device scratch.
					expand := p.denseExpand[m.Kind]
					if expand != 0 && p.wideDraft != 0 && (n >= 3072 || m.Kind == 11) &&
						2*rows*m.Cols <= scratchSize && (y < p.scratch || y >= p.scratch+scratchSize) {
						dst := p.scratch
						pa := [4]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&dst), unsafe.Pointer(&dims[0]), unsafe.Pointer(&dims[1])}
						if err := p.check("expand dense weights", p.launch(expand, dims[0]/32, dims[2]/16, 1, 32, 1, 1, 0, p.stream, &pa[0], 0)); err != nil {
							return err
						}
						addr, dims[1], fn = dst, dims[0]*2, p.wideDraft
						if output == denseSwiGLU && p.wideSwiGLU != 0 {
							// The gate lives in p.y until this launch finishes.
							fused := [9]unsafe.Pointer{}
							copy(fused[:], args[:])
							fused[8] = unsafe.Pointer(&p.y)
							*packing = packedDenseProduct
							return p.check("dense up + SwiGLU", p.launch(p.wideSwiGLU, uint32(gx), uint32(gy), uint32(gz), threads, 1, 1, 0, p.stream, &fused[0], 0))
						}
					}
					// MTP consumes only the last Q. Retain the complete packed
					// input for K/V, and skip all but the final 128-row tile
					// of the projection. Keep the original weight expansion.
					if output == denseLastPanel && gy > 1 {
						skip := (gy - 1) * 128
						x += uintptr(skip * m.Cols * 2)
						y += uintptr(skip * rows * 4)
						dims[4] = uint32(n - skip)
						gy = 1
					}
				} else if gx%32 == 0 {
					gx, gz = 32, gx/32
				}
			}
		}
		if !p.DisableShortMM && m.Kind == 14 && m.Cols == denseWidth && rows == maxFloats && n == 4 && p.denseHead4 != 0 {
			fn, gx = p.denseHead4, rows/4
		}
		if !p.DisableShortMM && m.Kind == 14 && m.Cols == 2048 && rows == maxFloats {
			switch {
			case n == 4 && p.headQ64 != 0:
				fn, gy = p.headQ64, 1
			case n >= 5 && n <= 8 && p.headQ68 != 0:
				fn, gy = p.headQ68, 1
			case n > 8:
				// 16 行同时解包 Q6_K 会限制并发。拆成 8 行并让尾批走对应短核。
				for start := 0; start < n; start += 8 {
					if err := p.dense(m, x+uintptr(start*pitch*4), y+uintptr(start*rows*4), min(8, n-start), pitch, rows); err != nil {
						return err
					}
				}
				return nil
			}
		}
	}
	// 验证短批固定输入宽度和累加器数；5 行及以上单趟累加 8 个位置，避免重复扫描权重。
	if !p.DisableVerifyProjections && !p.DisableShortMM && n >= 2 && p.verifyRows == uint32(n) {
		switch m.Kind {
		case 0:
			if n <= 3 && m.Cols == 2048 && pitch == 2048 {
				fn = p.verifyRouter[n-2]
			} else if n >= 5 && p.verifyF328 != 0 {
				fn, gy = p.verifyF328, (n+7)/8
			}
		case 30:
			if n <= 3 && m.Cols == 2048 && pitch == 2048 {
				fn = p.verifyIndex[n-2]
			} else if n >= 5 && p.verifyBF168 != 0 {
				fn, gy = p.verifyBF168, (n+7)/8
			}
		}
	}
	// 大矩阵每个波前处理四个输出行：2..8 行单趟扫完权重，更宽的复制验证按 8 行分块。
	// 窄行数矩阵保持每波前一行以铺满 40 个 SIMD，仅在超过 4 个位置时扩为单趟 8 列。
	if m.Kind == 8 && n >= 2 && !p.DisableShortMM {
		if rows == gdnHeads && m.Cols == denseWidth && pitch == denseWidth && n >= 128 && p.gdn27.q8 != 0 {
			// Share each input load across four alpha or beta coefficients.
			fn, gx = p.gdn27.q8, rows/4
		} else if rows >= 2048 && rows%4 == 0 && pitch%4 == 0 && x%16 == 0 {
			if (p.verifyRows == uint32(n) || p.verifyRows == 0) && n <= 8 {
				if fast := p.verifyQ8[n-2]; fast != 0 {
					fn, gx, gy = fast, rows/4, 1
				}
			} else if p.verifyRows == uint32(n) && n >= 9 && p.verifyQ8Tiles != 0 {
				fn, gx, gy = p.verifyQ8Tiles, rows/4, (n+7)/8
			}
		} else if p.verifyRows == uint32(n) && rows >= 256 && n >= 5 && p.verifyQ8Small8 != 0 {
			fn, gy = p.verifyQ8Small8, (n+7)/8
		}
	}
	// Flash-Next uses 2560 columns for routing, GDN coefficients and
	// attention indexing. Preserve the original FP32 reduction order.
	if !p.DisableDensePanel && pitch == m.Cols && n >= 32 {
		switch {
		case m.Kind == 0 && m.Cols == 2560 && (rows == 512 || rows == 48) && p.flashRouter8 != 0:
			fn, gx, gy = p.flashRouter8, rows/8, (n+7)/8
		case m.Kind == 30 && m.Cols == 2560 && (rows == 512 || rows == 128) && p.flashIndex8 != 0:
			fn, gx, gy = p.flashIndex8, rows/8, (n+7)/8
		case m.Kind == 0 && m.Cols == 10240 && rows == 4 && n >= 512 && p.flashInject4 != 0:
			fn, gx, gy = p.flashInject4, 1, (n+3)/4
		}
	}
	router := m.Kind == 0 && rows == 256
	bf16 := m.Kind == 30 && (rows == 128 || rows == 512 || rows == 2048 || rows == 8192)
	if p.verifyRows == 0 && p.narrowProjections && (router || bf16) && n >= 96 && p.stream == 0 && m.Cols == 2048 && pitch == 2048 && x%16 == 0 {
		pw, px := p.halfWorkspace+workspace/2, p.halfWorkspace+workspace
		fn, gx, gy = p.projectRouter, rows/16, (n+63)/64
		if bf16 {
			fn = p.projectIndex
		}
		if panel := p.narrow.weights[tileKey{addr, rows, m.Cols}]; panel != 0 {
			pw = panel
		} else if err := p.packNarrow(addr, pw, rows, bf16, true); err != nil {
			return err
		}
		if !bf16 && !p.disableInputReuse && p.hasHCPackedFP16(x, n, pitch) {
			px = p.hcPackedFP16()
		} else if bf16 && !p.disableInputReuse && p.hasHCPackedBF16(x, n, pitch) {
			px = p.hcPackedBF16()
		} else {
			if !(bf16 && previous == packedBF16 && !p.disableInputReuse) {
				if err := p.packNarrow(x, px, n, bf16, false); err != nil {
					return err
				}
			}
			if bf16 && packing != nil {
				*packing = packedBF16
			}
		}
		addr, x = pw, px
	} else if p.verifyRows == 0 && m.Kind == 0 && rows == 256 && m.Cols == 2048 && n >= 32 {
		// 一个 wave 复用 8 行权重和 8 个位置的输入，旧模块仍按 4×4 启动。
		fn, gx, gy = p.routerBlock, rows/4, (n+3)/4
		if p.router8 != 0 {
			fn, gx, gy = p.router8, rows/8, (n+7)/8
		}
	} else if p.verifyRows == 0 && m.Kind == 30 && m.Cols == 2048 && rows%4 == 0 && n >= 32 && p.bf16Block != 0 {
		fn, gx = p.bf16Block, rows/4
		if p.bf16Block8 != 0 && rows%8 == 0 {
			fn, gx, gy = p.bf16Block8, rows/8, (n+7)/8
		}
	}
	// K/V can reuse Q's packed input. The two Q8 output projections
	// need a fresh activation panel.
	kv27 := previous == packedDenseWide && m.Cols == denseWidth && rows == 1024
	out27 := m.Cols == gdnValues && rows == denseWidth && n >= 256
	// Flash-Next Q/K/V and GDN share 2560-wide inputs. Pack weights
	// transiently below the sparse list, without extra resident copies.
	flashWide := n >= 256 && ((m.Cols == 2560 && (rows == 12288 || rows == 10240 || rows == 6144 || rows == 512)) || (m.Cols == 6144 && rows == 2560))
	if m.Kind == 8 && pitch == m.Cols && (kv27 || out27 || flashWide) && p.WMMA && p.stream == 0 &&
		p.packQ8 != 0 && p.wideQKV != 0 && p.packHalf != 0 && !p.DisableDensePanel &&
		y%16 == 0 && (y < p.scratch || y >= p.scratch+scratchSize) {
		if out27 || flashWide && previous != packedDenseWide {
			tmp := p.halfWorkspace
			pack := [5]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&tmp), unsafe.Pointer(&dims[0]), unsafe.Pointer(&dims[3]), unsafe.Pointer(&dims[4])}
			if err := p.check("pack dense Q8 activations", p.launch(p.packHalf, dims[0]/32, uint32((n+127)/128*8), 1, 32, 1, 1, 0, p.stream, &pack[0], 0)); err != nil {
				return err
			}
		}
		dst := p.scratch
		pa := [4]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&dst), unsafe.Pointer(&dims[1]), unsafe.Pointer(&dims[2])}
		if err := p.check("pack dense Q8 weights", p.launch(p.packQ8, dims[0]/32, dims[2]/16, 1, 32, 1, 1, 0, p.stream, &pa[0], 0)); err != nil {
			return err
		}
		addr, x = dst, p.halfWorkspace
		if kv27 || flashWide && packing != nil {
			*packing = packedDenseWide
		}
		status := p.launch(p.wideQKV, 2, uint32((n+127)/128), uint32(rows/512), 256, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("wide dense Q8", status)
	}
	mixer := (rows == 320 && m.Cols == 10240 && y == p.scratch) ||
		(rows == 10240 && m.Cols == 320 && x == p.scratch)
	if mixer && p.WMMA && !p.DisableDensePanel && m.Kind == 8 && n >= 128 &&
		n <= compute.FlashNextBatch && pitch == m.Cols && p.stream == 0 && x%16 == 0 {
		// At 2048 tokens the live mixer buffers occupy 82.5 MiB.
		// Reuse the upper half of scratch for one 6.25 MiB panel.
		dst := p.scratch + (128 << 20)
		if err := p.kernelGrid(p.packQ8, dims[0]/32, dims[2]/16, 32, addr, dst, uintptr(stride), uintptr(rows)); err != nil {
			return err
		}
		if err := p.kernelGrid(p.packHalf, dims[0]/32, uint32((n+63)/64*4), 32, x, p.halfWorkspace, uintptr(m.Cols), uintptr(pitch), uintptr(n)); err != nil {
			return err
		}
		return p.kernelGrid(p.tileMM[2], uint32(rows/16), uint32((n+63)/64), 32, dst, p.halfWorkspace, y, uintptr(m.Cols), uintptr(stride), uintptr(rows), uintptr(pitch), uintptr(n))
	}
	if p.verifyRows == 0 && p.WMMA && m.Kind == 8 && n > 8 && rows >= 256 && pitch%4 == 0 && x%16 == 0 {
		fn = p.wmmaQ8
		gx, gy = (rows+15)/16, (n+15)/16
		if panel := p.tiles.weights[tileKey{addr, rows, m.Cols}]; panel != 0 {
			// 大矩阵每份权重复用 2 或 4 组位置。窄输出保留更多独立波前。
			tiles := 1
			if n >= 32 && rows >= 1024 {
				tiles = 2
				if (n >= 128 && rows >= 8192 && m.Cols >= 2048) || (n >= 256 && m.Cols == 4096 && rows >= 2048) {
					tiles = 4
				}
			}
			// 每 512 行权重先遍历所有输入块，再切换到下一组权重，增加缓存复用。
			const stripe = 32
			if gx%stripe == 0 && n >= 64 {
				gx, gz = stripe, gx/stripe
			}
			gy = (gy + tiles - 1) / tiles
			// 与专家输入量化共用临时区，两类投影在同一流里依次执行。
			tmp := p.halfWorkspace
			if p.stream != 0 && p.stream == p.side.stream {
				tmp += workspace + workspace/2
			}
			if p.stream == 0 && m.Cols == 2048 && !p.disableInputReuse && p.hasHCPackedFP16(x, n, pitch) {
				tmp = p.hcPackedFP16()
			} else {
				if previous != packedFP16 {
					pack := [5]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&tmp), unsafe.Pointer(&dims[0]), unsafe.Pointer(&dims[3]), unsafe.Pointer(&dims[4])}
					result := p.launch(p.packHalf, uint32(m.Cols/32), uint32(gy*tiles), 1, 32, 1, 1, 0, p.stream, &pack[0], 0)
					runtime.KeepAlive(pack)
					if err := p.check("pack WMMA input", result); err != nil {
						return err
					}
				}
				if packing != nil {
					*packing = packedFP16
				}
			}
			addr, x, fn = panel, tmp, p.tileMM[tiles/2]
			// 复用原有 64 词元分块的输入。两块拼成 128，奇数块仍走原内核，
			// 避免额外填充和跨投影复用时读到未初始化的行。
			if p.wideQKV != 0 && tiles == 4 && n >= 512 && (m.Cols == 2048 || m.Cols == 4096) && rows%512 == 0 && gy%2 == 0 && y%16 == 0 {
				gx, gy, threads, fn = gx/16, gy/2, 256, p.wideQKV
			} else if tiles == 4 && gx%4 == 0 && p.group4 != 0 {
				gx, threads, fn = gx/4, 128, p.group4
			}
		}
	}
	status := p.launch(fn, uint32(gx), uint32(gy), uint32(gz), threads, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("packed GEMM", status)
}

// 按专家把路由槽串成逆序链表，整数点积一次最多共享 8 个槽的权重读取。
// 每个结果写回原槽，最后的加权求和仍按选中专家的顺序执行。
func routeTiles(ids []int, ptrs, table []uintptr, dot bool) (int, int) {
	var heads [256]uint16
	var prev [8 * maxTokens]uint16
	for slot, e := range ids {
		prev[slot] = heads[e]
		heads[e] = uint16(slot + 1)
	}
	// 通用描述符占两个字，整数点积使用四个字，最后一字用于对齐。
	// 每个专家最多浪费 7 个槽，整数点积至多 (8192+7*256)/8=1248 组。
	stride := 2
	if dot {
		stride = 4
	}
	words := 0
	for _, head := range heads {
		for head != 0 {
			tile := table[words : words+stride]
			tile[0] = ptrs[head-1]
			tile[1] = ^uintptr(0)
			limit := 4
			if dot {
				tile[2] = ^uintptr(0)
				limit = 8
			}
			for i := 0; i < limit && head != 0; i++ {
				slot := head - 1
				shift := 16 * (i % 4)
				tile[1+i/4] &^= uintptr(0xffff) << shift
				tile[1+i/4] |= uintptr(slot) << shift
				head = prev[slot]
			}
			words += stride
		}
	}
	return words / stride, words
}

// pairRoutes 把同一专家的两组满槽移到表头，尾组仍由点积内核处理。
// 两次交换只改描述符顺序。每组里的槽号始终指向原输出位置。
func pairRoutes(table []uintptr) int {
	const words = 4
	first := 0
	for i := 0; i+2*words <= len(table); {
		a, b := (*[words]uintptr)(table[i:]), (*[words]uintptr)(table[i+words:])
		// 每个描述符的第三个字存第 5 到 8 个槽，0xffff 表示空位。
		if a[0] != b[0] || a[2]>>48 == 0xffff || b[2]>>48 == 0xffff {
			i += words
			continue
		}
		left, right := (*[words]uintptr)(table[first:]), (*[words]uintptr)(table[first+words:])
		*left, *a = *a, *left
		*right, *b = *b, *right
		first += 2 * words
		i += 2 * words
	}
	return first / (2 * words)
}

func dotDownShape(m compute.PackedMatrix) bool {
	return m.Rows == 2048 && m.Cols == 512 && (m.Kind == 13 || m.Kind == 14)
}

func (p *Packed) groupedProject(m compute.PackedMatrix, ids []int, ptrs []uintptr, x, y uintptr, stride int, shared bool, reuse *bool) error {
	// 与 dot.ll 的固定列数和输入索引一一对应。其他形状沿用通用路径。
	gateUp := shared && m.Rows == 512 && m.Cols == 2048 && (m.Kind == 12 || m.Kind == 13)
	down := !shared && dotDownShape(m)
	useDot := p.DotExperts && (gateUp || down)
	var tiles [maxTokens * 8 * 2]uintptr
	count, words := routeTiles(ids, ptrs, tiles[:], useDot)
	pairs := 0
	if p.MMQ && useDot && (m.Kind == 12 || m.Kind == 13) {
		pairs = pairRoutes(tiles[:words])
	}
	// 统一按原始八槽组数统计，另记真正交给矩阵指令的槽数。
	if p.Projections != nil {
		p.Projections.MMQSlots += 16 * pairs
	}
	if p.Projections != nil && down {
		p.Projections.Groups += count
	}
	addr, err := p.expertTable(tiles[:words])
	if err != nil {
		return err
	}
	dims := [5]uint32{uint32(m.Cols), uint32(stride), uint32(m.Rows), 0, uint32(len(ids))}
	if shared {
		dims[3] = 3
	}
	fn := p.routed[m.Kind]
	var stats uintptr
	if useDot {
		// 两个连续的独立区域分别存 int8 向量、每 16 个数的缩放系数与整数和。
		packed := p.halfWorkspace
		stats = packed + workspace
		size := len(ids) * m.Cols
		if shared {
			size /= 8
		}
		if reuse == nil || !*reuse {
			packArgs := [3]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&packed), unsafe.Pointer(&stats)}
			status := p.launch(p.packX8, uint32(size/32), 1, 1, 32, 1, 1, 0, p.stream, &packArgs[0], 0)
			runtime.KeepAlive(packArgs)
			if err := p.check("quantize expert input", status); err != nil {
				return err
			}
			if reuse != nil {
				*reuse = true
			}
		}
		x = packed
		fn = p.dotRoute[m.Kind]
		if down && m.Kind == 13 {
			fn = p.dotDown
		}
	}
	args := [9]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&x), unsafe.Pointer(&y), 8: unsafe.Pointer(&stats)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	if pairs > 0 {
		status := p.launch(p.mmq[m.Kind], uint32(m.Rows/16), uint32(pairs), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("mmq", status); err != nil {
			return err
		}
		count -= 2 * pairs
		if count == 0 {
			return nil
		}
		addr += uintptr(pairs * 64)
	}
	// 与 dot.ll 的 route_rows 配套。Down 每个波前算 8 行，Gate 和 Up 各算 2 行。
	gx, gz := m.Rows, 1
	if useDot {
		if down {
			gx = m.Rows / 8
		} else {
			gx, gz = 128, m.Rows/(2*128)
		}
	}
	status := p.launch(fn, uint32(gx), uint32(count), uint32(gz), 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("grouped expert projection", status)
}

func (p *Packed) deviceCoefficients() uintptr {
	return p.x + 2*workspace - maxTokens*4*4
}

func (p *Packed) savedDelta() uintptr {
	return p.scratch + scratchSize + workspace
}

// 输入区后半段保留四条残差流；前半段按顺序存归一化输出、增量、系数和权重。
// 其他层只使用前半段，中间结果在各次 MixStreams 之间保持有效。
func (p *Packed) residual(b *compute.ResidualBatch, n int, normalized, fn uintptr) error {
	var weight uintptr
	if len(b.NormBytes) == 8192*4 {
		weight = p.cache[&b.NormBytes[0]]
	}
	if len(b.Delta) != n*2048 || len(b.Scale) != n*4 || (weight == 0 && len(b.Norm) != 8192) ||
		(len(b.Initial) != 0 && len(b.Initial) != n*8192) || (len(b.Last) != 0 && len(b.Last) != 8192 && len(b.Last) != n*8192) {
		return errors.New("invalid residual batch")
	}
	res := p.x + 2*workspace
	// 归一化输出可能在设备临时区，主机写入的增量、系数仍须放在映射区。
	base := normalized
	if p.mapped.active && base == p.scratch+scratchSize {
		base = p.x + uintptr(4*2048*n)
	}
	delta := base + uintptr(4*8192*n)
	coeff := delta + uintptr(4*len(b.Delta))
	if weight == 0 {
		weight = coeff + uintptr(4*len(b.Scale))
	}
	if p.step.recording {
		if len(b.NormBytes) != 8192*4 || p.cache[&b.NormBytes[0]] == 0 {
			return errors.New("graph requires resident normalization")
		}
		coeff = p.deviceCoefficients()
		switch b.Source {
		case compute.HostDelta:
			delta, coeff = p.step.zero, p.step.zero
		case compute.ExpertDelta:
			delta = p.y + 8*2048*4
		case compute.RecurrentDelta:
			delta = p.y
		}
		b.Source = compute.HostDelta
		b.DeviceScale = false
	} else {
		// 同一默认流里，前一项只读输入区开头，系数和归一化权重位于其后。
		if b.Source == compute.HostDelta || !p.mapped.pending || len(b.Initial) > 0 {
			if err := p.beginInput(); err != nil {
				return err
			}
		}
		if len(b.PackedIQ4) != 0 {
			if err := p.expandIQ4(b.PackedIQ4, res, n, 4); err != nil {
				return err
			}
			b.PackedIQ4 = nil
		} else if len(b.Initial) != 0 {
			if err := p.writeInput(res, b.Initial); err != nil {
				return err
			}
		}
		switch b.Source {
		case compute.ExpertDelta:
			delta = p.y + uintptr(4*len(b.Delta)*8)
		case compute.RecurrentDelta:
			delta = p.y
		case compute.SavedDelta:
			delta = p.savedDelta()
		case compute.HostDelta:
			if err := p.writeInput(delta, b.Delta); err != nil {
				return err
			}
		default:
			return errors.New("invalid residual source")
		}
		b.Source = compute.HostDelta
		if b.DeviceScale {
			coeff = p.deviceCoefficients()
			// 上一次归一化可能还在执行，使用第二份权重缓冲区。
			if len(b.NormBytes) != 8192*4 || p.cache[&b.NormBytes[0]] == 0 {
				weight = coeff - (64+8192)*4
			}
			b.DeviceScale = false
		} else if err := p.writeInput(coeff, b.Scale); err != nil {
			return err
		}
		if len(b.NormBytes) != 8192*4 || p.cache[&b.NormBytes[0]] == 0 {
			if err := p.writeInput(weight, b.Norm); err != nil {
				return err
			}
		}
	}
	// 映射模式下原设备输入区空闲，BF16 与当前的 FP32 残差不能原地互相覆盖。
	if p.hcW8A8Dst == p.projectionBuffer {
		p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	}
	bf := p.scratch + scratchSize + 2*workspace
	if fn == p.defer16 && fn != 0 {
		return p.kernelThreads(fn, uint32(n), 128, delta, coeff, weight, normalized, p.projectionBuffer, bf, p.savedDelta()+maxTokens*2048*4)
	}
	if fn == p.moeDefer && fn != 0 {
		prior := p.savedDelta()
		return p.kernelThreads(fn, uint32(n), 128, prior, prior+maxTokens*2048*4, coeff, weight, normalized, p.projectionBuffer, bf, p.y, p.x+uintptr(n*2048*4), delta, delta+uintptr(n*2048*4))
	}
	if fn == p.moeNorm && fn != 0 {
		return p.kernelThreads(fn, uint32(n), 128, res, delta, coeff, weight, normalized, p.projectionBuffer, bf, p.y, p.x+uintptr(n*2048*4), delta+uintptr(n*2048*4))
	}
	args := [7]unsafe.Pointer{unsafe.Pointer(&res), unsafe.Pointer(&delta), unsafe.Pointer(&coeff), unsafe.Pointer(&weight), unsafe.Pointer(&normalized), unsafe.Pointer(&p.projectionBuffer), unsafe.Pointer(&bf)}
	status := p.launch(fn, uint32(n*4), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("residual normalization", status)
}

// PrefillAttention 复用当前批的查询和全部可见 K/V。后半个输入区的残差不可覆盖。
// 返回 false 时由模型继续用原有顺序计算，便于比较数值。
func (p *Packed) PrefillAttention(proj compute.PackedMatrix, qg, k, v, out []float32) (bool, error) {
	n := len(qg) / 8192
	if !p.WMMA || n <= 8 {
		return false, nil
	}
	history := len(k) / 512
	if p.mod == 0 || n > maxTokens || len(qg) != n*8192 || history < n || history > 2048 || len(k) != history*512 || len(v) != len(k) || len(out) != n*2048 || proj.Cols != 4096 {
		return false, errors.New("invalid causal prefill")
	}
	keys := p.y
	values := keys + uintptr(4*len(k))
	heads := p.x + uintptr(4*len(qg))
	if err := p.writeInput(p.x, qg); err != nil {
		return false, err
	}
	if err := p.writeInput(keys, k); err != nil {
		return false, err
	}
	if err := p.writeInput(values, v); err != nil {
		return false, err
	}
	return p.causalProject(proj, p.x, keys, values, heads, p.y, n, history, out, 0, nil)
}

func (p *Packed) causalProject(proj compute.PackedMatrix, q, keys, values, heads, dst uintptr, n, history int, out []float32, selection uintptr, tiled *attentionBank) (bool, error) {
	var err error
	if tiled != nil {
		err = p.kernelThreads(p.flashTiled, uint32(n/4*2), 256, q, keys, values, heads, uintptr(history-n), uintptr(n), selection)
	} else {
		err = p.causalRows(q, keys, values, heads, n, history, selection)
	}
	if err != nil {
		return false, err
	}
	// 在末批输出投影的同时恢复行序，避免首次 Decode 等待整个历史的转换。
	restore := tiled != nil && history == p.prefillEnd
	if restore {
		if err := p.startSide(true, func() error { return p.restoreKV(tiled) }); err != nil {
			return false, err
		}
	}
	err = p.dense(proj, heads, dst, n, 4096, 2048)
	if restore {
		err = errors.Join(err, p.joinSide())
	}
	if err != nil {
		return false, err
	}
	if out == nil {
		return true, nil
	}
	return true, p.readOutput(dst, out)
}

// Attention 将 Q/K/V 投影、归一化和旋转留在设备，只回传新 K/V 供后续解码。
func (p *Packed) Attention(b compute.AttentionBatch, x, out []float32) (bool, error) {
	n := len(out) / 2048
	kvOnly := b.Draft && out == nil
	input := p.x
	if b.DraftRows != 0 {
		if !kvOnly || !p.UseDraftMix() || len(x) != 0 || b.DraftRows < 8 || b.DraftRows > maxTokens || !p.mapped.pending {
			return false, errors.New("invalid device draft rows")
		}
		n = b.DraftRows
		input = p.y
	} else if kvOnly {
		n = len(x) / 2048
	}
	if !p.WMMA || (n <= 8 && b.Next == nil && !b.Draft) || n < 1 {
		return false, nil
	}
	history := len(b.K) / 512
	device := b.Draft || b.Slot != 0
	maxHistory := compute.QwenDenseContext
	if device {
		if b.Index.Key.Rows != 0 {
			maxHistory = compute.QwenContext
		}
		if b.Past < 0 || b.Past > maxHistory-n || len(b.K)+len(b.V) != 0 {
			return false, errors.New("invalid device KV range")
		}
		if b.Draft {
			if b.Slot != 0 || b.Next != nil || p.step.recording {
				return false, errors.New("invalid draft KV")
			}
		} else if b.Slot < 1 || b.Slot > 10 || b.Next == nil {
			return false, errors.New("invalid device KV slot")
		}
		history = b.Past + n
	}
	if n > maxTokens || (!kvOnly && len(out) != n*2048) || (b.Next == nil && b.DraftRows == 0 && len(x) != n*2048) || (b.Next != nil && x != nil) || (!b.Draft && b.Slot == 0 && len(b.K) != history*512) || len(b.V) != len(b.K) || history < n || history > maxHistory || len(b.QNorm) != 256 || len(b.KNorm) != 256 || len(b.Angles) != 64*n || b.Output.Cols != 4096 || b.Query.Cols != 2048 || b.Key.Cols != 2048 || b.Value.Cols != 2048 {
		return false, errors.New("invalid attention batch")
	}
	// x 的后半段保存跨层残差。y 开头的查询在输出投影时即可覆盖。
	w := p.x + uintptr(n*2048*4)
	if b.DraftRows != 0 {
		w = p.x + workspace
	}
	if b.Next != nil {
		// 每层使用独立的归一化参数和旋转角度，流同步后才允许主机覆盖。
		const inputStride = (512 + maxTokens*64) * 4
		if b.Next.DeviceScale && b.Slot != 0 && n > 8 && p.mapped.pending &&
			p.mapped.attentionInputs < workspace/inputStride && p.mixedTokens == n &&
			p.mixedRows == 0 && !p.Graphs && p.stream == 0 && !p.step.recording {
			p.mixedTokens = 0
			w = p.x + 3*workspace + uintptr(p.mapped.attentionInputs*inputStride)
			p.mapped.attentionInputs++
		} else if err := p.mixInput(nil, n, 0); err != nil {
			return false, err
		}
		out = nil
	}
	angles := w + 512*4
	heads := p.x + uintptr((n*2048+512+len(b.Angles))*4)
	keys := p.y + uintptr(n*8192*4)
	values := keys + uintptr(len(b.K)*4)
	past := (history - n) * 512
	if p.halfKV && (!device || len(p.active) > 0 || p.step.host != nil) {
		return false, errors.New("FP16 KV requires single-session device attention")
	}
	var bank *attentionBank
	if len(p.active) > 1 {
		if !device || b.Draft || len(p.active) != n {
			return false, errors.New("invalid sequence attention")
		}
	} else if device {
		if p.step.host != nil && !b.Draft {
			keys = p.kv + uintptr(b.Slot-1)*2*kvBytes
			values = keys + kvBytes
			if p.step.recording {
				return true, p.decodeAttention(b, keys, values)
			}
		} else {
			bank = &p.banks[b.Slot]
			if len(p.active) == 1 {
				bank = &p.active[0].banks[b.Slot]
			}
			if err := p.growBank(bank, b.Past, history); err != nil {
				return false, err
			}
			keys = bank.ptr
			values = keys + bank.planeBytes()
		}
	}
	kp, vp := keys+uintptr(past*4), values+uintptr(past*4)
	if p.halfKV {
		// 先按原精度投影和旋转，再把本批 K/V 一次性写入缓存。
		kp = p.y + 2*workspace
		vp = kp + maxTokens*512*4
	}
	for _, in := range []struct {
		addr uintptr
		data []float32
	}{
		{p.x, x}, {w, b.QNorm}, {w + 256*4, b.KNorm}, {angles, b.Angles}, {keys, b.K[:min(past, len(b.K))]}, {values, b.V[:min(past, len(b.V))]},
	} {
		if len(in.data) > 0 {
			if err := p.writeInput(in.addr, in.data); err != nil {
				return false, err
			}
		}
	}
	if len(p.active) > 1 {
		return true, p.sequenceAttention(b, w, angles, heads)
	}
	var selection uintptr
	if bank != nil && b.Index.Key.Rows != 0 {
		var err error
		selection, err = p.indexBlocks(bank, b, n, kvOnly, angles, input)
		if err != nil {
			return false, err
		}
	}
	// 只在主干的完整四行块上复用转置布局。其余路径先恢复行序，
	// 以便非整批追加、验证及 Decode 继续使用同一份 KV。
	var tiled *attentionBank
	if bank != nil && p.halfKV && !b.Draft && p.mixed && !p.Graphs && p.stream == 0 &&
		!p.DisablePairedHeads && !p.DisableLongAttention && p.TiledKV && p.flashTiled != 0 &&
		selection != 0 && n >= 1024 && history > 4096 && history <= p.prefillEnd && history%4 == 0 && n%4 == 0 {
		tiled = bank
	} else if bank != nil {
		if err := p.restoreKV(bank); err != nil {
			return false, err
		}
	}
	var packing densePacking
	query := p.y
	if kvOnly {
		query = 0
	} else if err := p.denseWith(b.Query, p.x, p.y, n, 2048, 8192, &packing); err != nil {
		return false, err
	}
	p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
	projectKV := func(m compute.PackedMatrix, dst uintptr) error {
		if b.Draft && kvOnly && n >= 8 && p.UseDraftMix() {
			return p.draftDense(m, input, dst, n, 2048, 512)
		}
		return p.denseWith(m, input, dst, n, 2048, 512, &packing)
	}
	if err := projectKV(b.Key, kp); err != nil {
		return false, err
	}
	if err := projectKV(b.Value, vp); err != nil {
		return false, err
	}
	args := [4]unsafe.Pointer{unsafe.Pointer(&query), unsafe.Pointer(&kp), unsafe.Pointer(&w), unsafe.Pointer(&angles)}
	status := p.launch(p.rotateHeads, 18, uint32(n), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("rotate attention heads", status); err != nil {
		return false, err
	}
	if p.halfKV {
		if err := p.decodeKernel(p.storeKV16, uint32(n*2), kp, vp, keys+uintptr(past*2), values+uintptr(past*2)); err != nil {
			return false, err
		}
	}
	if tiled != nil {
		if err := p.tileKV(bank, history); err != nil {
			return false, err
		}
	}
	if kvOnly {
		return true, p.finishMapped()
	}
	outDst := p.y
	saved := b.Slot != 0 && !b.Draft && b.Next != nil && p.mapped.active && !p.step.recording && n >= 96
	if saved {
		outDst = p.savedDelta()
	}
	if _, err := p.causalProject(b.Output, p.y, keys, values, heads, outDst, n, history, out, selection, tiled); err != nil {
		return false, err
	}
	if b.Draft {
		return true, nil
	}
	if b.Slot != 0 {
		b.Next.Source = compute.RecurrentDelta
		if saved {
			b.Next.Source = compute.SavedDelta
		}
		return true, p.deferDelta()
	}
	if err := p.readOutput(kp, b.K[past:]); err != nil {
		return false, err
	}
	if b.Next != nil {
		b.Next.Source = compute.RecurrentDelta
	}
	return true, p.readOutput(vp, b.V[past:])
}

// 设备增量由下一次残差内核直接消费。分项计时仍在边界同步，以免把等待算入后一项。
func (p *Packed) deferDelta() error {
	if p.step.recording {
		return nil
	}
	if p.Graphs || p.Timing != nil || p.stream != 0 {
		return p.finishMapped()
	}
	return nil
}

// 固定列数和同时累加的向量数，让编译器展开循环。输入行之间不能有填充。
// 单行入口与多行入口的参数表不同，分别由 launchProjection 和 denseWith 调用。
func (p *Packed) shortProjection(fallback uintptr, kind, cols, rows, n int) uintptr {
	if p.DisableShortMM || n < 1 || n > 3 {
		return fallback
	}
	if n >= 2 && kind >= 12 && kind <= 14 && dense27Shape(kind, cols, rows) && p.shortDenseK[kind-12][n-2] != 0 {
		return p.shortDenseK[kind-12][n-2]
	}
	if kind == 14 && cols == 2048 && rows == maxFloats {
		return p.headQ6[n-1]
	}
	if kind == 8 {
		switch cols {
		case 2048:
			return p.shortQ8[0][n-1]
		case 4096:
			return p.shortQ8[1][n-1]
		case 8192:
			// 8192 列单行投影在 8060S 上沿用原内核。
			if n > 1 {
				return p.shortQ8[2][n-1]
			}
		}
	}
	return fallback
}

func (p *Packed) causalRows(q, keys, values, heads uintptr, n, history int, selection uintptr) error {
	// 短批验证并行扫描 16 段历史，每个头写 16 份 264 个浮点数，最多使用 2112 KiB。
	if p.mixed && n >= 2 && n <= compute.MaxCopyRows && p.verifyRows == uint32(n) && history-n >= 128 && p.verifyAttention != 0 {
		verify := p.verifyAttention
		if p.halfKV {
			verify = p.verify16
		}
		if err := p.decodeKernel(verify, uint32(n*16*16), q, keys, values, p.scratch, uintptr(history-n), selection); err != nil {
			return err
		}
		return p.decodeKernel(p.mergeAttention, uint32(n*16), q, p.scratch, heads)
	}
	// WMMA 一次处理相邻两个查询，K/V 每 16 个位置组成完整块。
	if p.mixed && !p.DisablePairedHeads && p.flashPrefill != 0 && n >= 64 && history >= 256 {
		if history <= 4096 && n%2 == 0 && history%16 == 0 {
			return p.tiledAttention(q, keys, values, heads, n, history, selection)
		}
		if !p.DisableLongAttention && history > 4096 && selection != 0 && p.flashSparse != 0 && (!p.halfKV || p.flashSparse16 != 0) {
			fn := p.flashSparse
			if p.halfKV {
				fn = p.flashSparse16
			}
			return p.kernelThreads(fn, uint32((n+3)/4*2), 256, q, keys, values, heads, uintptr(history-n), uintptr(n), selection)
		}
		extended := history <= extendedFlashContext && p.compactExtended != 0 && p.compactFlash != 0
		longTiles := !p.DisableLongAttention && history > 4096 && (history <= flashMaskContext || extended) && selection != 0 && p.flashLong != 0
		if history <= 4096 || longTiles {
			// 续写可能从奇数位置开始。至多一个开头和 15 个结尾走 FP32，
			// 中间段使用原始 K/V，查询、输出、索引列表同步移动。
			lead := (history - n) & 1
			tail := history % 16
			middle := n - lead - tail
			if lead != 0 {
				if err := p.attentionRowsFP32(q, keys, values, heads, lead, history-n+lead, selection); err != nil {
					return err
				}
			}
			// 短上下文没有稀疏列表，偏移后也必须保留空指针。
			if selection != 0 {
				selection += uintptr(lead * 513 * 4)
			}
			if err := p.tiledAttention(q+uintptr(lead*8192*4), keys, values, heads+uintptr(lead*4096*4), middle, history-tail, selection); err != nil {
				return err
			}
			if tail == 0 {
				return nil
			}
			offset := n - tail
			if selection != 0 {
				selection += uintptr(middle * 513 * 4)
			}
			return p.attentionRowsFP32(q+uintptr(offset*8192*4), keys, values, heads+uintptr(offset*4096*4), tail, history, selection)
		}
	}
	return p.attentionRowsFP32(q, keys, values, heads, n, history, selection)
}

func (p *Packed) attentionRowsFP32(q, keys, values, heads uintptr, n, history int, selection uintptr) error {
	past := uint32(history - n)
	fn := p.causalHeads
	if selection != 0 {
		fn = p.sparseHeads
	}
	args := [6]unsafe.Pointer{unsafe.Pointer(&q), unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&heads), unsafe.Pointer(&past), unsafe.Pointer(&selection)}
	groups, threads := uint32(n*16), uint32(32)
	// 每个工作组的四个波前覆盖同一个 KV 头对应的八个查询头。
	if !p.DisablePairedHeads && p.pairedHeads != 0 && n >= 64 && history >= 256 {
		fn, groups, threads = p.pairedHeads, uint32(n*2), 128
	}
	if p.halfKV {
		fn = p.sparse16
		if threads == 128 {
			fn = p.paired16
		}
	}
	status := p.launch(fn, groups, 1, 1, threads, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("causal attention", status); err != nil {
		return err
	}
	return nil
}

// 每个块对应四个位置。新模块为块号留出 15 位，超出范围时直接读取稀疏块列表。
const flashMaskContext = 4096 * 4
const extendedFlashContext = 32768 * 4

// 把 Q、K 转成 WMMA 输入格式，V 按 16 行或 4 行转置。只转换本次计算所需的布局。
func (p *Packed) tiledAttention(q, keys, values, heads uintptr, n, history int, selection uintptr) error {
	capacity, scatter, flash, compact := 4096, p.maskSet, p.flashPrefill, p.compactMasks
	if history > flashMaskContext {
		capacity, scatter, compact = extendedFlashContext, p.maskExtended, p.compactExtended
	} else if history > 4096 {
		capacity, scatter, flash = flashMaskContext, p.maskLong, p.flashLong
	}
	valueBytes := uintptr(capacity * 512 * 2)
	maskBytes := uintptr(maxTokens * capacity / 4)
	const queryBytes = maxTokens * 16 * 256 * 2
	v := p.scratch
	maskBase := v + valueBytes
	pq := maskBase + maskBytes
	pk := pq + queryBytes
	table := pk + valueBytes
	if history > flashMaskContext {
		// QKV 投影结束后复用 256 MiB 输入打包区存放 K/V。掩码、Q、合并表
		// 最多 169 MiB，可覆盖已消费的索引分数，但不能覆盖 200 MiB 处的选块列表。
		v = p.halfWorkspace
		pk = v + valueBytes
		maskBase = p.scratch
		pq = maskBase + maskBytes
		table = pq + queryBytes
	}
	// 长历史每对查询只合并 1024 个选块，工作组在片上直接生成合并表。
	local := history > flashMaskContext && p.compactLocal != 0 && selection != 0
	var mask uintptr
	if local {
		if err := p.kernelThreads(p.compactLocal, uint32(n/2), 256, selection, table, uintptr(history-n)); err != nil {
			return err
		}
		mask = table
	} else if selection != 0 {
		mask = maskBase
		if err := p.decodeKernel(p.maskClear, uint32(n*capacity/(4*32*16)), mask); err != nil {
			return err
		}
		if err := p.decodeKernel(scatter, uint32(n*16), mask, selection, uintptr(history-n)); err != nil {
			return err
		}
	}
	packV, groups := p.valueTiles, uint32(history)
	if p.compactFlash != 0 && history-n >= 4096 && mask != 0 {
		// 一对查询最多有 2×512 个不同历史块和一个尾块。每对占 1032 个
		// uint32（4 个表头、1025 个块和 3 个补齐位），总计最多 8.063 MiB。
		if !local {
			if err := p.decodeKernel(compact, uint32(n/2), mask, table, uintptr(history-n)); err != nil {
				return err
			}
		}
		mask, flash, packV, groups = table, p.compactFlash, p.valueFour, groups*4
	}
	if p.halfKV {
		if packV == p.valueFour {
			packV = p.four16
		} else {
			packV = p.tiles16
		}
	}
	if err := p.decodeKernel(packV, groups, values, v); err != nil {
		return err
	}
	pack := func(x, y uintptr, cols, pitch, rows uint32) error {
		args := [5]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&cols), unsafe.Pointer(&pitch), unsafe.Pointer(&rows)}
		fn := p.packHalf
		if p.halfKV && x == keys {
			fn = p.pack16
		}
		code := p.launch(fn, cols/32, rows/16, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("pack attention", code)
	}
	if err := pack(q, pq, 256, 512, uint32(n*16)); err != nil {
		return err
	}
	if err := pack(keys, pk, 512, 512, uint32(history)); err != nil {
		return err
	}
	// 仅首个完整 4K 批次倒序分配工作组。直接从原始 Q 读取门控，省去独立的 flash_gate。
	if n == 4096 && history == n && p.flash4096 != 0 {
		return p.decodeKernel(p.flash4096, uint32(n), pq, pk, v, heads, 0, mask, q)
	}
	if err := p.decodeKernel(flash, uint32(n), pq, pk, v, heads, uintptr(history-n), mask); err != nil {
		return err
	}
	return p.decodeKernel(p.flashGate, uint32(n*16), q, heads)
}

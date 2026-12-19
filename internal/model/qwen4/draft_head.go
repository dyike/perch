package qwen4

import (
	"encoding/binary"
	"errors"
	"math"
	"runtime"
	"sort"
	"sync"

	"github.com/dyike/perch/internal/compute"
)

// PrepareMixed 在 Prepare 后、首次推理前选择混合精度，草稿权重只转换一次。
// 关闭 MTP 时使用相同的主干投影，跳过额外的词表准备。
func (m *Model) PrepareMixed() error {
	gpu, ok := m.gpu.(interface {
		EnableMixed(compute.PackedMatrix) error
	})
	if !ok {
		return errors.New("mixed precision requires a prepared compatible accelerator")
	}
	var prefix compute.PackedMatrix
	rows := 32768
	scripts, ok := m.gpu.(interface{ SetDraftScripts(*compute.DraftScripts) })
	if m.MTP && m.Gufo043 && m.GufoMTP && ok {
		rows = compute.QwenDraftPrefix
	}
	if m.MTP {
		w := m.tensors["output.weight"]
		if w == nil || w.kind != q6k || w.cols != width || w.rows < rows {
			return errors.New("mixed precision requires a Q6_K output head")
		}
		prefix = draftPrefix(w, rows)
	}
	if err := gpu.EnableMixed(prefix); err != nil {
		return err
	}
	if rows == compute.QwenDraftPrefix {
		scripts.SetDraftScripts(m.draftScripts())
	}
	m.adaptiveMTP = true
	return nil
}

// Gufo v0.40.0 的草稿前缀经 Q6_K → Q8_0 → Q4_K。
// 使用已有的 half 表对正缩放系数做最近偶数舍入。
func scaleBits(v float32) uint16 {
	i := sort.Search(0x7bff, func(i int) bool { return halves[i] >= v })
	if i > 0 {
		a, b := v-halves[i-1], halves[i]-v
		if a < b || a == b && i%2 != 0 {
			i--
		}
	}
	return uint16(i)
}

func roundCode(v float32) float32 { return min(15, max(0, float32(math.RoundToEven(float64(v))))) }

// 一组 32 个权重。按幅度加权，搜索量化步长，用最小二乘估算缩放与偏移。
func fitGroup(x []float32) (float32, float32) {
	var w, codes [32]float32
	lo, hi := float32(0), x[0]
	var sq, sw, sx float32
	for _, v := range x {
		lo = min(lo, v)
		hi = max(hi, v)
		sq += v * v
	}
	if hi == lo {
		return 0, -lo
	}
	rms := float32(math.Sqrt(float64(sq / 32)))
	for i, v := range x {
		w[i] = rms + max(v, -v)
		sw += w[i]
		sx += w[i] * v
	}
	step := 1 / (15 / (hi - lo))
	best := float32(math.Inf(1))
	for trial := -1; trial <= 20; trial++ {
		inv := float32(15) / (hi - lo)
		if trial >= 0 {
			inv = (14 + .1*float32(trial)) / (hi - lo)
		}
		var sc, scc, sxc float32
		for i, v := range x {
			c := roundCode((v - lo) * inv)
			codes[i] = c
			wc := w[i] * c
			sc += wc
			scc += wc * c
			sxc += wc * v
		}
		a, b := step, lo
		if trial >= 0 {
			det := sw*scc - sc*sc
			if det <= 0 {
				continue
			}
			a, b = (sw*sxc-sx*sc)/det, (scc*sx-sc*sxc)/det
			if b > 0 {
				a, b = sxc/scc, 0
			}
		}
		var loss float32
		for i, v := range x {
			e := a*codes[i] + b - v
			loss += w[i] * (e * e)
		}
		if loss < best {
			best, step, lo = loss, a, b
		}
	}
	return step, -lo
}

func encodeDraftBlock(dst []byte, x []float32) {
	var scales, offsets [8]float32
	var a, b float32
	for j := range 8 {
		group := x[j*32 : (j+1)*32]
		var peak float32
		for _, v := range group {
			peak = max(peak, v, -v)
		}
		if peak == 0 {
			continue
		}
		step := peak / 127
		inv, d := 1/step, halves[scaleBits(step)]
		for i, v := range group {
			group[i] = float32(math.Round(float64(v*inv))) * d
		}
		scales[j], offsets[j] = fitGroup(group)
		a, b = max(a, scales[j]), max(b, offsets[j])
	}
	sa, sb := scaleBits(a/63), scaleBits(b/63)
	binary.LittleEndian.PutUint16(dst, sa)
	binary.LittleEndian.PutUint16(dst[2:], sb)
	code := func(v, peak float32) byte {
		if peak == 0 {
			return 0
		}
		return byte(min(63, max(0, math.RoundToEven(float64((63/peak)*v)))))
	}
	for j := range 8 {
		u, v := code(scales[j], a), code(offsets[j], b)
		if j < 4 {
			dst[4+j] = u
			dst[8+j] = v
		} else {
			dst[8+j] = u&15 | v<<4
			dst[j] |= (u >> 4) << 6
			dst[4+j] |= (v >> 4) << 6
		}
		scale, off := halves[sa]*float32(u), halves[sb]*float32(v)
		if scale == 0 {
			continue
		}
		for k, val := range x[j*32 : (j+1)*32] {
			dst[16+j/2*32+k] |= byte(roundCode((val+off)/scale)) << uint(j%2*4)
		}
	}
}

func draftPrefix(t *tensor, rows int) compute.PackedMatrix {
	stride := rowBytes(q4k, t.cols)
	data := make([]byte, rows*stride)
	workers := min(runtime.GOMAXPROCS(0), 32)
	var wg sync.WaitGroup
	for worker := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			x := make([]float32, t.cols)
			for row := worker; row < rows; row += workers {
				unpack(t.kind, t.data[row*t.stride:], x)
				for j := 0; j < t.cols/256; j++ {
					encodeDraftBlock(data[row*stride+j*144:], x[j*256:(j+1)*256])
				}
			}
		}()
	}
	wg.Wait()
	return compute.PackedMatrix{Data: data, Rows: rows, Cols: t.cols, Kind: q4k}
}

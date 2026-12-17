//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// 仅在草稿层补齐长历史时使用半精度矩阵指令。主干选词保持原有精度。
func (p *Packed) draftMM(x, y uintptr, n, cols, rows, pitch, stride int, w uintptr) error {
	dims := [5]uint32{uint32(cols), uint32(stride), uint32(rows), uint32(pitch), uint32(n)}
	args := [8]unsafe.Pointer{unsafe.Pointer(&w), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	for i := range dims {
		args[3+i] = unsafe.Pointer(&dims[i])
	}
	status := p.launch(p.draftWMMA, uint32((rows+15)/16), uint32((n+15)/16), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("draft WMMA", status)
}

func (p *Packed) draftDense(m compute.PackedMatrix, x, y uintptr, n, pitch, rows int) error {
	if n < 8 || m.Kind != 13 || m.Cols < 256 || m.Cols > 8192 || m.Cols%256 != 0 || m.Rows != rows || rows < 1 || rows > 8192 || pitch < m.Cols || len(m.Data) != rows*(m.Cols/256)*176 {
		return p.dense(m, x, y, n, pitch, rows)
	}
	addr := p.cache[&m.Data[0]]
	if addr == 0 {
		return errors.New("draft matrix not resident")
	}
	if err := p.decodeKernel(p.draftHalf, uint32(m.Cols*rows/32), addr, p.scratch); err != nil {
		return err
	}
	return p.draftMM(x, y, n, m.Cols, rows, pitch, m.Cols*2, p.scratch)
}

// SetDraftHan 保存递增的汉字词元编号。词表小于 2^24，可用映射输入区的 float32 精确表示。
func (p *Packed) SetDraftHan(ids []int) error {
	table := make([]float32, len(ids))
	for i, id := range ids {
		if id < 32768 || id >= maxFloats || i > 0 && id <= ids[i-1] {
			return errors.New("invalid draft token table")
		}
		table[i] = float32(id)
	}
	p.draftHan = table
	return nil
}

func (p *Packed) UseDraftMix() bool {
	return p.mapped.active && p.WMMA && !p.Generic && !p.Graphs && p.stream == 0 && !p.SplitDraft
}

// DraftMix 只上传一份词嵌入以及四条主干残差。投影、归一化、四路混合在同一条流上连续执行。
func (p *Packed) DraftMix(b compute.DraftBatch, hidden, emb, out []float32) error {
	const width, wide = 2048, 8192
	n := len(emb) / width
	if p.mod == 0 || !p.UseDraftMix() || b.EH.Kind != 13 || n < 8 || n > maxTokens/4 || len(emb) != n*width || len(hidden) != n*wide || len(out) != n*(width+4) || b.EH.Cols != 4096 || b.EH.Rows != 2048 || len(b.EH.Data) != 2048*2816 || len(b.ENorm) != width || len(b.HNorm) != wide || len(b.MixNorm) != wide || b.Down.Rows != 260 || b.Up.Rows != wide {
		return errors.New("invalid draft input")
	}
	w := p.cache[&b.EH.Data[0]]
	if w == 0 {
		return errors.New("draft input projection not resident")
	}
	// x 的前半段可由混合层覆盖。y 的后半段保留四路投影结果。
	e := p.x + 2*workspace
	ew := e + uintptr(4*len(emb))
	hw := ew + width*4
	mw := hw + wide*4
	h := p.y + 2*workspace
	for _, in := range []struct {
		addr uintptr
		data []float32
	}{{p.x, hidden}, {e, emb}, {ew, b.ENorm}, {hw, b.HNorm}, {mw, b.MixNorm}} {
		if err := p.writeInput(in.addr, in.data); err != nil {
			return err
		}
	}
	if err := p.decodeKernel(p.draftNorm, uint32(n), e, e, ew, width, 0); err != nil {
		return err
	}
	if err := p.decodeKernel(p.draftNorm, uint32(n), p.x, p.x, hw, wide, 0); err != nil {
		return err
	}
	// 一行 4096 个权重，左右两半分别对应词嵌入和隐藏向量。
	if err := p.decodeKernel(p.draftHalf, 4096*width/32, w, p.scratch); err != nil {
		return err
	}
	if err := p.draftMM(e, p.y, n, width, width, width, 4096*2, p.scratch); err != nil {
		return err
	}
	if err := p.draftMM(p.x, h, 4*n, width, width, width, 4096*2, p.scratch+width*2); err != nil {
		return err
	}
	if err := p.decodeKernel(p.draftAdd, uint32(n*wide/32), p.y, h); err != nil {
		return err
	}
	if err := p.decodeKernel(p.draftNorm, uint32(n*4), h, p.x, mw, width, 3); err != nil {
		return err
	}
	return p.mixStreams(b.Down, b.Up, compute.PackedMatrix{}, hidden, out, nil, true)
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"slices"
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
	// 草稿矩阵是 Q5_K 解量化后的 FP16，复用 QKV 的 8 波前输入分块，
	// 不能直接把半精度权重交给 Q8_0 的解码逻辑。
	if !p.DisableDeviceDraft && p.wideDraft != 0 && p.pack16 != 0 && cols == 2048 && rows%512 == 0 && rows <= 2048 && n >= 512 && n <= 4*maxTokens && p.stream == 0 {
		pack := func(fn, src, dst uintptr, step, count, tiles uint32) error {
			args := [5]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&dims[0]), unsafe.Pointer(&step), unsafe.Pointer(&count)}
			status := p.launch(fn, 64, tiles, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
			runtime.KeepAlive(args)
			return p.check("draft panel", status)
		}
		pw, px := p.halfWorkspace+workspace, p.halfWorkspace
		if err := pack(p.pack16, w, pw, uint32(stride/2), uint32(rows), uint32(rows/16)); err != nil {
			return err
		}
		if err := pack(p.packHalf, x, px, uint32(pitch), uint32(n), uint32((n+127)/128*8)); err != nil {
			return err
		}
		w, x, dims[1] = pw, px, uint32(cols*2)
		status := p.launch(p.wideDraft, 2, uint32((n+127)/128), uint32(rows/512), 256, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		return p.check("wide draft projection", status)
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

// DraftMix 在设备路径只上传词嵌入和可选的跨批残差末行。投影、归一化、四路混合在同一条流上连续执行。
func (p *Packed) DraftMix(b compute.DraftBatch, hidden, emb, out []float32) error {
	const width, wide = 2048, 8192
	n := len(emb) / width
	if len(b.PackedIQ4) != 0 {
		if !b.DeviceHidden || len(emb) != 0 {
			return errors.New("invalid packed draft embedding")
		}
		n = len(b.PackedIQ4) / (64 * 18)
	}
	validRows := n <= maxTokens/4 && len(hidden) == n*wide && len(out) == n*(width+4)
	if b.DeviceHidden {
		validRows = n <= maxTokens && len(hidden) == 0 && len(out) == 0 &&
			(len(b.Previous) == 0 || len(b.Previous) == wide)
	}
	if p.mod == 0 || !p.UseDraftMix() || !validRows || n < 8 || len(b.PackedIQ4) == 0 && len(emb) != n*width ||
		b.EH.Kind != 13 || b.EH.Cols != 4096 || b.EH.Rows != 2048 || len(b.EH.Data) != 2048*2816 ||
		len(b.ENorm) != width || len(b.HNorm) != wide || len(b.MixNorm) != wide || b.Down.Rows != 260 || b.Up.Rows != wide {
		return errors.New("invalid draft input")
	}
	w := p.cache[&b.EH.Data[0]]
	if w == 0 {
		return errors.New("draft input projection not resident")
	}
	// x 的前半段可由混合层覆盖。y 的后半段保留四路投影结果。
	e := p.x + 2*workspace
	src := p.x
	rows := 0
	if b.DeviceHidden {
		if err := p.beginInput(); err != nil {
			return err
		}
		rows = n
		src = e
		if len(b.Previous) > 0 {
			src -= wide * 4
			if err := p.writeInput(src, b.Previous); err != nil {
				return err
			}
		}
		// x 前 128 MiB 写归一化结果，接着为注意力参数和词嵌入留出空间。
		e = p.x + workspace + (2 << 20)
	}
	if len(b.PackedIQ4) != 0 {
		if err := p.expandIQ4(b.PackedIQ4, e, n, 1); err != nil {
			return err
		}
	}
	ew := e + uintptr(4*n*width)
	hw := ew + width*4
	mw := hw + wide*4
	h := p.y + 2*workspace
	for _, in := range []struct {
		addr uintptr
		data []float32
	}{{p.x, hidden}, {e, emb}, {ew, b.ENorm}, {hw, b.HNorm}, {mw, b.MixNorm}} {
		if len(in.data) == 0 {
			continue
		}
		if err := p.writeInput(in.addr, in.data); err != nil {
			return err
		}
	}
	if err := p.decodeKernel(p.draftNorm, uint32(n), e, e, ew, width, 0); err != nil {
		return err
	}
	if err := p.decodeKernel(p.draftNorm, uint32(n), src, p.x, hw, wide, 0); err != nil {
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
	return p.mixStreams(b.Down, b.Up, compute.PackedMatrix{}, hidden, out, nil, true, rows)
}

// 单请求的补充词表只接收已提交的 token。草稿被拒绝时不会污染下次预测。
type draftVocabulary struct {
	active                       uint16
	cycle, compact               bool
	scanned, lastMiss, priorMiss int
	known                        map[int]bool
	rare, combined               []float32
	han                          bool
}

const draftExtraLimit = 1024

// SyncDraftHistory 接收本次请求不断增长的前缀。传入 nil 释放请求状态。
// 多语种词表在扫描提示时就开始计数，旧词表从首轮结束后开始计数。
func (p *Packed) SyncDraftHistory(history []int) {
	v := &p.draftVocab
	if len(history) == 0 || len(history) < v.scanned || v.cycle && len(history) == v.scanned {
		*v = draftVocabulary{}
	}
	if len(history) == 0 || p.SplitDraft {
		return
	}
	if p.draftScripts != nil {
		v.syncScripts(p.draftScripts, history)
		return
	}
	if v.known == nil {
		v.known = make(map[int]bool)
	}
	initial := v.scanned == 0
	for _, id := range history[v.scanned:] {
		v.scanned++
		if id < 32768 || id >= maxFloats || v.known[id] {
			continue
		}
		if _, ok := slices.BinarySearch(p.draftHan, float32(id)); ok {
			if !v.han {
				v.han = true
				v.combined = append(v.combined, p.draftHan...)
			}
			continue
		}
		if !initial && id < 248044 {
			v.priorMiss, v.lastMiss = v.lastMiss, v.scanned
		}
		if len(v.rare) >= draftExtraLimit {
			continue
		}
		v.known[id] = true
		v.rare = append(v.rare, float32(id))
		v.combined = append(v.combined, float32(id))
	}
}

func (p *Packed) draftSubset(anchor int, recent []int) ([]float32, bool) {
	v := &p.draftVocab
	if v.cycle {
		if !v.compact {
			return nil, false
		}
		return v.combined, true
	}
	_, han := slices.BinarySearch(p.draftHan, float32(anchor))
	if v.scanned > 0 {
		// 32 个词内出现两个新词时，回到完整投影。未知草稿也走完整词表。
		if v.priorMiss > 0 && v.scanned-v.priorMiss < 32 || anchor >= 32768 && !han && !v.known[anchor] {
			return nil, false
		}
		if han && !v.han {
			return append(v.rare[:len(v.rare):len(v.rare)], p.draftHan...), true
		}
		return v.combined, true
	}
	if han {
		return p.draftHan, true
	}
	if anchor >= max(32768, p.draftQ4.Rows) {
		return nil, false
	}
	for _, id := range recent {
		if _, ok := slices.BinarySearch(p.draftHan, float32(id)); ok {
			return p.draftHan, true
		}
	}
	return nil, true
}

func (p *Packed) SetDraftScripts(d *compute.DraftScripts) {
	p.draftScripts = d
	i, _ := slices.BinarySearch(p.draftHan, float32(compute.QwenDraftPrefix))
	p.draftHan = p.draftHan[i:]
}

// 最后一个词是本轮锚点，下一轮才纳入历史。本轮所有神经草稿共享词表选择。
func (v *draftVocabulary) syncScripts(d *compute.DraftScripts, history []int) {
	if v.known == nil {
		v.known = make(map[int]bool)
		for _, id := range d.Special {
			v.known[int(id)] = true
		}
		v.combined = append(v.combined, d.Special...)
	}
	fits := func(id int) bool {
		return id >= 0 && id < len(d.Group) && (id < compute.QwenDraftPrefix || v.known[id] || d.Group[id]&v.active != 0)
	}
	for v.scanned < len(history)-1 {
		id := history[v.scanned]
		v.scanned++
		if id < 0 || id >= len(d.Group) {
			continue
		}
		if added := d.Trigger[id] &^ v.active; added != 0 {
			v.active |= added
			for i, ids := range d.IDs {
				if added&(1<<i) != 0 {
					for _, row := range ids {
						if !v.known[int(row)] {
							v.combined = append(v.combined, row)
						}
					}
				}
			}
		}
		if fits(id) {
			continue
		}
		v.priorMiss, v.lastMiss = v.lastMiss, v.scanned
		if len(v.known) < draftExtraLimit {
			v.known[id] = true
			v.combined = append(v.combined, float32(id))
		}
	}
	v.cycle = true
	v.compact = fits(history[len(history)-1]) && (v.priorMiss == 0 || v.scanned-v.priorMiss >= 32)
}

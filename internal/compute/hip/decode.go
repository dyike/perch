//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"syscall"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// 独立于预填充的映射区，捕获时固定所有地址。开头是控制字和九行 PLE
// 历史（外加一行临时输出），余下空间只写一次，保存角度表与归一化参数。
const (
	decodeTableBytes = 160003584*72 + maxFloats*64*18
	decodeBytes      = 2 << 20
	pleOffset        = 4096
	pleRow           = 8192 * 4
)

type decodeGraph struct {
	recording                                                      bool
	advanceFn                                                      uintptr
	host                                                           unsafe.Pointer
	control, params, angles, zero, embedding, ple                  uintptr
	used                                                           int
	embedFn, pleFn, scaleFn, shiftFn, appendFn, rotateFn, causalFn uintptr
	launches, syncs                                                uint64
}

func (p *Packed) DecodeStats() (uint64, uint64) { return p.step.launches, p.step.syncs }

func (d *decodeGraph) constants(data ...[]float32) (uintptr, error) {
	start := d.used
	for _, v := range data {
		if d.used+4*len(v) > decodeBytes {
			return 0, errors.New("decode constants overflow")
		}
		copy(unsafe.Slice((*float32)(unsafe.Add(d.host, d.used)), len(v)), v)
		d.used += 4 * len(v)
	}
	return d.control + uintptr(start), nil
}

func (p *Packed) PrepareDecode(embedding, ple []byte, mult, mod, offset []uint64, angles []float32) error {
	d := &p.step
	if d.host == nil || d.angles != 0 || !p.WMMA || !p.mapped.active || p.Graphs || p.Generic || p.HostPLE || p.deltaGates == 0 || p.decodeRoutes == 0 || d.scaleFn == 0 || len(p.resident.whole) < 120 {
		return errors.New("decode graph requires mapped HIP, OCML and all resident experts")
	}
	if len(embedding) != maxFloats*64*18 || len(ple) != 160003584*72 || len(mult) < 3 || len(mod) != 16 || len(offset) != 16 || len(angles) != 2048*64 {
		return errors.New("invalid decode tables")
	}
	for i, n := range mod {
		if n == 0 || n > 160003584 || offset[i] > 160003584-n {
			return errors.New("invalid PLE hash range")
		}
	}
	var err error
	// 大表直接以 IQ4 压缩格式驻留。限制单次上传大小，避免驱动尝试一次
	// 注册整个 10.7 GiB 文件映射，源页也可以在分块上传后被回收。
	if d.ple == 0 {
		return errors.New("missing PLE reservation")
	}
	if err := p.stageDecode(d.ple, ple); err != nil {
		return err
	}
	d.embedding = d.ple + uintptr(len(ple))
	if err = p.stageDecode(d.embedding, embedding); err != nil {
		return err
	}
	clear(unsafe.Slice((*byte)(d.host), decodeBytes))
	d.params = d.control + 256
	words := unsafe.Slice((*uint64)(unsafe.Add(d.host, 256)), 36)
	copy(words, mult[:3])
	copy(words[4:], mod)
	copy(words[20:], offset)
	d.zero = d.control + pleOffset + 10*pleRow
	d.used = pleOffset + 11*pleRow
	d.angles, err = d.constants(angles)
	return err
}

func (p *Packed) decodeKernel(fn uintptr, groups uint32, values ...uintptr) error {
	return p.kernelThreads(fn, groups, 32, values...)
}

func (p *Packed) kernelThreads(fn uintptr, groups, threads uint32, values ...uintptr) error {
	return p.kernelGrid(fn, groups, 1, threads, values...)
}

func (p *Packed) kernelGrid(fn uintptr, groups, rows, threads uint32, values ...uintptr) error {
	args := make([]unsafe.Pointer, len(values))
	for i := range values {
		args[i] = unsafe.Pointer(&values[i])
	}
	status := p.launch(fn, groups, rows, 1, threads, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("decode kernel", status)
}

// DecodeStep 在每轮生成的开头从预填充接管 PLE 历史。捕获回调仅运行一次。
func (p *Packed) DecodeStep(id, pos int, prev [2]uint64, initial []float32, record func() error) (int, error) {
	d := &p.step
	if d.host == nil || p.kv == 0 || id < 0 || id >= maxFloats || pos < 1 || pos >= 2048 || p.mapped.pending || p.stream != 0 || !p.mapped.active {
		return 0, errors.New("invalid decode graph state")
	}
	control := unsafe.Slice((*int32)(d.host), 5)
	if initial != nil {
		if len(initial) != 9*8192 {
			return 0, errors.New("invalid PLE history")
		}
		copy(d.history(), initial)
		control[0], control[1], control[2], control[3] = int32(id), int32(prev[0]), int32(prev[1]), int32(pos)
	}
	err := p.replay(graphKey{whole: true}, func() error {
		// 图内工作区使用设备内存，不能让主机在捕获期间写入临时向量。
		x, y, table := p.x, p.y, p.table
		d.recording = true
		defer func() { p.x, p.y, p.table = x, y, table; d.recording = false }()
		p.x = p.scratch + scratchSize
		p.y = p.x + 4*workspace
		p.table = p.y + 4*workspace
		if err := p.decodeKernel(d.embedFn, 64, d.control, d.embedding, p.x+2*workspace); err != nil {
			return err
		}
		return record()
	})
	if err != nil {
		p.stream = 0
		return 0, err
	}
	d.launches++
	status := p.mapped.sync(p.stream)
	d.syncs++
	p.stream = 0
	if err := p.check("sync decode graph", status); err != nil {
		return 0, err
	}
	next := int(control[0])
	if next < 0 || next >= maxFloats {
		return 0, fmt.Errorf("invalid graph token %d", next)
	}
	return next, nil
}

func (d *decodeGraph) history() []float32 {
	return unsafe.Slice((*float32)(unsafe.Add(d.host, pleOffset)), 9*8192)
}
func (p *Packed) DecodeHistory(dst []float32) { copy(dst, p.step.history()) }

func (p *Packed) decodeAttention(b compute.AttentionBatch, keys, values uintptr) error {
	d := &p.step
	w, err := d.constants(b.QNorm, b.KNorm)
	if err != nil {
		return err
	}
	kv := p.y + 8192*4
	heads := p.x + 2048*4
	for _, proj := range []struct {
		m    compute.PackedMatrix
		dst  uintptr
		rows int
	}{{b.Query, p.y, 8192}, {b.Key, kv, 512}, {b.Value, kv + 512*4, 512}} {
		if err := p.dense(proj.m, p.x, proj.dst, 1, 2048, proj.rows); err != nil {
			return err
		}
	}
	if err := p.decodeKernel(d.rotateFn, 18, p.y, kv, w, d.angles, d.control); err != nil {
		return err
	}
	if err := p.decodeKernel(d.appendFn, 16, d.control, kv, keys, values); err != nil {
		return err
	}
	if err := p.decodeKernel(d.causalFn, 16, p.y, keys, values, heads, d.control); err != nil {
		return err
	}
	b.Next.Source = compute.RecurrentDelta
	return p.dense(b.Output, heads, p.y, 1, 4096, 2048)
}

// FinishDecode 把输出混合的结果直接送入词表投影，只有获胜的 ID 写回控制区。
func (p *Packed) FinishDecode(output compute.PackedMatrix) error {
	if !p.step.recording {
		return errors.New("no active decode capture")
	}
	if err := p.project(output, nil, p.y, p.scratch, 2048, maxFloats); err != nil {
		return err
	}
	if _, err := p.selectToken(); err != nil {
		return err
	}
	return p.decodeKernel(p.step.advanceFn, 1, p.step.control)
}

// 复用预填充的固定映射区作中转，避免 HIP 上传时反复锁定大块文件页。
func (p *Packed) stageDecode(dst uintptr, data []byte) error {
	// 仅读取文件映射内的整页，提示内核顺序读取以降低双模型时的缓存压力。
	const page = 4096
	start := int(-uintptr(unsafe.Pointer(&data[0])) & (page - 1))
	if len(data)-start >= page {
		pages := data[start : start+(len(data)-start)/page*page]
		_ = syscall.Madvise(pages, syscall.MADV_SEQUENTIAL)
		defer syscall.Madvise(pages, syscall.MADV_NORMAL)
	}
	buf := unsafe.Slice((*byte)(p.mapped.host), 16<<20)
	for len(data) > 0 {
		n := copy(buf, data)
		if err := p.check("upload decode weights", p.uploadBytes(dst, &buf[0], uintptr(n), hostToDevice)); err != nil {
			return err
		}
		data = data[n:]
		dst += uintptr(n)
	}
	return nil
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"
)

// Radeon 8060S 的 CPU 和 GPU 共享物理内存，但两边的地址可能不同。
// 只把高频通信区映射给主机。权重、专家临时区和循环状态仍由 hipMalloc 管理。
type mappedBuffers struct {
	host     unsafe.Pointer
	device   uintptr
	active   bool
	pending  bool
	tables   int
	allocate func(*unsafe.Pointer, uintptr, uint32) int32
	release  func(unsafe.Pointer) int32
	address  func(*uintptr, unsafe.Pointer, uint32) int32
	sync     func(uintptr) int32
}

const tableBytes = maxTokens * 8 * 8
const tableCount = 3

// SetMapped 只能在同步操作之间切换。保留传统拷贝路径，方便同一次运行内对照。
func (p *Packed) SetMapped(enable bool) error {
	if p.mod == 0 {
		return errors.New("closed module")
	}
	if err := p.finishMapped(); err != nil {
		return err
	}
	m := &p.mapped
	if enable && m.host == nil {
		const hipHostMallocNonCoherent = 0x80000000
		var host unsafe.Pointer
		if err := p.check("hipHostMalloc", m.allocate(&host, 8*maxFloats+tableCount*tableBytes, hipHostMallocNonCoherent)); err != nil {
			return err
		}
		if err := p.check("hipHostGetDevicePointer", m.address(&m.device, host, 0)); err != nil {
			m.release(host)
			return err
		}
		m.host = host
	}
	m.active = enable
	p.x = p.scratch + scratchSize
	if enable {
		p.x = m.device
	}
	p.y = p.x + 4*maxFloats
	p.table = p.y + 4*maxFloats
	return nil
}

func (p *Packed) writeInput(addr uintptr, v []float32) error {
	if !p.mapped.active {
		return p.check("upload input", p.upload(addr, &v[0], uintptr(len(v))*4, hostToDevice))
	}
	// 上一批中途报错时，仍需等待已提交的内核，不可提前覆盖输入。
	if addr == p.x {
		if err := p.finishMapped(); err != nil {
			return err
		}
		p.mapped.pending = true
	}
	dst := unsafe.Add(p.mapped.host, addr-p.x)
	copy(unsafe.Slice((*float32)(dst), len(v)), v)
	return nil
}

func (p *Packed) finishMapped() error {
	if !p.mapped.pending {
		return nil
	}
	// 非一致性内存只能在 HIP 同步完成后交还给主机读取。
	if err := p.check("hipStreamSynchronize", p.mapped.sync(p.stream)); err != nil {
		return err
	}
	p.stream = 0
	p.mapped.pending = false
	p.mapped.tables = 0
	return nil
}

func (p *Packed) readOutput(addr uintptr, v []float32) error {
	if p.mapped.active {
		if err := p.finishMapped(); err != nil {
			return err
		}
		src := unsafe.Add(p.mapped.host, addr-p.x)
		copy(v, unsafe.Slice((*float32)(src), len(v)))
		return nil
	}
	return p.check("download result", p.download(&v[0], addr, uintptr(len(v))*4, deviceToHost))
}

func (p *Packed) expertTable(ptrs []uintptr) (uintptr, error) {
	if !p.mapped.active {
		return p.table, p.check("expert pointers", p.uploadBytes(p.table, (*byte)(unsafe.Pointer(&ptrs[0])), uintptr(len(ptrs)*8), hostToDevice))
	}
	// Gate、Up、Down 可能同时在队列中，分别保留各自的设备地址表，每个位置占 8 项。
	if p.mapped.tables >= tableCount {
		return 0, errors.New("expert pointer tables exhausted")
	}
	addr := p.table + uintptr(p.mapped.tables)*tableBytes
	p.mapped.tables++
	dst := unsafe.Add(p.mapped.host, addr-p.x)
	copy(unsafe.Slice((*uintptr)(dst), len(ptrs)), ptrs)
	return addr, nil
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"sync"
	"time"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// Radeon 8060S 的 CPU 和 GPU 共享物理内存，但两边的地址可能不同。
// 高频通信区与可选的专家临时区各有一对主机地址和设备地址。
type mappedBuffers struct {
	expertHost      unsafe.Pointer
	expertDevice    uintptr
	stageExperts    bool
	host            unsafe.Pointer
	device          uintptr
	active          bool
	pending         bool
	tables          int
	attentionInputs int
	allocate        func(*unsafe.Pointer, uintptr, uint32) int32
	release         func(unsafe.Pointer) int32
	address         func(*uintptr, unsafe.Pointer, uint32) int32
	sync            func(uintptr) int32
}

const tableBytes = maxTokens * 8 * 24 // 每个槽最多存三份投影地址，也能容纳分组后的描述符
const tableCount = 3

// SetMapped 只能在同步操作之间切换。保留传统拷贝路径，方便同一次运行内对照。
func (p *Packed) SetMapped(enable bool) error {
	p.mixedTokens, p.mixedRows = 0, 0
	p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
	p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	if p.mod == 0 {
		return errors.New("closed module")
	}
	if err := p.finishMapped(); err != nil {
		return err
	}
	m := &p.mapped
	if enable && m.host == nil {
		var err error
		m.host, m.device, err = p.allocateMapped(8*workspace + tableCount*tableBytes)
		if err != nil {
			return err
		}
	}
	m.active = enable
	if !enable {
		m.stageExperts = false
	}
	p.x = p.scratch + scratchSize
	if enable {
		p.x = m.device
	}
	p.y = p.x + 4*workspace
	p.table = p.y + 4*workspace
	return nil
}

// 上一批中途报错时，仍需等待已提交的内核，不可提前覆盖输入。
func (p *Packed) beginInput() error {
	if p.mapped.active {
		if err := p.finishMapped(); err != nil {
			return err
		}
		p.mapped.pending = true
	}
	return nil
}

// FlashNextResidual borrows the mapped residual shared by both spans and
// PLE. The caller must consume it before the next batch reuses the workspace.
func (p *Packed) FlashNextResidual(n int) ([]float32, error) {
	if n < 64 || n > compute.FlashNextBatch || !p.mapped.active || p.mod == 0 || !p.WMMA || p.HostPLE || p.pleGate2560 == 0 || p.pleConv2560 == 0 || p.step.recording || len(p.active) > 0 {
		return nil, nil
	}
	if err := p.finishMapped(); err != nil {
		return nil, err
	}
	size := n * 10240
	return unsafe.Slice((*float32)(unsafe.Add(p.mapped.host, size*4)), size), nil
}

func (p *Packed) writeInput(addr uintptr, v []float32) error {
	if p.step.recording {
		return errors.New("unexpected host input during decode capture")
	}
	if addr == p.x {
		p.mixedTokens, p.mixedRows = 0, 0
		p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
		p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	}
	if !p.mapped.active {
		return p.check("upload input", p.upload(addr, &v[0], uintptr(len(v))*4, hostToDevice))
	}
	if addr == p.x {
		if err := p.beginInput(); err != nil {
			return err
		}
	}
	dst := unsafe.Add(p.mapped.host, addr-p.x)
	if unsafe.Pointer(unsafe.SliceData(v)) != dst {
		copy(unsafe.Slice((*float32)(dst), len(v)), v)
	}
	return nil
}

func (p *Packed) finishMapped() error {
	if !p.mapped.pending {
		return nil
	}
	// 非一致性内存只能在 HIP 同步完成后交还给主机读取。
	var start time.Time
	if p.Timing != nil {
		start = time.Now()
	}
	status := p.mapped.sync(p.stream)
	p.MappedSyncs++
	if p.Timing != nil {
		p.Timing.Wait += time.Since(start)
		p.Timing.Syncs++
	}
	if err := p.check("hipStreamSynchronize", status); err != nil {
		return err
	}
	p.stream = 0
	p.mapped.pending = false
	p.mapped.tables = 0
	p.mapped.attentionInputs = 0
	return nil
}

func (p *Packed) readOutput(addr uintptr, v []float32) error {
	if p.step.recording {
		return errors.New("unexpected host read during decode capture")
	}
	if p.mapped.active {
		if err := p.finishMapped(); err != nil {
			return err
		}
		src := unsafe.Add(p.mapped.host, addr-p.x)
		if unsafe.Pointer(unsafe.SliceData(v)) != src {
			copy(v, unsafe.Slice((*float32)(src), len(v)))
		}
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

func (p *Packed) allocateMapped(size uintptr) (unsafe.Pointer, uintptr, error) {
	const hipHostMallocNonCoherent = 0x80000000
	var host unsafe.Pointer
	var device uintptr
	m := &p.mapped
	if err := p.check("hipHostMalloc", m.allocate(&host, size, hipHostMallocNonCoherent)); err != nil {
		return nil, 0, err
	}
	if err := p.check("hipHostGetDevicePointer", m.address(&device, host, 0)); err != nil {
		return nil, 0, errors.Join(err, p.check("free mapped", m.release(host)))
	}
	return host, device, nil
}

// SetMappedExperts 在共享物理内存上试用主机写入、GPU 直接读取的临时区。
// Gate、Up、Down 可能尚未执行完，必须各占一个区，下一层同步后再复用。
func (p *Packed) SetMappedExperts(enable bool) error {
	m := &p.mapped
	if p.mod == 0 || enable && !m.active {
		return errors.New("mapped experts require active mapped buffers")
	}
	if err := p.finishMapped(); err != nil {
		return err
	}
	if enable && m.expertHost == nil {
		var err error
		m.expertHost, m.expertDevice, err = p.allocateMapped(tableCount * scratchSize)
		if err != nil {
			return err
		}
	}
	m.stageExperts = enable
	return nil
}

// stageMisses 只搬运量化字节，线程写入互不重叠的槽位。指针表在全部写完后才提交。
func (p *Packed) stageMisses(w []byte, size int, ids []int) {
	var start time.Time
	if p.Timing != nil {
		start = time.Now()
	}
	m := &p.mapped
	dst := unsafe.Slice((*byte)(unsafe.Add(m.expertHost, m.tables*scratchSize)), len(ids)*size)
	workers := 1
	if p.ParallelCopies {
		workers = min(8, len(ids))
	}
	write := func(worker int) {
		for i := worker; i < len(ids); i += workers {
			from := ids[i] * size
			copy(dst[i*size:(i+1)*size], w[from:from+size])
		}
	}
	var group sync.WaitGroup
	for i := 1; i < workers; i++ {
		group.Go(func() { write(i) })
	}
	write(0)
	group.Wait()
	if p.Timing != nil {
		p.Timing.ExpertCopy += time.Since(start)
		p.Timing.Copies += len(ids)
	}
}

// UsePackedEmbedding 只允许单会话预填充使用映射区。短批和图捕获仍沿用原路径。
func (p *Packed) UsePackedEmbedding() bool {
	return !p.DisablePackedEmbedding && p.prefillIQ4 != 0 && p.GufoPrefill && p.mapped.active && !p.Graphs && !p.step.recording && p.stream == 0 && len(p.active) == 0
}

// 调用方已通过 beginInput 等待上一批。224 MiB 处在增量和系数之后、
// 四流残差之前，最多暂存 4.5 MiB。每次写入都在不同的同步区间。
func (p *Packed) expandIQ4(data []byte, dst uintptr, n, streams int) error {
	if !p.UsePackedEmbedding() || !p.mapped.pending || n < 1 || n > maxTokens || len(data) != n*64*18 || (streams != 1 && streams != 4) {
		return errors.New("invalid packed IQ4 input")
	}
	const offset = workspace + (96 << 20)
	copy(unsafe.Slice((*byte)(unsafe.Add(p.mapped.host, offset)), len(data)), data)
	return p.decodeKernel(p.prefillIQ4, uint32(n*64), p.x+offset, dst, uintptr(streams))
}

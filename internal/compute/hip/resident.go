//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/dyike/perch/internal/compute"
)

type expertBlock struct{ next, end uintptr }

type residency struct {
	// 完整预载时，矩阵内的所有专家按原始顺序连续存放。
	whole     map[*byte]expertBlock
	info      func(*uintptr, *uintptr) int32
	blocks    []uintptr
	active    map[uintptr]expertBlock // 相同大小的专家共用块，避免尾部碎片。
	allocated uintptr
}

func (p *Packed) DeviceExpertAllocated() uintptr {
	if p.pool != 0 {
		return p.capacity
	}
	return p.resident.allocated
}

func (p *Packed) DeviceExpertBytes() uintptr { return p.used }

func (p *Packed) available(sourceBytes uintptr) (uintptr, error) {
	var free, total uintptr
	if err := p.check("device memory", p.resident.info(&free, &total)); err != nil {
		return 0, err
	}
	// 8060S 的设备分配也占用系统内存。两个数字不能相加。
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, err
	}
	_, line, ok := strings.Cut(string(data), "MemAvailable:")
	var kib uintptr
	if !ok {
		return 0, errors.New("missing MemAvailable")
	}
	if _, err := fmt.Sscan(line, &kib); err != nil {
		return 0, err
	}
	const reserve = 4 << 30
	// 整体预载时还要读取 GGUF 源页，避免设备池挤掉文件缓存。
	host := kib << 10
	available := min(free, host-min(host, sourceBytes))
	return available - min(available, uintptr(reserve)), nil
}

// PrepareExperts 尽量在推理前一次装入所有专家。内存紧张时按路由分块分配。
func (p *Packed) PrepareExperts(weights []compute.PackedMatrix, count int) (budget uintptr, eager bool, err error) {
	if count <= 0 || len(weights) == 0 || p.experts != nil || p.mod == 0 {
		return 0, false, errors.New("invalid expert preload")
	}
	for _, w := range weights {
		if len(w.Data) == 0 || len(w.Data)%count != 0 {
			return 0, false, errors.New("invalid expert matrix")
		}
		budget += uintptr(len(w.Data))
	}
	free, err := p.available(budget)
	if err != nil {
		return 0, false, err
	}
	if free < budget {
		p.capacity = budget
		p.experts = make(map[*byte]uintptr)
		p.resident.active = make(map[uintptr]expertBlock)
		return budget, false, nil
	}
	if err := p.CacheExperts(budget); err != nil {
		return 0, false, err
	}
	p.resident.whole = make(map[*byte]expertBlock, len(weights))
	for _, w := range weights {
		dst := p.pool + p.used
		if err := p.check("preload experts", p.uploadBytes(dst, &w.Data[0], uintptr(len(w.Data)), hostToDevice)); err != nil {
			return 0, false, err
		}
		p.resident.whole[&w.Data[0]] = expertBlock{dst, dst + uintptr(len(w.Data))}
		size := len(w.Data) / count
		for offset := 0; offset < len(w.Data); offset += size {
			p.experts[&w.Data[offset]] = dst + uintptr(offset)
		}
		p.used += uintptr(len(w.Data))
	}
	return budget, true, nil
}

func (p *Packed) expertSlot(size uintptr) (uintptr, error) {
	if size > p.capacity-p.used {
		return 0, nil
	}
	r := &p.resident
	if r.active == nil {
		return p.pool + p.used, nil
	}
	b := r.active[size]
	if b.next == b.end {
		n := min(uintptr(256), (p.capacity-r.allocated)/size) * size
		if n == 0 {
			return 0, nil
		}
		free, err := p.available(n)
		if err != nil {
			return 0, err
		}
		if free < n {
			// 保留已分配的块，新请求走临时区，不再逐专家查询内存。
			p.capacity = r.allocated
			return 0, nil
		}
		var addr uintptr
		if err := p.check("allocate expert block", p.malloc(&addr, n)); err != nil {
			return 0, err
		}
		r.blocks = append(r.blocks, addr)
		r.allocated += n
		b = expertBlock{addr, addr + n}
	}
	addr := b.next
	b.next += size
	r.active[size] = b
	return addr, nil
}

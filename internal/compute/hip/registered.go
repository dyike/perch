//go:build hip && linux && amd64

package hip

import (
	"errors"
	"unsafe"
)

// 文件映射归模型所有。解除 HIP 注册必须早于模型 Unmap。
type registeredExperts struct {
	register    func(*byte, uintptr, uint32) int32
	unregister  func(*byte) int32
	keys        []*byte
	limit, used uintptr
}

// RegisterExperts 在设备缓存之外，按需注册只读 GGUF 专家。预算按权重字节计。
// 第一次访问才建立 GPU 地址，超额部分仍走临时区。
func (p *Packed) RegisterExperts(bytes uintptr) error {
	if p.mod == 0 || bytes == 0 || p.registered.limit != 0 {
		return errors.New("invalid expert registration budget")
	}
	if p.experts == nil {
		p.experts = make(map[*byte]uintptr)
	}
	p.registered.limit = bytes
	return nil
}

func (p *Packed) registerExpert(key *byte, size uintptr) (uintptr, error) {
	const mappedReadOnly = 0x02 | 0x08 // hipHostRegisterMapped | hipHostRegisterReadOnly
	r := &p.registered
	if err := p.check("register read-only expert", r.register(key, size, mappedReadOnly)); err != nil {
		return 0, err
	}
	var dst uintptr
	if err := p.check("registered expert address", p.mapped.address(&dst, unsafe.Pointer(key), 0)); err != nil {
		return 0, errors.Join(err, p.check("unregister expert", r.unregister(key)))
	}
	r.keys = append(r.keys, key)
	r.used += size
	p.experts[key] = dst
	return dst, nil
}

func (p *Packed) RegisteredBytes() uintptr { return p.registered.used }

func (p *Packed) releaseExperts() error {
	r := &p.registered
	if len(r.keys) == 0 {
		return nil
	}
	err := p.check("sync registered experts", p.mapped.sync(0))
	for _, key := range r.keys {
		err = errors.Join(err, p.check("unregister expert", r.unregister(key)))
	}
	r.keys = nil
	r.used = 0
	return err
}

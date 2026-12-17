//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Packed 直接使用量化权重。单线程同步调用，模型的稠密矩阵常驻，专家按需上传。
type Packed struct {
	*api
	delta, state, table      uintptr
	pool, used, capacity     uintptr
	experts                  map[*byte]uintptr
	Hits, Requests, Uploaded uint64
	mod, fn, x, y, scratch   uintptr
	cache                    map[*byte]uintptr
	uploadBytes              func(uintptr, *byte, uintptr, int32) int32
	launch                   func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	unload                   func(uintptr) int32
}

const scratchSize = 8 * 1024 * 1024
const maxFloats = 248320

func OpenPacked(path string) (*Packed, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	p := &Packed{api: a, cache: make(map[*byte]uintptr)}
	lib, err := purego.Dlopen("libamdhip64.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, err
	}
	defer purego.Dlclose(lib)
	var initHIP func(uint32) int32
	var loadModule func(*uintptr, string) int32
	var getFunction func(*uintptr, uintptr, string) int32
	for name, fn := range map[string]any{
		"hipInit": &initHIP, "hipModuleLoad": &loadModule, "hipModuleGetFunction": &getFunction, "hipModuleUnload": &p.unload,
		"hipModuleLaunchKernel": &p.launch, "hipMemcpy": &p.uploadBytes,
	} {
		if err := bind(lib, name, fn); err != nil {
			return nil, err
		}
	}
	if err := p.check("hipInit", initHIP(0)); err != nil {
		return nil, err
	}
	if err := p.check("hipModuleLoad", loadModule(&p.mod, path)); err != nil {
		return nil, err
	}
	if err := p.check("hipModuleGetFunction", getFunction(&p.fn, p.mod, "packed_mv")); err != nil {
		p.Close()
		return nil, err
	}
	if err := p.check("delta", getFunction(&p.delta, p.mod, "delta")); err != nil {
		p.Close()
		return nil, err
	}
	if err := p.check("hipMalloc", p.malloc(&p.scratch, scratchSize+8*maxFloats+64+30*stateBytes)); err != nil {
		p.Close()
		return nil, err
	}
	p.x = p.scratch + scratchSize
	p.y = p.x + 4*maxFloats
	p.table = p.y + 4*maxFloats
	p.state = p.table + 64
	return p, nil
}

func (p *Packed) Close() error {
	var err error
	for _, addr := range p.cache {
		err = errors.Join(err, p.check("hipFree", p.free(addr)))
	}
	p.cache = nil
	if p.pool != 0 {
		err = errors.Join(err, p.check("free experts", p.free(p.pool)))
		p.pool = 0
	}
	p.experts = nil
	if p.scratch != 0 {
		err = errors.Join(err, p.check("free scratch", p.free(p.scratch)))
		p.scratch = 0
	}
	if p.mod != 0 {
		err = errors.Join(err, p.check("unload", p.unload(p.mod)))
		p.mod = 0
	}
	return err
}

func (p *Packed) PreparePacked(w []byte) error {
	if p.mod == 0 || len(w) == 0 {
		return fmt.Errorf("closed module or empty weight")
	}
	if _, ok := p.cache[&w[0]]; ok {
		return nil
	}
	var addr uintptr
	if err := p.check("allocate matrix", p.malloc(&addr, uintptr(len(w)))); err != nil {
		return err
	}
	if err := p.check("upload matrix", p.uploadBytes(addr, &w[0], uintptr(len(w)), hostToDevice)); err != nil {
		p.free(addr)
		return err
	}
	p.cache[&w[0]] = addr
	return nil
}

// Mul 的输入可由全部专家共享，或为每个专家提供一个向量。
func (p *Packed) Mul(w []byte, kind, cols, rows int, experts []int, x, y []float32) error {
	batch := max(1, len(experts))
	if p.mod == 0 || batch > 8 || rows <= 0 || cols <= 0 || cols > 8192 || rows > maxFloats || cols%32 != 0 || len(y) > maxFloats || len(y) != rows*batch || len(x) > maxFloats || (len(x) != cols && len(x) != cols*batch) {
		return errors.New("invalid packed matrix dimensions")
	}
	var stride int
	switch kind {
	case 0:
		stride = cols * 4
	case 30:
		stride = cols * 2
	case 8:
		stride = cols / 32 * 34
	case 12, 13, 14:
		if cols%256 != 0 {
			return errors.New("invalid K block length")
		}
		stride = cols / 256 * map[int]int{12: 144, 13: 176, 14: 210}[kind]
	default:
		return fmt.Errorf("unsupported packed format %d", kind)
	}
	size := rows * stride
	if size > len(w) || size > 1<<31-1 {
		return errors.New("invalid weight length")
	}
	var addr uintptr
	if len(experts) == 0 {
		addr = p.cache[&w[0]]
		if addr == 0 {
			return errors.New("matrix not resident")
		}
	} else {
		if batch*size > scratchSize {
			return errors.New("expert batch exceeds scratch")
		}
		addr = p.table
		var ptrs [8]uintptr
		for i, e := range experts {
			if e < 0 || e >= len(w)/size {
				return errors.New("expert index out of bounds")
			}
			key := &w[e*size]
			p.Requests++
			if a := p.experts[key]; a != 0 {
				ptrs[i] = a
				p.Hits++
				continue
			}
			dst := p.scratch + uintptr(i*size)
			keep := uintptr(size) <= p.capacity-p.used
			if keep {
				dst = p.pool + p.used
			}
			if err := p.check("upload expert", p.uploadBytes(dst, key, uintptr(size), hostToDevice)); err != nil {
				return err
			}
			if keep {
				p.experts[key] = dst
				p.used += uintptr(size)
			}
			p.Uploaded += uint64(size)
			ptrs[i] = dst
		}
		if err := p.check("expert pointers", p.uploadBytes(addr, (*byte)(unsafe.Pointer(&ptrs[0])), uintptr(batch*8), hostToDevice)); err != nil {
			return err
		}
	}
	if err := p.check("upload vector", p.upload(p.x, &x[0], uintptr(len(x))*4, hostToDevice)); err != nil {
		return err
	}
	dims := [6]uint32{uint32(cols), uint32(stride), uint32(kind), uint32(rows), 0}
	if len(x) > cols {
		dims[4] = uint32(cols)
	}
	if len(experts) > 0 {
		dims[5] = 1
	}
	args := [9]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	status := p.launch(p.fn, uint32(len(y)), 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("packed_mv", status); err != nil {
		return err
	}
	return p.check("download result", p.download(&y[0], p.y, uintptr(len(y))*4, deviceToHost))
}

// CacheExperts 保留最先访问的专家矩阵。空间耗尽后新矩阵走临时区，不驱逐已有项。
func (p *Packed) CacheExperts(bytes uintptr) error {
	if bytes == 0 || p.pool != 0 || p.mod == 0 {
		return errors.New("invalid expert pool")
	}
	if err := p.check("allocate experts", p.malloc(&p.pool, bytes)); err != nil {
		return err
	}
	p.capacity = bytes
	p.experts = make(map[*byte]uintptr)
	return nil
}

const stateBytes = 32 * 128 * 128 * 4

// Delta 的 layer 是循环层序号，跳过了普通注意力层。
func (p *Packed) Delta(layer int, reset bool, input, output []float32) error {
	if p.mod == 0 || layer < 0 || layer >= 30 || len(input) != 8256 || len(output) != 4096 {
		return errors.New("invalid DeltaNet arguments")
	}
	if err := p.check("delta input", p.upload(p.x, &input[0], uintptr(len(input)*4), hostToDevice)); err != nil {
		return err
	}
	state := p.state + uintptr(layer)*stateBytes
	var clearState uint32
	if reset {
		clearState = 1
	}
	args := [4]unsafe.Pointer{unsafe.Pointer(&state), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y), unsafe.Pointer(&clearState)}
	status := p.launch(p.delta, 4096, 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("delta", status); err != nil {
		return err
	}
	return p.check("delta output", p.download(&output[0], p.y, uintptr(len(output)*4), deviceToHost))
}

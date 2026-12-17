//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/dyike/perch/internal/compute"
)

// Packed 直接使用量化权重。单线程同步调用，模型的稠密矩阵常驻，专家按需上传。
type Packed struct {
	*api
	swiglu, mix              uintptr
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
	for name, fn := range map[string]*uintptr{"packed_mv": &p.fn, "delta": &p.delta, "swiglu": &p.swiglu, "mix_experts": &p.mix} {
		if err := p.check("hipModuleGetFunction "+name, getFunction(fn, p.mod, name)); err != nil {
			p.Close()
			return nil, err
		}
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
	if p.mod == 0 || len(x) == 0 || len(x) > maxFloats || len(y) == 0 || len(y) > maxFloats {
		return errors.New("invalid packed buffers")
	}
	if err := p.check("upload vector", p.upload(p.x, &x[0], uintptr(len(x))*4, hostToDevice)); err != nil {
		return err
	}
	m := compute.PackedMatrix{Data: w, Kind: kind, Cols: cols, Rows: rows}
	if err := p.project(m, experts, p.x, p.y, len(x), len(y)); err != nil {
		return err
	}
	return p.check("download result", p.download(&y[0], p.y, uintptr(len(y))*4, deviceToHost))
}

// project 只提交 GPU 计算，输入和输出地址均属于当前设备工作区。
func (p *Packed) project(m compute.PackedMatrix, experts []int, x, y uintptr, nx, ny int) error {
	w, kind, cols, rows := m.Data, m.Kind, m.Cols, m.Rows
	batch := max(1, len(experts))
	if p.mod == 0 || batch > 8 || rows <= 0 || cols <= 0 || cols > 8192 || rows > maxFloats || cols%32 != 0 || ny > maxFloats || ny != rows*batch || nx > maxFloats || (nx != cols && nx != cols*batch) {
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
	dims := [6]uint32{uint32(cols), uint32(stride), uint32(kind), uint32(rows), 0}
	if nx > cols {
		dims[4] = uint32(cols)
	}
	if len(experts) > 0 {
		dims[5] = 1
	}
	args := [9]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	status := p.launch(p.fn, uint32(ny), 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("packed_mv", status); err != nil {
		return err
	}
	return nil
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

// Experts 串联路由专家和共享专家。复用当前流的执行顺序，中途无需读回激活值。
func (p *Packed) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	const width = 2048
	const count = 8
	if p.mod == 0 || len(ids) != count || len(weights) != count || len(x) != width || len(y) != width {
		return errors.New("invalid expert inputs")
	}
	// x 区存输入和路由权重。y 区依次存 8 份输出、共享输出、共享门和两份中间值。
	coeff := p.x + 4*width
	parts := p.y
	shared := parts + 4*width*count
	scalar := shared + 4*width
	gate := scalar + 4
	if err := p.check("expert input", p.upload(p.x, &x[0], 4*width, hostToDevice)); err != nil {
		return err
	}
	if err := p.check("router weights", p.upload(coeff, &weights[0], 4*count, hostToDevice)); err != nil {
		return err
	}
	ffn := func(f compute.ExpertFFN, ids []int, out uintptr) error {
		batch := max(1, len(ids))
		hidden := f.Gate.Rows
		if hidden <= 0 || hidden > 8192 || hidden%32 != 0 || f.Gate.Cols != width || f.Up.Cols != width || f.Down.Cols != hidden || f.Down.Rows != width {
			return errors.New("invalid expert projection")
		}
		n := hidden * batch
		up := gate + uintptr(4*n)
		if up+uintptr(4*n) > p.table {
			return errors.New("expert workspace too small")
		}
		if err := p.project(f.Gate, ids, p.x, gate, width, n); err != nil {
			return err
		}
		if err := p.project(f.Up, ids, p.x, up, width, n); err != nil {
			return err
		}
		args := [2]unsafe.Pointer{unsafe.Pointer(&gate), unsafe.Pointer(&up)}
		status := p.launch(p.swiglu, uint32(n/32), 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("swiglu", status); err != nil {
			return err
		}
		return p.project(f.Down, ids, gate, out, n, width*batch)
	}
	if err := ffn(w.Routed, ids, parts); err != nil {
		return err
	}
	if err := ffn(w.Shared, nil, shared); err != nil {
		return err
	}
	if err := p.project(w.SharedGate, nil, p.x, scalar, width, 1); err != nil {
		return err
	}
	args := [4]unsafe.Pointer{unsafe.Pointer(&parts), unsafe.Pointer(&coeff), unsafe.Pointer(&shared), unsafe.Pointer(&scalar)}
	status := p.launch(p.mix, width/32, 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("mix_experts", status); err != nil {
		return err
	}
	return p.check("expert result", p.download(&y[0], shared, 4*width, deviceToHost))
}

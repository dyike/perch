//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

type tileKey struct {
	src        uintptr
	rows, cols int
}

type q8Tiles struct {
	pool    uintptr
	weights map[tileKey]uintptr
}

// PrepareTiles 按 16 行重排 Q8_0，保留原始矩阵供解码。
// 在捕获 HIP 图之前分配一次。空间不足时沿用原 WMMA 布局。
func (p *Packed) PrepareTiles(ms []compute.PackedMatrix) (uintptr, error) {
	if p.mod == 0 || p.tiles.pool != 0 || p.stream != 0 || len(p.graph.execs) > 0 {
		return 0, errors.New("prepare tiles before graph capture")
	}
	var total uintptr
	var keys []tileKey
	for _, m := range ms {
		if m.Kind != 8 || m.Rows < 256 {
			continue
		}
		if m.Cols <= 0 || m.Cols > 8192 || m.Cols%32 != 0 || m.Rows > workspace || len(m.Data) < m.Rows*(m.Cols/32*34) {
			return 0, errors.New("invalid Q8 tile dimensions")
		}
		src := p.cache[&m.Data[0]]
		if src == 0 {
			return 0, errors.New("Q8 weight not prepared")
		}
		keys = append(keys, tileKey{src, m.Rows, m.Cols})
		total += uintptr((m.Rows + 15) / 16 * 16 * (m.Cols / 32 * 34))
	}
	if total == 0 {
		return 0, nil
	}
	free, err := p.available(0)
	if err != nil || free < total {
		return 0, err
	}
	var pool uintptr
	if err := p.check("allocate Q8 tiles", p.malloc(&pool, total)); err != nil {
		return 0, err
	}
	p.tiles.pool = pool
	weights := make(map[tileKey]uintptr, len(keys))
	dst := pool
	for _, key := range keys {
		stride, rows := uint32(key.cols/32*34), uint32(key.rows)
		blocks := (rows + 15) / 16
		args := [4]unsafe.Pointer{unsafe.Pointer(&key.src), unsafe.Pointer(&dst), unsafe.Pointer(&stride), unsafe.Pointer(&rows)}
		status := p.launch(p.packQ8, uint32(key.cols/32), blocks, 1, 32, 1, 1, 0, 0, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("pack Q8 tiles", status); err != nil {
			return 0, err
		}
		weights[key] = dst
		dst += uintptr(blocks) * 16 * uintptr(stride)
	}
	if err := p.check("sync packed tiles", p.mapped.sync(0)); err != nil {
		return 0, err
	}
	p.tiles.weights = weights
	return total, nil
}

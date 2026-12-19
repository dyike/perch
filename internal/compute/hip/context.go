//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// 每层独立保存 K、V、索引原始键、每四行池化的索引键。
// 主干使用 1..10，草稿使用 0。四行未写满前不能发布池化键。
type attentionBank struct {
	ptr     uintptr
	rows    int
	rawBase int
	half    bool
}

const bankStride = 512 + 512 + 128 + 32
const indexScoreBytes = 64 << 20
const indexListOffset = (128 << 20) + maxTokens*512*4 + indexScoreBytes

// 四行合成一个索引键。原始键只需保留未满的块和推测回滚区。
// 两个批次的容量保证搬移时源、目标不重叠。
const rawWindow = 2*maxTokens + compute.MaxCopyRows

// EnableHalfKV 必须在首次分配缓存之前调用。索引和注意力累加仍用 FP32。
func (p *Packed) EnableHalfKV() error {
	for _, bank := range p.banks {
		if bank.ptr != 0 {
			return errors.New("KV format already allocated")
		}
	}
	p.halfKV = true
	return nil
}

func (b *attentionBank) planeBytes() uintptr {
	if b.half {
		return uintptr(b.rows * 512 * 2)
	}
	return uintptr(b.rows * 512 * 4)
}
func (b *attentionBank) bytes() uintptr {
	return 2*b.planeBytes() + uintptr((b.rows*32+min(b.rows, rawWindow)*128)*4)
}
func (b *attentionBank) raw() uintptr    { return b.ptr + 2*b.planeBytes() }
func (b *attentionBank) pooled() uintptr { return b.raw() + uintptr(min(b.rows, rawWindow)*128*4) }

func (p *Packed) shiftRaw(b *attentionBank, past, n int) error {
	if past == 0 {
		b.rawBase = 0
	}
	if past < b.rawBase {
		return errors.New("attention rewind exceeds index window")
	}
	if past+n-b.rawBase <= rawWindow {
		return nil
	}
	base := (past - compute.MaxCopyRows) &^ 3
	if err := p.check("retain partial index keys", p.copyGPU(b.raw(), b.raw()+uintptr((base-b.rawBase)*512), uintptr((past-base)*512))); err != nil {
		return err
	}
	b.rawBase = base
	return nil
}

func (p *Packed) reserveIndexAngles(rows int) error {
	if p.indexAngleCapacity >= rows {
		return nil
	}
	var ptr uintptr
	if err := p.check("allocate index angles", p.malloc(&ptr, uintptr(rows*64*4))); err != nil {
		return err
	}
	if p.indexAngles != 0 {
		if err := p.check("release index angles", p.free(p.indexAngles)); err != nil {
			p.free(ptr)
			return err
		}
	}
	p.indexAngles, p.indexAngleCapacity, p.indexAngleRows = ptr, rows, 0
	return nil
}

func (p *Packed) growBank(bank *attentionBank, past, history int) error {
	if history < 1 || history > compute.QwenContext || past < 0 || past > bank.rows || past-bank.rawBase > rawWindow || past != 0 && past < bank.rawBase {
		return errors.New("invalid attention history")
	}
	if bank.rows >= history {
		return nil
	}
	rows := compute.QwenDenseContext
	if len(p.active) > 0 {
		rows = 256
	}
	for rows < history {
		rows *= 2
	}
	next := attentionBank{rows: rows, rawBase: bank.rawBase, half: p.halfKV}
	var dst uintptr
	if err := p.check("grow attention cache", p.malloc(&dst, next.bytes())); err != nil {
		return err
	}
	// 只复制已经提交的前缀。部分块在后续追加时会由原始键重新计算。
	next.ptr = dst
	if bank.ptr != 0 {
		if past == 0 {
			next.rawBase = 0
		}
		size := bank.planeBytes() / uintptr(bank.rows) * uintptr(past)
		for _, part := range [][3]uintptr{
			{dst, bank.ptr, size},
			{dst + next.planeBytes(), bank.ptr + bank.planeBytes(), size},
			{next.raw(), bank.raw(), uintptr((past - next.rawBase) * 512)},
			{next.pooled(), bank.pooled(), uintptr(past / 4 * 128 * 4)},
		} {
			if part[2] != 0 {
				if err := p.check("copy attention cache", p.copyGPU(part[0], part[1], part[2])); err != nil {
					p.free(dst)
					return err
				}
			}
		}
		if err := p.check("release previous cache", p.free(bank.ptr)); err != nil {
			p.free(dst)
			return err
		}
	}
	*bank = next
	return nil
}

func (p *Packed) indexBlocks(bank *attentionBank, b compute.AttentionBatch, n int, kvOnly bool, angles, input uintptr) (uintptr, error) {
	idx := b.Index
	past, end := b.Past, b.Past+n
	if len(idx.Rope) < end*64 || len(idx.Rope) > compute.QwenContext*64 || idx.Query.Kind != 30 || idx.Key.Kind != 30 || idx.Key.Rows != 128 || idx.Query.Rows != 512 || idx.Query.Cols != 2048 || idx.Key.Cols != 2048 || len(idx.KNorm.Data) != 512 || len(idx.QNorm.Data) != 512 {
		return 0, errors.New("invalid attention index")
	}
	kn, qn := p.cache[&idx.KNorm.Data[0]], p.cache[&idx.QNorm.Data[0]]
	if kn == 0 || qn == 0 {
		return 0, errors.New("missing index norms")
	}
	if p.indexAngleRows < end {
		rows := min(bank.rows, len(idx.Rope)/64)
		if err := p.reserveIndexAngles(rows); err != nil {
			return 0, err
		}
		if err := p.check("upload index angles", p.upload(p.indexAngles, &idx.Rope[0], uintptr(rows*64*4), hostToDevice)); err != nil {
			return 0, err
		}
		p.indexAngleRows = rows
	}
	if err := p.shiftRaw(bank, past, n); err != nil {
		return 0, err
	}
	raw, pooled := bank.raw(), bank.pooled()
	if err := p.dense(idx.Key, input, raw+uintptr((past-bank.rawBase)*128*4), n, 2048, 128); err != nil {
		return 0, err
	}
	if blocks := end/4 - past/4; blocks > 0 {
		first := uintptr(past / 4)
		if err := p.decodeKernel(p.indexNorm, uint32(blocks), raw+uintptr(past/4*4-bank.rawBase)*128*4, pooled+first*128*4, kn, p.indexAngles+first*4*64*4, 1); err != nil {
			return 0, err
		}
	}
	if kvOnly || end/4 <= 512 {
		return 0, nil
	}
	// 查询、分数、按时间排序的块号分开，选块之后的 QKV 投影不使用这段空间。
	q := p.scratch + (128 << 20)
	if err := p.dense(idx.Query, input, q, n, 2048, 512); err != nil {
		return 0, err
	}
	if err := p.decodeKernel(p.indexNorm, uint32(n*4), q, q, qn, angles, 0); err != nil {
		return 0, err
	}
	return p.selectIndexBlocks(q, pooled, past, n)
}

func (p *Packed) selectIndexBlocks(q, pooled uintptr, past, n int) (uintptr, error) {
	list := p.scratch + indexListOffset
	scores := list - indexScoreBytes
	stride := ((past+n)/4 + 31) &^ 31
	// 每批查询可见的块数随历史增长。分行复用固定的 64 MiB 分数区，
	// 每行选出的 512 个块和尾块编号保留到本层注意力完成。
	rows := indexScoreBytes / (stride * 4)
	// 保证满批能两两共用同一键。即便分数区只能容纳奇数行也不拆散查询对。
	tiled := stride > 4096 && p.indexTiled != 0 && !p.DisableLongIndex && !p.DisableIndexTiles
	if tiled {
		rows &^= 1
	}
	for offset := 0; offset < n; offset += rows {
		count := min(rows, n-offset)
		score, groups := p.indexScore, count*stride
		selectFn := p.indexSelect
		if count >= 64 && p.indexFour != 0 {
			score, groups = p.indexFour, groups/4
			if p.indexCached != 0 && stride <= 4096 {
				selectFn = p.indexCached
			}
			if p.indexPair != 0 && count%2 == 0 {
				score, groups = p.indexPair, count*stride/32
			}
		}
		start := uintptr(past + offset)
		query := q + uintptr(offset*512*4)
		if tiled && count >= 8 && count%2 == 0 {
			if err := p.tiledIndexScores(query, pooled, scores, stride, int(start), count); err != nil {
				return 0, err
			}
		} else if err := p.decodeKernel(score, uint32(groups), query, pooled, scores, uintptr(stride), start); err != nil {
			return 0, err
		}
		// 短批每行用更多线程隐藏显存延迟。16K 内的大批继续用寄存器缓存。
		threads := uint32(32)
		if (stride > 4096 || count < 64) && p.indexRadix != 0 && !p.DisableLongIndex {
			selectFn, threads = p.indexRadix, 256
			if count < 64 && p.indexNarrow != 0 {
				selectFn, threads = p.indexNarrow, 1024
			}
		}
		if err := p.kernelThreads(selectFn, uint32(count), threads, scores, list+uintptr(offset*513*4), uintptr(stride), start); err != nil {
			return 0, err
		}
	}
	return list, nil
}

// 一个网格行只触及 1024 个池化键，所有查询对共用这段历史。
// 最后一个分块由每行的可见块数裁掉越界读写。
func (p *Packed) tiledIndexScores(q, pooled, scores uintptr, stride, past, count int) error {
	args := [5]unsafe.Pointer{unsafe.Pointer(&q), unsafe.Pointer(&pooled), unsafe.Pointer(&scores), unsafe.Pointer(&stride), unsafe.Pointer(&past)}
	status := p.launch(p.indexTiled, uint32(count/2*64), uint32((stride+1023)/1024), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("tiled index scores", status)
}

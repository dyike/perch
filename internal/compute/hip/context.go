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
	ptr        uintptr
	rows       int
	rawBase    int
	tiledRows  int // 两个平面按 KV 头分开，每四行连续存放 K 和转置后的 V。
	half       bool
	decodeKeys uintptr // 池化键的 FP16 副本，仅长上下文短批打分使用。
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
func (b *attentionBank) decodeBytes() uintptr {
	if !b.half || b.rows < 131072 {
		return 0
	}
	return uintptr(b.rows) * 64
}

func (b *attentionBank) raw() uintptr    { return b.ptr + 2*b.planeBytes() }
func (b *attentionBank) pooled() uintptr { return b.raw() + uintptr(min(b.rows, rawWindow)*128*4) }

// index_norm 写入池化键前已按 FP16 舍入。保留原布局供长批初筛和 SSD 快照使用。
// 每次只更新新完成的四词块，回滚后的同一块也会重新打包。
func (p *Packed) packDecodeKeys(b *attentionBank, first, end int) error {
	if b.decodeKeys == 0 || end <= first {
		return nil
	}
	return p.decodeKernel(p.indexPackDecode, uint32(end-first),
		b.pooled()+uintptr(first)*512, b.decodeKeys+uintptr(first)*256)
}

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

// ReserveContext 在长请求分批预填充前一次性分配到位，避免中途多次扩容和整段显存搬移。
func (p *Packed) ReserveContext(past, draftPast, history int, draft bool) error {
	if history <= compute.QwenDenseContext || history > compute.QwenContext || past < 0 || past > history || len(p.active) > 0 || p.step.host != nil {
		return nil
	}
	if draft && draftPast >= 0 && draftPast <= history {
		if err := p.growBank(&p.banks[0], draftPast, history); err != nil {
			return err
		}
	}
	for slot := 1; slot <= 10; slot++ {
		if err := p.growBank(&p.banks[slot], past, history); err != nil {
			return err
		}
	}
	p.prefillEnd = history
	return p.reserveIndexAngles(p.banks[1].rows)
}

// 同一块显存可逆重排。前缀保存、回退、逐词解码都读取原始行布局。
func (p *Packed) restoreKV(bank *attentionBank) error {
	if bank.tiledRows == 0 {
		return nil
	}
	if err := p.kernelThreads(p.transposeKV, uint32(bank.tiledRows/4), 256, bank.ptr, bank.ptr+bank.planeBytes(), 1); err != nil {
		return err
	}
	bank.tiledRows = 0
	return nil
}

func (p *Packed) tileKV(bank *attentionBank, end int) error {
	start := bank.tiledRows
	if end <= start || end > bank.rows || end%4 != 0 || !bank.half {
		return errors.New("invalid KV tile range")
	}
	ptr := bank.ptr + uintptr(start)*1024
	if err := p.kernelThreads(p.transposeKV, uint32((end-start)/4), 256, ptr, ptr+bank.planeBytes(), 0); err != nil {
		return err
	}
	bank.tiledRows = end
	return nil
}

func (p *Packed) growBank(bank *attentionBank, past, history int) error {
	if history < 1 || history > compute.QwenContext || past < 0 || past > bank.rows || past-bank.rawBase > rawWindow || past != 0 && past < bank.rawBase {
		return errors.New("invalid attention history")
	}
	if past < bank.tiledRows || history > bank.rows {
		if err := p.restoreKV(bank); err != nil {
			return err
		}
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
	// 单次分配，尾部每四个位置占 256 字节。空间不足时仍可走原打分路径。
	if extra := next.decodeBytes(); extra != 0 && p.indexDecode != 0 && p.malloc(&dst, next.bytes()+extra) == 0 {
		next.decodeKeys = dst + next.bytes()
	} else if err := p.check("grow attention cache", p.malloc(&dst, next.bytes())); err != nil {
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
		if err := p.packDecodeKeys(&next, 0, past/4); err != nil {
			p.free(dst)
			return err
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
	return p.indexBlocksWidth(bank, b, n, kvOnly, angles, input, 2048)
}

// SetIndexAngles invalidates the pooled key position cache on both transitions.
func (p *Packed) SetIndexAngles(angles []float32) {
	p.visualAngles = angles
	p.indexAngleRows = 0
}

func (p *Packed) indexBlocksWidth(bank *attentionBank, b compute.AttentionBatch, n int, kvOnly bool, angles, input uintptr, width int) (uintptr, error) {
	idx := b.Index
	if p.visualAngles != nil {
		idx.Rope = p.visualAngles
	}
	past, end := b.Past, b.Past+n
	if len(idx.Rope) < end*64 || len(idx.Rope) > compute.QwenContext*64 || idx.Query.Kind != 30 || idx.Key.Kind != 30 || idx.Key.Rows != 128 || idx.Query.Rows != 512 || idx.Query.Cols != width || idx.Key.Cols != width || len(idx.KNorm.Data) != 512 || len(idx.QNorm.Data) != 512 {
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
	var indexPacking densePacking
	if err := p.denseWith(idx.Key, input, raw+uintptr((past-bank.rawBase)*128*4), n, width, 128, &indexPacking); err != nil {
		return 0, err
	}
	if blocks := end/4 - past/4; blocks > 0 {
		first := uintptr(past / 4)
		if err := p.decodeKernel(p.indexNorm, uint32(blocks), raw+uintptr(past/4*4-bank.rawBase)*128*4, pooled+first*128*4, kn, p.indexAngles+first*4*64*4, 1); err != nil {
			return 0, err
		}
		if err := p.packDecodeKeys(bank, past/4, end/4); err != nil {
			return 0, err
		}
	}
	if kvOnly || end/4 <= 512 {
		return 0, nil
	}
	// 查询、分数、按时间排序的块号分开，选块之后的 QKV 投影不使用这段空间。
	q := p.scratch + (128 << 20)
	if err := p.denseWith(idx.Query, input, q, n, width, 512, &indexPacking); err != nil {
		return 0, err
	}
	if err := p.decodeKernel(p.indexNorm, uint32(n*4), q, q, qn, angles, 0); err != nil {
		return 0, err
	}
	return p.selectIndexBlocks(q, pooled, bank.decodeKeys, past, n)
}

func (p *Packed) selectIndexBlocks(q, pooled, decodeKeys uintptr, past, n int) (uintptr, error) {
	list := p.scratch + indexListOffset
	scores := list - indexScoreBytes
	stride := ((past+n)/4 + 31) &^ 31
	// 每批查询可见的块数随历史增长。分行复用固定的 64 MiB 分数区，
	// 每行选出的 512 个块和尾块编号保留到本层注意力完成。
	rows := indexScoreBytes / (stride * 4)
	// 保证满批能两两共用同一键。即便分数区只能容纳奇数行也不拆散查询对。
	tiled := stride > 4096 && p.indexTiled != 0 && !p.DisableLongIndex && !p.DisableIndexTiles
	// 查询和键每层只打包一次。8K 及以上上下文启用 WMMA 筛选，每批最多 2048 行以匹配候选表。
	screen := p.screenScore != 0 && p.maskClear != 0 && !p.DisableLongIndex && !p.DisableIndexScreen && stride >= 2048 && n >= 256
	if screen {
		// 将 64 MiB 分数区用于高位编码。精确复核复用投影临时区的前 128 MiB。
		scores = p.halfWorkspace
		rows = min(2048, (indexScoreBytes/(stride*2))&^7)
		if err := p.prepareScreen(q, pooled, stride, (past+n)/4, n); err != nil {
			return 0, err
		}
	} else if tiled {
		rows &^= 1
	}
	for offset := 0; offset < n; {
		count := min(rows, n-offset)
		if screen && count >= 64 {
			count &^= 7
			if err := p.screenedScores(q+uintptr(offset*512*4), pooled, scores, stride, past+offset, offset, count, n); err != nil {
				return 0, err
			}
			if err := p.selectScreen(scores, list+uintptr(offset*513*4), stride, past+offset, count); err != nil {
				return 0, err
			}
			offset += count
			continue
		}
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
		if decodeKeys != 0 && !p.DisableDecodeIndex && !p.DisableLongIndex && !p.DisableIndexTiles &&
			count < 8 && stride >= 16384 {
			if err := p.decodeIndexScores(query, decodeKeys, scores, stride, int(start), count); err != nil {
				return 0, err
			}
		} else if tiled && count >= 8 && count%2 == 0 {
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
		offset += count
	}
	return list, nil
}

// 256 个键占 64 KiB。相邻查询在同一段键上打分，奇数行也能复用。
func (p *Packed) decodeIndexScores(q, keys, scores uintptr, stride, past, count int) error {
	args := [5]unsafe.Pointer{unsafe.Pointer(&q), unsafe.Pointer(&keys), unsafe.Pointer(&scores), unsafe.Pointer(&stride), unsafe.Pointer(&past)}
	status := p.launch(p.indexDecode, uint32(count*64), uint32((stride+255)/256), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("decode index scores", status)
}

// 一个网格行只触及 1024 个池化键，所有查询对共用这段历史。
// 最后一个分块由每行的可见块数裁掉越界读写。
func (p *Packed) tiledIndexScores(q, pooled, scores uintptr, stride, past, count int) error {
	args := [5]unsafe.Pointer{unsafe.Pointer(&q), unsafe.Pointer(&pooled), unsafe.Pointer(&scores), unsafe.Pointer(&stride), unsafe.Pointer(&past)}
	status := p.launch(p.indexTiled, uint32(count/2*64), uint32((stride+1023)/1024), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("tiled index scores", status)
}

// 复用索引查询向量之前的 128 MiB 工作区。按半精度存放 262144 个键和
// 4096 个四头查询。候选表最多 2048 行，每行 4128 个 32 位字，结束于 106.25 MiB。
// index_repair16 和 index_collect 在候选掩码后 40 MiB 处读写复核掩码，
// 两张掩码各占至多 4 MiB，分别落在 [69,73) 和 [109,113) MiB。
const (
	screenQOffset     = 64 << 20
	screenMaxOffset   = screenQOffset + maxTokens*512*2
	screenBoundOffset = screenMaxOffset + 256*4
	screenMaskOffset  = 69 << 20
	screenListOffset  = 74 << 20
	screenCodeOffset  = indexListOffset - indexScoreBytes
)

func (p *Packed) prepareScreen(q, pooled uintptr, keys, valid, n int) error {
	k16 := p.scratch
	q16 := k16 + screenQOffset
	maxima := k16 + screenMaxOffset
	bounds := k16 + screenBoundOffset
	if err := p.decodeKernel(p.maskClear, 2, maxima); err != nil {
		return err
	}
	if err := p.decodeKernel(p.screenPack, uint32((keys+63)/64), pooled, k16, maxima, uintptr(keys), uintptr(valid)); err != nil {
		return err
	}
	if err := p.decodeKernel(p.screenPack, uint32((n*4+63)/64), q, q16, 0, uintptr(n*4), uintptr(n*4)); err != nil {
		return err
	}
	return p.decodeKernel(p.screenBound, uint32(n), q, maxima, bounds)
}

func (p *Packed) screenedScores(q, pooled, scores uintptr, stride, past, offset, count, n int) error {
	k16 := p.scratch
	q16 := k16 + screenQOffset + uintptr(offset*4*16*2)
	bounds := k16 + screenBoundOffset + uintptr(offset*4)
	// 三个连续的 maxTokens 行数组依次存误差、下界和上界，均位于掩码区之前。
	floors := bounds + maxTokens*4
	qrows := n * 4
	codes := p.scratch + screenCodeOffset
	nrows := uintptr(count)
	args := [6]unsafe.Pointer{unsafe.Pointer(&q16), unsafe.Pointer(&k16), unsafe.Pointer(&codes), unsafe.Pointer(&stride), unsafe.Pointer(&qrows), unsafe.Pointer(&nrows)}
	status := p.launch(p.screenScore, uint32(((count+15)/16)*16), uint32((stride+1023)/1024), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("screen index scores", status); err != nil {
		return err
	}
	if err := p.kernelThreads(p.screenFloor, uint32(count), 256, codes, bounds, floors, uintptr(stride), uintptr(past)); err != nil {
		return err
	}
	masks := p.scratch + screenMaskOffset
	words := uint32(stride / 32)
	repairArgs := [8]unsafe.Pointer{
		unsafe.Pointer(&q), unsafe.Pointer(&pooled), unsafe.Pointer(&scores),
		unsafe.Pointer(&floors), unsafe.Pointer(&stride), unsafe.Pointer(&past),
		unsafe.Pointer(&masks), unsafe.Pointer(&codes),
	}
	status = p.launch(p.screenRepair, uint32(count), (words+7)/8, 1, 32, 1, 1, 0, p.stream, &repairArgs[0], 0)
	runtime.KeepAlive(repairArgs)
	return p.check("repair index scores", status)
}

// 每 32 个分数用两个掩码区分直接入选和精确复核。按原位置压缩，同分优先选较早的块。
func (p *Packed) selectScreen(scores, list uintptr, stride, past, count int) error {
	masks, compact := p.scratch+screenMaskOffset, p.scratch+screenListOffset
	if err := p.kernelThreads(p.screenCollect, uint32(count), 256, scores, masks, compact, uintptr(stride)); err != nil {
		return err
	}
	return p.kernelThreads(p.screenSelect, uint32(count), 256, scores, list, uintptr(stride), uintptr(past), compact)
}

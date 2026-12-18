//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// 每层独立保存 K、V、索引原始键、每四行池化的索引键。
// 主干使用 1..10，草稿使用 0。四行未写满前不能发布池化键。
type attentionBank struct {
	ptr  uintptr
	rows int
}

const bankStride = 512 + 512 + 128 + 32

func (p *Packed) growBank(bank *attentionBank, past, history int) error {
	if history < 1 || history > compute.QwenContext || past < 0 || past > bank.rows {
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
	var dst uintptr
	if err := p.check("grow attention cache", p.malloc(&dst, uintptr(rows*bankStride*4))); err != nil {
		return err
	}
	// 只复制已经提交的前缀。部分块在后续追加时会由原始键重新计算。
	if bank.ptr != 0 {
		off := 0
		for _, width := range []int{512, 512, 128, 32} {
			size := past * width * 4
			if width == 32 {
				size = (past / 4) * 128 * 4
			}
			if size > 0 {
				if err := p.check("copy attention cache", p.copyGPU(dst+uintptr(off*rows*4), bank.ptr+uintptr(off*bank.rows*4), uintptr(size))); err != nil {
					p.free(dst)
					return err
				}
			}
			off += width
		}
		if err := p.check("release previous cache", p.free(bank.ptr)); err != nil {
			p.free(dst)
			return err
		}
	}
	*bank = attentionBank{dst, rows}
	return nil
}

func (p *Packed) indexBlocks(bank *attentionBank, b compute.AttentionBatch, n int, kvOnly bool, angles, input uintptr) (uintptr, error) {
	idx := b.Index
	past, end := b.Past, b.Past+n
	if len(idx.Rope) != compute.QwenContext*64 || idx.Query.Kind != 30 || idx.Key.Kind != 30 || idx.Key.Rows != 128 || idx.Query.Rows != 512 || idx.Query.Cols != 2048 || idx.Key.Cols != 2048 || len(idx.KNorm.Data) != 512 || len(idx.QNorm.Data) != 512 {
		return 0, errors.New("invalid attention index")
	}
	kn, qn := p.cache[&idx.KNorm.Data[0]], p.cache[&idx.QNorm.Data[0]]
	if kn == 0 || qn == 0 {
		return 0, errors.New("missing index norms")
	}
	if p.indexAngles == 0 {
		var ptr uintptr
		size := uintptr(len(idx.Rope) * 4)
		if err := p.check("allocate index angles", p.malloc(&ptr, size)); err != nil {
			return 0, err
		}
		if err := p.check("upload index angles", p.upload(ptr, &idx.Rope[0], size, hostToDevice)); err != nil {
			p.free(ptr)
			return 0, err
		}
		p.indexAngles = ptr
	}
	raw := bank.ptr + uintptr(bank.rows*1024*4)
	pooled := raw + uintptr(bank.rows*128*4)
	if err := p.dense(idx.Key, input, raw+uintptr(past*128*4), n, 2048, 128); err != nil {
		return 0, err
	}
	if blocks := end/4 - past/4; blocks > 0 {
		first := uintptr(past / 4)
		if err := p.decodeKernel(p.indexNorm, uint32(blocks), raw+first*4*128*4, pooled+first*128*4, kn, p.indexAngles+first*4*64*4, 1); err != nil {
			return 0, err
		}
	}
	if kvOnly || end/4 <= 512 {
		return 0, nil
	}
	// 查询、分数、按时间排序的块号分开，选块之后的 QKV 投影不使用这段空间。
	q := p.scratch + (128 << 20)
	scores := q + maxTokens*512*4
	list := scores + maxTokens*(compute.QwenContext/4)*4
	if err := p.dense(idx.Query, input, q, n, 2048, 512); err != nil {
		return 0, err
	}
	if err := p.decodeKernel(p.indexNorm, uint32(n*4), q, q, qn, angles, 0); err != nil {
		return 0, err
	}
	stride := (end/4 + 31) &^ 31
	score, groups := p.indexScore, n*stride
	// 每个波前同时处理两行，末行不成对时仍走单行版本。
	selectFn := p.indexSelect
	if n >= 64 && p.indexFour != 0 {
		score, groups = p.indexFour, groups/4
		// 32 个线程各保存 128 个分数。旧模块或更长的上下文沿用逐次扫描。
		if p.indexCached != 0 && stride <= 4096 {
			selectFn = p.indexCached
			if n%2 == 0 {
				score, groups = p.indexPair, n*stride/32
			}
		}
	}
	if err := p.decodeKernel(score, uint32(groups), q, pooled, scores, uintptr(stride), uintptr(past)); err != nil {
		return 0, err
	}
	return list, p.decodeKernel(selectFn, uint32(n), scores, list, uintptr(stride), uintptr(past))
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const pairRows = 32
const pairWords = 2 + pairRows/4

// 每块保存两个权重地址和最多 32 个原始槽号。尾块的 0xffff 不写回。
// 每个专家最多浪费 31 个表项。最多 312 块，仍能放进一张地址表。
func pairTable(ids []int, gate, up, size uintptr, table []uintptr) (int, error) {
	var heads [256]uint16
	var prev [8 * maxTokens]uint16
	for slot, e := range ids {
		if e < 0 || e >= len(heads) {
			return 0, errors.New("expert index out of bounds")
		}
		prev[slot] = heads[e]
		heads[e] = uint16(slot + 1)
	}
	words := 0
	for e, head := range heads {
		for head != 0 {
			tile := table[words : words+pairWords]
			tile[0], tile[1] = gate+uintptr(e)*size, up+uintptr(e)*size
			for j := 2; j < pairWords; j++ {
				word := ^uintptr(0)
				for shift := 0; shift < 64 && head != 0; shift += 16 {
					slot := head - 1
					word = word&^(uintptr(0xffff)<<shift) | uintptr(slot)<<shift
					head = prev[slot]
				}
				tile[j] = word
			}
			words += pairWords
		}
	}
	return words, nil
}

// 只在完整预载时使用连续的设备地址。未命中时由原路径负责上传。
func (p *Packed) pairedGate(f compute.ExpertFFN, ids []int, x, dst uintptr) (bool, error) {
	g, u := f.Gate, f.Up
	if g.Cols != 2048 || g.Rows != 512 || u.Cols != g.Cols || u.Rows != g.Rows || g.Kind != u.Kind || (g.Kind != 12 && g.Kind != 13) {
		return false, nil
	}
	// 每行 2048 列，分成 8 个 256 列的量化块。Q4_K 每块 144 字节，Q5_K 多 32 字节。
	size := uintptr(512 * 8 * (144 + 32*(g.Kind-12)))
	if uintptr(len(g.Data)) != 256*size || len(u.Data) != len(g.Data) {
		return false, nil
	}
	a, b := p.resident.whole[&g.Data[0]], p.resident.whole[&u.Data[0]]
	if a.end-a.next != 256*size || b.end-b.next != 256*size {
		return false, nil
	}
	var table [tableBytes / 8]uintptr
	words, err := pairTable(ids, a.next, b.next, size, table[:])
	if err != nil {
		return false, err
	}
	addr, err := p.expertTable(table[:words])
	if err != nil {
		return false, err
	}
	// 借用路由专家的量化区。融合完成后，Down 才会复用这块内存。
	half := p.history + 30*historyBytes
	pack := [2]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&half)}
	status := p.launch(p.pairInput, uint32(len(ids)/8*2048/128), 1, 1, 32, 1, 1, 0, p.stream, &pack[0], 0)
	runtime.KeepAlive(pack)
	if err := p.check("pair input", status); err != nil {
		return false, err
	}
	args := [3]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&half), unsafe.Pointer(&dst)}
	status = p.launch(p.pairKernel[g.Kind-12], 64, uint32(words/pairWords), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("paired gate/up", status); err != nil {
		return false, err
	}
	if p.Projections != nil {
		p.Projections.PairSlots += len(ids)
		// 第 6 个字（从 0 开始）的低 16 位是第二组的首个槽号。
		for i := 6; i < words; i += pairWords {
			p.Projections.PairPadded += 16
			if uint16(table[i]) != 0xffff {
				p.Projections.PairPadded += 16
			}
		}
	}
	p.Hits += uint64(2 * len(ids))
	p.Requests += uint64(2 * len(ids))
	return true, nil
}

//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

const pairRows = 64
const pairTableOffset = 256*(maxTokens+1)*4 + 256
const pairWords = 3 + pairRows/4

// 每块依次保存 Gate 和 Up 地址、64 个原始槽号、Down 地址。尾块的 0xffff 不写回。
// 最多 256 个专家、32768 个槽，最多 764 块，仍能放进一张地址表。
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
			for j := 2; j < pairWords-1; j++ {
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

type downPlan struct {
	table, kernel uintptr
	tiles         uint32
}

// 只在完整预载时使用连续的设备地址。未命中时由原路径负责上传。
func (p *Packed) pairedGate(f compute.ExpertFFN, ids []int, x, dst uintptr, plan *downPlan) (bool, error) {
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
	kernel := p.pairKernel[g.Kind-12]
	if d := f.Down; p.HalfDown && (len(ids) <= 2048 || p.compactPairs != 0) && dotDownShape(d) {
		stride := uintptr(2048 * 2 * (176 + 34*(d.Kind-13)))
		if uintptr(len(d.Data)) == 256*stride {
			down := p.resident.whole[&d.Data[0]]
			if down.end-down.next == 256*stride {
				for i := 0; i < words; i += pairWords {
					e := (table[i] - a.next) / size
					table[i+pairWords-1] = down.next + e*stride
				}
				kernel = p.pairHalf[g.Kind-12]
				plan.kernel = p.downHalf[d.Kind-13]
				plan.tiles = uint32(words / pairWords)
			}
		}
	}
	addr, err := p.expertTable(table[:words])
	if err != nil {
		return false, err
	}
	plan.table = addr
	// 借用路由专家的量化区。融合完成后，Down 才会复用这块内存。
	half := p.halfWorkspace
	pack := [2]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&half)}
	status := p.launch(p.pairInput, uint32(len(ids)/8*2048/128), 1, 1, 32, 1, 1, 0, p.stream, &pack[0], 0)
	runtime.KeepAlive(pack)
	if err := p.check("pair input", status); err != nil {
		return false, err
	}
	args := [3]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&half), unsafe.Pointer(&dst)}
	status = p.launch(kernel, 64, uint32(words/pairWords), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("paired gate/up", status); err != nil {
		return false, err
	}
	if p.Projections != nil {
		p.Projections.PairSlots += len(ids)
		// 第 6、10、14 个字（从 0 开始）的低 16 位分别是第 2、3、4 组的首个槽号。
		for i := 0; i < words; i += pairWords {
			p.Projections.PairPadded += 16
			for _, off := range [3]int{6, 10, 14} {
				if uint16(table[i+off]) != 0xffff {
					p.Projections.PairPadded += 16
				}
			}
		}
	}
	p.Hits += uint64(2 * len(ids))
	p.Requests += uint64(2 * len(ids))
	return true, nil
}

// 与 Gate/Up 同一条流、同一张表。按原始槽号写回，后续加权顺序保持不变。
func (p *Packed) projectHalf(plan downPlan, x, y uintptr, slots int) error {
	args := [3]unsafe.Pointer{unsafe.Pointer(&plan.table), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	status := p.launch(plan.kernel, 128, plan.tiles, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("FP16 expert down", status); err != nil {
		return err
	}
	p.Hits += uint64(slots)
	p.Requests += uint64(slots)
	if p.Projections != nil {
		p.Projections.HalfSlots += slots
	}
	return nil
}

// 每个专家至多多占一个不满 128 行的尾块。网格和中间缓冲区共用此上界。
func widePairTiles(slots int) int {
	return min(slots, 256+slots/128)
}

// GPU 按专家收集槽号，工作区中每个专家最多收到每个位置一个槽。
// 每个非空专家先占一块，此后每满 64 或 128 个槽才可能再占一块。
func (p *Packed) devicePairs(f compute.ExpertFFN, tokens int, weights, gate, parts uintptr, lastOnly bool, down [2]uintptr, gateWeight, scalar uintptr) error {
	g, u, d := f.Gate, f.Up, f.Down
	if tokens <= 8 || tokens > maxTokens || p.mixedTokens != tokens || p.mixedRows != 256 ||
		g.Kind < 12 || g.Kind > 13 || u.Kind != g.Kind || !dotDownShape(d) ||
		g.Rows != 512 || g.Cols != 2048 || u.Rows != g.Rows || u.Cols != g.Cols ||
		len(g.Data) != 256*512*8*(144+32*(g.Kind-12)) || len(u.Data) != len(g.Data) ||
		len(d.Data) != 256*2048*2*(176+34*(d.Kind-13)) {
		return errors.New("invalid device expert batch")
	}
	p.mixedTokens, p.mixedRows = 0, 0
	var addr [3]uintptr
	for i, m := range []compute.PackedMatrix{f.Gate, f.Up, f.Down} {
		b, ok := p.resident.whole[&m.Data[0]]
		if !ok || b.end-b.next != uintptr(len(m.Data)) {
			return errors.New("missing resident experts")
		}
		addr[i] = b.next
	}
	// 存 256 个计数及每个专家最多 maxTokens 个槽号。表的前一个字存实际块数。
	bins, table := p.scratch, p.scratch+pairTableOffset
	if err := p.decodeKernel(p.clearBins, 8, bins, table); err != nil {
		return err
	}
	inject := p.y + uintptr(tokens*2048*4)
	route, rows := p.prefillRoutes, tokens
	if lastOnly {
		route, rows = p.lastRoutes, 1
	}
	if err := p.decodeKernel(route, uint32(rows), inject, weights, p.deviceCoefficients(), bins, uintptr(tokens)); err != nil {
		return err
	}
	compact := p.compactPairs
	wide := down == p.wideDown && p.compactWide != 0
	if wide {
		compact = p.compactWide
	}
	fn := p.wideGate[f.Gate.Kind-12]
	size := uintptr(len(f.Gate.Data) / 256)
	if wide && p.panels != nil {
		if g, u := p.panels[addr[0]], p.panels[addr[1]]; g != 0 && u != 0 {
			addr[0], addr[1] = g, u
			fn = p.panelGate[f.Gate.Kind-12]
			size += panelExtra
		}
	}
	if err := p.decodeKernel(compact, 256, bins, table, addr[0], addr[1], addr[2], size, uintptr(len(f.Down.Data)/256)); err != nil {
		return err
	}
	if gateWeight != 0 {
		if err := p.decodeKernel(p.pairInputGate, uint32(tokens), p.x, p.halfWorkspace, gateWeight, scalar); err != nil {
			return err
		}
	} else if err := p.decodeKernel(p.pairInput, uint32(tokens*16), p.x, p.halfWorkspace); err != nil {
		return err
	}
	// 多发出的工作组在读取描述符前退出，避免为获得网格大小同步到主机。
	tiles := uint32(256 + tokens*8/pairRows)
	if lastOnly {
		tiles = 8
	}
	groups, threads := uint32(32), uint32(128)
	if wide {
		tiles = uint32(widePairTiles(tokens * 8))
		groups, threads = 16, 256
		if err := p.launchPairProjection(fn, table, p.halfWorkspace, gate, 8, tiles, threads); err != nil {
			return err
		}
	} else if err := p.launchPairGate(table, tiles, f.Gate.Kind, p.halfWorkspace, gate); err != nil {
		return err
	}
	if err := p.launchPairProjection(down[f.Down.Kind-13], table, gate, parts, groups, tiles, threads); err != nil {
		return err
	}
	p.Hits += uint64(rows * 24)
	p.Requests += uint64(rows * 24)
	p.DevicePairCalls++
	return nil
}

// 一个波前同时计算 8 行 Gate 和对应的 8 行 Up。扩大工作组让更多波前
// 在同一个计算单元组内读取相同输入，512 行仍由 64 个波前完成。
func (p *Packed) launchPairGate(table uintptr, tiles uint32, kind int, input, gate uintptr) error {
	if fn := p.gate128[kind-12]; fn != 0 && !p.DisableGate128 {
		return p.launchPairProjection(fn, table, input, gate, 4, tiles, 512)
	}
	return p.launchPairProjection(p.devicePair[kind-12], table, input, gate, 16, tiles, 128)
}

func (p *Packed) launchPairProjection(fn, table, x, y uintptr, groups, tiles, threads uint32) error {
	args := [3]unsafe.Pointer{unsafe.Pointer(&table), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	status := p.launch(fn, groups, tiles, 1, threads, 1, 1, 0, 0, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("device expert pairs", status)
}

// 每个专家有 512 行，每行 8 个量化块。将每块 16 字节头展开为
// 8 对 FP16 缩放与偏移，保留全部原始 4/5 位编码。
const panelExtra = 512 * 8 * (32 - 16)

// PrepareGatePanels 在预载完成后显式建立 Gate、Up 的只读副本。
// 仅供大批次实验。按 Gate、Up、Down 三元组传入，Decode 沿用原始权重。
func (p *Packed) PrepareGatePanels(weights []compute.PackedMatrix) (uintptr, error) {
	if p.packGate == 0 || p.panelPool != 0 || len(weights) == 0 || len(weights)%3 != 0 || p.stream != 0 || p.step.recording {
		return 0, errors.New("invalid expert panel setup")
	}
	type panel struct{ src, size, kind uintptr }
	var list []panel
	var bytes uintptr
	for i, w := range weights {
		if i%3 == 2 {
			continue
		}
		if w.Kind < 12 || w.Kind > 13 || w.Rows != 512 || w.Cols != 2048 || len(w.Data) != 256*512*8*(144+32*(w.Kind-12)) {
			return 0, errors.New("invalid gate panel shape")
		}
		block, ok := p.resident.whole[&w.Data[0]]
		if !ok || block.end-block.next != uintptr(len(w.Data)) {
			return 0, errors.New("missing resident gate weights")
		}
		size := uintptr(len(w.Data)) + 256*panelExtra
		list = append(list, panel{block.next, size, uintptr(w.Kind)})
		bytes += size
	}
	free, err := p.available(0)
	if err != nil {
		return 0, err
	}
	if bytes > free {
		return 0, errors.New("insufficient memory for expert panels")
	}
	var pool uintptr
	if err := p.check("allocate expert panels", p.malloc(&pool, bytes)); err != nil {
		return 0, err
	}
	dst := pool
	panels := make(map[uintptr]uintptr, len(list))
	for _, w := range list {
		// 每组处理 4 个 8 行面板，矩阵含 256 个专家、每行 8 个量化块。
		if err := p.kernelThreads(p.packGate, 256*512*8/(4*8), 256, w.src, dst, w.kind); err != nil {
			p.free(pool)
			return 0, err
		}
		panels[w.src] = dst
		dst += w.size
	}
	if err := p.check("prepare expert panels", p.mapped.sync(0)); err != nil {
		p.free(pool)
		return 0, err
	}
	p.panelPool, p.panels = pool, panels
	return bytes, nil
}

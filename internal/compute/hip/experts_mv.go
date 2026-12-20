//go:build hip && linux && amd64

package hip

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

// 这套内核只接受 Qwen4 固定的 8 个路由专家和一个共享专家。
func decodeExpertShape(w compute.ExpertWeights) bool {
	matrix := func(m compute.PackedMatrix, kind, rows, cols, count int) bool {
		if m.Kind != kind || m.Rows != rows || m.Cols != cols {
			return false
		}
		stride := cols / 256 * [...]int{0: 1024, 8: 272, 12: 144, 13: 176, 14: 210}[kind]
		return len(m.Data) == stride*rows*count
	}
	ffn := func(f compute.ExpertFFN, up, down, count int) bool {
		return matrix(f.Gate, up, 512, 2048, count) && matrix(f.Up, up, 512, 2048, count) && matrix(f.Down, down, 2048, 512, count)
	}
	g, d := w.Routed.Gate.Kind, w.Routed.Down.Kind
	return (g == 12 || g == 13) && (d == 13 || d == 14) && ffn(w.Routed, g, d, 256) && ffn(w.Shared, 8, 8, 1) && matrix(w.SharedGate, 0, 1, 2048, 1)
}

// FusedExpertCalls 统计提交或捕获的融合层数，图重放不重复计数。
func (p *Packed) FusedExpertCalls() uint64 { return p.fusedExpertCalls }

// routeTables 已在设备上排好 Gate、Up、Down 的三组地址。
// 先统一生成九份 SwiGLU 和共享门，再将九个结果投影回主干宽度。
func (p *Packed) decodeExperts(w compute.ExpertWeights, parts uintptr, tokens int) error {
	// mv_gate_up writes the shared scalar gates at hidden[-tokens:].
	// These must immediately follow the 8 routed and 1 shared outputs.
	hidden := parts + uintptr(tokens*(9*2048+1)*4)
	p.fusedExpertCalls++
	addr := func(m compute.PackedMatrix) uintptr { return p.cache[&m.Data[0]] }
	gate, up, down, scalar := addr(w.Shared.Gate), addr(w.Shared.Up), addr(w.Shared.Down), addr(w.SharedGate)
	if gate == 0 || up == 0 || down == 0 || scalar == 0 {
		return errors.New("missing shared expert weights")
	}
	input := p.x
	gateFn, downFn := p.mvGate, p.mvDown
	if tokens > 1 && p.pairedRoutes != 0 && !p.DisableReuse {
		gateFn, downFn = p.reuseGate, p.reuseDown
		if tokens == 2 && p.pairGate[0] != 0 && p.pairGate[1] != 0 {
			gateFn = p.pairGate
		}
	}
	if p.Probe&ProbeExperts != 0 {
		if err := p.probeInput(&input, tokens, 2048, 2048); err != nil {
			return err
		}
	}
	if err := p.decodeKernel(gateFn[w.Routed.Gate.Kind-12], uint32(tokens*(9*512+1)), p.table, input, hidden, gate, up, scalar, uintptr(tokens)); err != nil {
		return err
	}
	if p.Probe&ProbeExperts != 0 {
		if err := p.probeInput(&hidden, 9*tokens, 512, 512); err != nil {
			return err
		}
	}
	return p.decodeKernel(downFn[w.Routed.Down.Kind-13], uint32(tokens*9*2048), p.table, hidden, parts, down, uintptr(tokens))
}

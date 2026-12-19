//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"math"

	"github.com/dyike/perch/internal/compute"
)

const flashRows = compute.QwenDFlashContext + 8
const flashPlane = flashRows * 256 * 4

type flashState struct {
	capture, rope, conv, attn, top, pick uintptr
	pool, angles, features               uintptr
	w                                    map[string]compute.PackedMatrix
}

func (p *Packed) PrepareFlash(w map[string]compute.PackedMatrix) error {
	d := &p.flash
	if d.pool != 0 || !p.mapped.active || p.Graphs || p.step.host != nil {
		return errors.New("DFlash2 needs ordinary mapped decode")
	}
	for name, m := range w {
		if err := p.PreparePacked(m.Data); err != nil {
			return fmt.Errorf("DFlash2 %s: %w", name, err)
		}
	}
	if err := p.check("DFlash2 cache", p.malloc(&d.pool, 10*flashPlane+flashRows*128*4+maxTokens*10240*4)); err != nil {
		return err
	}
	d.angles = d.pool + 10*flashPlane
	d.features = d.angles + flashRows*128*4
	d.w = w
	angles := make([]float32, flashRows*128)
	for i := range 64 {
		f := math.Pow(1e7, -float64(i)/64)
		for t := range flashRows {
			sn, cs := math.Sincos(float64(t) * f)
			angles[128*t+i] = float32(sn)
			angles[128*t+64+i] = float32(cs)
		}
	}
	return p.check("DFlash2 RoPE", p.upload(d.angles, &angles[0], uintptr(len(angles)*4), hostToDevice))
}

func (p *Packed) CaptureFlash(layer, n int) error {
	d := &p.flash
	if d.pool == 0 || layer < 0 || layer >= 5 || n < 1 || n > maxTokens || p.mixedTokens != n || p.mixedRows != 64 {
		return errors.New("missing DFlash2 mixed attention input")
	}
	return p.decodeKernel(d.capture, uint32(n*64), p.x, d.features+uintptr(layer*2048*4))
}

// 把多次提交的错误统一交给调用方。第一次失败后不得再提交相关算子。
type flashOps struct {
	p   *Packed
	err error
}

func (f *flashOps) launch(fn uintptr, groups int, params ...uintptr) {
	if f.err == nil {
		f.err = f.p.decodeKernel(fn, uint32(groups), params...)
	}
}
func (f *flashOps) addr(name string) uintptr {
	w := f.p.flash.w[name]
	if len(w.Data) == 0 {
		f.err = fmt.Errorf("missing DFlash2 %s", name)
		return 0
	}
	return f.p.cache[&w.Data[0]]
}
func (f *flashOps) mat(name string, x, y uintptr, n int) {
	if f.err != nil {
		return
	}
	m := f.p.flash.w[name]
	f.err = f.p.dense(m, x, y, n, m.Cols, m.Rows)
}
func (f *flashOps) norm(x, y uintptr, w string, n, width int) {
	f.launch(f.p.draftNorm, n, x, y, f.addr(w), uintptr(width), 0)
}
func (f *flashOps) rotate(x uintptr, w string, n, heads, pos int) {
	f.norm(x, x, w, n*heads, 128)
	f.launch(f.p.flash.rope, n*heads*2, x, f.p.flash.angles+uintptr(pos*128*4), uintptr(heads))
}

func (d *flashState) kv(layer, pos int) (uintptr, uintptr) {
	k := d.pool + uintptr(2*layer*flashPlane+pos*256*4)
	return k, k + flashPlane
}

// 验证写入的每个位置在下一轮只有确认的前缀可读。下一次草稿会重写尾部。
func (p *Packed) CommitFlash(pos, n int) error {
	if p.flash.pool == 0 || n < 1 || n > maxTokens || pos < 0 || pos > compute.QwenDFlashContext-n {
		return errors.New("invalid DFlash2 commit")
	}
	f := flashOps{p: p}
	h := p.scratch + (16 << 20)
	f.mat("fc.weight", p.flash.features, h, n)
	f.norm(h, h, "enc.output_norm.weight", n, 2048)
	for l := range 5 {
		pre := fmt.Sprintf("blk.%d.attn_", l)
		k, v := p.flash.kv(l, pos)
		f.mat(pre+"k.weight", h, k, n)
		f.mat(pre+"v.weight", h, v, n)
		f.rotate(k, pre+"k_norm.weight", n, 2, pos)
	}
	return f.err
}

// 整个八行块都留在设备上。第零行是真实词嵌入，其余七行是同一个掩码词。
// 读回的只有最终候选 ID 和候选集合内的置信度。
func (p *Packed) ProposeFlash(pos, id, n int, embedding, mask []float32) ([]int, []float32, error) {
	d := &p.flash
	if d.pool == 0 || n < 1 || n > 7 || pos < 1 || pos >= compute.QwenDFlashContext || id < 0 || id >= maxFloats || len(embedding) != 2048 || len(mask) != 2048 {
		return nil, nil, errors.New("invalid DFlash2 block")
	}
	input := make([]float32, 8*2048)
	copy(input, embedding)
	for i := 1; i < 8; i++ {
		copy(input[i*2048:], mask)
	}
	if err := p.writeInput(p.x, input); err != nil {
		return nil, nil, err
	}
	f := flashOps{p: p}
	x := p.x
	const mb = 1 << 20
	h, coef, a, q, y, g, u := p.scratch+16*mb, p.scratch+17*mb, p.scratch+18*mb, p.scratch+19*mb, p.scratch+20*mb, p.scratch+21*mb, p.scratch+22*mb
	for l := range 5 {
		for _, side := range []string{"attn", "ffn"} {
			pre := fmt.Sprintf("blk.%d.%s_", l, side)
			f.norm(x, h, pre+"norm.weight", 8, 2048)
			f.mat(pre+"conv_proj.weight", h, coef, 8)
			base := f.addr(pre + "conv_base")
			f.launch(d.conv, 512, h, coef, base, a, 0)
			if side == "attn" {
				k, v := d.kv(l, pos)
				f.mat(pre+"q.weight", a, q, 8)
				f.mat(pre+"k.weight", a, k, 8)
				f.mat(pre+"v.weight", a, v, 8)
				f.rotate(q, pre+"q_norm.weight", 8, 16, pos)
				f.rotate(k, pre+"k_norm.weight", 8, 2, pos)
				start := max(0, pos-2047)
				kc, vc := d.kv(l, start)
				f.launch(d.attn, 128, q, kc, vc, h, uintptr(pos-start))
				f.mat(pre+"output.weight", h, y, 8)
			} else {
				f.mat(pre+"gate.weight", a, g, 8)
				f.mat(pre+"up.weight", a, u, 8)
				f.launch(p.swiglu, 8*6144/32, g, u)
				f.mat(pre+"down.weight", g, y, 8)
			}
			f.launch(d.conv, 512, y, coef+256*4, base+4096*4, x, 1)
		}
	}
	f.norm(x+2048*4, h, "output_norm.weight", n, 2048)
	f.mat("selector_hidden.weight", h, q, n)
	// 每行从真实 Q6_K 词表求前 16 名，逐级合并，保留原始词表编号。
	f.mat("target", h, p.scratch, n)
	scores, ids := p.scratch, uintptr(0)
	for size, pass := maxFloats, 0; size > 16; pass++ {
		groups := (size + 255) / 256
		dst := p.scratch + uintptr(24+2*(pass%2))*mb
		f.launch(d.top, n*groups, scores, ids, dst, dst+mb, uintptr(size), uintptr(groups))
		scores, ids, size = dst, dst+mb, groups*16
	}
	for i := range n {
		f.launch(d.pick, 1, scores, ids, q, f.addr("selector_predecessor.weight"), f.addr("selector_successor.weight"), p.y, uintptr(i), uintptr(id))
	}
	if f.err != nil {
		return nil, nil, f.err
	}
	var out [14]float32
	if err := p.readOutput(p.y, out[:2*n]); err != nil {
		return nil, nil, err
	}
	result, conf := make([]int, n), make([]float32, n)
	for i := range n {
		result[i] = int(math.Float32bits(out[2*i]))
		conf[i] = out[2*i+1]
		if result[i] >= maxFloats || !(conf[i] > 0 && conf[i] <= 1) {
			return nil, nil, errors.New("invalid DFlash2 selection")
		}
	}
	return result, conf, nil
}

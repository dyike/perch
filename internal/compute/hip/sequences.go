//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// 每个并发槽拥有独立的循环状态和注意力历史。模型权重和临时空间仍只分配一次。
type sequence struct {
	state uintptr
	banks [11]attentionBank
	pos   int
}

// UseSequences 由唯一的推理线程调用。单槽可预填充多行，多槽每行只消费一个词。
func (p *Packed) UseSequences(slots, positions []int) error {
	p.active = nil
	if len(slots) != len(positions) || len(slots) > 8 || p.Graphs || p.step.host != nil || p.verifyRows != 0 {
		return errors.New("invalid sequence mode")
	}
	var seen [8]bool
	for i, id := range slots {
		if id < 0 || id >= 8 || seen[id] || positions[i] < 0 || positions[i] >= compute.QwenContext {
			return errors.New("invalid sequence slot")
		}
		seen[id] = true
		s := &p.sequences[id]
		if s.state == 0 {
			var ptr uintptr
			if err := p.check("allocate sequence", p.malloc(&ptr, checkpointBytes)); err != nil {
				return err
			}
			s.state = ptr
		}
		s.pos = positions[i]
		p.active = append(p.active, s)
	}
	return nil
}

func (p *Packed) ReleaseSequence(id int) error {
	if id < 0 || id >= len(p.sequences) {
		return errors.New("invalid sequence slot")
	}
	p.active = nil
	s := &p.sequences[id]
	var err error
	for i, b := range s.banks {
		if b.ptr != 0 {
			err = errors.Join(err, p.check("free sequence KV", p.free(b.ptr)))
			s.banks[i] = attentionBank{}
		}
	}
	if s.state != 0 {
		err = errors.Join(err, p.check("free sequence state", p.free(s.state)))
		s.state = 0
	}
	return err
}

// Q 和输出投影按整批计算，K/V 直接写入各自的缓存，索引选择只访问该会话。
func (p *Packed) sequenceAttention(b compute.AttentionBatch, w, angles, heads uintptr) error {
	n := len(p.active)
	if err := p.dense(b.Query, p.x, p.y, n, 2048, 8192); err != nil {
		return err
	}
	for i, s := range p.active {
		bank := &s.banks[b.Slot]
		b.Past = s.pos
		if err := p.growBank(bank, s.pos, s.pos+1); err != nil {
			return err
		}
		x := p.x + uintptr(i*2048*4)
		angle := angles + uintptr(i*64*4)
		sel, err := p.indexBlocks(bank, b, 1, false, angle, x)
		if err != nil {
			return err
		}
		keys := bank.ptr
		values := keys + uintptr(bank.rows*512*4)
		kp := keys + uintptr(s.pos*512*4)
		if err := p.dense(b.Key, x, kp, 1, 2048, 512); err != nil {
			return err
		}
		if err := p.dense(b.Value, x, values+uintptr(s.pos*512*4), 1, 2048, 512); err != nil {
			return err
		}
		query := p.y + uintptr(i*8192*4)
		args := [4]unsafe.Pointer{unsafe.Pointer(&query), unsafe.Pointer(&kp), unsafe.Pointer(&w), unsafe.Pointer(&angle)}
		status := p.launch(p.rotateHeads, 18, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("rotate sequence heads", status); err != nil {
			return err
		}
		if err := p.causalRows(query, keys, values, heads+uintptr(i*4096*4), 1, s.pos+1, sel); err != nil {
			return err
		}
	}
	if err := p.dense(b.Output, heads, p.y, n, 4096, 2048); err != nil {
		return err
	}
	b.Next.Source = compute.RecurrentDelta
	return p.deferDelta()
}

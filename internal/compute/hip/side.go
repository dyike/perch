//go:build hip && linux && amd64

package hip

import "errors"

// 非阻塞流不自动等待默认流。共享专家只在输入就绪后提交，合并前由默认流等待事件。
type sideQueue struct {
	stream, ready, done uintptr
	create, newEvent    func(*uintptr, uint32) int32
	destroy             func(uintptr) int32
	record              func(uintptr, uintptr) int32
	wait                func(uintptr, uintptr, uint32) int32
}

func (p *Packed) startSide(waitInput bool, body func() error) error {
	q := &p.side
	if q.stream == 0 {
		if err := p.check("create shared stream", q.create(&q.stream, 1)); err != nil {
			return err
		}
	}
	if q.done == 0 {
		if err := p.check("create shared event", q.newEvent(&q.done, 2)); err != nil {
			return err
		}
	}
	if waitInput {
		if q.ready == 0 {
			if err := p.check("create input event", q.newEvent(&q.ready, 2)); err != nil {
				return err
			}
		}
		if err := p.check("record input event", q.record(q.ready, 0)); err != nil {
			return err
		}
		if err := p.check("wait input event", q.wait(q.stream, q.ready, 0)); err != nil {
			return err
		}
	}
	p.stream = q.stream
	err := body()
	p.stream = 0
	if err == nil {
		err = p.check("record shared event", q.record(q.done, q.stream))
	}
	if err != nil {
		return errors.Join(err, p.check("drain shared stream", p.mapped.sync(q.stream)))
	}
	return nil
}

func (p *Packed) joinSide() error {
	if err := p.check("wait shared event", p.side.wait(0, p.side.done, 0)); err != nil {
		return errors.Join(err, p.check("drain shared stream", p.mapped.sync(p.side.stream)))
	}
	return nil
}

func (p *Packed) closeSide() error {
	var err error
	if p.side.stream != 0 {
		err = errors.Join(p.check("sync shared stream", p.mapped.sync(p.side.stream)), p.check("destroy shared stream", p.graph.destroy(p.side.stream)))
		p.side.stream = 0
	}
	if p.side.ready != 0 {
		err = errors.Join(err, p.check("destroy input event", p.side.destroy(p.side.ready)))
		p.side.ready = 0
	}
	if p.side.done != 0 {
		err = errors.Join(err, p.check("destroy shared event", p.side.destroy(p.side.done)))
		p.side.done = 0
	}
	return err
}

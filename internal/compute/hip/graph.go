//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
)

// 图只保存内核及参数地址。输入值按 token 重写，绑定权重的地址在模型生命周期内固定。
type graphKey struct {
	whole, verify             bool
	mixed, keepInput          bool
	router                    uintptr
	serial                    bool
	first, second, conv, norm uintptr
	layer                     int
	tokens                    int
	reset                     bool
	flashTag                  uintptr
	flashSplit, flashHalfKV   bool
}
type graphCache struct {
	stream        uintptr
	execs         map[graphKey]uintptr
	create        func(*uintptr) int32
	destroy       func(uintptr) int32
	begin         func(uintptr, int32) int32
	end           func(uintptr, *uintptr) int32
	instantiate   func(*uintptr, uintptr, uintptr, uintptr, uintptr) int32
	release, free func(uintptr) int32
	launch        func(uintptr, uintptr) int32
}

func (p *Packed) replay(key graphKey, body func() error) error {
	if !key.whole && !key.verify && (!p.Graphs || !p.mapped.active || p.Generic) {
		return body()
	}
	key.mixed = p.WMMA
	g := &p.graph
	if g.stream == 0 {
		if err := p.check("create graph stream", g.create(&g.stream)); err != nil {
			return err
		}
		g.execs = make(map[graphKey]uintptr)
	}
	exec := g.execs[key]
	if exec == 0 {
		// HIP 的 ThreadLocal 捕获必须在同一个系统线程上开始和结束。
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := p.check("begin capture", g.begin(g.stream, 1)); err != nil {
			return err
		}
		p.stream = g.stream
		err := body()
		p.stream = 0
		var graph uintptr
		endErr := p.check("end capture", g.end(g.stream, &graph))
		if graph != 0 {
			defer g.release(graph)
		}
		if err != nil || endErr != nil {
			return errors.Join(err, endErr)
		}
		if err := p.check("instantiate graph", g.instantiate(&exec, graph, 0, 0, 0)); err != nil {
			return err
		}
		g.execs[key] = exec
	}
	if key.verify {
		// 在默认流上与前后的动态 KV、快照操作保持顺序。
		p.verifyLaunches++
		return p.check("launch verification graph", g.launch(exec, 0))
	}
	p.stream = g.stream
	return p.check("graph launch", g.launch(exec, p.stream))
}

func (p *Packed) closeGraphs() error {
	g := &p.graph
	if g.stream == 0 {
		return nil
	}
	err := p.check("sync graph stream", p.mapped.sync(g.stream))
	for _, exec := range g.execs {
		err = errors.Join(err, p.check("free graph", g.free(exec)))
	}
	err = errors.Join(err, p.check("destroy graph stream", g.destroy(g.stream)))
	g.stream = 0
	return err
}

// VerifyGraphLaunches 包括首次捕获后的启动。
func (p *Packed) VerifyGraphLaunches() uint64 { return p.verifyLaunches }

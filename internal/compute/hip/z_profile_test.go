//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/dyike/perch/internal/model/qwen4"
)

// 用同一批真实层输入核对 Z 门控投影的调度。事件全部在提交之前分配。
func profileZ(t *testing.T, p *Packed, m *qwen4.Model, ids []int, elapsed func(*float32, uintptr, uintptr) int32) {
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(p.startSide(true, func() error { return nil }))
	check(p.joinSide())
	launch := p.launch
	const (
		begin = iota
		projected
		zBegin
		zEnd
		deltaBegin
		deltaEnd
		joined
		numEvents
	)
	var events [30][numEvents]uintptr
	defer func() {
		p.launch = launch
		for _, layer := range events {
			for _, ev := range layer {
				if ev != 0 {
					p.side.destroy(ev)
				}
			}
		}
	}()
	for i := range events {
		for j := range events[i] {
			check(p.check("create Z event", p.side.newEvent(&events[i][j], 0)))
		}
	}
	// 每块投影 512 行。tiles 指从融合内核末尾拆出的块数，重叠模式在 GDN 后才等待。
	type schedule struct {
		name    string
		tiles   uint32
		overlap bool
	}
	modes := []schedule{
		{"fused", 0, false}, {"serial", 8, false}, {"empty", 8, false},
		{"ordered", 8, false}, {"overlap", 8, true},
	}
	for _, n := range []int{512, 2048, 4096} {
		if n == 4096 {
			modes = append(modes, schedule{"overlap1", 1, true}, schedule{"overlap4", 4, true})
		}
		var ref []int
		for run := 0; run <= 5; run++ {
			for step := range modes {
				plan := modes[(step+run)%len(modes)]
				mode, tiles := plan.name, plan.tiles
				layer := 0
				active := false
				record := func(id int, stream uintptr) {
					check(p.check("record Z event", p.side.record(events[layer][id], stream)))
				}
				p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
					call := func() int32 { return launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra) }
					if fn == p.convQKV {
						if active || layer >= len(events) || gz != 24 || stream != 0 {
							t.Fatal("unexpected QKV dispatch")
						}
						active = true
						record(begin, 0)
						gz -= tiles
						check(p.check("QKV", call()))
						record(projected, 0)
						if mode == "fused" {
							return 0
						}
						// QKV 占前 8192 行，Z 占剩余 4096 行。输入面板不变，输出跨度仍为 12288。
						var z [8]unsafe.Pointer
						copy(z[:], unsafe.Slice(args, 8))
						panel := *(*uintptr)(z[0]) + uintptr(gz)*512*uintptr(*(*uint32)(z[4]))
						y := *(*uintptr)(z[2]) + uintptr(gz)*512*4
						z[0], z[2] = unsafe.Pointer(&panel), unsafe.Pointer(&y)
						project := func() error {
							record(zBegin, p.stream)
							rc := launch(p.wideQKV, gx, gy, tiles, bx, by, bz, shared, p.stream, &z[0], 0)
							runtime.KeepAlive(z)
							record(zEnd, p.stream)
							return p.check("Z", rc)
						}
						switch mode {
						case "serial":
							check(project())
						case "empty":
							check(project())
							check(p.startSide(true, func() error { return nil }))
							check(p.joinSide())
						default:
							check(p.startSide(true, project))
							if !plan.overlap {
								check(p.joinSide())
							}
						}
						return 0
					}
					if active && (fn == p.deltaFMA2 || fn == p.deltaLDS) {
						record(deltaBegin, 0)
						rc := call()
						record(deltaEnd, 0)
						if plan.overlap {
							check(p.joinSide())
						}
						record(joined, 0)
						layer++
						active = false
						return rc
					}
					return call()
				}
				m.ClearPrefix()
				r, err := m.RunIDs(ids[:n], 1)
				p.launch = launch
				check(err)
				if active || layer != len(events) || r.Cached != 0 || len(r.IDs) != 1 {
					t.Fatalf("layers=%d cached=%d ids=%v", layer, r.Cached, r.IDs)
				}
				if ref == nil {
					ref = slices.Clone(r.IDs)
				} else if !slices.Equal(ref, r.IDs) {
					t.Fatalf("%s changed first token", mode)
				}
				check(p.check("sync", p.mapped.sync(0)))
				var cost [6]float64
				for _, ev := range events {
					ms := func(a, b int) float64 {
						var v float32
						check(p.check("Z duration", elapsed(&v, ev[a], ev[b])))
						return float64(v)
					}
					cost[0] += ms(begin, projected)
					if mode != "fused" {
						cost[1] += ms(zBegin, zEnd)
					}
					cost[2] += ms(projected, deltaBegin)
					cost[3] += ms(deltaBegin, deltaEnd)
					cost[4] += ms(deltaEnd, joined)
					cost[5] += ms(begin, joined)
				}
				fmt.Printf("ZPROFILE,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", n, run, mode, cost[0], cost[1], cost[2], cost[3], cost[4], cost[5], r.First.Seconds()*1000)
			}
		}
	}
}

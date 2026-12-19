//go:build hip && linux && amd64

package hip

import (
	"cmp"
	"fmt"
	"os"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/dyike/perch/internal/model/qwen4"
	"github.com/ebitengine/purego"
)

// 只在测试进程包装 launch。先统计一次请求的提交数量，在计时前分配全部事件。
// 事件与被测内核走同一条流，等整个请求完成后才读取时间，保留共享专家的并发。
func profilePrefill(t *testing.T, p *Packed, m *qwen4.Model, ids []int) {
	t.Helper()
	lib, err := purego.Dlopen("libamdhip64.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		t.Fatal(err)
	}
	defer purego.Dlclose(lib)
	var elapsed func(*float32, uintptr, uintptr) int32
	if err := bind(lib, "hipEventElapsedTime", &elapsed); err != nil {
		t.Fatal(err)
	}
	var kernelName func(uintptr) string
	if err := bind(lib, "hipKernelNameRef", &kernelName); err != nil {
		t.Fatal(err)
	}
	type sample struct {
		start, stop, fn, stream uintptr
		label                   string
	}
	var events []sample
	launch := p.launch
	defer func() {
		p.launch = launch
		for _, e := range events {
			for _, ev := range []uintptr{e.start, e.stop} {
				if ev != 0 {
					if err := p.check("destroy profiling event", p.side.destroy(ev)); err != nil {
						t.Error(err)
					}
				}
			}
		}
	}()
	output := 1
	verify := os.Getenv("PERCH_PROFILE_VERIFY") == "1"
	if verify {
		ids = ids[:256]
		output = 16
	}
	if os.Getenv("PERCH_PROFILE_LONG") == "1" {
		ids = slices.Repeat(ids, 4)[:16376]
	}
	count := 0
	var label string
	p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
		if verify && p.verifyRows == 0 {
			return launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra)
		}
		i := count
		count++
		if i >= len(events) {
			return launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra)
		}
		e := &events[i]
		e.fn, e.stream, e.label = fn, stream, label
		if rc := p.side.record(e.start, stream); rc != 0 {
			return rc
		}
		if rc := launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra); rc != 0 {
			return rc
		}
		return p.side.record(e.stop, stream)
	}
	// 长窗口只采集最后一个批次。两轮均从空缓存建立相同历史，前缀不插入计时事件。
	var prefix []int
	if os.Getenv("PERCH_PROFILE_128K") == "1" {
		prefix = slices.Repeat(ids, 31)
		ids = slices.Repeat(ids, 32)
	}
	run := func() qwen4.Result {
		count = 0
		m.ClearPrefix()
		if len(prefix) > 0 {
			timed := p.launch
			p.launch = launch
			pre, err := m.RunIDs(prefix, 1)
			p.launch = timed
			if err != nil || pre.Cached != 0 {
				t.Fatalf("profile prefix: cached=%d err=%v", pre.Cached, err)
			}
			fmt.Printf("PREFIX,%d,%.3f\n", len(prefix), pre.Prefill.Seconds()*1000)
		}
		r, err := m.RunIDs(ids, output)
		if err != nil || r.Cached != len(prefix) || len(r.IDs) != output {
			t.Fatalf("profile run: cached=%d ids=%v err=%v", r.Cached, r.IDs, err)
		}
		return r
	}
	rounds := 3
	ref := run()
	if verify && count == 0 {
		t.Fatal("no verification launches")
	}
	if len(ids) > 4096 {
		rounds = 1
	}
	if os.Getenv("PERCH_PROFILE_SLOTS") == "1" {
		if !p.GufoPrefill || p.wideGate[0] == 0 || p.wideGate[1] == 0 {
			t.Fatal("slot profiling requires wide expert projections")
		}
		var lookup func(*uintptr, uintptr, string) int32
		if err := bind(lib, "hipModuleGetFunction", &lookup); err != nil {
			t.Fatal(err)
		}
		probes := map[uintptr]uintptr{}
		for i, gate := range p.wideGate {
			var probe uintptr
			name := fmt.Sprintf("profile_gate_%d", 12+i)
			if err := p.check(name, lookup(&probe, p.mod, name)); err != nil {
				t.Fatal(err)
			}
			probes[gate] = probe
		}
		// 每档共用原始路由表，过滤后仍调用同一段投影代码。先与正常提交的首词元对照。
		// 分档计时会增加提交次数。轮换每层的起始档，五轮覆盖每种提交顺序的起点。
		bounds := [...]uint32{0, 16, 32, 64, 96, 128}
		rounds = len(bounds) - 1
		labels := make([]string, rounds)
		for i := range labels {
			labels[i] = fmt.Sprintf("slots_%03d-%03d", bounds[i]+1, bounds[i+1])
		}
		first := 0
		timed := p.launch
		p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
			probe, ok := probes[fn]
			if !ok {
				return timed(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra)
			}
			for i := range labels {
				k := (first + i) % len(labels)
				var params [5]unsafe.Pointer
				copy(params[:3], unsafe.Slice(args, 3))
				params[3], params[4] = unsafe.Pointer(&bounds[k]), unsafe.Pointer(&bounds[k+1])
				label = labels[k]
				rc := timed(probe, gx, gy, gz, bx, by, bz, shared, stream, &params[0], extra)
				runtime.KeepAlive(params)
				label = ""
				if rc != 0 {
					return rc
				}
			}
			first = (first + 1) % len(labels)
			return 0
		}
		if r := run(); !slices.Equal(r.IDs, ref.IDs) {
			t.Fatalf("slot filters changed first token: %v vs %v", r.IDs, ref.IDs)
		}
	}
	if count == 0 {
		t.Fatal("no GPU launches")
	}
	// 冷启动可能包含额外提交，少量余量留给第一次执行不同的路由。
	events = make([]sample, count+64)
	for i := range events {
		for _, dst := range []*uintptr{&events[i].start, &events[i].stop} {
			if err := p.check("create timing event", p.side.newEvent(dst, 0)); err != nil {
				t.Fatal(err)
			}
		}
	}
	names := make(map[uintptr]string)
	type key struct{ kernel, queue string }
	type cost struct {
		key
		calls int
		ms    float64
	}
	compareRouter := os.Getenv("PERCH_COMPARE_ROUTER") == "1"
	router, bf := p.router8, p.bf16Block8
	if compareRouter {
		if !p.GufoPrefill || router == 0 || bf == 0 {
			t.Fatal("router profile requires Gufo settings and 8x8 projections")
		}
		rounds = 10
	}
	for round := 1; round <= rounds; round++ {
		if compareRouter {
			p.router8, p.bf16Block8 = router, bf
			if round%2 == 1 {
				p.router8, p.bf16Block8 = 0, 0
			}
		}
		r := run()
		if count > len(events) || !slices.Equal(r.IDs, ref.IDs) {
			t.Fatalf("launches=%d capacity=%d ids=%v ref=%v", count, len(events), r.IDs, ref.IDs)
		}
		if err := p.check("finish profile", p.mapped.sync(0)); err != nil {
			t.Fatal(err)
		}
		totals := map[key]cost{}
		for _, e := range events[:count] {
			var ms float32
			if err := p.check("elapsed GPU time", elapsed(&ms, e.start, e.stop)); err != nil {
				t.Fatal(err)
			}
			k := key{names[e.fn], "main"}
			if e.label != "" {
				k.kernel = e.label
			}
			if k.kernel == "" {
				k.kernel = kernelName(e.fn)
				if k.kernel == "" {
					t.Fatal("missing HIP kernel name")
				}
				names[e.fn] = k.kernel
			}
			if e.stream != 0 {
				k.queue = "shared"
			}
			c := totals[k]
			c.key = k
			c.calls++
			c.ms += float64(ms)
			totals[k] = c
		}
		elapsedMS := r.Prefill.Seconds() * 1000
		if verify {
			elapsedMS = r.VerifyTime.Seconds() * 1000
			fmt.Printf("WIDTHS %v\n", r.Widths)
		}
		fmt.Printf("PROFILE,%d,%d,%d,%.3f,%d\n", len(ids)-len(prefix), round, count, elapsedMS, r.IDs[0])
		var rows []cost
		for _, v := range totals {
			rows = append(rows, v)
		}
		slices.SortFunc(rows, func(a, b cost) int { return cmp.Compare(b.ms, a.ms) })
		for _, v := range rows {
			fmt.Printf("KERNEL,%d,%d,%s,%s,%d,%.3f\n", len(ids)-len(prefix), round, v.queue, v.kernel, v.calls, v.ms)
		}
	}
}

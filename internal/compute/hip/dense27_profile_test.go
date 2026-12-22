//go:build hip && linux && amd64

package hip

import (
	"cmp"
	"maps"
	"os"
	"slices"
	"testing"
	"unsafe"

	"github.com/dyike/perch/internal/model/qwen4"
	"github.com/ebitengine/purego"
)

// Measure kernels on the HIP stream. Event overhead makes this unsuitable
// for reporting end-to-end latency. Use TestDense27Long for that.
func TestDense27Profile(t *testing.T) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	mode := os.Getenv("PERCH_DENSE_PROFILE")
	if path == "" || mode == "" {
		t.Skip("set PERCH_QWEN38_GGUF and PERCH_DENSE_PROFILE")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	w, err := qwen4.OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	p.WMMA = true
	s, err := w.NewSession(p, 4096)
	check(err)
	ids, err := w.UserPrompt("请用中文给新手解释为什么大模型推理的预填充和逐词生成速度不同，分三点，至少300字。")
	check(err)
	ids = slices.Repeat(ids, 4096/len(ids)+1)[:4096]

	_, err = s.PrefillMTP(ids[:256])
	check(err)
	// Finish the deferred draft prefill before timing a steady-state step.
	if mode == "step" {
		_, err = s.StepMTP(3)
		check(err)
	}
	lib, err := purego.Dlopen("libamdhip64.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	check(err)
	defer purego.Dlclose(lib)
	var elapsed func(*float32, uintptr, uintptr) int32
	var name func(uintptr) string
	check(bind(lib, "hipEventElapsedTime", &elapsed))
	check(bind(lib, "hipKernelNameRef", &name))
	type sample struct{ start, stop, fn uintptr }
	var events []sample
	launch := p.launch
	defer func() {
		p.launch = launch
		for _, e := range events {
			p.side.destroy(e.start)
			p.side.destroy(e.stop)
		}
	}()
	p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
		e := sample{fn: fn}
		check(p.check("event", p.side.newEvent(&e.start, 0)))
		check(p.check("event", p.side.newEvent(&e.stop, 0)))
		events = append(events, e)
		check(p.check("start", p.side.record(e.start, stream)))
		rc := launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra)
		check(p.check("stop", p.side.record(e.stop, stream)))
		return rc
	}
	if mode == "step" {
		_, err = s.StepMTP(3)
	} else {
		_, err = s.PrefillMTP(ids)
	}
	check(err)
	totals := map[uintptr]float64{}
	counts := map[uintptr]int{}
	for _, e := range events {
		var ms float32
		check(p.check("elapsed", elapsed(&ms, e.start, e.stop)))
		totals[e.fn] += float64(ms)
		counts[e.fn]++
	}
	kernels := slices.Collect(maps.Keys(totals))
	slices.SortFunc(kernels, func(a, b uintptr) int { return cmp.Compare(totals[b], totals[a]) })
	for _, fn := range kernels {
		t.Logf("%9.3f ms %4d calls %s", totals[fn], counts[fn], name(fn))
	}
}

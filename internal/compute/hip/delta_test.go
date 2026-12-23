//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"
)

// 将同一批交给两种线程布局。比较所有输出，再让解码路径消费最后的状态。
func TestDeltaPrefill(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	params := p.x + 12288*maxTokens*4
	x := make([]float32, 12288*maxTokens)
	coeff := make([]float32, 64*maxTokens)
	for i := range x {
		x[i] = float32(i%73-36) / 512
	}
	for i := range coeff {
		coeff[i] = float32(64+i%63) / 128
	}
	if err := p.writeInput(p.x, x); err != nil {
		t.Fatal(err)
	}
	if err := p.writeInput(params, coeff); err != nil {
		t.Fatal(err)
	}
	for _, n := range []uint32{9, 17, 128, 255, 256, 257, maxTokens} {
		run := func(layer int) []float32 {
			launch := func() {
				var err error
				if layer == 0 {
					err = p.launchDelta(p.delta, 4096, 32, layer, true, p.x, p.y, params, n)
				} else {
					err = p.runDelta(layer, true, p.x, p.y, params, n)
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			launch()
			y := make([]float32, 4096*(n+1))
			if err := p.readOutput(p.y, y[:n*4096]); err != nil {
				t.Fatal(err)
			}
			if err := p.runDelta(layer, false, p.x, p.y, params, 1); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(p.y, y[n*4096:]); err != nil {
				t.Fatal(err)
			}
			if os.Getenv("PERCH_PROFILE_DELTA") == "1" && (n == 128 || n == 256) {
				var durations []time.Duration
				for range 7 {
					start := time.Now()
					for range 30 {
						launch()
					}
					if err := p.check("delta sync", p.mapped.sync(0)); err != nil {
						t.Fatal(err)
					}
					durations = append(durations, time.Since(start))
				}
				slices.Sort(durations)
				t.Logf("tokens=%d lanes=%d 30 calls=%v", n, []int{32, 8}[layer], durations[3])
			}
			return y
		}
		if !slices.Equal(run(0), run(1)) {
			t.Fatalf("delta mismatch n=%d", n)
		}
	}
}

// 同一组 FP32 输入，分别核对整批输出、最终状态和下一步解码。
// 长序列中交替使用快慢衰减，避免仅测试接近零的状态。
func TestGDNFMA(t *testing.T) {
	if os.Getenv("PERCH_TEST_GDN") != "1" {
		t.Skip("run scripts/test-prefill --gdn")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(err)
	defer p.Close()
	check(p.EnableGDNFMA())
	params := p.x + 12288*maxTokens*4
	x := make([]float32, 12288*maxTokens)
	coeff := make([]float32, 64*maxTokens)
	rng := rand.New(rand.NewPCG(41, 73))
	for i := range x {
		x[i] = (rng.Float32() - 0.5) * 0.25
	}
	for i := range coeff {
		coeff[i] = rng.Float32()
		if i%64 < 32 {
			coeff[i] = 0.8 + 0.199*coeff[i]
		}
	}
	check(p.writeInput(p.x, x))
	check(p.writeInput(params, coeff))
	lds := p.deltaLDS
	compareLDS := os.Getenv("PERCH_COMPARE_GDN_LDS") == "1"
	if compareLDS && (lds == 0 || p.deltaFMA2 == 0) {
		t.Fatal("rebuild GDN kernels")
	}
	for _, n := range []uint32{511, 512, 513, 514, 515, 516, 4092, 4095, 4096} {
		run := func(fused bool) []float32 {
			p.gdnFMA = fused
			check(p.runDelta(0, true, p.x, p.y, params, n))
			out := make([]float32, n*4096+stateBytes/4+4096)
			check(p.readOutput(p.y, out[:n*4096]))
			check(p.readOutput(p.state, out[n*4096:n*4096+stateBytes/4]))
			check(p.runDelta(0, false, p.x, p.y, params, 1))
			check(p.readOutput(p.y, out[len(out)-4096:]))
			return out
		}
		ref, got := run(false), run(true)
		if compareLDS && n >= 512 {
			// 先核对清空状态的输出、状态和下一步解码，再从非零状态续算。
			continued := func() []float32 {
				check(p.runDelta(0, false, p.x, p.y, params, n))
				out := make([]float32, n*4096+stateBytes/4)
				check(p.readOutput(p.y, out[:n*4096]))
				check(p.readOutput(p.state, out[n*4096:]))
				return out
			}
			equal := func(phase string, a, b []float32) {
				for i, v := range a {
					if math.Float32bits(v) != math.Float32bits(b[i]) {
						t.Fatalf("GDN LDS %s n=%d at %d: %g vs %g", phase, n, i, v, b[i])
					}
				}
			}
			next := continued()
			p.deltaLDS = 0
			equal("reset", got, run(true))
			equal("continue", next, continued())
			p.deltaLDS = lds
		}
		bounds := []int{0, int(n) * 4096, len(ref) - 4096, len(ref)}
		for j, name := range []string{"output", "state", "decode"} {
			var diff, norm float64
			for k := bounds[j]; k < bounds[j+1]; k++ {
				v := float64(ref[k])
				d := float64(got[k]) - v
				diff += d * d
				norm += v * v
			}
			rel := math.Sqrt(diff / norm)
			if !(rel < 1e-5) || n < 512 && diff != 0 {
				t.Fatalf("n=%d %s relative L2=%g", n, name, rel)
			}
			t.Logf("n=%d %s relative L2=%g", n, name, rel)
		}
	}

	// 整模共有 30 层 GDN。对照组和融合组轮换，同步后才停止计时。
	for round := 0; round <= 7; round++ {
		for _, path := range []int{round % 2, 1 - round%2} {
			p.gdnFMA = compareLDS || path == 1
			p.deltaLDS = lds
			if compareLDS && path == 0 {
				p.deltaLDS = 0
			}
			start := time.Now()
			for layer := range 30 {
				check(p.runDelta(layer, true, p.x, p.y, params, maxTokens))
			}
			check(p.check("GDN sync", p.mapped.sync(0)))
			if round > 0 {
				fmt.Printf("GDN,%d,%d,%.3f\n", path, round, time.Since(start).Seconds()*1000)
			}
		}
	}
}

// Compare all three banks, including the saved state after a continuation.
func TestDelta27Three(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" && os.Getenv("PERCH_QWEN38_GGUF") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.gdn27.triple == 0 || p.gdn27.tripleRows8 == 0 {
		t.Fatal("rebuild quant.hsaco with both delta27_three kernels")
	}
	const n = 4096 // Exercise the unrolled loop and a partial tail.
	x := make([]float32, n*gdnChannels)
	params := make([]float32, n*gdnHeads*2)
	for i := range x {
		x[i] = float32(i%97-48) / 512
	}
	for i := range params {
		params[i] = float32(64+i%61) / 128
	}
	coeff := p.x + uintptr(len(x)*4)
	if err := p.writeInput(p.x, x); err != nil {
		t.Fatal(err)
	}
	if err := p.writeInput(coeff, params); err != nil {
		t.Fatal(err)
	}
	launch := func(fn uintptr, waves uint32, reset uintptr) {
		if err := p.decodeKernel(fn, waves, p.scratch, p.x, p.y, reset, coeff, n); err != nil {
			t.Fatal(err)
		}
	}
	run := func(fn uintptr, waves uint32) []float32 {
		y := make([]float32, n*gdnValues+gdnMatrix)
		for _, reset := range []uintptr{1, 0} {
			launch(fn, waves, reset)
		}
		if err := p.readOutput(p.y, y[:n*gdnValues]); err != nil {
			t.Fatal(err)
		}
		if err := p.readOutput(p.scratch, y[n*gdnValues:]); err != nil {
			t.Fatal(err)
		}
		return y
	}
	want := run(p.gdn27.delta, gdnValues/4)
	paths := [...]struct {
		rows uint32
		fn   uintptr
	}{{4, p.gdn27.triple}, {8, p.gdn27.tripleRows8}}
	for _, tc := range paths {
		got := run(tc.fn, gdnValues/(3*tc.rows))
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("%d rows: output/state[%d] = %g, want %g", tc.rows, i, v, want[i])
			}
		}
	}
	// Alternate launch order and synchronize once per group of three layers.
	var times [2][]time.Duration
	for round := range 10 {
		for _, i := range []int{round % 2, 1 - round%2} {
			tc := paths[i]
			start := time.Now()
			for range 3 {
				launch(tc.fn, gdnValues/(3*tc.rows), 1)
			}
			if err := p.readOutput(p.y, x[:1]); err != nil {
				t.Fatal(err)
			}
			if round > 0 {
				times[i] = append(times[i], time.Since(start)/3)
			}
		}
	}
	for i, ts := range times {
		slices.Sort(ts)
		t.Logf("%d tokens, %d rows/wave, median %v per layer", n, paths[i].rows, ts[len(ts)/2])
	}
}

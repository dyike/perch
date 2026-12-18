//go:build hip && linux && amd64

package hip

import (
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
					err = p.launchDelta(p.delta, 4096, layer, true, p.x, p.y, params, n)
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

//go:build hip && linux && amd64

package hip

import (
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/dyike/perch/internal/model/qwen4"
)

// Compare the draft's final query with the final row of full attention.
// Build real FP16 history incrementally, including an unaligned tail.
func TestDense27LastQuery(t *testing.T) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	if path == "" {
		t.Skip("set PERCH_QWEN38_GGUF")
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
	chunks := []int{128, 513}
	if history := os.Getenv("PERCH_DENSE_HISTORY"); history != "" {
		batches := 8
		if history == "128k" {
			batches = 32
		}
		chunks = nil
		for range batches {
			chunks = append(chunks, 4096)
		}
		chunks = append(chunks, 325)
	}
	capacity := 0
	for _, n := range chunks {
		capacity += n
	}
	weights, err := w.Attention(63, capacity)
	check(err)
	a, err := p.NewDenseAttention(weights)
	check(err)
	x, y := make([]float32, 4096*denseWidth), make([]float32, 4096*denseWidth)
	last := make([]float32, denseWidth)
	// A numerically correct fallback must not silently pass the fast-path test.
	launch := p.launch
	flashRows := 0
	p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
		if fn == p.attn27.flash {
			if gy != 4 || gx%6 != 0 {
				t.Fatalf("unexpected KV grid %d x %d", gx, gy)
			}
			flashRows += int(gx / 6 * 16)
		}
		return launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra)
	}
	defer func() { p.launch = launch }()
	past := 0
	for _, n := range chunks {
		size := n * denseWidth
		for i := range x[:size] {
			x[i] = float32(((i+past)*71+i/23)%503-251) / 128
		}
		flashRows = 0
		start := time.Now()
		check(a.Forward(past == 0, x[:size], y[:size]))
		elapsed := time.Since(start)
		want := n &^ 15
		if past+want < 256 || past+want > 131072 {
			want = 0
		}
		if flashRows != want {
			t.Fatalf("past=%d n=%d flash rows=%d want %d", past, n, flashRows, want)
		}
		a.pos = past
		check(p.writeInput(p.x, x[:size]))
		check(a.runQueries(past == 0, n, true))
		check(p.readOutput(p.x, last))
		var diff, norm float64
		for i, v := range y[size-denseWidth : size] {
			d := float64(v - last[i])
			diff += d * d
			norm += float64(v) * float64(v)
		}
		rel := math.Sqrt(diff / norm)
		t.Logf("past=%d n=%d full=%v last query relative L2=%.6g", past, n, elapsed, rel)
		if !(rel < 0.005) {
			t.Fatal("final query mismatch")
		}
		past += n
		a.pos = past
	}
}

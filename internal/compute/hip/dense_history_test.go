//go:build hip && linux && amd64

package hip

import (
	"math"
	"os"
	"slices"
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
	if p.attn27.flashSingle == 0 || p.attn27.packVSingle == 0 {
		t.Fatal("missing single KV head kernels")
	}
	chunks := []int{128, 1040, 513}
	if history := os.Getenv("PERCH_DENSE_HISTORY"); history != "" {
		batches := 8
		if history == "128k" {
			batches = 32
		} else if history == "256k" {
			batches = 64
		}
		chunks = nil
		for range batches {
			chunks = append(chunks, 4096)
		}
		if batches < 64 {
			chunks = append(chunks, 325)
		}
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
	usedSingle, usedTrio := false, false
	p.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args *unsafe.Pointer, extra uintptr) int32 {
		if fn == p.attn27.splitTrio {
			usedTrio = true
		}
		if fn == p.attn27.flash || fn == p.attn27.flashPair || fn == p.attn27.flashSingle {
			heads := uint32(4)
			if fn == p.attn27.flashPair {
				heads = 2
			}
			waves := uint32(1)
			if fn == p.attn27.flashSingle {
				usedSingle = true
				heads, waves = 1, 2
			}
			if gy != heads || bx != waves*32 || gx*waves%6 != 0 {
				t.Fatalf("unexpected KV grid %d x %d", gx, gy)
			}
			flashRows += int(gx * waves / 6 * 16 * gy / 4)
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
		flashRows, usedSingle = 0, false
		start := time.Now()
		check(a.Forward(past == 0, x[:size], y[:size]))
		elapsed := time.Since(start)
		want := n &^ 15
		if past+want < 256 {
			want = 0
		}
		if usedSingle != (want >= 1024) {
			t.Fatalf("past=%d n=%d single KV=%t", past, n, usedSingle)
		}
		if flashRows != want {
			t.Fatalf("past=%d n=%d flash rows=%d want %d", past, n, flashRows, want)
		}
		// Force two passes on a short history so we can compare every
		// projected row (including both halves of the gate) bit for bit.
		if past+want >= 256 && past <= 4096 {
			ref := slices.Clone(y[:size])
			full, single := p.attn27.flash, p.attn27.flashSingle
			p.attn27.flashSingle = 0
			a.pos = past
			p.attn27.flash = 0
			flashRows = 0
			check(a.Forward(past == 0, x[:size], y[:size]))
			p.attn27.flash, p.attn27.flashSingle = full, single
			if flashRows != want || !slices.Equal(ref, y[:size]) {
				t.Fatalf("paired flash mismatch past=%d rows=%d", past, n)
			}
		}
		a.pos = past
		check(p.writeInput(p.x, x[:size]))
		check(a.runQueries(past == 0, n, true))
		check(p.readOutput(p.x, last))
		// Reference retains the entire Q projection and rotates every Q.
		// The final projection panel must match it exactly.
		if n >= 256 && (past == 0 || n < 4096) {
			keysOnly := p.attn27.rotateKeys
			if keysOnly == 0 {
				t.Fatal("missing dense key RoPE")
			}
			p.attn27.rotateKeys = 0
			check(p.writeInput(p.x, x[:size]))
			check(a.runQueries(past == 0, n, true))
			ref := make([]float32, denseWidth)
			check(p.readOutput(p.x, ref))
			p.attn27.rotateKeys = keysOnly
			if !slices.Equal(ref, last) {
				t.Fatalf("last Q panel differs past=%d rows=%d", past, n)
			}
		}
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
		// Replay new rows with the original split kernel and the shared
		// KV kernel. Each run rewrites the same keys and values.
		if past == 4096 || past == 32768 || past == 131072 {
			trio := p.attn27.splitTrio
			if trio == 0 {
				t.Fatal("missing three-head split")
			}
			// Advance by the replayed rows to cover uneven segment lengths.
			prefix := past
			for _, batch := range []int{1, 2, 3, 4, 8} {
				replay := func(fn uintptr) []float32 {
					p.attn27.splitTrio = fn
					usedTrio = false
					a.pos = prefix
					dst := make([]float32, batch*denseWidth)
					check(a.Forward(false, x[size-len(dst):size], dst))
					if usedTrio != (fn != 0) {
						t.Fatalf("unexpected split dispatch past=%d rows=%d trio=%t", prefix, batch, usedTrio)
					}
					return dst
				}
				if !slices.Equal(replay(0), replay(trio)) {
					t.Fatalf("split KV differs at %d rows=%d", prefix, batch)
				}
				prefix += batch
			}
		}
		a.pos = past
	}
}

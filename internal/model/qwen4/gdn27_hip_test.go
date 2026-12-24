//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// A scalar recurrence with independent CPU dequantization and FP64 dot sums.
func gdn48Reference(w compute.DenseGDNWeights, x []float32, activate func(float32) float32) (y, state, history []float32) {
	floats := func(b []byte) []float32 { v := make([]float32, len(b)/4); unpack(f32, b, v); return v }
	conv, normW, a, dt := floats(w.Conv), floats(w.Norm), floats(w.A), floats(w.DT)
	state = make([]float32, 48*128*128)
	var past vector
	for len(x) > 0 {
		input := x[:w.QKV.Cols]
		x = x[w.QKV.Cols:]
		qkv := convolve(&past, denseReference(w.QKV, input), conv, 1)
		gate := denseReference(w.Gate, input)
		alpha, beta := denseReference(w.Alpha, input), denseReference(w.Beta, input)
		for j := 0; j < 4096; j += 128 {
			norm(qkv[j:j+128], nil)
		}
		out := make([]float32, 6144)
		for h := range 48 {
			start := h % 16 * 128
			q, k := qkv[start:start+128], qkv[2048+start:2048+start+128]
			z := float64(alpha[h] + dt[h])
			decay := float32(math.Exp(float64(a[h]) * (max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))))
			write := sigmoid(beta[h])
			for j := h * 128; j < (h+1)*128; j++ {
				row := state[j*128 : (j+1)*128]
				for i := range row {
					row[i] *= decay
				}
				change := (qkv[4096+j] - dot(row, k)) * write
				for i := range row {
					row[i] += change * k[i]
				}
				out[j] = dot(row, q) / float32(math.Sqrt(128))
			}
			norm(out[h*128:(h+1)*128], normW)
		}
		for i := range out {
			out[i] *= activate(gate[i])
		}
		y = append(y, denseReference(w.Out, out)...)
	}
	return y, state, past
}

func TestDense27GDN(t *testing.T) {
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
	w, err := OpenDense27(path)
	check(err)
	defer w.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	const width = 5120
	x := make([]float32, 17*width)
	for i := range x {
		x[i] = float32((i*71+i/23)%503-251) / 128
	}
	var layers []*hip.DenseGDN
	var ffns []compute.ExpertFFN
	for b := 0; b <= 64; b++ {
		f, err := w.GDN(b)
		if b%4 == 3 || b == 64 {
			if err == nil {
				t.Fatalf("unexpected GDN %d", b)
			}
			continue
		}
		check(err)
		g, err := p.NewDenseGDN(f)
		check(err)
		layers = append(layers, g)
		ffn, err := w.FFN(b)
		check(err)
		ffns = append(ffns, ffn)
		if b == 0 {
			const count = 5
			input := x[:count*width]
			got := make([]float32, len(input))
			if g.Forward(false, input, got) == nil {
				t.Fatal("continued uninitialized state")
			}
			check(g.Forward(true, input, got))
			want, s, h := gdn48Reference(f, input, silu)
			matrix, hist := make([]float32, len(s)), make([]float32, len(h))
			check(g.ReadState(matrix, hist))
			compare := func(name string, got, want []float32) {
				var d, n float64
				for i, v := range got {
					diff := float64(v - want[i])
					d += diff * diff
					n += float64(want[i]) * float64(want[i])
				}
				rel := math.Sqrt(d / n)
				t.Logf("%s relative L2 %.3g", name, rel)
				if !(rel < 2e-5) {
					t.Fatalf("%s mismatch", name)
				}
			}
			for i := range count {
				compare(fmt.Sprintf("token %d", i), got[i*width:(i+1)*width], want[i*width:(i+1)*width])
			}
			compare("state", matrix, s)
			compare("history", hist, h)
			// Exercise a split after the convolution window, including a nonzero history.
			check(g.Forward(true, input[:3*width], got[:3*width]))
			check(g.Forward(false, input[3*width:], got[3*width:]))
			check(g.ReadState(matrix, hist))
			compare("continued state", matrix, s)
			compare("continued output", got, want)

			raw := slices.Clone(input[:width])
			before, after := make([]float32, width), make([]float32, width)
			unpack(f32, f.Before, before)
			unpack(f32, f.After, after)
			norm(raw, before)
			delta, _, _ := gdn48Reference(f, raw, silu)
			for i := range delta {
				delta[i] += input[i]
			}
			post := slices.Clone(delta)
			norm(post, after)
			gate, up := denseReference(ffn.Gate, post), denseReference(ffn.Up, post)
			for i := range gate {
				gate[i] = silu(gate[i]) * up[i]
			}
			update := denseReference(ffn.Down, gate)
			for i := range delta {
				delta[i] += update[i]
			}
			check(g.Block(true, ffn, input[:width], got[:width]))
			compare("complete block", got[:width], delta)
		}
	}
	if len(layers) != 48 {
		t.Fatal(len(layers))
	}
	for i, g := range layers {
		got := make([]float32, len(x))
		ref := make([]float32, len(x))
		check(g.Forward(true, x, ref))
		for j := range 17 {
			check(g.Forward(j == 0, x[j*width:(j+1)*width], got[j*width:(j+1)*width]))
		}
		if !slices.Equal(ref, got) {
			t.Fatalf("layer %d different serial output", i)
		}
	}
	// Check the same first three blocks chained in place under mapped I/O.
	check(p.SetMapped(true))
	batch := slices.Clone(x)
	serial := slices.Clone(x)
	for i, g := range layers[:3] {
		check(g.Block(true, ffns[i], batch, batch))
		for j := range 17 {
			row := serial[j*width : (j+1)*width]
			check(g.Block(j == 0, ffns[i], row, row))
		}
		if !slices.Equal(batch, serial) {
			t.Fatalf("chained block %d differs", i)
		}
	}
	check(p.SetMapped(false))
	for _, n := range []int{1, 2, 5, 8} {
		out := make([]float32, n*width*len(layers))
		var want []float32
		for run := range 6 {
			for i := range 2 {
				p.DisableShortMM = (run+i)%2 == 0
				start := time.Now()
				for j, g := range layers {
					check(g.Block(true, ffns[j], x[:n*width], out[j*n*width:(j+1)*n*width]))
				}
				ms := float64(time.Since(start)) / 1e6
				if want == nil {
					want = slices.Clone(out)
				} else if !slices.Equal(out, want) {
					t.Fatalf("block outputs differ, n=%d", n)
				}
				fmt.Printf("GDN27,%d,%d,%t,%.3f\n", n, run, !p.DisableShortMM, ms)
			}
		}
	}
}

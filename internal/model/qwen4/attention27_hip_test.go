//go:build hip && linux && amd64

package qwen4

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// Keep the reference KV in FP32 to measure the cost of cache rounding too.
func dense27AttentionReference(w compute.DenseAttentionWeights, x []float32) []float32 {
	scales := make([]float32, 512)
	unpack(f32, w.Norm, scales)
	var keys, values [][]float32
	var result []float32
	for len(x) > 0 {
		row := x[:5120]
		x = x[5120:]
		q, k, v := denseReference(w.Q, row), denseReference(w.K, row), denseReference(w.V, row)
		pos := len(keys)
		for i := 0; i < len(k); i += 256 {
			rotate(k[i:i+256], scales[256:], pos)
		}
		keys = append(keys, k)
		values = append(values, v)
		out := make([]float32, 6144)
		for h := range 24 {
			query := q[h*512 : h*512+256]
			rotate(query, scales[:256], pos)
			off := h / 6 * 256
			scores := make([]float32, pos+1)
			for j, key := range keys {
				scores[j] = dot(query, key[off:off+256]) / 16
			}
			softmax(scores)
			for d := range 256 {
				var sum float32
				for j, s := range scores {
					sum += s * values[j][off+d]
				}
				out[h*256+d] = sum * sigmoid(q[h*512+256+d])
			}
		}
		result = append(result, denseReference(w.Out, out)...)
	}
	return result
}

func TestDense27Attention(t *testing.T) {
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
	x := make([]float32, 69*width)
	for i := range x {
		x[i] = float32((i*71+i/23)%503-251) / 128
	}
	compare := func(got, want []float32, tol float64) {
		t.Helper()
		var d, s float64
		for i, v := range want {
			diff := float64(v - got[i])
			d += diff * diff
			s += float64(v) * float64(v)
		}
		rel := math.Sqrt(d / s)
		t.Logf("relative L2 %.4g", rel)
		if !(rel < tol) {
			t.Fatal("attention mismatch")
		}
	}
	for b := 0; b <= 64; b++ {
		weights, err := w.Attention(b, 69)
		if b%4 != 3 {
			if err == nil {
				t.Fatal("unexpected attention layer", b)
			}
			continue
		}
		check(err)
		a, err := p.NewDenseAttention(weights)
		check(err)
		y := make([]float32, len(x))
		if a.Forward(false, x, y) == nil {
			t.Fatal("continued uninitialized cache")
		}
		if b == 3 {
			check(a.Forward(true, x, y))
			if a.Forward(false, x[:width], y[:width]) == nil {
				t.Fatal("exceeded cache capacity")
			}
			ref := dense27AttentionReference(weights, x[:5*width])
			for i := range 5 {
				compare(y[i*width:(i+1)*width], ref[i*width:(i+1)*width], 0.002)
			}
			z := make([]float32, len(y))
			check(a.Forward(true, x[:64*width], z[:64*width]))
			check(a.Forward(false, x[64*width:], z[64*width:]))
			compare(z[64*width:], y[64*width:], 2e-5)
		}
		f, err := w.FFN(b)
		check(err)
		batch := x[:5*width]
		check(a.Block(true, f, batch, y[:len(batch)]))
		serial := slices.Clone(batch)
		for i := 0; i < len(serial); i += width {
			row := serial[i : i+width]
			check(a.Block(i == 0, f, row, row))
		}
		if !slices.Equal(serial, y[:len(batch)]) {
			t.Log("layer", b)
			compare(serial, y[:len(batch)], 2e-5)
		}
	}
}

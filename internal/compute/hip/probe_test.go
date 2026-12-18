//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

// 用同一份舍入输入，在 GPU 上逐行对照原有反量化乘加与整数点积。
func TestIntegerProjection(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-precision")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	rng := rand.New(rand.NewSource(56))
	for _, kind := range []int{8, 14} {
		rows, block, size, scale := 36, 32, 34, 0
		if kind == 14 {
			rows, block, size, scale = 32768, 256, 210, 208
		}
		w := compute.PackedMatrix{Kind: kind, Rows: rows, Cols: 512}
		w.Data = make([]byte, rows*w.Cols/block*size)
		rng.Read(w.Data)
		for j := scale; j < len(w.Data); j += size {
			binary.LittleEndian.PutUint16(w.Data[j:], uint16(0x0800+rng.Intn(1024)))
		}
		if err := p.PreparePacked(w.Data); err != nil {
			t.Fatal(err)
		}
		counts := []int{1, 2, 7, 8}
		if kind == 8 {
			counts = append(counts, 9, 12, 15, 16, 65, 128, 256)
		}
		for _, n := range counts {
			x := make([]float32, n*w.Cols)
			for i := 32; i < len(x); i++ {
				x[i] = rng.Float32()*2 - 1
			}
			ref, out := make([]float32, n*rows), make([]float32, n*rows)
			p.Probe = ProbeHead | ProbeDense | ProbeWide
			if err := p.Dense(w, x, ref); err != nil {
				t.Fatal(err)
			}
			p.Probe |= ProbeInteger | ProbeFour
			if err := p.Dense(w, x, out); err != nil {
				t.Fatal(err)
			}
			if kind == 8 && n >= 4 {
				if p.fourInt8 == 0 || p.tileInt8 == 0 {
					t.Fatal("missing grouped projection kernels")
				}
				single := make([]float32, len(out))
				p.Probe &^= ProbeFour
				if err := p.Dense(w, x, single); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(single, out) {
					t.Fatal("weight sharing changed scores")
				}
			}
			var peak float64
			for i, v := range out {
				peak = max(peak, math.Abs(float64(v-ref[i])))
			}
			t.Logf("kind=%d n=%d max_abs=%g", kind, n, peak)
			if !(peak < 0.0001) {
				t.Fatal("integer projection differs")
			}
		}
	}
}

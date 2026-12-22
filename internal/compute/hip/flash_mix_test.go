//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// Rotate sixteen mixer weights to keep the comparison larger than cache.
// The final four floats for each input are raw injection coefficients.
func TestFlashNextMixDown(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	fast := p.flashMixDown
	if fast == 0 {
		t.Fatal("missing flash_mix_down")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewPCG(47, 32))
	matrix := func(kind, rows, cols int) compute.PackedMatrix {
		size := rows * cols * 4
		if kind == 8 {
			size = rows * cols / 32 * 34
		}
		data := make([]byte, size)
		if kind == 8 {
			for i := range data {
				data[i] = byte(rng.Uint32())
				if i%34 == 1 {
					data[i] = byte(8 + rng.IntN(10))
				}
			}
		} else {
			for i := 0; i < size; i += 4 {
				binary.LittleEndian.PutUint32(data[i:], math.Float32bits((rng.Float32()-0.5)/64))
			}
		}
		check(p.PreparePacked(data))
		return compute.PackedMatrix{Kind: kind, Rows: rows, Cols: cols, Data: data}
	}
	const count = 16
	var layers [count]compute.FlashNextMixer
	for i := range layers {
		layers[i] = compute.FlashNextMixer{Down: matrix(8, 320, 10240), Up: matrix(8, 10240, 320), Inject: matrix(0, 4, 10240)}
	}
	x := make([]float32, 4*10240)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))
	for n := 1; n <= 4; n++ {
		var samples [2][]time.Duration
		var ref []float32
		out := make([]float32, count*n*2564)
		for round := range 8 {
			for _, path := range []int{round % 2, 1 - round%2} {
				p.flashMixDown = []uintptr{0, fast}[path]
				start := time.Now()
				for i, m := range layers {
					dst := p.y + uintptr(i*n*2564*4)
					check(p.runFlashMixer(m.Down, m.Up, m.Inject, p.x, dst, dst+uintptr(n*2560*4), n))
				}
				check(p.readOutput(p.y, out[:1]))
				if round > 0 {
					samples[path] = append(samples[path], time.Since(start)/count)
				}
				if round != 0 {
					continue
				}
				check(p.readOutput(p.y, out))
				if path == 0 {
					ref = slices.Clone(out)
					continue
				}
				for i, v := range out {
					if math.Float32bits(v) != math.Float32bits(ref[i]) {
						t.Fatalf("n=%d index=%d got %v want %v", n, i, v, ref[i])
					}
				}
			}
		}
		for _, v := range samples {
			slices.Sort(v)
		}
		t.Logf("n=%d original=%v fused=%v", n, samples[0][3], samples[1][3])
	}
}

//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"
)

func TestAttentionProfile(t *testing.T) {
	if os.Getenv("PERCH_ATTN_PROFILE") != "1" {
		t.Skip("use scripts/profile-attention")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	x := make([]float32, 256*8192+4096*1024)
	for i := range x {
		x[i] = float32((i*97+i/13)%211-105) / 128
	}
	check(p.writeInput(p.x, x))
	k := p.x + 256*8192*4
	v := k + 4096*512*4
	list := v + 4096*512*4
	a := make([]float32, 256*513)
	for i := range a {
		j := i % 513
		b := 2 * j
		if j == 512 {
			b = (3073 + i/513) / 4
		}
		a[i] = math.Float32frombits(uint32(b))
	}
	check(p.writeInput(list, a))

	for _, past := range []int{0, 1920, 3072} {
		sel := uintptr(0)
		if past == 3072 {
			sel = list
		}
		for _, n := range []int{64, 128, 256} {
			var ref []float32
			for j := range 2 {
				p.DisablePairedHeads = j == 0
				run := func() { check(p.causalRows(p.x, k, v, p.y, n, n+past, sel)) }
				run()
				got := make([]float32, n*4096)
				check(p.readOutput(p.y, got))
				if j == 0 {
					ref = got
				} else if !slices.Equal(got, ref) {
					t.Fatal("different attention", j, n, past)
				}
				var times []float64
				for range 3 {
					start := time.Now()
					for range 10 {
						run()
					}
					check(p.check("sync", p.mapped.sync(0)))
					times = append(times, time.Since(start).Seconds()*1000)
				}
				slices.Sort(times)
				fmt.Printf("ATTN,%d,%d,%d,%.3f\n", past, n, j, times[1])
			}
		}
	}
}

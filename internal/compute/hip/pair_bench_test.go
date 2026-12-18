//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

// 固定合成路由。让少数专家跨多个位置重复出现，同时保留很多不满 16 个位置的尾块。
func TestPairSpeed(t *testing.T) {
	if os.Getenv("PERCH_PROFILE_PAIR") != "1" {
		t.Skip("run scripts/profile-pair")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	p.HalfDown = true
	matrix := func(rows, cols, kind int) compute.PackedMatrix {
		buf := make([]byte, 256*rows*cols/256*(144+32*(kind-12)))
		for i := range buf {
			buf[i] = byte(i % 49)
		}
		return compute.PackedMatrix{Data: buf, Rows: rows, Cols: cols, Kind: kind}
	}
	f := compute.ExpertFFN{Gate: matrix(512, 2048, 12), Up: matrix(512, 2048, 12), Down: matrix(2048, 512, 13)}
	if _, ok, err := p.PrepareExperts([]compute.PackedMatrix{f.Gate, f.Up, f.Down}, 256); !ok || err != nil {
		t.Fatal(ok, err)
	}
	if err := p.writeInput(p.x, make([]float32, 256*2048)); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{64, 128, 256} {
		ids := make([]int, n*8)
		offset := 0
		for j, count := range []int{3, 6, 11, 17, 23, 33, 37, 41} {
			for i := range n {
				ids[8*i+j] = offset + i%count
			}
			offset += count
		}
		var plan downPlan
		if ok, err := p.pairedGate(f, ids, p.x, p.y, &plan); err != nil || !ok || plan.kernel == 0 {
			t.Fatal(ok, err)
		}
		bench := func(fn uintptr, groups uint32, src, dst uintptr) float64 {
			var all []float64
			args := [3]unsafe.Pointer{unsafe.Pointer(&plan.table), unsafe.Pointer(&src), unsafe.Pointer(&dst)}
			for run := range 8 {
				start := time.Now()
				for range 16 {
					if err := p.check("bench", p.launch(fn, groups, plan.tiles, 1, 32, 1, 1, 0, 0, &args[0], 0)); err != nil {
						t.Fatal(err)
					}
				}
				if err := p.check("sync", p.mapped.sync(0)); err != nil {
					t.Fatal(err)
				}
				if run > 0 {
					all = append(all, float64(time.Since(start))/16000)
				}
			}
			slices.Sort(all)
			return all[3]
		}
		gate := bench(p.pairHalf[0], 64, p.halfWorkspace, p.y)
		down := bench(plan.kernel, 128, p.y, p.y+workspace)
		fmt.Printf("PAIR,%d,%.3f,%.3f\n", n, gate, down)
	}
}

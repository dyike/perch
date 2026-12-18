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

// 比较打分和选块两个阶段。预热时检查每个可见块的分数及选块顺序。
func TestIndexBench(t *testing.T) {
	if os.Getenv("PERCH_INDEX_BENCH") != "1" {
		t.Skip("run scripts/test-context --index")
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
	if p.indexFour == 0 || p.indexPair == 0 || p.indexCached == 0 {
		t.Fatal("rebuild index kernels")
	}
	rng := rand.New(rand.NewPCG(17, 37))
	const n = 4096
	x := make([]float32, n*(512+128))
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))
	keys := p.x + n*512*4
	lists := p.y + n*4096*4
	// 在计时前读回结果。先写入 NaN，使漏写的有效分数和列表也能被发现。
	read := func(addr uintptr, size int, launch func()) []float32 {
		t.Helper()
		got := make([]float32, size)
		for i := range got {
			got[i] = float32(math.NaN())
		}
		check(p.writeInput(addr, got))
		launch()
		check(p.readOutput(addr, got))
		return got
	}
	for _, stride := range []int{1024, 2048, 4096} {
		past := stride*4 - n
		var ref, selected []float32
		for run := 0; run <= 5; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				score, groups, choose := p.indexFour, n*stride/4, p.indexSelect
				if path == 1 {
					score, groups, choose = p.indexPair, n*stride/32, p.indexCached
				}
				scores := func() { check(p.decodeKernel(score, uint32(groups), p.x, keys, p.y, uintptr(stride), uintptr(past))) }
				selectBlocks := func() { check(p.decodeKernel(choose, n, p.y, lists, uintptr(stride), uintptr(past))) }
				if run == 0 {
					got := read(p.y, n*stride, scores)
					blocks := read(lists, n*513, selectBlocks)
					if path == 0 {
						ref, selected = got, blocks
						continue
					}
					for row := range n {
						k := (past + row + 1) / 4
						if k <= 512 {
							continue
						}
						off := row * stride
						if !slices.Equal(ref[off:off+k], got[off:off+k]) {
							t.Fatal("scores", past, row)
						}
						off = row * 513
						if !slices.Equal(selected[off:off+513], blocks[off:off+513]) {
							t.Fatal("selection", past, row)
						}
					}
					continue
				}
				measure := func(stage string, launch func()) {
					const calls = 5
					start := time.Now()
					for range calls {
						launch()
					}
					check(p.check("sync", p.mapped.sync(0)))
					fmt.Printf("INDEX,%d,%s,%d,%d,%.3f\n", past, stage, path, run, float64(time.Since(start))/float64(time.Microsecond*calls))
				}
				measure("scores", scores)
				measure("selection", selectBlocks)
			}
		}
	}
}

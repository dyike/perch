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

func TestLongIndexBench(t *testing.T) {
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
	if p.indexRadix == 0 || p.indexNarrow == 0 {
		t.Fatal("missing index_radix")
	}
	rng := rand.New(rand.NewPCG(101, 57))
	data := make([]float32, 1<<24)
	for i := range data {
		data[i] = rng.Float32() * 32
	}
	check(p.writeInput(p.x, data))
	for _, end := range []int{16384, 32768, 65536, 131072, 262144, 524288, 1048576} {
		stride := end / 4
		for _, rows := range []int{1, 8, len(data) / stride} {
			var ref []float32
			for run := 0; run <= 5; run++ {
				for _, path := range []int{run % 2, 1 - run%2} {
					fn, threads := p.indexSelect, uint32(32)
					if rows >= 64 && stride <= 4096 {
						fn = p.indexCached
					}
					if path == 1 {
						fn, threads = p.indexRadix, 256
						if rows < 64 {
							fn, threads = p.indexNarrow, 1024
						}
					}
					start := time.Now()
					check(p.kernelThreads(fn, uint32(rows), threads, p.x, p.y, uintptr(stride), uintptr(end-rows)))
					check(p.check("sync", p.mapped.sync(0)))
					elapsed := time.Since(start)
					out := make([]float32, rows*513)
					check(p.readOutput(p.y, out))
					if ref == nil {
						ref = out
					} else if !slices.Equal(out, ref) {
						for j := range out {
							if out[j] != ref[j] {
								t.Fatalf("end=%d rows=%d row=%d block=%d got=%d want=%d", end, rows, j/513, j%513, math.Float32bits(out[j]), math.Float32bits(ref[j]))
							}
						}
					}
					check(p.writeInput(p.y, make([]float32, rows*513)))
					if run > 0 {
						fmt.Printf("INDEX,%d,top512_%d,%d,%d,%.3f\n", end-rows, rows, path, run, float64(elapsed)/1e3)
					}
				}
			}
		}
	}
}

// 相同数量的分数，历史键从 8 MiB 增长到 128 MiB，包含未对齐的末块。
func TestIndexTiles(t *testing.T) {
	if os.Getenv("PERCH_INDEX_BENCH") != "1" {
		t.Skip("run scripts/test-context --index")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	check(err)
	defer p.Close()
	if p.indexTiled == 0 || p.indexPair == 0 {
		t.Fatal("missing paired kernels")
	}
	rng := rand.New(rand.NewPCG(11, 17))
	data := make([]float32, 1024*512+262144*128)
	for i := range data {
		data[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, data))
	keys := p.x + 1024*512*4
	for _, stride := range []int{16384, 32768, 65536, 81920, 131072, 197024, 262144} {
		rows := (indexScoreBytes / (4 * stride)) &^ 1
		past := stride*4 - rows - 3
		var ref []float32
		for run := 0; run <= 5; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				start := time.Now()
				if path == 0 {
					check(p.decodeKernel(p.indexPair, uint32(rows*stride/32), p.x, keys, p.y, uintptr(stride), uintptr(past)))
				} else {
					check(p.tiledIndexScores(p.x, keys, p.y, stride, past, rows))
				}
				check(p.check("sync", p.mapped.sync(0)))
				elapsed := time.Since(start)
				if run > 0 {
					fmt.Printf("INDEX,%d,tile_%d,%d,%d,%.3f\n", past, rows, path, run, float64(elapsed)/1e3)
					continue
				}
				out := make([]float32, rows*stride)
				check(p.readOutput(p.y, out))
				if path == 0 {
					ref = out
					clear(data[:len(out)])
					check(p.writeInput(p.y, data[:len(out)]))
					continue
				}
				for i := range rows {
					off := i * stride
					end := off + (past+i+1)/4
					if !slices.Equal(out[off:end], ref[off:end]) {
						t.Fatalf("score mismatch at stride %d row %d", stride, i)
					}
				}
			}
		}
	}
}

// 长历史短批必须保留原打分的 FP32 加法顺序和同分时的选块顺序。
func TestDecodeIndex(t *testing.T) {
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
	if p.indexDecode == 0 {
		t.Fatal("rebuild decode index kernels")
	}
	check(p.EnableHalfKV())
	b := &p.banks[1]
	rng := rand.New(rand.NewPCG(92, 23))
	q := make([]float32, 16*512)
	for i := range q {
		q[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, q))
	// 先跨容量增长，再重写末块，模拟验证失败后从部分块继续。
	prev := 0
	for _, end := range []int{131072, 262144, 1048576} {
		b.rawBase = prev // 整块边界上没有未完成的原始键。
		check(p.growBank(b, prev, end))
		if b.decodeKeys == 0 {
			t.Fatal("missing packed keys")
		}
		stride := end / 4
		keys := make([]float32, (end-prev)*32)
		for i := range keys {
			keys[i] = float32(rng.IntN(2049)-1024) / 1024
		}
		check(p.writeInput(b.pooled()+uintptr(prev)*128, keys))
		check(p.packDecodeKeys(b, prev/4, stride))
		check(p.writeInput(b.pooled()+uintptr(stride-1)*512, keys[:128]))
		check(p.packDecodeKeys(b, stride-1, stride))
		prev = end
		for _, n := range []int{1, 2, 3, 4, 5, 6, 7, 8, 16} {
			past := end - n - n%4
			if n == 3 {
				past -= 156 // 最后一个 256 键分块和分数行都不满。
			}
			pitch := ((past+n)/4 + 31) &^ 31
			var ref, selected []float32
			for run := 0; run <= 5; run++ {
				for _, path := range []int{run % 2, 1 - run%2} {
					var packed uintptr
					if path == 1 {
						packed = b.decodeKeys
					}
					scores := p.scratch + indexListOffset - indexScoreBytes
					var got []float32
					if run == 0 {
						got = make([]float32, n*pitch)
						for j := range got {
							got[j] = float32(math.NaN())
						}
						check(p.writeInput(scores, got))
						check(p.writeInput(p.scratch+indexListOffset, got[:n*513]))
					}
					start := time.Now()
					list, e := p.selectIndexBlocks(p.x, b.pooled(), packed, past, n)
					check(e)
					check(p.check("sync decode index", p.mapped.sync(0)))
					if run > 0 {
						fmt.Printf("INDEX,%d,decode_%d,%d,%d,%.3f\n", past, n, path, run, float64(time.Since(start))/1e3)
						continue
					}
					check(p.readOutput(scores, got))
					blocks := make([]float32, n*513)
					check(p.readOutput(list, blocks))
					if path == 0 {
						ref, selected = got, blocks
						continue
					}
					for j := range n {
						lo := j * pitch
						hi := lo + (past+j+1)/4
						if !slices.Equal(got[lo:hi], ref[lo:hi]) {
							t.Fatalf("different scores end=%d n=%d row=%d", end, n, j)
						}
					}
					if !slices.Equal(selected, blocks) {
						t.Fatalf("different blocks end=%d n=%d", end, n)
					}
				}
			}
		}
	}
}

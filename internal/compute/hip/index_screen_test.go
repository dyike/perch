//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"
)

func TestIndexScreen(t *testing.T) {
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
	if p.screenScore == 0 {
		t.Fatal("rebuild index screen kernels")
	}
	rng := rand.New(rand.NewPCG(17, 233))
	const n = 4096
	q, k, scores, list := p.x, p.x+workspace, p.y, p.scratch+indexListOffset
	x := make([]float32, n*512)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	check(p.writeInput(q, x))
	keys := make([]float32, 262144*128)
	for i := range keys {
		keys[i] = float32(rng.IntN(2049)-1024) / 1024
	}
	check(p.writeInput(k, keys))
	for _, stride := range []int{16384, 32768, 65536, 131072, 197024, 262144} {
		rows := (indexScoreBytes / (4 * stride)) &^ 7
		past := stride*4 - rows - 3
		off := n - rows
		query := q + uintptr(off*512*4)
		var ref []float32
		for run := 0; run <= 5; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				start := time.Now()
				if path == 1 {
					check(p.prepareScreen(q, k, stride, (past+rows)/4, n))
					check(p.check("sync", p.mapped.sync(0)))
					if run > 0 {
						fmt.Printf("INDEX,%d,pack_%d,%d,%d,%.3f\n", past, rows, path, run, float64(time.Since(start))/1e3)
					}
				}
				start = time.Now()
				if path == 0 {
					check(p.tiledIndexScores(query, k, scores, stride, past, rows))
				} else {
					check(p.screenedScores(query, k, scores, stride, past, off, rows, n))
				}
				check(p.check("sync", p.mapped.sync(0)))
				scoreTime := time.Since(start)
				if path == 0 {
					check(p.kernelThreads(p.indexRadix, uint32(rows), 256, scores, list, uintptr(stride), uintptr(past)))
				} else {
					check(p.selectScreen(scores, list, stride, past, rows))
				}
				check(p.check("sync", p.mapped.sync(0)))
				if run > 0 {
					elapsed := time.Since(start)
					fmt.Printf("INDEX,%d,screen_%d,%d,%d,%.3f\n", past, rows, path, run, float64(scoreTime)/1e3)
					fmt.Printf("INDEX,%d,total_%d,%d,%d,%.3f\n", past, rows, path, run, float64(elapsed)/1e3)
				}
				out := make([]float32, rows*513)
				check(p.readOutput(list, out))
				check(p.writeInput(list, make([]float32, len(out))))
				if ref == nil {
					ref = out
				} else if !slices.Equal(out, ref) {
					for i := range out {
						if out[i] != ref[i] {
							t.Fatalf("mismatch stride=%d row=%d column=%d path=%d", stride, i/513, i%513, path)
						}
					}
				}
			}
		}
	}
	// 整个 4096 行批次，包含打包与分批选块。每个长度先核对所有行，再计时。
	ref, got := make([]float32, n*513), make([]float32, n*513)
	for _, end := range []int{32768, 65536, 126976, 262144, 1048576} {
		p.DisableIndexScreen = true
		addr, err := p.selectIndexBlocks(q, k, 0, end-n, n)
		check(err)
		check(p.readOutput(addr, ref))
		clear(got)
		check(p.writeInput(addr, got))
		p.DisableIndexScreen = false
		var times []time.Duration
		for run := range 12 {
			start := time.Now()
			addr, err := p.selectIndexBlocks(q, k, 0, end-n, n)
			check(err)
			check(p.check("sync", p.mapped.sync(0)))
			if run > 0 {
				times = append(times, time.Since(start))
				continue
			}
			check(p.readOutput(addr, got))
			for i, v := range ref {
				if got[i] != v {
					t.Fatalf("batch mismatch end=%d row=%d column=%d", end, i/513, i%513)
				}
			}
		}
		slices.Sort(times)
		t.Logf("selectIndexBlocks end=%d rows=%d median=%v", end, n, times[len(times)/2])
	}
}

// 强制候选表溢出、近似同分、键不满足 FP16 前提、跨分数区和不足八行的尾批。
func TestIndexScreenEdges(t *testing.T) {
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
	if p.screenScore == 0 {
		t.Fatal("missing screen")
	}
	const n = 2067
	// Cross both the new 2048-query limit at 8K and the score-buffer limit at 64K.
	for _, past := range []int{8192 - n, 65536 - 35} {
		t.Run(fmt.Sprintf("past-%d", past), func(t *testing.T) {
			checkScreenEdges(t, p, past, n)
		})
	}
}

func checkScreenEdges(t *testing.T, p *Packed, past, n int) {
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	q := make([]float32, n*512)
	k := make([]float32, ((past+n)/4+32)*128)
	rng := rand.New(rand.NewPCG(33, 54))
	for i := range k {
		k[i] = float32(rng.IntN(2048)-1024) / 2048
	}
	for i := range q {
		q[i] = 2*rng.Float32() - 1
	}
	for row := 0; row < 12; row++ {
		v := q[row*512 : (row+1)*512]
		clear(v)
		if row%3 == 1 {
			v[0] = 1
			v[1] = 0.0000001
		}
		if row%3 == 2 {
			v[26] = 70000
		}
	}
	for _, test := range []string{"random", "ties", "unrounded", "partial-overflow", "mixed", "band", "tiny", "saturated"} {
		if test == "ties" {
			for i := 0; i < len(k)/128; i++ {
				copy(k[i*128:], k[(i%8)*128:(i%8+1)*128])
			}
		} else if test == "unrounded" {
			k[0] = 0.1
		} else if test == "partial-overflow" {
			// 约四分之一的键同分入围，超过 2048 个。其余位置必须清除旧批次的高分。
			clear(k)
			for i := 3; i < len(k)/128; i += 4 {
				k[i*128] = 1
			}
			clear(q)
			for i := range n {
				q[i*512] = 1
			}
		} else if test == "mixed" {
			// 511 个直接入选，两个同编码分数竞争末位。后一个键精确分数更高。
			// 此时只有 513 个候选，必须走紧凑表且不能读取直接入选处的旧分数。
			clear(q)
			clear(k)
			for i := range n {
				q[i*512] = 1
			}
			k[0], k[128] = 1, 1+1.0/1024
			for i := 800; i < 800+511; i++ {
				k[i*128] = 2
			}
		} else if test == "band" || test == "tiny" || test == "saturated" {
			// 511 个确定命中，最后一名由大批同分键竞争。高分键放在后面，
			// 检查溢出回退、按位置打破同分以及直方图末桶饱和。
			clear(k)
			clear(q)
			for i := range n {
				q[i*512] = 1
			}
			scale := float32(1)
			if test == "tiny" {
				// 第一个桶下界必须为零，不能剪掉小于 2^-4 的非零分数。
				scale = 1.0 / 64
			} else if test == "saturated" {
				scale = 8192
				for i := range n {
					q[i*512] = 16
				}
			}
			for i := 0; i < len(k)/128; i++ {
				k[i*128] = scale
				if i >= 800 && i < 800+511 {
					k[i*128] = 2 * scale
				}
			}
		}
		check(p.writeInput(p.x, q))
		check(p.writeInput(p.y, k))
		var ref []float32
		for _, old := range []bool{true, false} {
			p.DisableIndexScreen = old
			if !old && (test == "partial-overflow" || test == "mixed" || test == "band") {
				stale := make([]float32, indexScoreBytes/2)
				// 确定入选位置若被误读为零会落选，淘汰位置若未清零会错误入选。
				if test == "partial-overflow" {
					for i := range stale {
						stale[i] = 100
					}
				}
				check(p.writeInput(p.halfWorkspace, stale))
			}
			list, e := p.selectIndexBlocks(p.x, p.y, 0, past, n)
			check(e)
			out := make([]float32, n*513)
			check(p.readOutput(list, out))
			if old {
				ref = slices.Clone(out)
			} else if !slices.Equal(out, ref) {
				for j := range out {
					if out[j] != ref[j] {
						t.Fatalf("%s row=%d col=%d", test, j/513, j%513)
					}
				}
			}
			clear(out)
			check(p.writeInput(list, out))
		}
	}
}

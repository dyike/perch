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

// 排序只用于构造 GPU 选块的独立参考答案；正式推理不读回分数。
func TestIndexSelection(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context")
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
	if p.indexCached == 0 || p.indexRadix == 0 || p.indexNarrow == 0 {
		t.Fatal("rebuild index kernels")
	}
	for _, past := range []int{2047, 2051, 4093, 8191, 16376, 32760, 65528, 131064, 1048568} {
		const rows = 8
		stride := max(4096, (past+rows)/4)
		scores := make([]float32, rows*stride)
		for i := range scores {
			if i/stride != 4 {
				scores[i] = float32((i*331+17)%751) / 37
			}
		}
		// 第 4 行全零，第 5、6 行分别有 512 和 513 个并列最高分。
		for j := range 513 {
			if j < 512 {
				scores[5*stride+j] = 64
			}
			scores[6*stride+j] = 64
		}
		check(p.writeInput(p.x, scores))
		for _, fn := range []uintptr{p.indexSelect, p.indexCached, p.indexRadix, p.indexNarrow} {
			if fn == p.indexCached && stride > 4096 {
				continue
			}
			out := make([]float32, rows*513)
			for j := range out {
				out[j] = float32(math.NaN())
			}
			check(p.writeInput(p.y, out))
			threads := uint32(32)
			if fn == p.indexRadix {
				threads = 256
			}
			if fn == p.indexNarrow {
				threads = 1024
			}
			check(p.kernelThreads(fn, rows, threads, p.x, p.y, uintptr(stride), uintptr(past)))
			check(p.readOutput(p.y, out))
			for i := range rows {
				complete := (past + i + 1) / 4
				if complete <= 512 {
					continue
				}
				want := make([]int, complete)
				for j := range want {
					want[j] = j
				}
				row := scores[i*stride:]
				slices.SortStableFunc(want, func(a, b int) int {
					if row[a] > row[b] {
						return -1
					}
					if row[a] < row[b] {
						return 1
					}
					return 0
				})
				want = want[:512]
				slices.Sort(want)
				want = append(want, complete)
				for j, v := range want {
					if got := int(math.Float32bits(out[i*513+j])); got != v {
						t.Fatalf("pos=%d selected[%d]=%d want %d", past+i, j, got, v)
					}
				}
			}
		}
	}
}

// 直接在设备上验证扩容的四个区段。末尾三个位置尚未组成完整的池化键。
func TestSequenceStorage(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context")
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
	check(p.UseSequences([]int{0, 1}, []int{0, 0}))
	a, b := p.active[0], p.active[1]
	if a.state == 0 || a.state == b.state {
		t.Fatal("aliased recurrent state")
	}
	k := &a.banks[1]
	check(p.growBank(k, 0, 255))
	if k.rows != 256 {
		t.Fatal("initial capacity", k.rows)
	}
	check(p.growBank(&b.banks[1], 0, 1))
	if b.banks[1].ptr == k.ptr {
		t.Fatal("aliased attention state")
	}
	const past = 255
	original := make([]float32, 256*bankStride)
	for i := range original {
		original[i] = float32(i + 1)
	}
	check(p.check("seed KV", p.upload(k.ptr, &original[0], uintptr(len(original)*4), hostToDevice)))
	check(p.growBank(k, past, 257))
	if k.rows != 512 {
		t.Fatal("grown capacity", k.rows)
	}
	got := make([]float32, k.rows*bankStride)
	check(p.check("check KV", p.download(&got[0], k.ptr, uintptr(len(got)*4), deviceToHost)))
	off := 0
	for _, stride := range []int{512, 512, 128, 32} {
		n := past * stride
		if stride == 32 {
			n = past / 4 * 128
		}
		if !slices.Equal(original[off*256:off*256+n], got[off*k.rows:off*k.rows+n]) {
			t.Fatalf("lost prefix at offset %d", off)
		}
		off += stride
	}
	// 跨过旧的 16K 边界，四个区段最后一个已提交元素都必须保留。
	check(p.growBank(k, past, 16384))
	check(p.shiftRaw(k, 8191, 4096))
	check(p.shiftRaw(k, 12287, 4096))
	ends := func() []uintptr {
		return []uintptr{k.ptr + 16384*512*4, k.ptr + uintptr(k.rows+16384)*512*4, k.raw() + uintptr(16384-k.rawBase)*512, k.pooled() + 16384*32*4}
	}
	for i, end := range ends() {
		check(p.writeInput(end-4, []float32{float32(i + 1)}))
	}
	check(p.growBank(k, 16384, 16385))
	if k.rows != 32768 {
		t.Fatal("extended capacity", k.rows)
	}
	check(p.shiftRaw(k, 16384, 4096))
	for i, end := range ends() {
		check(p.readOutput(end-4, got[:1]))
		if got[0] != float32(i+1) {
			t.Fatal("lost extended prefix", i, got[0])
		}
	}
	check(p.shiftRaw(k, 16377, 8))
	check(p.shiftRaw(k, 0, 1))
	if k.rawBase != 0 {
		t.Fatal("stale index window")
	}
	check(p.ReleaseSequence(0))
	if a.state != 0 || k.ptr != 0 || b.state == 0 || b.banks[1].ptr == 0 {
		t.Fatal("incorrect release")
	}
	check(p.ReleaseSequence(0))
	check(p.ReleaseSequence(1))
}

// 验证分段归并的浮点误差，并检查稀疏列表末尾不满四词的部分。
func TestVerifyAttention(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context")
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
	if p.verifyAttention == 0 || p.indexFour == 0 || p.indexPair == 0 {
		t.Fatal("rebuild attention kernels")
	}
	const rows = 8
	const capacity = 32768
	data := make([]float32, rows*8192+capacity*1024)
	rng := rand.New(rand.NewPCG(38, 77))
	for i := range data {
		data[i] = 4*rng.Float32() - 2
	}
	check(p.writeInput(p.x, data))
	keys := p.x + rows*8192*4
	values := keys + capacity*512*4
	list := values + capacity*512*4
	p.mixed = true
	for _, past := range []int{128, 2047, 4095, 16384 - rows, 16384, capacity - rows} {
		var sel uintptr
		if past+rows >= 2052 {
			sel = list
			indices := make([]float32, rows*513)
			for i := range rows {
				complete := (past + i + 1) / 4
				for j := range 512 {
					indices[i*513+j] = math.Float32frombits(uint32(j * complete / 512))
				}
				indices[i*513+512] = math.Float32frombits(uint32(complete))
			}
			check(p.writeInput(list, indices))
		}
		for n := 2; n <= rows; n++ {
			ref, got := make([]float32, n*4096), make([]float32, n*4096)
			check(p.attentionRowsFP32(p.x, keys, values, p.y, n, past+n, sel))
			check(p.readOutput(p.y, ref))
			p.verifyRows = uint32(n)
			check(p.causalRows(p.x, keys, values, p.y, n, past+n, sel))
			p.verifyRows = 0
			check(p.readOutput(p.y, got))
			var norm, diff float64
			for j, v := range ref {
				d := float64(v) - float64(got[j])
				diff += d * d
				norm += float64(v) * float64(v)
			}
			rel := math.Sqrt(diff / norm)
			if !(rel < 1e-5) {
				t.Fatalf("past=%d rows=%d error=%g", past, n, rel)
			}
			t.Logf("past=%d rows=%d error=%g", past, n, rel)
		}
	}
	// 逐分数比较，每组最后一至三个无效块不参与选块。
	for _, past := range []int{2048, 4093, capacity - rows} {
		const stride = capacity / 4
		ref, got := make([]float32, rows*stride), make([]float32, rows*stride)
		check(p.decodeKernel(p.indexScore, rows*stride, p.x, keys, p.y, stride, uintptr(past)))
		check(p.readOutput(p.y, ref))
		// past=4093 时，同一对查询的后一行刚好能多看到一个完整块。
		for _, path := range []struct {
			fn     uintptr
			scores int
		}{{p.indexFour, 4}, {p.indexPair, 32}} {
			for i := range got {
				got[i] = float32(math.NaN())
			}
			check(p.writeInput(p.y, got))
			check(p.decodeKernel(path.fn, uint32(rows*stride/path.scores), p.x, keys, p.y, stride, uintptr(past)))
			check(p.readOutput(p.y, got))
			for i := range rows {
				k := (past + i + 1) / 4
				if k > 512 && !slices.Equal(ref[i*stride:i*stride+k], got[i*stride:i*stride+k]) {
					t.Fatal("different index scores", past, i, path.scores)
				}
			}
		}
	}
}

// 选中窗口两端的块，检查高位块号没有折回到开头。选块表放在实际推理的偏移处。
func TestExtendedAttention(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context --extended")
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
	if p.compactExtended == 0 || p.compactFlash == 0 || p.flashSparse == 0 || p.flashSparse16 == 0 {
		t.Fatal("rebuild extended attention kernels")
	}
	p.mixed = true
	const maxRows = 4096
	q, k, v, list := p.x, p.x+workspace, p.y+workspace, p.scratch+indexListOffset
	rng := rand.New(rand.NewPCG(117, 23))
	fill := func(ptr uintptr, rows int) {
		data := make([]float32, 4096*512)
		for off := 0; off < rows; off += 4096 {
			for i := range data {
				data[i] = 2*rng.Float32() - 1
			}
			check(p.writeInput(ptr+uintptr(off*512*4), data[:min(4096, rows-off)*512]))
		}
	}
	fill(q, maxRows*16)
	fill(k, extendedFlashContext)
	fill(v, extendedFlashContext)
	hk, hv := p.x+3*workspace, p.y+3*workspace
	check(p.decodeKernel(p.storeKV16, extendedFlashContext*2, k, v, hk, hv))
	for _, end := range []int{4097, 4098, 4099, 16384, 16384 + 17, 32768, 65536, 131072} {
		n := 128
		// 只有末组的 1、2、3 个查询有效，并且最后一个历史块也不完整。
		if end < 4100 {
			n = 64 + end%4
		}
		if end == 32768 {
			n = maxRows
		}
		selection := make([]float32, n*513)
		for i := range n {
			blocks := (end - n + i + 1) / 4
			for j := range 512 {
				b := j
				if j >= 256 {
					b = blocks - 512 + j
				}
				selection[i*513+j] = math.Float32frombits(uint32(b))
			}
			selection[i*513+512] = math.Float32frombits(uint32(blocks))
		}
		check(p.writeInput(list, selection))
		ref, got := make([]float32, n*4096), make([]float32, n*4096)
		check(p.attentionRowsFP32(q, k, v, p.y, n, end, list))
		check(p.readOutput(p.y, ref))
		check(p.causalRows(q, k, v, p.y, n, end, list))
		check(p.readOutput(p.y, got))
		var diff, norm float64
		for i, x := range ref {
			d := float64(x - got[i])
			diff += d * d
			norm += float64(x * x)
		}
		rel := math.Sqrt(diff / norm)
		if !(rel < .001) {
			t.Fatalf("history=%d relative L2=%g", end, rel)
		}
		t.Logf("history=%d relative L2=%g", end, rel)
		p.halfKV = true
		check(p.causalRows(q, hk, hv, p.y, n, end, list))
		p.halfKV = false
		check(p.readOutput(p.y, got))
		diff = 0
		for i, x := range ref {
			d := float64(x - got[i])
			diff += d * d
		}
		if rel := math.Sqrt(diff / norm); !(rel < .001) {
			t.Fatalf("FP16 KV history=%d relative L2=%g", end, rel)
		}
		if end%4 == 0 && n%4 == 0 {
			// 保持查询、选块与精度相同，只改变物理布局。
			check(p.kernelThreads(p.transposeKV, uint32(end/4), 256, hk, hv, 0))
			check(p.kernelThreads(p.flashTiled, uint32(n/4*2), 256, q, hk, hv, p.y, uintptr(end-n), uintptr(n), list))
			check(p.kernelThreads(p.transposeKV, uint32(end/4), 256, hk, hv, 1))
			check(p.readOutput(p.y, ref))
			for i, v := range ref {
				if math.Float32bits(v) != math.Float32bits(got[i]) {
					t.Fatalf("tiled KV history=%d output word %d", end, i)
				}
			}
		}
	}
}

// 百万词元时，64 MiB 只能保存 64 行分数。第 65 行必须切换到新的工作批次，
// 且前 64 行选出的高位块号和尾部绝对位置都不能被覆盖。
func TestExtendedIndexBatches(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context --extended")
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
	const end = 1 << 20
	const n = 65
	q := make([]float32, n*512)
	for i := range q {
		q[i] = 1
	}
	keys := make([]float32, end/4*128)
	for i := range end / 4 {
		keys[i*128] = float32(i)
	}
	check(p.writeInput(p.x, q))
	check(p.writeInput(p.y, keys))
	ptr, err := p.selectIndexBlocks(p.x, p.y, 0, end-n, n)
	check(err)
	out := make([]float32, n*513)
	check(p.readOutput(ptr, out))
	for i := range n {
		complete := (end - n + i + 1) / 4
		for j := range 513 {
			if b := int(math.Float32bits(out[i*513+j])); b != complete-512+j {
				t.Fatalf("row %d block %d got %d want %d", i, j, b, complete-512+j)
			}
		}
	}
	// 实际分配一层百万位置的 FP16 KV，只填充命中的尾段。零查询的门控值
	// 是 0.5，常量 V 经归一化后仍为 1，输出应全部为 0.5。
	check(p.EnableHalfKV())
	bank := &p.banks[1]
	check(p.growBank(bank, 0, end))
	const tail = 2048 + 128
	ones := make([]float32, tail*512)
	for i := range ones {
		ones[i] = 1
	}
	check(p.writeInput(p.x, ones))
	k, v := bank.ptr, bank.ptr+bank.planeBytes()
	const start = (end - tail) * 512 * 2
	check(p.decodeKernel(p.storeKV16, tail*2, p.x, p.x, k+start, v+start))
	check(p.writeInput(p.x, make([]float32, n*8192)))
	p.mixed = true
	for _, rows := range []int{1, 8, n} {
		if rows == 8 {
			p.verifyRows = 8
		}
		check(p.causalRows(p.x, k, v, p.y, rows, end, ptr+uintptr((n-rows)*513*4)))
		got := make([]float32, rows*4096)
		check(p.readOutput(p.y, got))
		for i, x := range got {
			if !(math.Abs(float64(x)-.5) < 1e-5) {
				t.Fatalf("1M rows=%d value[%d]=%g", rows, i, x)
			}
		}
	}

}

func TestKVSize(t *testing.T) {
	for _, rows := range []int{2048, 16384, 131072, 1048576} {
		bank := attentionBank{rows: rows}
		full := bank.bytes()
		bank.half = true
		if full-bank.bytes() != uintptr(rows*2048) || bank.pooled()+uintptr(rows*32*4) != bank.bytes() {
			t.Fatal("bad FP16 layout", rows)
		}
		t.Logf("rows=%d fp32=%.2f MiB fp16=%.2f MiB decode keys=%.2f MiB", rows,
			float64(full*11)/(1<<20), float64(bank.bytes()*11)/(1<<20), float64(bank.decodeBytes()*11)/(1<<20))
	}
}

// 两行选块可能完全不重合，也可能完全相同。逐字比较表头、可见性、顺序及补齐位。
func TestLocalMasks(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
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
	if p.compactLocal == 0 {
		t.Fatal("rebuild compact_local")
	}
	const n = 4096
	rng := rand.New(rand.NewPCG(42, 96))
	for _, history := range []int{32768, 131072} {
		past := history - n
		sel := make([]float32, n*513)
		for row := range n {
			end := (past + row + 1) / 4
			for j := range 512 {
				block := j
				switch row / 2 % 4 {
				case 0:
					block += 512 * (row % 2)
				case 1:
					block = end - 512 + j
				case 2:
					block = j*end/512 + rng.IntN(end/512)
				}
				sel[row*513+j] = math.Float32frombits(uint32(block))
			}
			sel[row*513+512] = math.Float32frombits(uint32(end))
		}
		check(p.writeInput(p.x, sel))
		var ref []float32
		for _, local := range []bool{false, true} {
			var times []int64
			for run := 0; run < 6; run++ {
				start := time.Now()
				if local {
					check(p.kernelThreads(p.compactLocal, n/2, 256, p.x, p.y, uintptr(past)))
				} else {
					check(p.decodeKernel(p.maskClear, n*32768/(32*16), p.scratch))
					check(p.decodeKernel(p.maskExtended, n*16, p.scratch, p.x, uintptr(past)))
					check(p.decodeKernel(p.compactExtended, n/2, p.scratch, p.y, uintptr(past)))
				}
				check(p.check("sync", p.mapped.sync(0)))
				if run > 0 {
					times = append(times, time.Since(start).Microseconds())
				}
			}
			slices.Sort(times)
			t.Logf("history=%d local=%t median=%d us", history, local, times[2])
			got := make([]float32, n/2*1032)
			check(p.readOutput(p.y, got))
			if !local {
				ref = got
				check(p.writeInput(p.y, make([]float32, len(got))))
				continue
			}
			for i := 0; i < len(got); i += 1032 {
				end := i + 7 + int(math.Float32bits(ref[i]))
				if got[i] != ref[i] || !slices.Equal(got[i+4:end], ref[i+4:end]) {
					t.Fatalf("history=%d pair=%d", history, i/1032)
				}
			}
		}
	}
}

func TestSparseValueTraffic(t *testing.T) {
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
	p.mixed, p.halfKV = true, true
	if p.flashSparse16 == 0 {
		t.Fatal("rebuild sparse attention")
	}
	const n, end = 4096, 131072
	q, k, v, list := p.x, p.x+workspace, p.y+workspace, p.scratch+indexListOffset
	rng := rand.New(rand.NewPCG(140, 9))
	fill := make([]float32, workspace/4)
	for i := range fill {
		fill[i] = 2*rng.Float32() - 1
	}
	check(p.writeInput(q, fill))
	// 用两组有限的 FP16 位模式填充每个字，避免随机 FP32 的低半字产生 NaN。
	for i := range fill {
		fill[i] = math.Float32frombits(0x34003400 | rng.Uint32()&0x83ff83ff)
	}
	check(p.writeInput(k, fill))
	for i := range fill {
		fill[i] = math.Float32frombits(0x34003400 | rng.Uint32()&0x83ff83ff)
	}
	check(p.writeInput(v, fill))
	sel := make([]float32, n*513)
	for row := range n {
		count := (end - n + row + 1) / 4
		for j := range 512 {
			block := j*count/512 + rng.IntN(count/512)
			if j%2 == 0 {
				block = j * count / 512
			}
			sel[row*513+j] = math.Float32frombits(uint32(block))
		}
		sel[row*513+512] = math.Float32frombits(uint32(count))
	}
	check(p.writeInput(list, sel))
	if p.flashTiled == 0 {
		t.Fatal("missing tiled attention")
	}
	kernels := []uintptr{p.flashSparse16, p.flashTiled}
	if module := os.Getenv("PERCH_COMPARE_HOT"); module != "" {
		old, err := OpenPacked(module)
		check(err)
		defer old.Close()
		if old.flashSparse16 == 0 {
			t.Fatal("missing baseline sparse kernel")
		}
		kernels[0] = old.flashSparse16
	}
	var ref []float32
	for i := 0; i < 6; i++ {
		for j := range kernels {
			path := (i + j) % len(kernels)
			p.flashSparse16 = kernels[path]
			if path == 1 {
				check(p.kernelThreads(p.transposeKV, end/4, 256, k, v, 0))
				check(p.check("sync", p.mapped.sync(0)))
			}
			start := time.Now()
			check(p.causalRows(q, k, v, p.y, n, end, list))
			check(p.check("sync", p.mapped.sync(0)))
			if i > 0 {
				fmt.Printf("INDEX,%d,sparse_v,%d,%d,%.3f\n", end-n, path, i, float64(time.Since(start))/1e3)
			} else {
				got := make([]float32, n*4096)
				check(p.readOutput(p.y, got))
				if ref == nil {
					ref = got
					check(p.writeInput(p.y, make([]float32, len(got))))
				} else {
					for k, x := range got {
						if math.Float32bits(x) != math.Float32bits(ref[k]) {
							t.Fatalf("sparse attention at %d: got %g, want %g", k, x, ref[k])
						}
					}
				}
			}
			if path == 1 {
				check(p.kernelThreads(p.transposeKV, end/4, 256, k, v, 1))
				check(p.check("sync", p.mapped.sync(0)))
			}
		}
	}
}

// 对照 IQ4_NL 的两组半字节、负缩放和跨行偏移。四流必须逐元素复制。
func TestPrefillIQ4(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("run scripts/test-context --embedding")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	check := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	check(p.SetMapped(true))
	check(p.EnableGufoPrefill())
	code := [16]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
	const n = 123
	packed := make([]byte, n*64*18)
	for i := range n * 64 {
		packed[i*18+1] = 0x38 | byte(i%2)<<7
		for j := range 16 {
			packed[i*18+2+j] = byte(i*17 + j*29)
		}
	}
	for _, streams := range []int{1, 4} {
		dst := p.x
		if streams == 4 {
			dst += 2 * workspace
		}
		check(p.beginInput())
		check(p.expandIQ4(packed, dst, n, streams))
		got := make([]float32, n*streams*2048)
		check(p.readOutput(dst, got))
		for i, v := range got {
			block := i/(streams*2048)*64 + i%2048/32
			bits := packed[block*18+2+i%16]
			want := code[(bits>>(i%32/16*4))&15] * 0.5
			if block%2 != 0 {
				want = -want
			}
			if v != want {
				t.Fatalf("streams=%d i=%d got %g want %g", streams, i, v, want)
			}
		}
	}
}

// 覆盖分批追加、截断到半块和恢复行序。两头、K/V 及尾部使用不同的位模式。
func TestSparseKVLayout(t *testing.T) {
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
	p.halfKV = true
	bank := &p.banks[1]
	check(p.growBank(bank, 0, 20))
	if p.transposeKV == 0 {
		t.Fatal("missing KV transpose")
	}
	input := make([]float32, 20*256)
	output := make([]float32, len(input))
	for i := range input {
		input[i] = math.Float32frombits(uint32(i*7919 + 71))
	}
	k, v := bank.ptr, bank.ptr+bank.planeBytes()
	check(p.writeInput(k, input))
	slices.Reverse(input)
	check(p.writeInput(v, input))
	check(p.tileKV(bank, 8))
	check(p.tileKV(bank, 16))
	check(p.growBank(bank, 13, 20))
	if bank.tiledRows != 0 {
		t.Fatal("rewind left tiled KV")
	}
	for _, ptr := range []uintptr{v, k} {
		check(p.readOutput(ptr, output))
		for i, x := range output {
			if math.Float32bits(input[i]) != math.Float32bits(x) {
				t.Fatalf("round trip at word %d", i)
			}
		}
		slices.Reverse(input)
	}
}

// Compare each of the 24 heads independently. The synthetic high-position
// test only initializes the two ends of KV that the supplied lists visit.
func TestFlashNextSparseHeads(t *testing.T) {
	if os.Getenv("PERCH_TEST_CONTEXT") != "1" {
		t.Skip("set PERCH_TEST_CONTEXT=1 for device tests")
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
	if p.flashNextLegacyGrid || p.flashNextSparse == 0 || p.flashHeads == 0 || p.flashNextSparse16 == 0 || p.flashNextTiled == 0 || p.flashHeads16 == 0 || p.flashSplit16 == 0 || p.storeKV16 == 0 {
		t.Fatal("rebuild Flash-Next kernels")
	}
	const n = 129
	const plane = 262144 * 512 * 2
	var hk uintptr
	check(p.check("allocate FP16 KV", p.malloc(&hk, plane*2)))
	defer p.free(hk)
	hv := hk + plane
	q, k, v, out, list := p.scratch, p.x, p.y, p.scratch+(16<<20), p.scratch+indexListOffset
	rng := rand.New(rand.NewPCG(24, 12))
	fill := func(ptr uintptr, count int) {
		x := make([]float32, count)
		for i := range x {
			x[i] = 2*rng.Float32() - 1
		}
		check(p.writeInput(ptr, x))
	}
	fill(q, n*12288)
	for _, end := range []int{512, 2113, 2114, 2115, 262142, 262144} {
		past := end - n
		var selection uintptr
		for _, base := range []uintptr{k, v} {
			fill(base, min(end, 2048)*512)
			if end > 2048 {
				fill(base+uintptr((end-2048)*512*4), 2048*512)
			}
		}
		if end > 2048 {
			ids := make([]float32, n*513)
			for i := range n {
				blocks := (past + i + 1) / 4
				for j := range 512 {
					b := j
					// Vary the split per token so adjacent rows have distinct
					// masks even within the same four-token KV block.
					if j >= 256+(i%4)*32 {
						b = blocks - 512 + j
					}
					ids[i*513+j] = math.Float32frombits(uint32(b))
				}
				ids[i*513+512] = math.Float32frombits(uint32(blocks))
			}
			check(p.writeInput(list, ids))
			selection = list
		}
		ref, got := make([]float32, n*6144), make([]float32, n*6144)
		check(p.decodeKernel(p.flashHeads, n*24, q, k, v, out, uintptr(past), selection))
		check(p.readOutput(out, ref))
		convert := func(start, rows int) {
			off := uintptr(start * 512)
			check(p.decodeKernel(p.storeKV16, uint32(rows*2), k+off*4, v+off*4, hk+off*2, hv+off*2))
		}
		convert(0, min(end, 2048))
		if end > 2048 {
			convert(end-2048, 2048)
		}
		var raw []float32
		for _, mode := range []string{"sparse", "sparse16", "heads16", "split16", "tiled16", "restored"} {
			clear(got)
			check(p.writeInput(out, got))
			switch mode {
			case "sparse":
				check(p.kernelThreads(p.flashNextSparse, p.flashNextGroups(n), 256, q, k, v, out, uintptr(past), n, selection))
			case "tiled16":
				bank := attentionBank{ptr: hk, rows: 262144, half: true}
				check(p.tileKV(&bank, past&^3))
				check(p.flashTileKV(&bank, end, (end+3)&^3))
				check(p.kernelThreads(p.flashNextTiled, p.flashNextGroups(n), 256, q, hk, hv, out, uintptr(past), n, selection))
				check(p.restoreKV(&bank))
			case "sparse16", "restored":
				check(p.kernelThreads(p.flashNextSparse16, p.flashNextGroups(n), 256, q, hk, hv, out, uintptr(past), n, selection))
			case "heads16":
				check(p.decodeKernel(p.flashHeads16, n*24, q, hk, hv, out, uintptr(past), selection))
			case "split16":
				tmp := p.scratch + (32 << 20)
				check(p.decodeKernel(p.flashSplit16, n*24*16, q, hk, hv, tmp, uintptr(past), selection))
				check(p.decodeKernel(p.mergeAttention, n*24, q, tmp, out))
			}
			check(p.readOutput(out, got))
			if mode == "sparse16" {
				raw = slices.Clone(got)
			}
			if (mode == "tiled16" || mode == "restored") && !slices.Equal(raw, got) {
				t.Errorf("end=%d mode=%s differs from raw FP16 attention", end, mode)
			}
			if mode == "sparse" && end == 262144 {
				// The first group per KV head covers 12 + 12 + 8 rows.
				// Change only token 3's list, shifting the union by one
				// block if it is accidentally included in that group.
				fourth := list + 3*513*4
				original := make([]float32, 513)
				check(p.readOutput(fourth, original))
				changed := slices.Clone(original)
				changed[352] = math.Float32frombits(352)
				check(p.writeInput(fourth, changed))
				check(p.kernelThreads(p.flashNextSparse, p.flashNextGroups(n), 256, q, k, v, out, uintptr(past), n, selection))
				after := make([]float32, 4*6144)
				check(p.readOutput(out, after))
				check(p.writeInput(fourth, original))
				for kv := range 2 {
					for row := range 32 {
						off := (row/12*24 + kv*12 + row%12) * 256
						if !slices.Equal(got[off:off+256], after[off:off+256]) {
							t.Fatalf("fourth list affected KV head %d row %d", kv, row)
						}
					}
				}
				if slices.Equal(got[3*6144:4*6144], after[3*6144:]) {
					t.Fatal("fourth list change had no effect on its own token")
				}
			}
			var worst float64
			for h := range 24 {
				var d, norm float64
				for i := range n {
					offset := (i*24 + h) * 256
					for j, x := range ref[offset : offset+256] {
						diff := float64(x - got[offset+j])
						d += diff * diff
						norm += float64(x) * float64(x)
					}
				}
				worst = max(worst, math.Sqrt(d/norm))
			}
			t.Logf("end=%d mode=%s worst head relative L2=%g", end, mode, worst)
			if !(worst < .001) {
				t.Fatalf("attention mismatch at %d in %s", end, mode)
			}
		}
	}
}

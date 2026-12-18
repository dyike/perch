//go:build hip && linux && amd64

package hip

import (
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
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
	if p.indexCached == 0 {
		t.Fatal("rebuild index kernels")
	}
	for _, past := range []int{2047, 2051, 4093, 8191, 16376} {
		const rows = 8
		const stride = 4096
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
		for _, fn := range []uintptr{p.indexSelect, p.indexCached} {
			out := make([]float32, rows*513)
			for j := range out {
				out[j] = float32(math.NaN())
			}
			check(p.writeInput(p.y, out))
			check(p.decodeKernel(fn, rows, p.x, p.y, stride, uintptr(past)))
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
	const capacity = 16384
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
	for _, past := range []int{128, 2047, 4095, capacity - rows} {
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

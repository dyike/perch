//go:build hip && linux && amd64

package hip

import (
	"math"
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
	for _, past := range []int{2047, 2051, 4093, 8191, 16376} {
		const rows = 8
		const stride = 4096
		scores := make([]float32, rows*stride)
		for i := range scores {
			if i/stride != 4 {
				scores[i] = float32((i*331+17)%751) / 37
			}
		}
		check(p.writeInput(p.x, scores))
		check(p.decodeKernel(p.indexSelect, rows, p.x, p.y, stride, uintptr(past)))
		out := make([]float32, rows*513)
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

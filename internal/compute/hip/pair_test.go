//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

func TestPairTable(t *testing.T) {
	// 每个专家先占一块，再把剩余槽给同一个专家，达到表长上限。
	ids := make([]int, maxTokens*8)
	for i := range 256 {
		ids[i] = i
	}
	var table [tableBytes / 8]uintptr
	words, err := pairTable(ids, 1024, 2048, 16, table[:])
	if err != nil || words != 312*pairWords {
		t.Fatalf("words=%d err=%v", words, err)
	}
	seen := make([]bool, len(ids))
	for i := 0; i < words; i += pairWords {
		for j := range pairRows {
			slot := int(uint16(table[i+2+j/4] >> (16 * (j % 4))))
			if slot == 0xffff {
				continue
			}
			if slot >= len(ids) || seen[slot] {
				t.Fatalf("invalid or duplicate slot %d", slot)
			}
			seen[slot] = true
			off := uintptr(16 * ids[slot])
			if table[i] != 1024+off || table[i+1] != 2048+off {
				t.Fatalf("wrong weights for slot %d", slot)
			}
		}
	}
	for slot, ok := range seen {
		if !ok {
			t.Fatalf("missing slot %d", slot)
		}
	}
	for _, id := range []int{-1, 256} {
		if _, err := pairTable([]int{id}, 0, 0, 0, table[:]); err == nil {
			t.Fatalf("accepted expert %d", id)
		}
	}
}

// 对比未量化输入的 FP32 投影。为不同专家设置不同权重，检查槽号和每个输出行。
func TestPairKernel(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	for _, kind := range []int{12, 13} {
		t.Run(map[int]string{12: "Q4_K", 13: "Q5_K"}[kind], func(t *testing.T) {
			p, err := OpenPacked("../../../build/quant.hsaco")
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			const n = 33
			ids := make([]int, n*8)
			for i := range ids {
				ids[i] = i % 8
			}
			ids[0] = 8
			ids[1] = 9
			for i := 2; i < 18; i++ {
				ids[i*8+1] = 9
			}
			block := map[int]int{12: 144, 13: 176}[kind]
			makeWeight := func(seed int) compute.PackedMatrix {
				size := 512 * 8 * block
				data := make([]byte, 256*size)
				for i := 0; i < 10*size; i++ {
					data[i] = byte((i*37 + i/113 + seed) % 256)
				}
				for i := 0; i < 10*size; i += block {
					binary.LittleEndian.PutUint16(data[i:], 0x0800)
					binary.LittleEndian.PutUint16(data[i+2:], 0x0700)
				}
				return compute.PackedMatrix{Kind: kind, Data: data, Rows: 512, Cols: 2048}
			}
			f := compute.ExpertFFN{Gate: makeWeight(3), Up: makeWeight(97)}
			if _, ok, err := p.PrepareExperts([]compute.PackedMatrix{f.Gate, f.Up}, 256); err != nil || !ok {
				t.Fatalf("preload %t %v", ok, err)
			}
			x := make([]float32, n*2048)
			for i := range x {
				x[i] = float32(i*71%257-128) / 128
			}
			project := func(w compute.PackedMatrix) []float32 {
				y := make([]float32, len(ids)*512)
				if err := p.Mul(w.Data, w.Kind, w.Cols, w.Rows, ids, x, y); err != nil {
					t.Fatal(err)
				}
				return y
			}
			g, u := project(f.Gate), project(f.Up)
			got := make([]float32, len(g))
			for i := range got {
				got[i] = float32(math.NaN())
			}
			if err := p.writeInput(p.x, x); err != nil {
				t.Fatal(err)
			}
			if err := p.writeInput(p.y, got); err != nil {
				t.Fatal(err)
			}
			if used, err := p.pairedGate(f, ids, p.x, p.y); err != nil || !used {
				t.Fatalf("paired %t %v", used, err)
			}
			if err := p.readOutput(p.y, got); err != nil {
				t.Fatal(err)
			}
			var diff, norm float64
			for i, v := range got {
				want := float64(g[i]) * float64(u[i]) / (1 + math.Exp(-float64(g[i])))
				d := float64(v) - want
				diff += d * d
				norm += want * want
			}
			rel := math.Sqrt(diff / norm)
			t.Logf("relative error=%g", rel)
			if !(rel < 0.003) {
				t.Fatal("paired projection mismatch")
			}
		})
	}
}

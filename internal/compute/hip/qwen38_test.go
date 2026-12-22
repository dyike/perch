//go:build hip && linux && amd64

package hip

import (
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

func TestDenseFFNDispatch(t *testing.T) {
	p := &Packed{}
	const original = 99
	for k := range p.shortDenseK {
		m := compute.PackedMatrix{Cols: 17408, Rows: 5120, Kind: 12 + k}
		if !validProjectionWidth(m, m.Cols, false) || validProjectionWidth(m, m.Cols, true) || validProjectionWidth(m, m.Cols+4, false) || validProjectionWidth(m, m.Cols-1, false) {
			t.Fatalf("invalid width policy for kind %d", m.Kind)
		}
		for i := range p.shortDenseK[k] {
			n := i + 2
			if p.shortProjection(original, m.Kind, m.Cols, m.Rows, n) != original {
				t.Fatal("missing kernel must fall back")
			}
			fn := uintptr(10*k + n)
			p.shortDenseK[k][i] = fn
			for _, shape := range [][2]int{{17408, 5120}, {5120, 17408}, {5120, 10240}, {5120, 12288}, {5120, 1024}, {5120, 6144}, {6144, 5120}, {10240, 5120}} {
				if p.shortProjection(original, m.Kind, shape[0], shape[1], n) != fn {
					t.Fatal("wrong projection kernel", shape, k, n)
				}
			}
			if p.shortProjection(original, m.Kind, 2048, 512, n) != original {
				t.Fatal("unrelated projection changed")
			}
		}
	}
}

// 只读取已核对 GGUF 头的六个真实矩阵。偏移相对 32 字节对齐后的数据区起点。
func TestQwen38Dense(t *testing.T) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	if path == "" {
		t.Skip("set PERCH_QWEN38_GGUF")
	}
	check := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	header := make([]byte, 10996640)
	_, err = f.ReadAt(header, 0)
	check(err)
	if fmt.Sprintf("%x", sha256.Sum256(header)) != "e937400256e4fb1930e10ebcb76194ebb63c459bcf491395a79a4132f4e48542" {
		t.Fatal("expected Qwen3.8-27B UD-Q4_K_XL GGUF")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	for _, s := range []struct {
		name             string
		kind, cols, rows int
		offset           int64
	}{
		{"blk.3.ffn_up", 13, 5120, 17408, 2611030656},
		{"blk.3.ffn_down", 13, 17408, 5120, 2499619456},
		{"blk.3.ffn_gate", 12, 5120, 17408, 2560895616},
		{"blk.6.ffn_down", 12, 17408, 5120, 3207840128},
		{"blk.59.ffn_up", 14, 5120, 17408, 16117144960},
		{"blk.59.ffn_down", 14, 17408, 5120, 15970917760},
	} {
		m := compute.PackedMatrix{Data: make([]byte, s.cols/256*[3]int{144, 176, 210}[s.kind-12]*s.rows), Kind: s.kind, Cols: s.cols, Rows: s.rows}
		_, err = f.ReadAt(m.Data, int64(len(header))+s.offset)
		check(err)
		check(p.PreparePacked(m.Data))
		if p.shortDenseK[m.Kind-12][0] == 0 || p.shortDenseK[m.Kind-12][1] == 0 {
			t.Fatal("rebuild HIP kernels with scripts/build-quant")
		}
		if p.denseWMMA[m.Kind-12] == 0 {
			t.Fatal("rebuild dense WMMA")
		}
		x := make([]float32, 19*m.Cols)
		for i := range x {
			x[i] = float32((i*17+i/31)%97-48) / 32
		}
		ref, fast := make([]float32, 19*m.Rows), make([]float32, 19*m.Rows)
		p.WMMA = false
		check(p.Dense(m, x, ref))
		p.WMMA = true
		check(p.Dense(m, x, fast))
		p.WMMA = false
		var d, norm float64
		for i, v := range ref {
			diff := float64(fast[i] - v)
			d += diff * diff
			norm += float64(v) * float64(v)
		}
		rel := math.Sqrt(d / norm)
		t.Logf("%s WMMA relative L2 %.5g", s.name, rel)
		if !(rel < 0.002) {
			t.Errorf("mismatch %v %v", ref[:4], fast[:4])
		}
		for n := 1; n <= 8; n++ {
			x := make([]float32, s.cols*n)
			for i := range x {
				x[i] = float32((i*17+i/31)%97-48) / 32
			}
			ref := make([]float32, s.rows*n)
			p.Generic = true
			for i := range n {
				check(p.Mul(m.Data, m.Kind, m.Cols, m.Rows, nil, x[i*s.cols:(i+1)*s.cols], ref[i*s.rows:(i+1)*s.rows]))
			}
			p.Generic = false
			check(p.writeInput(p.x, x))
			for r := range 10 {
				for i := range 2 {
					path := (r + i) % 2
					p.DisableShortMM = path == 0
					reps := max(2, 60/n)
					if r == 0 {
						check(p.writeInput(p.y, make([]float32, len(ref))))
					}
					t0 := time.Now()
					for range reps {
						check(p.dense(m, p.x, p.y, n, s.cols, s.rows))
					}
					check(p.check("sync", p.mapped.sync(0)))
					us := float64(time.Since(t0)) / 1e3 / float64(reps)
					if r == 0 {
						got := make([]float32, len(ref))
						check(p.readOutput(p.y, got))
						if !slices.Equal(got, ref) {
							t.Fatal("different output", s.name, n, path)
						}
					} else {
						fmt.Printf("DENSE38,%s_%d,%d,%d,%.3f,%.2f\n", s.name, n, path, r, us, float64(len(m.Data))/us/1e3)
					}
				}
			}
		}
	}
}

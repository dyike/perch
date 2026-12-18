//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// 测量与主干相同形状的稠密投影。固定权重，计时不含分配、首次提交和数据读回。
func TestDenseProfile(t *testing.T) {
	if os.Getenv("PERCH_DENSE_PROFILE") != "1" {
		t.Skip("use scripts/profile-dense")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	fmt.Println("DENSE,layout,projection,tokens,us,calls,estimated_ms")
	shapes := []struct {
		name                    string
		rows, cols, kind, calls int
	}{
		{"down", 260, 8192, 8, 80},
		{"up", 8192, 256, 8, 80},
		{"router", 256, 2048, 0, 40},
		{"qkv", 12288, 2048, 8, 30},
		{"out", 2048, 4096, 8, 30},
		{"beta", 64, 2048, 8, 30},
		{"shared", 512, 2048, 8, 80},
	}
	var matrices []compute.PackedMatrix
	for _, shape := range shapes {
		stride := shape.cols / 32 * 34
		if shape.kind == 0 {
			stride = shape.cols * 4
		}
		data := make([]byte, shape.rows*stride)
		for i := range data {
			data[i] = byte(i % 53)
		}
		m := compute.PackedMatrix{Data: data, Kind: shape.kind, Rows: shape.rows, Cols: shape.cols}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		matrices = append(matrices, m)
	}
	layouts := []string{"untiled", "tiled"}
	if os.Getenv("PERCH_INT8_PROFILE") == "1" {
		if p.tileInt8 == 0 || p.w8a8 == 0 {
			t.Fatal("missing int8_tile or w8a8")
		}
		layouts = []string{"four", "tile", "wmma"}
		p.mixed = true
	}
	for _, layout := range layouts {
		p.DisableInt8Tile = layout == "four"
		p.DisableW8A8 = layout != "wmma"
		if layout == "tiled" || layout == "wmma" {
			if size, err := p.PrepareTiles(matrices); err != nil || size == 0 {
				t.Fatalf("preparing Q8 tiles: %v", err)
			}
		}
		for idx, shape := range shapes {
			if p.mixed && (shape.kind != 8 || useHalfProjection(shape.rows, shape.cols)) {
				continue
			}
			m := matrices[idx]
			pitch := shape.cols
			if shape.name == "up" || shape.name == "router" {
				pitch += 4
			}
			for _, n := range []int{32, 64, 128, 256} {
				x := make([]float32, n*pitch)
				for i := range x {
					x[i] = float32(i%17-8) / 8
				}
				if err := p.writeInput(p.x, x); err != nil {
					t.Fatal(err)
				}
				var timings []float64
				for run := range 6 {
					start := time.Now()
					for range 40 {
						if err := p.dense(m, p.x, p.y, n, pitch, m.Rows); err != nil {
							t.Fatal(err)
						}
					}
					if err := p.check("sync projection", p.mapped.sync(0)); err != nil {
						t.Fatal(err)
					}
					if run != 0 {
						timings = append(timings, float64(time.Since(start))/40000)
					}
				}
				slices.Sort(timings)
				fmt.Printf("DENSE,%s,%s,%d,%.2f,%d,%.3f\n", layout, shape.name, n, timings[2], shape.calls, timings[2]*float64(shape.calls)/1000)
			}
		}
	}
}

func TestWideDense(t *testing.T) {
	if os.Getenv("PERCH_WIDE_DENSE") != "1" {
		t.Skip("run scripts/profile-dense --qkv")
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
	p.WMMA = true
	wide := p.wideQKV
	if wide == 0 || p.group4 == 0 {
		t.Fatal("rebuild QKV kernels")
	}
	var ms []compute.PackedMatrix
	for _, rows := range []int{12288, 8192} {
		data := make([]byte, rows*2176)
		for j := range data {
			data[j] = byte(j*137 + j/401)
			if j%34 == 1 {
				data[j] = byte(j%23 + 26)
			}
		}
		check(p.PreparePacked(data))
		ms = append(ms, compute.PackedMatrix{Data: data, Kind: 8, Rows: rows, Cols: 2048})
	}
	size, err := p.PrepareTiles(ms)
	check(err)
	if size == 0 {
		t.Fatal("QKV comparison needs tiled weights")
	}
	for _, m := range ms {
		for _, n := range []int{512, 513, 1024, 4088, 4096} {
			x := make([]float32, n*2048)
			for j := range x {
				x[j] = float32(j%251-100) / 79
			}
			check(p.writeInput(p.x, x))
			var ref []float32
			loops := max(1, 8192/n)
			for run := 0; run <= 5; run++ {
				for _, path := range []int{run % 2, 1 - run%2} {
					p.wideQKV = 0
					if path == 1 {
						p.wideQKV = wide
					}
					mul := func() { check(p.dense(m, p.x, p.y, n, 2048, m.Rows)) }
					if run == 0 {
						// 清除上一路的结果，暴露边缘分块漏写的输出。
						got := make([]float32, n*m.Rows)
						for i := range got {
							got[i] = float32(math.NaN())
						}
						check(p.writeInput(p.y, got))
						mul()
						check(p.readOutput(p.y, got))
						if ref == nil {
							ref = got
						} else if !slices.Equal(ref, got) {
							t.Fatal(m.Rows, n, path, "different output")
						}
						continue
					}
					start := time.Now()
					for range loops {
						mul()
					}
					check(p.check("sync", p.mapped.sync(0)))
					fmt.Printf("WIDE,%d,%d,%d,%d,%.3f\n", m.Rows, n, path, run, float64(time.Since(start))/1000/float64(loops))
				}
			}
		}
	}
}

// 整数输入用于对照 FP32 点积。给非零输入加一个小于半个
// 目标格式末位的偏移，检查新内核是否在乘法前完成舍入，并核对所有行。
func TestNarrowProjections(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-prefill --narrow")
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
	check(p.EnableNarrowProjections())
	const cols = 2048
	for _, rows := range []int{128, 256, 512, 2048, 8192} {
		kind, size := 30, 2
		if rows == 256 {
			kind, size = 0, 4
		}
		m := compute.PackedMatrix{Kind: kind, Rows: rows, Cols: cols, Data: make([]byte, rows*cols*size)}
		for j := range rows * cols {
			v := float32((j*71+j/23+j/cols)%13 - 6)
			if kind == 0 {
				binary.LittleEndian.PutUint32(m.Data[4*j:], math.Float32bits(v))
			} else {
				binary.LittleEndian.PutUint16(m.Data[2*j:], uint16(math.Float32bits(v)>>16))
			}
		}
		check(p.PreparePacked(m.Data))
		for _, n := range []int{96, 127, 128, 129} {
			x := make([]float32, n*cols)
			for j := range x {
				x[j] = float32((j*53+j/11+j/cols)%17 - 8)
			}
			want := make([]float32, n*rows)
			got := make([]float32, n*rows)
			p.narrowProjections = false
			check(p.Dense(m, x, want))
			p.narrowProjections = true
			rounded := make([]float32, len(got))
			check(p.Dense(m, x, rounded))
			for j, v := range x {
				if v != 0 {
					if kind == 0 {
						x[j] += 1.0 / 8192
					} else {
						x[j] += 1.0 / 512
					}
				}
			}
			for j := range got {
				got[j] = float32(math.NaN())
			}
			check(p.writeInput(p.y, got))
			check(p.Dense(m, x, got))
			for j, v := range got {
				// 两组输入经舍入后必须完全相同。另用 FP32 路径独立检查
				// 索引和累加，允许矩阵指令与标量归约的浮点误差。
				if v != rounded[j] {
					t.Fatalf("rounding rows=%d tokens=%d output=%d got=%g want=%g", rows, n, j, v, rounded[j])
				}
				if math.Abs(float64(v-want[j])) > 0.001 {
					t.Fatalf("rows=%d tokens=%d output=%d got=%g want=%g", rows, n, j, v, want[j])
				}
			}
		}
	}
}

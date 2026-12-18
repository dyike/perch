//go:build hip && linux && amd64

package hip

import (
	"fmt"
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

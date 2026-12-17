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

// 固定矩阵重复调用以分离内核成本。小矩阵可能命中缓存，GB/s 只是等效读速。
func TestDecodeProjections(t *testing.T) {
	if os.Getenv("PERCH_MV") != "1" {
		t.Skip("use scripts/profile-matvec")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	fmt.Println("MV,name,kind,rows,cols,calls,us,effective_GBs,estimated_ms")
	for _, s := range []struct {
		name                    string
		kind, rows, cols, calls int
	}{
		{"qkv", 8, 12288, 2048, 30},
		{"out", 8, 2048, 4096, 40},
		{"mix_down", 8, 260, 8192, 80},
		{"mix_up", 8, 8192, 256, 80},
		{"attn_q", 8, 8192, 2048, 10},
		{"shared_and_kv", 8, 512, 2048, 100},
		{"shared_down", 8, 2048, 512, 40},
		{"beta", 8, 64, 2048, 30},
		{"gate_up", 12, 4096, 2048, 48},
		{"gate_up", 13, 4096, 2048, 32},
		{"down", 13, 16384, 512, 16},
		{"down", 14, 16384, 512, 24},
		{"vocab", 14, 248320, 2048, 1},
	} {
		stride := s.cols / 256 * map[int]int{8: 272, 12: 144, 13: 176, 14: 210}[s.kind]
		data := make([]byte, stride*s.rows)
		for i := range data {
			data[i] = byte(27 + (i*13+i/41)%24)
		}
		m := compute.PackedMatrix{Kind: s.kind, Cols: s.cols, Rows: s.rows, Data: data}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		x := make([]float32, s.cols)
		for i := range x {
			x[i] = float32((i*17+i/31)%97-48) / 32
		}
		if err := p.writeInput(p.x, x); err != nil {
			t.Fatal(err)
		}
		reps := max(3, min(80, 300000000/len(data)))
		var times []float64
		for r := range 6 {
			start := time.Now()
			for range reps {
				if err := p.project(m, nil, p.x, p.y, s.cols, s.rows); err != nil {
					t.Fatal(err)
				}
			}
			if err := p.check("sync", p.mapped.sync(0)); err != nil {
				t.Fatal(err)
			}
			if r > 0 {
				times = append(times, float64(time.Since(start))/float64(reps)/1000)
			}
		}
		slices.Sort(times)
		us := times[2]
		fmt.Printf("MV,%s,%d,%d,%d,%d,%.3f,%.2f,%.3f\n", s.name, s.kind, s.rows, s.cols, s.calls, us, float64(len(data))/us/1e3, us*float64(s.calls)/1000)
	}
}

//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

// 用不同位置的输入覆盖四列分块、末块补齐和不同权重格式。
func TestDenseTiles(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("build quant.hsaco and enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	const cols, rows = 256, 7
	x := make([]float32, cols*maxTokens)
	for i := range x {
		x[i] = float32(i%23-11) / 16
	}
	for _, kind := range []int{0, 8, 30} {
		var data []byte
		for i := range rows * cols {
			v := math.Float32bits(float32(i%31-15) / 8)
			switch kind {
			case 0:
				data = binary.LittleEndian.AppendUint32(data, v)
			case 30:
				data = binary.LittleEndian.AppendUint16(data, uint16(v>>16))
			case 8:
				if i%32 == 0 {
					data = binary.LittleEndian.AppendUint16(data, 0x3000)
				} // FP16 的 1/8
				data = append(data, byte(i%31-15))
			}
		}
		m := compute.PackedMatrix{Data: data, Kind: kind, Cols: cols, Rows: rows}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		want := make([]float32, rows*maxTokens)
		for i := range maxTokens {
			if err := p.Mul(data, kind, cols, rows, nil, x[i*cols:(i+1)*cols], want[i*rows:(i+1)*rows]); err != nil {
				t.Fatal(err)
			}
		}
		for n := 1; n <= maxTokens; n++ {
			got := make([]float32, n*rows)
			if err := p.Dense(m, x[:n*cols], got); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want[:len(got)]) {
				t.Fatalf("format %d, batch %d differs from single-position projection", kind, n)
			}
		}
		if err := p.Dense(m, make([]float32, (maxTokens+1)*cols), make([]float32, (maxTokens+1)*rows)); err == nil {
			t.Fatal("accepted oversized batch")
		}
	}
}

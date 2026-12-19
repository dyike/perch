//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// 构造缩放系数可精确表示的矩阵，独立检查字节重排、奇偶行、舍入和尾块。
func TestW8A8(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-mixed")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	const rows, cols = 260, 256
	w := compute.PackedMatrix{Rows: rows, Cols: cols, Kind: 8, Data: make([]byte, rows*cols/32*34)}
	for i := 0; i < len(w.Data); i += 34 {
		binary.LittleEndian.PutUint16(w.Data[i:], uint16(0x2000+(i/34)%1024))
		for j := range 32 {
			w.Data[i+2+j] = byte(31*j + 13*i + j*i)
		}
	}
	if err = p.PreparePacked(w.Data); err != nil {
		t.Fatal(err)
	}
	if _, err = p.PrepareTiles([]compute.PackedMatrix{w}); err != nil {
		t.Fatal(err)
	}
	if p.w8a8 == 0 || p.w8a8Partial == 0 || p.residualWide == 0 || len(p.tiles.weights) != 1 {
		t.Fatal("W8A8 unavailable")
	}
	if err = p.EnableMixed(compute.PackedMatrix{}); err != nil {
		t.Fatal(err)
	}
	full := p.w8a8
	for _, test := range []struct {
		fn uintptr
		n  int
	}{
		{full, 128}, {full, 129}, {full, 159}, {full, 256},
		{p.w8a8Partial, 129}, {p.w8a8Partial, 143}, {p.w8a8Partial, 144}, {p.w8a8Partial, 145}, {p.w8a8Partial, 159},
	} {
		p.w8a8 = test.fn
		n := test.n
		x := make([]float32, n*cols)
		for i := 32; i < len(x); i++ {
			x[i] = float32((i*47+i/11)%507-253) / 256
			if i%32 == 0 {
				x[i] = 127.0 / 128
			}
		}
		got := make([]float32, n*rows)
		if err = p.Dense(w, x, got); err != nil {
			t.Fatal(err)
		}
		for tkn := range n {
			for r := range rows {
				var want float32
				for k := 0; k < cols; k += 32 {
					b := (r*cols + k) / 32
					var dot int
					for j := range 32 {
						dot += int(math.Round(float64(x[tkn*cols+k+j]*128))) * int(int8(w.Data[b*34+2+j]))
					}
					dw := float64(1024+b%1024) / (1024 * 128)
					want = float32(math.FMA(float64(dot)/128, dw, float64(want)))
				}
				if v := got[tkn*rows+r]; v != want {
					t.Fatalf("n=%d token=%d row=%d got=%g want=%g", n, tkn, r, v, want)
				}
			}
		}
	}
}

// 比较融合前后的每个字节。量化码按 float32 读回时可能恰好构成 NaN。
func TestW8A8Residual(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-mixed")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.EnableMixed(compute.PackedMatrix{}); err != nil {
		t.Fatal(err)
	}
	const n, cols = 96, 8192
	if !p.useWideInt8(n) || p.residualWide == 0 {
		t.Fatal("missing residual_w8a8")
	}
	values := func(size int) []float32 {
		v := make([]float32, size)
		for i := range v {
			v[i] = float32(i*31%1237-618) / 512
		}
		return v
	}
	b := compute.ResidualBatch{Initial: values(n * cols), Norm: values(cols), Scale: values(n * 4), Delta: values(n * 2048)}
	run := func(fn uintptr) []float32 {
		t.Helper()
		if err := p.residual(&b, n, p.x, fn); err != nil {
			t.Fatal(err)
		}
		if fn == p.residualNorm {
			if err := p.decodeKernel(p.packW8A8, n*cols/128, p.x, p.projectionBuffer, cols, cols, n); err != nil {
				t.Fatal(err)
			}
		}
		buf := make([]float32, n/16*(cols/32)*576/4)
		if err := p.readOutput(p.projectionBuffer, buf); err != nil {
			t.Fatal(err)
		}
		return buf
	}
	if p.residualFactors == 0 || p.hcFactors == 0 {
		t.Fatal("missing compact HC kernels")
	}
	want := run(p.residualNorm)
	// 保留完整归一化结果，再用紧凑路径的系数重建每个元素。
	full := make([]float32, n*cols)
	if err := p.readOutput(p.x, full); err != nil {
		t.Fatal(err)
	}
	for _, fn := range []uintptr{p.residualWide, p.residualFactors} {
		got := run(fn)
		for i, v := range want {
			if math.Float32bits(v) != math.Float32bits(got[i]) {
				t.Fatalf("compact=%t packed data mismatch at byte %d", fn == p.residualFactors, i*4)
			}
		}
	}

	factors, res := make([]float32, n*4), make([]float32, n*cols)
	if err := p.readOutput(p.x, factors); err != nil {
		t.Fatal(err)
	}
	if err := p.readOutput(p.x+2*workspace, res); err != nil {
		t.Fatal(err)
	}
	for i, v := range res {
		rebuilt := float32(v*factors[i/2048]) * b.Norm[i%cols]
		if math.Float32bits(rebuilt) != math.Float32bits(full[i]) {
			t.Fatalf("row=%d col=%d got=%g want=%g", i/2048, i%2048, rebuilt, full[i])
		}
	}
}

// 先写 BF16，下一层零增量读回。覆盖舍入中点两侧和正负数。
func TestGufoResidual(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-mixed")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err := p.EnableMixed(compute.PackedMatrix{}); err != nil {
		t.Fatal(err)
	}
	if err := p.EnableGufoPrefill(); err != nil {
		t.Fatal(err)
	}
	const n = 96
	initial := make([]float32, n*8192)
	for i := range initial {
		initial[i] = math.Float32frombits(uint32(i%2)<<31 | 0x3f000000 | uint32(i))
	}
	b := compute.ResidualBatch{Initial: initial, Norm: make([]float32, 8192), Delta: make([]float32, n*2048), Scale: make([]float32, n*4)}
	for i := range b.Norm {
		b.Norm[i] = 1
	}
	if err := p.residual(&b, n, p.x, p.save16); err != nil {
		t.Fatal(err)
	}
	b.Initial = nil
	if err := p.residual(&b, n, p.x, p.load16); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(initial))
	if err := p.readOutput(p.x+2*workspace, got); err != nil {
		t.Fatal(err)
	}
	for i, v := range initial {
		want := float32(math.RoundToEven(float64(v)*256) / 256)
		if got[i] != want {
			t.Fatalf("index=%d input=%g got=%g want=%g", i, v, got[i], want)
		}
	}
}

// 除了整模生成结果，还要核对每个位置的输出、卷积历史和下一批要继续使用的状态。
func TestRecurrentPrefill(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-prefill --recurrent")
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
	p.WMMA = true
	check(p.EnableMixed(compute.PackedMatrix{}))
	matrix := func(rows, cols int) compute.PackedMatrix {
		data := make([]byte, rows*cols/32*34)
		for i := 0; i < len(data); i += 34 {
			binary.LittleEndian.PutUint16(data[i:], uint16(0x1000+i%512))
			for j := range 32 {
				data[i+2+j] = byte((i*17 + j*7 + i/453) % 255)
			}
		}
		check(p.PreparePacked(data))
		return compute.PackedMatrix{Rows: rows, Cols: cols, Data: data, Kind: 8}
	}
	weights := func(size int) []byte {
		data := make([]byte, size*4)
		for i := range size {
			binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(float32(i%19-8)/10))
		}
		check(p.PreparePacked(data))
		return data
	}
	w := compute.RecurrentWeights{QKV: matrix(12288, 2048), Out: matrix(2048, 4096), Conv: weights(8192 * 4), Norm: weights(128)}
	_, err = p.PrepareTiles([]compute.PackedMatrix{w.QKV, w.Out})
	check(err)
	fused := p.convQKV
	if fused == 0 {
		t.Fatal("missing conv QKV")
	}
	conv, head := p.convHeads, p.headW8A8
	if conv == 0 || !p.canPackHeads(w.Out, 96) {
		t.Fatal("missing fused prefill kernels")
	}
	for i, n := range []int{96, 97, 127, 128, 513, 512, 4096, 1} {
		x := make([]float32, n*2048)
		ab := make([]float32, n*64)
		for j := range x {
			x[j] = float32((j*17+i*51)%131-65) / 71
		}
		for j := range ab {
			ab[j] = 0.5
		}
		var ref []float32
		for layer := range 3 {
			p.convQKV = fused
			if layer != 2 {
				p.convQKV = 0
			}
			p.convHeads, p.headW8A8 = conv, head
			if layer == 0 {
				p.convHeads = 0
			}
			if layer < 2 {
				p.headW8A8 = 0
			}
			got := make([]float32, len(x)+(stateBytes+historyBytes)/4)
			check(p.Recurrent(layer, i == 0 || i == 3, w, x, ab, got[:len(x)]))
			split := len(x) + stateBytes/4
			check(p.readOutput(p.state+uintptr(layer)*stateBytes, got[len(x):split]))
			check(p.readOutput(p.state+30*stateBytes+uintptr(layer)*historyBytes, got[split:]))
			if layer == 0 {
				ref = got
				continue
			}
			for j, v := range got {
				if v != ref[j] {
					t.Fatalf("tokens=%d path=%d index=%d got=%g want=%g", n, layer, j, v, ref[j])
				}
			}
		}
	}

	input := make([]float32, 4096*2048)
	for i := range input {
		input[i] = float32(i*17%131-65) / 71
	}
	check(p.writeInput(p.x, input))
	for run := 0; run <= 5; run++ {
		for _, path := range []int{run % 2, 1 - run%2} {
			panel := p.tiles.weights[tileKey{p.cache[&w.QKV.Data[0]], 12288, 2048}]
			filter := p.cache[&w.Conv[0]]
			start := time.Now()
			for layer := range 30 {
				if path == 1 {
					check(p.projectConv(panel, filter, 4096))
				} else {
					check(p.dense(w.QKV, p.x, p.y, 4096, 2048, 12288))
				}
				check(p.convPrefill(p.y, filter, p.state+30*stateBytes+uintptr(layer)*historyBytes, p.y+2*workspace, 1, 4096, path == 1))
			}
			check(p.check("conv sync", p.mapped.sync(0)))
			if run > 0 {
				fmt.Printf("QCONV,%d,%d,%.3f\n", path, run, time.Since(start).Seconds()*1000)
			}
		}
	}
}

func TestWideInt8(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-prefill --recurrent")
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
	check(p.EnableMixed(compute.PackedMatrix{}))
	check(p.allocateProjectionBuffer())
	wide := p.w8wide
	if wide == 0 {
		t.Fatal("missing w8a8_wide")
	}
	const rows, cols = 2048, 4096
	data := make([]byte, rows*cols/32*34)
	for i := 0; i < len(data); i += 34 {
		binary.LittleEndian.PutUint16(data[i:], uint16(0x1500+i%512))
		for j := range 32 {
			data[i+2+j] = byte((3*i + j*7 + i/31) % 255)
		}
	}
	check(p.PreparePacked(data))
	_, err = p.PrepareTiles([]compute.PackedMatrix{{Rows: rows, Cols: cols, Kind: 8, Data: data}})
	check(err)
	panel := p.tiles.weights[tileKey{p.cache[&data[0]], rows, cols}]
	if panel == 0 {
		t.Fatal("missing W8A8 panel")
	}
	for _, n := range []int{640, 4096} {
		in := make([]float32, n*cols)
		for i := range in {
			in[i] = float32(i*71%517-260) / 256
		}
		check(p.writeInput(p.x, in))
		check(p.decodeKernel(p.packW8A8, uint32(n*cols/128), p.x, p.projectionBuffer, uintptr(cols), uintptr(cols), uintptr(n)))
		var ref []float32
		for run := range 6 {
			for _, path := range []int{run % 2, 1 - run%2} {
				p.WideInt8 = path == 1
				start := time.Now()
				for range 5 {
					check(p.projectInt8(p.w8a8, panel, p.projectionBuffer, p.y, n, cols, rows))
				}
				check(p.check("sync int8", p.mapped.sync(0)))
				if run > 0 {
					fmt.Printf("INT8,%d,%d,%d,%d,%.3f\n", rows, n, path, run, time.Since(start).Seconds()*2e5)
					continue
				}
				got := make([]float32, n*rows)
				check(p.readOutput(p.y, got))
				if ref == nil {
					ref = got
					check(p.writeInput(p.y, make([]float32, len(got))))
					continue
				}
				for i, v := range got {
					if v != ref[i] {
						t.Fatalf("rows=%d n=%d idx=%d got %g want %g", rows, n, i, v, ref[i])
					}
				}
			}
			if n != 4096 {
				break
			}
		}
	}
}

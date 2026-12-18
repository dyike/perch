//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"os"
	"runtime"
	"slices"
	"testing"
	"unsafe"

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
	const cols, rows = 256, 260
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
		// FP32 路径逐项相等。WMMA 的分块累加会舍入，即使输入都能用半精度表示。
		for _, mixed := range []bool{false, true} {
			if mixed && kind != 8 {
				continue
			}
			p.WMMA = mixed
			for n := 1; n <= maxTokens; n++ {
				got := make([]float32, n*rows)
				if err := p.Dense(m, x[:n*cols], got); err != nil {
					t.Fatal(err)
				}
				for i, v := range got {
					tol := 0.0
					if mixed && n > 8 {
						tol = 1e-6
					}
					if !(math.Abs(float64(v-want[i])) <= tol) {
						t.Fatalf("kind=%d mixed=%v n=%d index=%d got=%g want=%g", kind, mixed, n, i, v, want[i])
					}
				}
			}
		}
		if err := p.Dense(m, make([]float32, (maxTokens+1)*cols), make([]float32, (maxTokens+1)*rows)); err == nil {
			t.Fatal("accepted oversized batch")
		}
	}
}

func TestPairRoutes(t *testing.T) {
	// 首个专家只有一组，下一对移到表头时源和目标相互重叠。
	for _, counts := range [][]int{{8, 16, 15, 32, 17, 7}, {8, 8, 8}, {16}, {256, 255, 1}} {
		var ids []int
		var ptrs []uintptr
		want := 0
		for e, n := range counts {
			want += n / 16
			for range n {
				ids = append(ids, e)
				ptrs = append(ptrs, uintptr(e+1))
			}
		}
		table := make([]uintptr, 4*len(ids))
		_, words := routeTiles(ids, ptrs, table, true)
		got := pairRoutes(table[:words])
		if got != want {
			t.Fatalf("counts %v pairs=%d want=%d", counts, got, want)
		}
		seen := make([]bool, len(ids))
		for i := 0; i < words; i += 4 {
			if i < 8*got && table[i] != table[i/8*8] {
				t.Fatal("mixed expert pair")
			}
			for j := range 8 {
				slot := int(uint16(table[i+1+j/4] >> (16 * (j % 4))))
				if slot == 0xffff && i >= 8*got {
					break
				}
				if slot >= len(ids) || seen[slot] || ptrs[slot] != table[i] {
					t.Fatalf("invalid slot %d in %v", slot, counts)
				}
				seen[slot] = true
			}
		}
		if slices.Contains(seen, false) {
			t.Fatal("missing route")
		}
	}
}

func TestRouteTiles(t *testing.T) {
	var ids []int
	var ptrs []uintptr
	for i := range maxTokens * 8 {
		e := (i*i + 17*i) % 251
		ids = append(ids, e)
		ptrs = append(ptrs, uintptr(e+1))
	}
	table := make([]uintptr, 2*len(ids))
	for _, dot := range []bool{false, true} {
		count, words := routeTiles(ids, ptrs, table, dot)
		stride := words / count
		limit := 4
		if dot {
			limit = 8
		}
		seen := make([]bool, len(ids))
		for i := range count {
			last := len(ids)
			for j := range limit {
				slot := int(uint16(table[i*stride+1+j/4] >> (16 * (j % 4))))
				if slot == 65535 {
					break
				}
				if slot >= last || seen[slot] || ptrs[slot] != table[stride*i] {
					t.Fatalf("bad tile=%d slot=%d", i, slot)
				}
				seen[slot] = true
				last = slot
			}
		}
		if slices.Contains(seen, false) {
			t.Fatal("missing route")
		}
	}
}

// 查询为零时，注意力是可见值的均值；门控为零再乘 1/2。
// 选取两组不同的 V，检查旧缓存偏移、因果上界、头映射及 16+1 尾块。
func TestCausalPrefill(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("build quant.hsaco and enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	const n, past = 17, 3
	const stride = 4096 / 32 * 34
	m := compute.PackedMatrix{Kind: 8, Rows: 2048, Cols: 4096, Data: make([]byte, stride*2048)}
	for i := range m.Rows {
		offset := i*stride + (i%2)*64*34
		binary.LittleEndian.PutUint16(m.Data[offset:], 0x3c00)
		m.Data[offset+2] = 1
	}
	if err := p.PreparePacked(m.Data); err != nil {
		t.Fatal(err)
	}
	q := make([]float32, n*8192)
	k := make([]float32, (past+n)*512)
	v := make([]float32, len(k))
	for i := range n + past {
		v[i*512] = float32(i)
		v[i*512+256] = float32(i + 100)
	}
	y := make([]float32, n*2048)
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		ok, err := p.PrefillAttention(m, q, k, v, y)
		if err != nil || !ok {
			t.Fatalf("attention used=%v err=%v", ok, err)
		}
		for i, a := range y {
			want := float32(past+i/2048)/4 + float32(i%2)*50
			if a != want {
				t.Fatalf("output %d: got %g want %g", i, a, want)
			}
		}
	}
}

// 模拟设备在第一次扩容后只剩下预留空间。已经分配的槽位仍应可用。
func TestExpertBlockReserve(t *testing.T) {
	p := &Packed{capacity: 4096}
	p.resident.active = make(map[uintptr]expertBlock)
	free := uintptr(4 << 30)
	p.resident.info = func(dst, total *uintptr) int32 { *dst = free; *total = 8 << 30; return 0 }
	p.api = &api{}
	p.resident.active[4] = expertBlock{1024, 2048}
	p.resident.blocks = []uintptr{1024}
	p.resident.allocated = 1024
	for _, tc := range []struct{ size, want uintptr }{{4, 1024}, {8, 0}, {4, 1028}} {
		got, err := p.expertSlot(tc.size)
		if err != nil || got != tc.want {
			t.Fatalf("size %d: got %d want %d err %v", tc.size, got, tc.want, err)
		}
		if got != 0 {
			p.used += tc.size
		}
	}
	if len(p.resident.blocks) != 1 || p.capacity != p.resident.allocated {
		t.Fatal("unexpected growth below reserve")
	}
}

// 两种 WMMA 布局必须逐项相同，覆盖非整齐行数、跨 32 的尾批和带间距的输入。
func TestPackedQ8Tiles(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	var matrices []compute.PackedMatrix
	for _, shape := range [][2]int{{260, 256}, {1025, 256}, {8192, 2048}} {
		rows, cols := shape[0], shape[1]
		data := make([]byte, rows*cols/32*34)
		for i := 0; i < len(data); i += 34 {
			binary.LittleEndian.PutUint16(data[i:], 0x2000+uint16(i%1024))
			for j := range 32 {
				data[i+2+j] = byte((i*13 + j*71) % 256)
			}
		}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		matrices = append(matrices, compute.PackedMatrix{Kind: 8, Rows: rows, Cols: cols, Data: data})
	}
	if size, err := p.PrepareTiles(matrices); err != nil || size != ((272+1040)*8+8192*64)*34 {
		t.Fatalf("tiles size=%d err=%v", size, err)
	}
	tiles := p.tiles.weights
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		for _, m := range matrices {
			for _, n := range []int{9, 16, 17, 31, 32, 33, 47, 64, 97, 128, 129, 255, 256, 257, 511, maxTokens} {
				pitch := m.Cols + 4
				x := make([]float32, n*pitch)
				for i := range x {
					x[i] = float32((i*31)%151-75) / 32
				}
				run := func(layout map[tileKey]uintptr) []float32 {
					p.tiles.weights = layout
					if err := p.writeInput(p.x, x); err != nil {
						t.Fatal(err)
					}
					if err := p.dense(m, p.x, p.y, n, pitch, m.Rows); err != nil {
						t.Fatal(err)
					}
					y := make([]float32, n*m.Rows)
					if err := p.readOutput(p.y, y); err != nil {
						t.Fatal(err)
					}
					return y
				}
				if !slices.Equal(run(nil), run(tiles)) {
					t.Fatalf("mapped=%t n=%d rows=%d", mapped, n, m.Rows)
				}
			}
		}
	}
}

// 同分时选择较小的专家编号，包括同一线程内和跨线程的并列。
func TestRouteTop8(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{1, 9, 128, 256} {
			x, y := make([]float32, n*256), make([]float32, n*16)
			for i := range x {
				row, j := i/256, i%256
				switch row % 4 {
				case 0:
					x[i] = -3
				case 1:
					x[i] = float32(j - 256)
				case 2:
					x[i] = float32((j*71+row)%23 - 13)
				case 3:
					x[i] = float32(-j)
				}
			}
			if err := p.writeInput(p.x, x); err != nil {
				t.Fatal(err)
			}
			if err := p.topExperts(p.x, p.y, n); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(p.y, y); err != nil {
				t.Fatal(err)
			}
			for tkn := range n {
				row := x[tkn*256 : (tkn+1)*256]
				for k := range 8 {
					best := slices.Max(row)
					id := slices.Index(row, best)
					if y[tkn*16+k] != float32(id) || y[tkn*16+k+8] != best {
						t.Fatalf("mapped=%t token=%d rank=%d want %d/%g got %v", mapped, tkn, k, id, best, y[tkn*16:(tkn+1)*16])
					}
					row[id] = float32(math.Inf(-1))
				}
			}
		}
	}
}

// 同一份权重和输入，先逐槽算，再让 1 到 16 个槽共用权重。
// 覆盖所有尾组长度。逆序槽号和输入行都不能因分组而改变。
func TestDotGroupParity(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.DotExperts = true
	var grouped, single []int
	for e := range 16 {
		for range e + 1 {
			grouped = append(grouped, e)
			single = append(single, len(single))
		}
	}
	for _, shape := range []struct{ kind, block, cols, rows int }{
		{12, 144, 2048, 512}, {13, 176, 2048, 512}, {13, 176, 512, 2048}, {14, 210, 512, 2048},
	} {
		stride := shape.cols / 256 * shape.block
		data := make([]byte, stride*shape.rows)
		for i := range data {
			data[i] = byte(i*37 + i/113)
		}
		for i := 0; i < len(data); i += shape.block {
			if shape.kind == 14 {
				binary.LittleEndian.PutUint16(data[i+208:], 0x1400)
			} else {
				binary.LittleEndian.PutUint16(data[i:], 0x1800)
				binary.LittleEndian.PutUint16(data[i+2:], 0x1700)
			}
		}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		m := compute.PackedMatrix{Data: data, Kind: shape.kind, Cols: shape.cols, Rows: shape.rows}
		ptrs := make([]uintptr, len(single))
		for i := range ptrs {
			ptrs[i] = p.cache[&data[0]]
		}
		shared := shape.cols == 2048
		n := len(single)
		if shared {
			n /= 8
		}
		x := make([]float32, n*shape.cols)
		for i := range x {
			x[i] = float32(i*71%257-128) / 128
		}
		run := func(ids []int) []float32 {
			y := make([]float32, len(ids)*shape.rows)
			for i := range y {
				y[i] = float32(math.NaN())
			}
			if err := p.writeInput(p.x, x); err != nil {
				t.Fatal(err)
			}
			if err := p.writeInput(p.y, y); err != nil {
				t.Fatal(err)
			}
			if err := p.groupedProject(m, ids, ptrs, p.x, p.y, stride, shared, nil); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(p.y, y); err != nil {
				t.Fatal(err)
			}
			return y
		}
		want, got := run(single), run(grouped)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("shape=%+v slot=%d row=%d got %g want %g", shape, i/shape.rows, i%shape.rows, got[i], want[i])
			}
		}
		// 所有槽指向同一份测试权重，覆盖全满的 16 槽组及后面的尾组。
		p.MMQ = true
		mixed := run(grouped)
		p.MMQ = false
		for i, v := range mixed {
			if !(math.Abs(float64(v-want[i])) <= 1e-5*(1+math.Abs(float64(want[i])))) {
				t.Fatalf("MMQ shape=%+v slot=%d row=%d got %g want %g", shape, i/shape.rows, i%shape.rows, v, want[i])
			}
		}
	}
}

// 激活和量化合并后，逐字比较 int8、缩放系数和分组整数和，包含全零分组。
func TestPackSwiGLU(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	const n = 4096
	input := make([]float32, 2*n)
	for i := 16; i < len(input); i++ {
		input[i] = float32((i*37)%557-278) / 16
	}
	run := func(fused bool) []float32 {
		if err := p.writeInput(p.x, input); err != nil {
			t.Fatal(err)
		}
		launch := func(fn uintptr, ptrs ...uintptr) {
			args := make([]unsafe.Pointer, len(ptrs))
			for i := range ptrs {
				args[i] = unsafe.Pointer(&ptrs[i])
			}
			status := p.launch(fn, n/32, 1, 1, 32, 1, 1, 0, 0, &args[0], 0)
			runtime.KeepAlive(args)
			if err := p.check("pack test", status); err != nil {
				t.Fatal(err)
			}
		}
		// 两种实现写到不同地址，避免未写入的字沿用上轮结果。
		dst := p.y
		if fused {
			dst += 2 * n
		}
		up, stats := p.x+4*n, dst+n
		if fused {
			launch(p.packSwiGLU, p.x, up, dst, stats)
		} else {
			launch(p.swiglu, p.x, up)
			launch(p.packX8, p.x, dst, stats)
		}
		out := make([]float32, n/4+n/16*2)
		if err := p.readOutput(dst, out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	want, got := run(false), run(true)
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("packed data differ at word %d", i)
		}
	}
}

// 多放一行权重走通用 FP32 内核，逐项检查路由分数，包括末尾不足八个位置的情况。
func TestRouterBlock(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("build quant.hsaco and enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	const cols, rows = 2048, 256
	if p.bf16Block == 0 || p.router8 == 0 || p.bf16Block8 == 0 {
		t.Fatal("missing blocked projection kernels")
	}
	for _, kind := range []int{0, 30} {
		size := 4
		if kind == 30 {
			size = 2
		}
		data := make([]byte, (rows+1)*cols*size)
		for i := range len(data) / size {
			bits := math.Float32bits(float32(i%103-51) / 103)
			if size == 4 {
				binary.LittleEndian.PutUint32(data[i*size:], bits)
			} else {
				binary.LittleEndian.PutUint16(data[i*size:], uint16(bits>>16))
			}
		}
		if err := p.PreparePacked(data); err != nil {
			t.Fatal(err)
		}
		x := make([]float32, maxTokens*cols)
		for i := range x {
			x[i] = float32(i%73-36) / 73
		}
		for _, n := range []int{32, 33, 35, 36, 39, 40, 128, 255, 256, 257, 511, maxTokens} {
			run := func(r int) []float32 {
				y := make([]float32, n*r)
				m := compute.PackedMatrix{Kind: kind, Data: data[:r*cols*size], Rows: r, Cols: cols}
				if err := p.Dense(m, x[:n*cols], y); err != nil {
					t.Fatal(err)
				}
				return y
			}
			want, got := run(rows+1), run(rows)
			for i := range n {
				if !slices.Equal(want[i*(rows+1):i*(rows+1)+rows], got[i*rows:(i+1)*rows]) {
					t.Fatalf("projection kind=%d n=%d token=%d", kind, n, i)
				}
			}
		}
	}
}

// 对比分离的 hc_up + hc_mix 与融合的 wmma_hc_mix，验证逐项一致。
func TestFusedHCMix(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	const width, bottleneck, wide = 2048, 256, 8192
	downData := make([]byte, 260*(wide/32*34))
	upData := make([]byte, wide*(bottleneck/32*34))
	for _, buf := range [][]byte{downData, upData} {
		for block := 0; block < len(buf); block += 34 {
			binary.LittleEndian.PutUint16(buf[block:], 0x3800) // 0.5
			for j := 2; j < 34; j++ {
				buf[block+j] = byte((block/34*13+j*7)%251 - 125)
			}
		}
	}
	for _, buf := range [][]byte{downData, upData} {
		if err := p.PreparePacked(buf); err != nil {
			t.Fatal(err)
		}
	}
	down := compute.PackedMatrix{Data: downData, Kind: 8, Cols: wide, Rows: 260}
	up := compute.PackedMatrix{Data: upData, Kind: 8, Cols: bottleneck, Rows: wide}
	x := make([]float32, maxTokens*wide)
	for i := range x {
		x[i] = float32(i%97-48) / 97
	}
	if _, err := p.PrepareTiles([]compute.PackedMatrix{down, up}); err != nil {
		t.Fatal(err)
	}
	fusedFn := p.wmmaHCMix
	for _, n := range []int{9, 17, 32, 64, 256, 257, 511, maxTokens} {
		want := make([]float32, n*(width+4))
		p.wmmaHCMix = 0
		if err := p.MixStreams(down, up, compute.PackedMatrix{}, x[:n*wide], want, nil); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, n*(width+4))
		p.wmmaHCMix = fusedFn
		if err := p.MixStreams(down, up, compute.PackedMatrix{}, x[:n*wide], got, nil); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(want, got) {
			for i := range want {
				if want[i] != got[i] {
					t.Fatalf("n=%d index=%d got=%g want=%g", n, i, got[i], want[i])
				}
			}
		}
	}
}

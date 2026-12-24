//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/model/qwen4"
)

type verifyCapture struct {
	*Packed
	calls   [9]int
	pairs   [9]int
	samples [9][]verifySample
	head    compute.PackedMatrix
	input   []float32
}

type verifySample struct {
	w        compute.ExpertWeights
	table, x []float32
}

func (g *verifyCapture) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	if err := g.Packed.Experts(w, ids, weights, x, y); err != nil {
		return err
	}
	n := len(ids) / 8
	if n < 2 || n > 8 || w.Next == nil || !w.Next.DeviceRoute {
		return nil
	}
	// 前 3×512 个地址每个占两字，后面是 512 个配对槽号。
	s := verifySample{w, make([]float32, 3*512*2+512), nil}
	if err := g.check("read table", g.download(&s.table[0], g.table, uintptr(len(s.table)*4), deviceToHost)); err != nil {
		return err
	}
	g.calls[n]++
	for t := 0; t+1 < n; t += 2 {
		for i := 0; i < 8; i++ {
			for j := 8; j < 16; j++ {
				a, b := 2*(8*t+i), 2*(8*t+j)
				if math.Float32bits(s.table[a]) == math.Float32bits(s.table[b]) && math.Float32bits(s.table[a+1]) == math.Float32bits(s.table[b+1]) {
					g.pairs[n]++
				}
			}
		}
	}
	if n <= 3 && len(g.samples[n]) < 40 {
		s.x = make([]float32, n*2048)
		if err := g.check("read x", g.download(&s.x[0], g.x, uintptr(len(s.x)*4), deviceToHost)); err != nil {
			return err
		}

		g.samples[n] = append(g.samples[n], s)
	}
	return nil
}

func (g *verifyCapture) GreedyBatch(w compute.PackedMatrix, x []float32) ([]int, error) {
	g.head = w
	if len(g.input) < len(x) {
		g.input = append([]float32(nil), x...)
	}
	return g.Packed.GreedyBatch(w, x)
}

func TestVerifyKernels(t *testing.T) {
	prompt := os.Getenv("PERCH_VERIFY_PROMPT")
	if prompt == "" {
		t.Skip("run scripts/profile-verify")
	}
	m, err := qwen4.Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	g := &verifyCapture{Packed: p}
	m.MTP, m.GufoMTP, m.DeviceDecode = true, true, true
	p.WMMA, p.HalfDown, p.MMQ, p.DotExperts = true, true, true, true
	if err := m.Prepare(g); err != nil {
		t.Fatal(err)
	}
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), 256); err != nil || !ok {
		t.Fatal(ok, err)
	}
	ids, err := m.Encode(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 256 || p.pairedRoutes == 0 {
		t.Fatal("need 256 tokens and GPU routing")
	}
	for _, n := range []int{64, 128, 256} {
		g.calls, g.pairs = [9]int{}, [9]int{}
		r, err := m.RunIDs(ids[:n], 16)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Println("WIDTH", n, r.Widths, g.calls, g.pairs)
	}
	if len(g.input) == 0 {
		t.Fatal("no verify")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	read := func(addr uintptr, size int) []float32 {
		v := make([]float32, size)
		check(p.check("read results", p.download(&v[0], addr, uintptr(size*4), deviceToHost)))
		return v
	}
	equal := func(a, b []float32) {
		t.Helper()
		for i, v := range a {
			if math.Float32bits(v) != math.Float32bits(b[i]) {
				t.Fatalf("index %d baseline=%g new=%g", i, v, b[i])
			}
		}
	}
	measure := func(label string, n int, fn func(bool)) {
		for i := 0; i <= 7; i++ {
			for _, j := range []int{i % 2, 1 - i%2} {
				start := time.Now()
				for range 4 {
					fn(j == 1)
				}
				check(p.check("sync", p.mapped.sync(0)))
				if i > 0 {
					fmt.Printf("%s,%d,%d,%d,%.3f\n", label, n, j, i, float64(time.Since(start))/4e6)
				}
			}
		}
	}
	for _, n := range []int{1, 2, 3} {
		if len(g.input) < n*2048 || (n > 1 && len(g.samples[n]) != 40) {
			t.Fatalf("missing %d-row verification", n)
		}
		check(p.writeInput(p.x, g.input[:n*2048]))
		head := func(on bool) {
			p.DisableShortMM = !on
			check(p.dense(g.head, p.x, p.scratch, n, 2048, maxFloats))
		}
		head(false)
		ref := read(p.scratch, n*maxFloats)
		head(true)
		equal(ref, read(p.scratch, n*maxFloats))
		measure("HEAD", n, head)
		if n == 1 {
			continue
		}
		oldX, oldTable := p.x, p.table
		upload := func(addr uintptr, v []float32) {
			check(p.check("upload sample", p.upload(addr, &v[0], uintptr(len(v)*4), hostToDevice)))
		}
		// 各层输入独立常驻，计时区只提交 Gate/Up 和 Down。
		const step = 65536
		for i, s := range g.samples[n] {
			addr := p.scratch + uintptr(i*step)
			upload(addr, s.table)
			upload(addr+16384, s.x)
		}
		const output = 4 << 20
		parts := p.scratch + output
		size := n * (9*2048 + 1 + 9*512)
		layer := func(i int, on bool) {
			p.DisableReuse = !on
			p.table = p.scratch + uintptr(i*step)
			p.x = p.table + 16384
			check(p.decodeExperts(g.samples[n][i].w, parts, n))
		}
		for i := range g.samples[n] {
			layer(i, false)
			want := read(parts, size)
			upload(parts, make([]float32, size))
			layer(i, true)
			equal(want, read(parts, size))
		}
		measure("EXPERT", n, func(on bool) {
			for i := range g.samples[n] {
				layer(i, on)
			}
		})
		p.x, p.table = oldX, oldTable
	}

	// 每种列宽取一张最大矩阵，验证专用入口的所有输出。
	for _, cols := range []int{2048, 4096, 8192} {
		var w compute.PackedMatrix
		for _, m := range m.DenseQ8() {
			if m.Cols == cols && m.Rows > w.Rows {
				w = m
			}
		}
		if w.Rows == 0 {
			t.Fatalf("missing Q8 width %d", cols)
		}
		x := make([]float32, cols*3)
		for i := range x {
			x[i] = g.input[i%len(g.input)]
		}
		check(p.writeInput(p.x, x))
		for n := 1; n <= 3; n++ {
			if cols == 8192 && n == 1 {
				continue
			}
			proj := func(on bool) {
				p.DisableShortMM = !on
				check(p.dense(w, p.x, p.scratch, n, cols, w.Rows))
			}
			proj(false)
			want := read(p.scratch, n*w.Rows)
			proj(true)
			equal(want, read(p.scratch, n*w.Rows))
			measure(fmt.Sprintf("Q8_%d", cols), n, proj)
		}
	}
	// 各对依次覆盖完全重合、无重合、部分重合，奇数批次尾行单独算。
	w := g.samples[2][0].w
	for n := 2; n <= 8; n++ {
		x := make([]float32, n*2048)
		for i := range x {
			x[i] = float32(i%47-23) / 23
		}
		check(p.writeInput(p.x, x))
		inject := make([]float32, n*20)
		for row := 0; row < n; row++ {
			for j := 0; j < 8; j++ {
				id := j
				if row%2 == 1 {
					id = 7 - j + []int{0, 8, 4}[(row/2)%3]
				}
				inject[4*n+row*16+j] = float32(id)
			}
		}
		size := n * (9*2048 + 1 + 9*512)
		layer := func(on bool) []float32 {
			p.DisableReuse = !on
			p.mixedTokens, p.mixedRows = n, 256
			check(p.writeInput(p.y+uintptr(n*2048*4), inject))
			check(p.routeTables(w.Routed, n, p.x+uintptr(n*2048*4)))
			check(p.decodeExperts(w, p.scratch, n))
			return read(p.scratch, size)
		}
		want := layer(false)
		zero := make([]float32, size)
		check(p.check("clear", p.upload(p.scratch, &zero[0], uintptr(size*4), hostToDevice)))
		equal(want, layer(true))
	}
}

// 同一份 Q8_0 原始权重。覆盖 260 的输入步长、分两批的 6/8 行、
// 5/7 行及小矩阵回退。比较所有输出，不能只比较最终选中的词。
func TestVerifyQ8(t *testing.T) {
	if os.Getenv("PERCH_VERIFY_Q8") != "1" {
		t.Skip("run scripts/profile-verify --q8")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	fast, tiles, small := p.verifyQ8, p.verifyQ8Tiles, p.verifyQ8Small8
	flash := p.flashQ8
	for _, funcs := range flash {
		if slices.Contains(funcs[:], uintptr(0)) {
			t.Fatal("rebuild Flash-Next Q8 kernels")
		}
	}
	if tiles == 0 || small == 0 || slices.Contains(fast[:], uintptr(0)) {
		t.Fatal("rebuild Q8 kernels")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewPCG(22, 71))
	for _, s := range [][3]int{{12288, 2048, 2048}, {8192, 2048, 2048}, {2048, 4096, 4096}, {8192, 256, 260}, {260, 8192, 8192},
		{10240, 2560, 2560}, {2560, 6144, 6144}, {2048, 2560, 2564}, {2048, 6144, 6148}} {
		rows, cols, pitch := s[0], s[1], s[2]
		data := make([]byte, rows*cols/32*34)
		for i := range data {
			data[i] = byte(rng.Uint32())
			if i%34 == 1 {
				data[i] = byte(32 + rng.IntN(24))
			}
		}
		m := compute.PackedMatrix{Data: data, Kind: 8, Rows: rows, Cols: cols}
		check(p.PreparePacked(data))
		x := make([]float32, compute.MaxCopyRows*pitch)
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		check(p.writeInput(p.x, x))
		for _, n := range []int{2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32, 64} {
			fixed := cols == 2560 || cols == 6144
			if fixed && n > 8 {
				break
			}
			p.verifyRows = uint32(n)
			var want []float32
			for run := 0; run <= 5; run++ {
				for _, path := range []int{run % 2, 1 - run%2} {
					p.verifyQ8, p.verifyQ8Tiles, p.verifyQ8Small8 = [7]uintptr{}, 0, 0
					if fixed || path == 1 {
						p.verifyQ8, p.verifyQ8Tiles, p.verifyQ8Small8 = fast, tiles, small
					}
					// Compare the specialized shapes directly against the original
					// Q8 vector kernels, including the padded-pitch fallback.
					p.flashQ8 = [2][7]uintptr{}
					if path == 1 {
						p.flashQ8 = flash
					}
					project := func() { check(p.dense(m, p.x, p.y, n, pitch, rows)) }
					if run == 0 {
						got := make([]float32, n*rows)
						for i := range got {
							got[i] = float32(math.NaN())
						}
						check(p.writeInput(p.y, got))
						project()
						check(p.readOutput(p.y, got))
						if path == 0 {
							want = got
						} else if !slices.Equal(want, got) {
							t.Fatalf("Q8 mismatch %v n=%d", s, n)
						}
						continue
					}
					start := time.Now()
					for range 40 {
						project()
					}
					check(p.check("sync Q8", p.mapped.sync(0)))
					fmt.Printf("VERIFYQ8,%d,%d,%d,%d,%d,%.3f\n", rows, cols, n, path, run, float64(time.Since(start))/40000)
				}
			}
		}
	}
}

// 短批路由和索引投影与通用 GEMM 保持相同的累加顺序。
func TestVerifyProjections(t *testing.T) {
	if os.Getenv("PERCH_VERIFY_Q8") != "1" {
		t.Skip("run scripts/profile-verify --q8")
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
	rng := rand.New(rand.NewPCG(7, 13))
	x := make([]float32, 3*2048)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))
	for _, shape := range [][2]int{{0, 256}, {30, 128}, {30, 512}} {
		kind, rows := shape[0], shape[1]
		size := 4
		if kind == 30 {
			size = 2
		}
		data := make([]byte, rows*2048*size)
		for i := 0; i < len(data); i += size {
			v := math.Float32bits(rng.Float32()*2 - 1)
			for j := range size {
				data[i+j] = byte(v >> (8 * (j + 4 - size)))
			}
		}
		m := compute.PackedMatrix{Data: data, Kind: kind, Rows: rows, Cols: 2048}
		check(p.PreparePacked(data))
		for n := 2; n <= 3; n++ {
			var want []float32
			for run := 0; run <= 5; run++ {
				for _, mode := range []int{run % 2, 1 - run%2} {
					p.verifyRows = uint32(n * mode)
					project := func() { check(p.dense(m, p.x, p.y, n, 2048, rows)) }
					if run == 0 {
						got := make([]float32, n*rows)
						for i := range got {
							got[i] = float32(math.NaN())
						}
						check(p.writeInput(p.y, got))
						project()
						check(p.readOutput(p.y, got))
						if mode == 0 {
							want = got
						} else if !slices.Equal(want, got) {
							t.Fatalf("projection mismatch shape=%v n=%d", shape, n)
						}
						continue
					}
					start := time.Now()
					for range 150 {
						project()
					}
					check(p.check("sync", p.mapped.sync(0)))
					fmt.Printf("PROJ,%d,%d,%d,%d,%d,%.3f\n", kind, rows, n, mode, run, float64(time.Since(start))/150000)
				}
			}
		}
	}
}

func TestVerifyWideParity(t *testing.T) {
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
	rng := rand.New(rand.NewPCG(91, 37))
	fillQuant := func(kind, rows, cols int) compute.PackedMatrix {
		var stride int
		switch kind {
		case 0:
			stride = cols * 4
		case 8:
			stride = cols / 32 * 34
		case 12:
			stride = cols / 256 * 144
		case 13:
			stride = cols / 256 * 176
		case 14:
			stride = cols / 256 * 210
		case 30:
			stride = cols * 2
		}
		data := make([]byte, rows*stride)
		if kind == 0 || kind == 30 {
			size := 4
			if kind == 30 {
				size = 2
			}
			for i := 0; i < len(data); i += size {
				v := math.Float32bits(rng.Float32()*2 - 1)
				for j := range size {
					data[i+j] = byte(v >> (8 * (j + 4 - size)))
				}
			}
		} else {
			for i := range data {
				data[i] = byte(rng.Uint32())
			}
			block := stride / (cols / 256)
			if kind == 8 {
				block = 34
			}
			for b := 0; b < len(data); b += block {
				if kind == 14 {
					data[b+209] = byte(32 + rng.IntN(24))
				} else {
					data[b+1] = byte(32 + rng.IntN(24))
					if kind == 12 || kind == 13 {
						data[b+3] = byte(32 + rng.IntN(24))
					}
				}
			}
		}
		return compute.PackedMatrix{Data: data, Kind: kind, Rows: rows, Cols: cols}
	}

	x := make([]float32, 17*2048)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))

	// 1. K-quant single-token vs Generic packed_mv (@unpack)
	for _, kind := range []int{8, 12, 13, 14, 30, 0} {
		rows := 2048
		if kind == 0 {
			rows = 256
		}
		m := fillQuant(kind, rows, 2048)
		check(p.PreparePacked(m.Data))
		p.Generic, p.DisableShortMM = true, true
		check(p.dense(m, p.x, p.y, 1, 2048, rows))
		want := make([]float32, rows)
		check(p.readOutput(p.y, want))
		p.Generic, p.DisableShortMM = false, false
		got := make([]float32, rows)
		check(p.writeInput(p.y, make([]float32, rows)))
		check(p.dense(m, p.x, p.y, 1, 2048, rows))
		check(p.readOutput(p.y, got))
		for i := range want {
			if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
				t.Fatalf("n=1 kind=%d i=%d want=%g got=%g", kind, i, want[i], got[i])
			}
		}
	}

	// 2. Verify projections with complete tiles and partial tails
	for _, shape := range [][2]int{{8, 2048}, {8, 512}, {0, 256}, {30, 128}, {30, 2048}} {
		m := fillQuant(shape[0], shape[1], 2048)
		check(p.PreparePacked(m.Data))
		for _, n := range []int{2, 3, 4, 5, 6, 7, 8, 9, 14, 16, 17} {
			p.verifyRows = 0
			p.DisableShortMM, p.DisableVerifyProjections = true, true
			check(p.dense(m, p.x, p.y, n, 2048, shape[1]))
			want := make([]float32, n*shape[1])
			check(p.readOutput(p.y, want))

			p.verifyRows = uint32(n)
			p.DisableShortMM, p.DisableVerifyProjections = false, false
			check(p.writeInput(p.y, make([]float32, n*shape[1])))
			check(p.dense(m, p.x, p.y, n, 2048, shape[1]))
			got := make([]float32, n*shape[1])
			check(p.readOutput(p.y, got))
			for i := range want {
				if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
					t.Fatalf("proj shape=%v n=%d i=%d want=%g got=%g", shape, n, i, want[i], got[i])
				}
			}
		}
	}
	p.verifyRows = 0

	// 2b. Head Q6_K (248320 x 2048), including a single-row tail
	head := fillQuant(14, maxFloats, 2048)
	check(p.PreparePacked(head.Data))
	for _, n := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 16, 17} {
		p.DisableShortMM = true
		check(p.dense(head, p.x, p.scratch, n, 2048, maxFloats))
		want := make([]float32, n*maxFloats)
		check(p.check("read head", p.download(&want[0], p.scratch, uintptr(len(want)*4), deviceToHost)))
		p.DisableShortMM = false
		check(p.dense(head, p.x, p.scratch, n, 2048, maxFloats))
		got := make([]float32, n*maxFloats)
		check(p.check("read head", p.download(&got[0], p.scratch, uintptr(len(got)*4), deviceToHost)))
		for i := range want {
			if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
				t.Fatalf("head n=%d i=%d want=%g got=%g", n, i, want[i], got[i])
			}
		}
	}

	// 3. 4-way Routed + Shared Experts for n = 2..16
	check(p.SetMapped(true))
	expand := func(m compute.PackedMatrix, count int) compute.PackedMatrix {
		buf := make([]byte, len(m.Data)*count)
		for e := range count {
			for i, b := range m.Data {
				buf[e*len(m.Data)+i] = b ^ byte(e*3)
			}
		}
		m.Data = buf
		return m
	}
	shared := compute.ExpertFFN{
		Gate: fillQuant(8, 512, 2048),
		Up:   fillQuant(8, 512, 2048),
		Down: fillQuant(8, 2048, 512),
	}
	sharedGate := fillQuant(0, 1, 2048)
	for _, m := range []compute.PackedMatrix{shared.Gate, shared.Up, shared.Down, sharedGate} {
		check(p.PreparePacked(m.Data))
	}
	ffns := [2]compute.ExpertFFN{
		{Gate: expand(fillQuant(12, 512, 2048), 256), Up: expand(fillQuant(12, 512, 2048), 256), Down: expand(fillQuant(13, 2048, 512), 256)},
		{Gate: expand(fillQuant(13, 512, 2048), 256), Up: expand(fillQuant(13, 512, 2048), 256), Down: expand(fillQuant(14, 2048, 512), 256)},
	}
	_, ok, err := p.PrepareExperts([]compute.PackedMatrix{ffns[0].Gate, ffns[0].Up, ffns[0].Down, ffns[1].Gate, ffns[1].Up, ffns[1].Down}, 256)
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	for _, routed := range ffns {
		w := compute.ExpertWeights{Routed: routed, Shared: shared, SharedGate: sharedGate}
		for _, n := range []int{2, 3, 4, 5, 6, 7, 8, 14, 16} {
			inject := make([]float32, n*20)
			for row := range n {
				for j := range 8 {
					// Top-8 IDs are unique per token; shift window across tokens to hit 1x..5x+ repeats.
					inject[4*n+row*16+j] = float32((j + row%5) % 11)
				}
			}
			size := n * (9*2048 + 1 + 9*512)
			run := func(on bool) []float32 {
				p.DisableReuse = !on
				p.verifyRows = uint32(n)
				check(p.writeInput(p.x, x[:n*2048]))
				check(p.writeInput(p.y+uintptr(n*2048*4), inject))
				p.mixedTokens, p.mixedRows = n, 256
				check(p.routeTables(w.Routed, n, p.x+uintptr(n*2048*4)))
				zero := make([]float32, size)
				check(p.check("zero", p.upload(p.scratch, &zero[0], uintptr(size*4), hostToDevice)))
				check(p.decodeExperts(w, p.scratch, n))
				out := make([]float32, size)
				check(p.check("read", p.download(&out[0], p.scratch, uintptr(size*4), deviceToHost)))
				return out
			}
			want := run(false)
			got := run(true)
			for i := range want {
				if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
					t.Fatalf("experts gate=%d n=%d i=%d want=%g got=%g", routed.Gate.Kind, n, i, want[i], got[i])
				}
			}
		}
	}
	p.verifyRows = 0

	// 4. Compare the two register kernels independently of the tiled fast path.
	lds := p.deltaLDS
	p.deltaLDS = 0
	defer func() { p.deltaLDS = lds }()
	check(p.EnableGDNFMA())
	if p.deltaFMA2 == 0 {
		t.Fatal("missing delta8_fma2")
	}
	for _, tokens := range []uint32{512, 523} {
		in := make([]float32, int(tokens)*12288)
		params := make([]float32, int(tokens)*64)
		for i := range in {
			in[i] = (rng.Float32()*2 - 1) * 0.1
		}
		for i := range params {
			params[i] = 0.5 + rng.Float32()*0.4
		}
		check(p.check("in", p.upload(p.x, &in[0], uintptr(len(in)*4), hostToDevice)))
		check(p.check("params", p.upload(p.x+uintptr(len(in)*4), &params[0], uintptr(len(params)*4), hostToDevice)))

		fn2 := p.deltaFMA2
		p.deltaFMA2 = 0
		check(p.runDelta(0, true, p.x, p.y, p.x+uintptr(len(in)*4), tokens))
		check(p.runDelta(0, false, p.x, p.y, p.x+uintptr(len(in)*4), tokens))
		wantY := make([]float32, int(tokens)*4096)
		wantS := make([]float32, 32*128*128)
		check(p.check("read y", p.download(&wantY[0], p.y, uintptr(len(wantY)*4), deviceToHost)))
		check(p.check("read s", p.download(&wantS[0], p.state, uintptr(len(wantS)*4), deviceToHost)))

		p.deltaFMA2 = fn2
		check(p.runDelta(0, true, p.x, p.y, p.x+uintptr(len(in)*4), tokens))
		check(p.runDelta(0, false, p.x, p.y, p.x+uintptr(len(in)*4), tokens))
		gotY := make([]float32, int(tokens)*4096)
		gotS := make([]float32, 32*128*128)
		check(p.check("read y2", p.download(&gotY[0], p.y, uintptr(len(gotY)*4), deviceToHost)))
		check(p.check("read s2", p.download(&gotS[0], p.state, uintptr(len(gotS)*4), deviceToHost)))

		for i := range wantY {
			if math.Float32bits(wantY[i]) != math.Float32bits(gotY[i]) {
				t.Fatalf("delta8_fma2 output tokens=%d i=%d want=%g got=%g", tokens, i, wantY[i], gotY[i])
			}
		}
		for i := range wantS {
			if math.Float32bits(wantS[i]) != math.Float32bits(gotS[i]) {
				t.Fatalf("delta8_fma2 state tokens=%d i=%d want=%g got=%g", tokens, i, wantS[i], gotS[i])
			}
		}
	}
}

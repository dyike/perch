//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// Rotate sixteen mixer weights to keep the comparison larger than cache.
// The final four floats for each input are raw injection coefficients.
func TestFlashNextMixDown(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	fast := p.flashMixDown
	if fast == 0 {
		t.Fatal("missing flash_mix_down")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewPCG(47, 32))
	const count = 16
	var layers [count]compute.FlashNextMixer
	for i := range layers {
		layers[i] = compute.FlashNextMixer{Down: flashTestMatrix(t, p, rng, 8, 320, 10240), Up: flashTestMatrix(t, p, rng, 8, 10240, 320), Inject: flashTestMatrix(t, p, rng, 0, 4, 10240)}
	}
	x := make([]float32, compute.FlashNextVerifyRows*10240)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))
	for n := 1; n <= compute.FlashNextVerifyRows; n++ {
		var samples [2][]time.Duration
		var ref []float32
		out := make([]float32, count*n*2564)
		for round := range 8 {
			for _, path := range []int{round % 2, 1 - round%2} {
				p.flashMixDown = []uintptr{0, fast}[path]
				start := time.Now()
				for i, m := range layers {
					dst := p.y + uintptr(i*n*2564*4)
					check(p.runFlashMixer(m.Down, m.Up, m.Inject, p.x, dst, dst+uintptr(n*2560*4), n))
				}
				check(p.readOutput(p.y, out[:1]))
				if round > 0 {
					samples[path] = append(samples[path], time.Since(start)/count)
				}
				if round != 0 {
					continue
				}
				check(p.readOutput(p.y, out))
				if path == 0 {
					ref = slices.Clone(out)
					continue
				}
				for i, v := range out {
					if math.Float32bits(v) != math.Float32bits(ref[i]) {
						t.Fatalf("n=%d index=%d got %v want %v", n, i, v, ref[i])
					}
				}
			}
		}
		for _, v := range samples {
			slices.Sort(v)
		}
		t.Logf("n=%d original=%v fused=%v", n, samples[0][3], samples[1][3])
	}
}

func flashTestMatrix(t *testing.T, p *Packed, rng *rand.Rand, kind, rows, cols int) compute.PackedMatrix {
	size := rows * cols * 4
	if kind == 8 {
		size = rows * cols / 32 * 34
	} else if kind == 30 {
		size = rows * cols * 2
	}
	data := make([]byte, size)
	if kind == 8 {
		for i := range data {
			data[i] = byte(rng.Uint32())
			if i%34 == 1 {
				data[i] = byte(8 + rng.IntN(10))
			}
		}
	} else if kind == 30 {
		for i := 0; i < size; i += 2 {
			binary.LittleEndian.PutUint16(data[i:], uint16(math.Float32bits((rng.Float32()-0.5)/64)>>16))
		}
	} else {
		for i := 0; i < size; i += 4 {
			binary.LittleEndian.PutUint32(data[i:], math.Float32bits((rng.Float32()-0.5)/64))
		}
	}
	if err := p.PreparePacked(data); err != nil {
		t.Fatal(err)
	}
	return compute.PackedMatrix{Kind: kind, Rows: rows, Cols: cols, Data: data}
}

// One-hot inputs expose each signed byte independently of the WMMA
// reduction. Sweep all 256 codes in every byte position, including a
// partial final token tile and the last K32 block.
func TestFlashNextWideQ8Codes(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	if p.wideQKV == 0 || p.packQ8 == 0 || p.packHalf == 0 {
		t.Fatal("rebuild quant.hsaco with wide Q8 kernels")
	}
	p.WMMA = true
	const n, rows, cols = 129, 512, 2560
	data := make([]byte, rows*cols/32*34)
	for r := range rows {
		for b := range cols / 32 {
			off := (r*(cols/32) + b) * 34
			binary.LittleEndian.PutUint16(data[off:], 0x3c00) // FP16 scale 1
			for i := range 32 {
				data[off+2+i] = byte(r + 37*b + 13*i)
			}
		}
	}
	check(p.PreparePacked(data))
	w := compute.PackedMatrix{Kind: 8, Rows: rows, Cols: cols, Data: data}
	x := make([]float32, n*cols)
	for i := range n {
		x[i*cols+cols-n+i] = 1
	}
	check(p.writeInput(p.x, x))
	// Compare against the direct Q8 WMMA path, which reads the original
	// blocks without the packed byte permutation.
	wide := p.wideQKV
	p.wideQKV = 0
	check(p.dense(w, p.x, p.y, n, cols, rows))
	ref := make([]float32, n*rows)
	check(p.readOutput(p.y, ref))
	p.wideQKV = wide
	y := make([]float32, len(ref))
	for i := range y {
		y[i] = float32(math.NaN())
	}
	check(p.writeInput(p.y, y))
	var packing densePacking
	check(p.denseWith(w, p.x, p.y, n, cols, rows, &packing))
	if packing != packedDenseWide {
		t.Fatal("wide Q8 path was not used")
	}
	check(p.readOutput(p.y, y))
	for i, v := range y {
		r, c := i%rows, cols-n+i/rows
		want := float32(int8(data[(r*(cols/32)+c/32)*34+2+c%32]))
		// Both WMMA paths can differ from the exact integer by one
		// FP32 step at magnitude 128. Require identical output bits.
		if math.Float32bits(v) != math.Float32bits(ref[i]) || !(math.Abs(float64(v-want)) <= 0x1p-16) {
			t.Fatalf("row=%d column=%d got %g reference %g code %g", r, c, v, ref[i], want)
		}
	}
}

func TestFlashNextProjections(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashDualF32 == 0 || p.flashRouter8 == 0 || p.flashInject4 == 0 || p.flashIndex8 == 0 || p.flashHCMix == 0 {
		t.Fatal("rebuild Flash-Next projections")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewPCG(19, 5))
	const wide = 10240
	x := make([]float32, wide*compute.FlashNextBatch)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	check(p.writeInput(p.x, x))
	p.WMMA = true
	for _, shape := range [][2]int{{48, 48}, {512, 1}} {
		a, b := flashTestMatrix(t, p, rng, 0, shape[0], 2560), flashTestMatrix(t, p, rng, 0, shape[1], 2560)
		for _, n := range []int{1, 2, 3, 4, 33, 257, 1024, 1149, 2048, compute.FlashNextBatch} {
			ref := make([]float32, n*(a.Rows+b.Rows))
			got := make([]float32, len(ref))
			yb := p.y + uintptr(a.Rows*n*4)
			p.DisableDensePanel = true
			check(p.dense(a, p.x, p.y, n, a.Cols, a.Rows))
			check(p.dense(b, p.x, yb, n, b.Cols, b.Rows))
			check(p.readOutput(p.y, ref))
			p.DisableDensePanel = false
			check(p.writeInput(p.y, got))
			used, err := p.flashDual(a, b, p.y, yb, n)
			check(err)
			if used != (n <= 4) {
				t.Fatalf("n=%d dual=%t", n, used)
			}
			if !used {
				check(p.dense(a, p.x, p.y, n, a.Cols, a.Rows))
				check(p.dense(b, p.x, yb, n, b.Cols, b.Rows))
			}
			check(p.readOutput(p.y, got))
			if !slices.Equal(ref, got) {
				t.Fatalf("n=%d projections %v differ", n, shape)
			}
		}
	}
	for _, rows := range []int{128, 512} {
		m := flashTestMatrix(t, p, rng, 30, rows, 2560)
		for _, n := range []int{33, 2048} {
			ref, got := make([]float32, n*rows), make([]float32, n*rows)
			for path, out := range [][]float32{ref, got} {
				p.DisableDensePanel = path == 0
				check(p.writeInput(p.y, out))
				check(p.dense(m, p.x, p.y, n, m.Cols, rows))
				check(p.readOutput(p.y, out))
			}
			if !slices.Equal(ref, got) {
				t.Fatalf("n=%d BF16 index rows=%d differ", n, rows)
			}
		}
	}
	down := flashTestMatrix(t, p, rng, 8, 320, wide)
	up := flashTestMatrix(t, p, rng, 8, wide, 320)
	inj := flashTestMatrix(t, p, rng, 0, 4, wide)
	for _, n := range []int{128, 129, 513, 2048, compute.FlashNextBatch} {
		ref := make([]float32, n*2564)
		got := make([]float32, len(ref))
		fused := p.flashHCMix
		for path, out := range [][]float32{ref, got, got} {
			p.DisableDensePanel = path == 0
			p.flashHCMix = fused
			if path == 1 {
				p.flashHCMix = 0
			}
			clear(out)
			check(p.writeInput(p.y, out))
			check(p.runFlashMixer(down, up, inj, p.x, p.y, p.y+uintptr(n*2560*4), n))
			check(p.readOutput(p.y, out))
			if path > 0 && !slices.Equal(ref, got) {
				t.Fatalf("n=%d path=%d prefill mixer differs", n, path)
			}
		}
	}
	// Compare compact and materialized HC inputs, including partial
	// 16-row panels and the final group of four injection coefficients.
	weight := flashTestMatrix(t, p, rng, 0, 1, wide)
	if p.flashCompactInject(inj, 2047) != 0 {
		t.Fatal("compact mixer selected below 2048 rows")
	}
	joined := p.flashHCInject
	if joined == 0 {
		t.Fatal("rebuild Flash-Next HC injection kernel")
	}
	for _, n := range []int{2048, 2049, 2111, 4022, compute.FlashNextBatch} {
		c := flashCompactInput{rms: p.y, weight: p.cache[&weight.Data[0]], inject: p.flashCompactInject(inj, n)}
		if c.inject == 0 {
			t.Fatal("unexpected compact mixer selection")
		}
		d, u := p.flashMixerPanels(down, up, p.y, n)
		if d == 0 || u == 0 {
			t.Fatal("missing mixer panels")
		}
		dst := p.y + uintptr(n*wide*4)
		coeff := dst + uintptr(n*2560*4)
		for _, delta := range []uintptr{0, p.x + uintptr(n*wide*4)} {
			if delta != 0 && n*(wide+2560) > len(x) {
				continue
			}
			run := func(fn, src uintptr, compact *flashCompactInput) []float32 {
				check(p.writeInput(p.x, x))
				// Catch injection writes from inactive waves on a partial tile.
				const guard = 32 * 4
				out := make([]float32, n*2564+guard)
				copy(out[n*2564:], x[:guard])
				check(p.writeInput(dst, out))
				check(p.writeInput(coeff, x[:4*n]))
				check(p.clearFlashPanelTail(n, wide, 64))
				check(p.kernelGrid(fn, 4, uint32(n), 32, p.x, delta, coeff, c.weight, p.y, p.halfWorkspace))
				check(p.flashMixerPrefill(d, u, inj, src, dst, coeff, n, true, false, compact))
				check(p.readOutput(dst, out))
				if !slices.Equal(out[n*2564:], x[:guard]) {
					t.Fatalf("injection wrote past row %d", n)
				}
				return out[:n*2564]
			}
			want := run(p.flashResPack, p.y, nil)
			for _, kernel := range []uintptr{0, joined} {
				p.flashHCInject = kernel
				got := run(p.flashResCompact, p.x, &c)
				for i, v := range want {
					if math.Float32bits(v) != math.Float32bits(got[i]) {
						t.Fatalf("compact mixer differs n=%d delta=%t joined=%t index=%d", n, delta != 0, kernel != 0, i)
					}
				}
			}
		}
	}
}

// Compare every packed FP16 bit, including signed zeros and tail padding.
func TestFlashNextActivatePack(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashActivatePack == 0 {
		t.Fatal("missing flash_activate_pack")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	const rank = 320
	rng := rand.New(rand.NewPCG(320, 16))
	for _, n := range []int{128, 129, 513, 2049, 4022, 4096} {
		x := make([]float32, n*rank)
		for i := range x {
			x[i] = (rng.Float32() - 0.5) * 80
		}
		x[0] = math.Float32frombits(1 << 31)
		panels := uint32((n + 63) / 64 * 4)
		want := make([]float32, int(panels)*16*rank/2)
		got := make([]float32, len(want))
		for i := range got {
			got[i] = -1
		}
		check(p.writeInput(p.x, x))
		check(p.decodeKernel(p.flashNextAct, uint32(n*rank/32), p.x))
		check(p.kernelGrid(p.packHalf, rank/32, panels, 32, p.x, p.y, rank, rank, uintptr(n)))
		check(p.readOutput(p.y, want))
		check(p.writeInput(p.x, x))
		check(p.writeInput(p.y, got))
		check(p.kernelGrid(p.flashActivatePack, rank/32, panels, 32, p.x, p.y, uintptr(n)))
		check(p.readOutput(p.y, got))
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("n=%d packed word %d: %08x want %08x", n, i, math.Float32bits(v), math.Float32bits(want[i]))
			}
		}
	}
}

// Check both residual branches and every FP16 bit. Comparing only the final
// mixer output can hide isolated one-ULP changes in the packed panel.
func TestFlashNextResidualPack(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashResPack == 0 {
		t.Fatal("rebuild quant.hsaco with flash_next_residual_pack")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	const n, width = 128, 10240
	const size = n * width
	rng := rand.New(rand.NewPCG(128, 2560))
	input := make([]float32, size+size/4+4*n+width)
	for i := range input {
		input[i] = rng.Float32()*2 - 1
	}
	coeff := p.x + 5*size
	weight := coeff + 4*n*4
	for _, delta := range []uintptr{0, p.x + 4*size} {
		run := func(fused bool) []float32 {
			check(p.writeInput(p.x, input))
			if fused {
				check(p.kernelGrid(p.flashResPack, 4, n, 32, p.x, delta, coeff, weight, p.y, p.halfWorkspace))
			} else {
				check(p.kernelGrid(p.flashRes, 4, n, 32, p.x, delta, coeff, weight, p.y))
				check(p.kernelGrid(p.packHalf, width/32, n/16, 32, p.y, p.halfWorkspace, width, width, n))
			}
			result := make([]float32, size*2+size/2)
			check(p.readOutput(p.x, result[:size]))
			check(p.readOutput(p.y, result[size:2*size]))
			check(p.readOutput(p.halfWorkspace, result[2*size:]))
			return result
		}
		want, got := run(false), run(true)
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("delta=%t residual/norm/panel word %d: %08x want %08x", delta != 0, i, math.Float32bits(v), math.Float32bits(want[i]))
			}
		}
	}
}

func flashTestGDNWeights(t *testing.T, p *Packed, rng *rand.Rand) compute.DenseGDNWeights {
	t.Helper()
	const width = 2560
	matrix := func(kind, rows, cols int) compute.PackedMatrix { return flashTestMatrix(t, p, rng, kind, rows, cols) }
	weights := compute.DenseGDNWeights{
		QKV: matrix(8, gdnChannels, width), Gate: matrix(8, gdnValues, width), Out: matrix(8, width, gdnValues),
		Alpha: matrix(0, gdnHeads, width), Beta: matrix(0, gdnHeads, width),
		Conv: matrix(0, gdnChannels, 4).Data, Norm: matrix(0, 1, 128).Data,
		A: make([]byte, 4*gdnHeads), DT: matrix(0, 1, gdnHeads).Data,
	}
	// gates27 computes exp(A * softplus(x)). Positive random A would
	// amplify the state across batches until even the reference overflows.
	for h := range gdnHeads {
		binary.LittleEndian.PutUint32(weights.A[4*h:], math.Float32bits(-rng.Float32()/128))
	}
	return weights
}

// Compare consecutive partial and full accepts against the original
// per-prefix matrices, including a rewind on the very first (reset) batch.
func TestFlashNextGDNReplay(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	if p.gdn27.deltaTo == 0 {
		t.Fatal("run scripts/build-quant")
	}
	const width = 2560
	rng := rand.New(rand.NewPCG(48, 128))
	w := flashTestGDNWeights(t, p, rng)
	base, err := p.newGDN(w, width)
	check(err)
	g, err := p.newGDN(w, width)
	check(err)
	var r flashReplay
	check(p.prepareFlashReplay(&r))
	check(p.check("allocate reference", p.malloc(&base.snap, (compute.FlashNextVerifyRows-1)*denseStateBytes)))
	p.denseStates = append(p.denseStates, base.snap)
	got, want := make([]float32, gdnMatrix+gdnHistory), make([]float32, gdnMatrix+gdnHistory)
	reset := true
	for n := compute.FlashNextVerifyRows; n >= 2; n-- {
		for keep := 1; keep <= n; keep++ {
			x := make([]float32, width*n)
			for i := range x {
				x[i] = rng.Float32()*2 - 1
			}
			check(p.writeInput(p.x, x))
			check(base.run(reset, n))
			check(p.readOutput(p.x, want[:len(x)]))
			check(p.writeInput(p.x, x))
			g.replay = &r
			check(g.run(reset, n))
			g.replay = nil
			check(p.readOutput(p.x, got[:len(x)]))
			if !slices.Equal(got[:len(x)], want[:len(x)]) {
				t.Fatalf("output mismatch width=%d keep=%d", n, keep)
			}
			if keep < n {
				check(p.check("restore reference", p.copyGPU(base.state, base.snap+uintptr(keep-1)*denseStateBytes, denseStateBytes)))
				check(r.rewind(g, keep))
			}
			check(p.readOutput(base.state, want))
			check(p.readOutput(g.state, got[:gdnMatrix]))
			check(p.readOutput(g.history, got[gdnMatrix:]))
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) {
					t.Fatalf("width=%d keep=%d state[%d]=%g want %g", n, keep, i, v, want[i])
				}
			}
			reset = false
		}
	}
}

// Compare whole and partial tiles in one stream, including the three
// history rows used by the next convolution and the transition to decode.
func TestFlashNextGDNFusion(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	k := p.gdn27
	if k.input == 0 || k.qkvConv == 0 || k.boundary == 0 || k.headPack == 0 || k.tripleRows8 == 0 {
		t.Fatal("rebuild quant.hsaco with Flash Next GDN kernels")
	}
	check := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	rng := rand.New(rand.NewPCG(48, 128))
	const width = 2560
	weights := flashTestGDNWeights(t, p, rng)
	ref, err := p.newGDN(weights, width)
	check(err)
	fused, err := p.newGDN(weights, width)
	check(err)
	// Cross the four/eight-row dispatch boundary in both directions
	// without resetting the recurrent state or convolution history.
	for step, n := range []int{513, 514, 515, 519, 520, 528, 639, 640, compute.FlashNextBatch, 2049, 3072, 3071, 4022, 4095, 512, 1} {
		x := make([]float32, n*width)
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		run := func(g *DenseGDN) []float32 {
			check(p.writeInput(p.x, x))
			check(g.run(step == 0, n))
			v := make([]float32, len(x)+gdnMatrix+gdnHistory)
			check(p.readOutput(p.x, v[:len(x)]))
			check(p.readOutput(g.state, v[len(x):]))
			return v
		}
		p.gdn27.qkvConv, p.gdn27.headPack, p.gdn27.tripleRows8 = 0, 0, 0
		want := run(ref)
		p.gdn27 = k
		if n == 519 {
			// A previous module has the convolution but no joint input kernel.
			p.gdn27.input = 0
		}
		got := run(fused)
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d n=%d output/state/history[%d]=%g want %g", step, n, i, v, want[i])
			}
		}
	}
}

// Isolate the mixer from Down rounding. The same exactly representable
// values in both layouts must produce the same FP32 results.
func TestFlashNextHalfMix(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashMixHalf == 0 || p.flashBatchMix == 0 {
		t.Fatal("rebuild quant.hsaco with Flash-Next expert mixers")
	}
	const n, width = 3, 2560
	parts := make([]float32, n*11*width)
	packed := make([]float32, len(parts)/2)
	for i := range packed {
		// Two consecutive halves belong to channels of the same parity.
		c := (i/8)*16 + (i%4)*4 + (i%8)/4
		var bits uint32
		for j := range 2 {
			m := uint32((2*i+j)*71+13) % 1024
			parts[c+2*j] = 1 + float32(m)/1024
			bits |= (0x3c00 + m) << (16 * j)
		}
		packed[i] = math.Float32frombits(bits)
	}
	weights := make([]float32, n*32)
	for i := range weights {
		weights[i] = float32(i+1) / 101
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	gate := p.scratch + n*32*4
	check(p.writeInput(p.scratch, weights))
	check(p.writeInput(gate, []float32{-2, 0, 1.25}))
	run := func(fn uintptr, groups uint32, x []float32) []float32 {
		y := make([]float32, n*width)
		check(p.writeInput(p.x, x))
		check(p.launchPairMix(fn, groups, n, p.x, p.scratch, p.y, gate))
		check(p.readOutput(p.y, y))
		return y
	}
	want := run(p.flashBatchMix, width/32, parts)
	got := run(p.flashMixHalf, width/(16*32), packed)
	for i, v := range got {
		if v != want[i] {
			t.Fatalf("channel %d got %g want %g", i, v, want[i])
		}
	}
}

// Include a partial 64-token tile, an all-tied row and an FP16 overflow.
func TestFlashNextRouterRefine(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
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
	const n, width, rows = 513, 2560, 512
	rng := rand.New(rand.NewPCG(512, 16))
	router := flashTestMatrix(t, p, rng, 0, rows, width)
	x := make([]float32, n*width)
	for i := width; i < len(x); i++ {
		x[i] = rng.Float32()*2 - 1
	}
	x[width] = 70000
	check(p.writeInput(p.x, x))
	p.WMMA = true
	run := func(screen bool) []float32 {
		p.FlashRouterFP16 = screen
		check(p.flashRouterScores(router, p.y, n))
		y := make([]float32, n*rows)
		check(p.readOutput(p.y, y))
		return y
	}
	ref, got := run(false), run(true)
	screened := 0
	for token := range n {
		want := ref[token*rows : (token+1)*rows]
		tile := got[token*rows : (token+1)*rows]
		top := slices.Clone(want)
		slices.Sort(top)
		cutoff := top[rows-10]
		kept := 0
		for i, v := range tile {
			if math.IsInf(float64(v), -1) {
				if want[i] >= cutoff {
					t.Fatalf("token %d omitted expert %d in the top ten", token, i)
				}
				continue
			}
			if v != want[i] {
				t.Fatalf("token %d expert %d got %g want %g", token, i, v, want[i])
			}
			kept++
		}
		if kept == 16 && token >= 2 {
			screened++
		} else if kept != rows {
			t.Fatalf("token %d retained %d experts", token, kept)
		}
	}
	if screened == 0 {
		t.Fatal("shortlist was never used")
	}
}

// Exercise every expert, including the fixed shared slot, with a partial
// batch and a full batch. Routed slots can arrive in any order.
func TestFlashNextScatter(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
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
	const stride = 905216
	for _, n := range []int{325, compute.FlashNextBatch} {
		pitch := 10 * n
		table := make([]float32, 66*n) // 33 uint64 addresses per token
		expert := func(t, k int) int { return (13*t + 37*k) % 512 }
		for token := range n {
			for k := range 10 {
				table[token*66+2*k] = math.Float32frombits(uint32(expert(token, k) * stride))
			}
		}
		desc, slots := p.x+uintptr(len(table)*4), p.y+544*4
		check(p.writeInput(p.x, table))
		check(p.writeInput(desc, []float32{0, 0, math.Float32frombits(stride), 0}))
		run := func() {
			check(p.decodeKernel(p.flashClear, 544/32, p.y))
			check(p.decodeKernel(p.flashScatter, uint32(n), p.x, desc, p.y, slots, uintptr(pitch)))
		}
		run()
		counts := make([]float32, 513)
		check(p.readOutput(p.y, counts))
		seen := make([]bool, n*11)
		for e, c := range counts {
			size := int(math.Float32bits(c))
			if size > pitch || e == 512 && size != n {
				t.Fatalf("expert %d count %d", e, size)
			}
			if size == 0 {
				continue
			}
			row := make([]float32, size)
			check(p.readOutput(slots+uintptr(e*pitch*4), row))
			for i, v := range row {
				slot := int(math.Float32bits(v))
				if slot >= len(seen) || seen[slot] {
					t.Fatalf("expert %d invalid or duplicate slot %d", e, slot)
				}
				seen[slot] = true
				if e == 512 {
					if slot != 11*i+10 {
						t.Fatalf("shared slot %d got %d", i, slot)
					}
				} else if slot%11 == 10 || expert(slot/11, slot%11) != e {
					t.Fatalf("expert %d received slot %d", e, slot)
				}
			}
		}
		if i := slices.Index(seen, false); i >= 0 {
			t.Fatalf("missing slot %d", i)
		}
		const reps = 200
		var times [15]time.Duration
		for i := range times {
			start := time.Now()
			for range reps {
				run()
			}
			check(p.check("scatter sync", p.mapped.sync(p.stream)))
			times[i] = time.Since(start) / reps
		}
		slices.Sort(times[:])
		t.Logf("n=%d clear + scatter median %v", n, times[len(times)/2])
	}
}

// Check both the final residual-only pass and a compact HC panel crossing
// the 16-row boundary. Shared values deliberately fall between FP16 values.
func TestFlashNextCombineMoe(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	p.WMMA = true
	check(p.SetFlashNextGufo(true))
	const n, h = 17, 2560
	parts := make([]float32, n*6*h)
	weights := make([]float32, n*32)
	gates := make([]float32, n)
	inject := make([]float32, n*4)
	gamma := make([]float32, 4*h)
	raw := make([]float32, n*4*h)
	want := make([]float64, len(raw))
	for i := range gamma {
		gamma[i] = 1 + float32(i%29)/32
	}
	for i := range inject {
		inject[i] = float32(i%11 - 5)
	}
	for r := range n {
		gates[r] = float32(r%7 - 3)
		for k := range 10 {
			weights[r*32+k] = float32(k+r+1) / 128
		}
		for j := range h {
			idx := j/16*16 + j%2*8 + j%16/2
			shared := float32(1.00031 + float64(j%19)/32)
			parts[(6*r+5)*h+idx] = shared
			sum := float64(shared) / (1 + math.Exp(-float64(gates[r])))
			for k := range 10 {
				m := uint32((r*79 + k*107 + j*23) % 1024)
				a := (6*r*h + k*h/2) + idx/2
				parts[a] = math.Float32frombits(math.Float32bits(parts[a]) | ((0x3c00 + m) << (16 * (idx % 2))))
				sum += float64(weights[r*32+k]) * (1 + float64(m)/1024)
			}
			for s := range 4 {
				i := (r*4+s)*h + j
				raw[i] = float32(i%17) / 16
				want[i] = float64(raw[i]) + 2*sum/(1+math.Exp(-float64(inject[4*r+s])/4))
			}
		}
	}
	w, g, c, y, rms := p.scratch, p.scratch+4096, p.scratch+8192, p.scratch+12288, p.scratch+65536
	check(p.writeInput(w, weights))
	check(p.writeInput(g, gates))
	check(p.writeInput(c, inject))
	check(p.writeInput(y, gamma))
	check(p.writeInput(p.y, parts))
	for _, norm := range []uintptr{0, y} {
		check(p.writeInput(p.x, raw))
		check(p.kernelGrid(p.flashCombineMoe, n, 1, 256, p.y, w, g, p.x, c, norm, rms, p.halfWorkspace))
		got := make([]float32, len(raw))
		check(p.readOutput(p.x, got))
		for i, v := range got {
			if !(math.Abs(float64(v)-want[i]) < 3e-6) {
				t.Fatalf("norm=%x residual[%d]=%g want %g", norm, i, v, want[i])
			}
		}
	}
	scales := make([]float32, n*4)
	panel := make([]float32, 32*4*h/2)
	check(p.readOutput(rms, scales))
	check(p.readOutput(p.halfWorkspace, panel))
	for row, v := range scales {
		var ss float64
		for _, x := range want[row*h : (row+1)*h] {
			ss += x * x
		}
		scale := 1 / math.Sqrt(ss/h+1e-6)
		if !(math.Abs(float64(v)-scale) < 1e-6) {
			t.Fatalf("rms[%d]=%g want %g", row, v, scale)
		}
		for j := range h {
			r, k := row/4, row%4*h+j
			dst := r/16*16*4*h + k/16*256 + r%16*16 + k%16
			bits := uint16(math.Float32bits(panel[dst/2]) >> (16 * (dst % 2)))
			// All reference values here are positive normal numbers.
			x := math.Float32frombits((uint32(bits) << 13) + (112 << 23))
			expected := want[row*h+j] * scale * float64(gamma[k])
			if !(math.Abs(float64(x)-expected) < expected*0.0005) {
				t.Fatalf("panel[%d]=%g want %g", dst, x, expected)
			}
		}
	}
}

// The FP32 variant must preserve all rounding boundaries, including the
// normalized panel and the inverse RMS used by the compact HC mixer.
func TestFlashNextCombineExact(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_DIR") == "" {
		t.Skip("enable Flash Next HIP integration tests")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()
	if p.flashCombineExact == 0 {
		t.Fatal("rebuild quant.hsaco with Flash-Next FP32 combine")
	}
	const n, h = 32, 2560
	rng := rand.New(rand.NewPCG(10, 4))
	random := func(size int) []float32 {
		v := make([]float32, size)
		for i := range v {
			v[i] = rng.Float32()*4 - 2
		}
		return v
	}
	w, g, c, y, rms := p.scratch, p.scratch+4096, p.scratch+8192, p.scratch+12288, p.scratch+65536
	check(p.writeInput(w, random(n*32)))
	check(p.writeInput(g, random(n)))
	check(p.writeInput(c, random(n*4)))
	check(p.writeInput(y, random(4*h)))
	check(p.writeInput(p.y, random(n*11*h)))
	raw := random(n * 4 * h)
	delta := p.x + uintptr(len(raw)*4)
	run := func(fused bool) []float32 {
		check(p.writeInput(p.x, raw))
		check(p.writeInput(rms, make([]float32, n*4)))
		check(p.writeInput(p.halfWorkspace, make([]float32, len(raw)/2)))
		if fused {
			check(p.kernelGrid(p.flashCombineExact, n, 1, 128, p.y, w, g, p.x, c, y, rms, p.halfWorkspace))
		} else {
			check(p.launchPairMix(p.flashBatchMix, h/32, n, p.y, w, delta, g))
			check(p.kernelGrid(p.flashResCompact, 4, n, 32, p.x, delta, c, y, rms, p.halfWorkspace))
		}
		out := make([]float32, len(raw)*3/2+n*4)
		check(p.readOutput(p.x, out[:len(raw)]))
		check(p.readOutput(rms, out[len(raw):len(raw)+n*4]))
		check(p.readOutput(p.halfWorkspace, out[len(raw)+n*4:]))
		return out
	}
	want, got := run(false), run(true)
	for i, v := range got {
		if math.Float32bits(v) != math.Float32bits(want[i]) {
			t.Fatalf("FP32 combine[%d] got %08x want %08x", i, math.Float32bits(v), math.Float32bits(want[i]))
		}
	}
}

// The verification head has no injection. Batching must preserve every
// row, including those that are discarded when a draft misses.
func TestFlashNextVerifyMixer(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	rng := rand.New(rand.NewPCG(81, 5))
	down := flashTestMatrix(t, p, rng, 8, 320, 10240)
	up := flashTestMatrix(t, p, rng, 8, 10240, 320)
	const rows = compute.FlashNextVerifyRows
	x := make([]float32, rows*10240)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	mix := func(in, out []float32) {
		if err := p.FlashNextMix(down, up, compute.PackedMatrix{}, in, out); err != nil {
			t.Fatal(err)
		}
	}
	ref := make([]float32, rows*2560)
	for i := range rows {
		mix(x[i*10240:(i+1)*10240], ref[i*2560:(i+1)*2560])
	}
	for n := 2; n <= rows; n++ {
		out := make([]float32, n*2560)
		mix(x[:n*10240], out)
		for i, v := range out {
			if math.Float32bits(v) != math.Float32bits(ref[i]) {
				t.Fatalf("n=%d index=%d got %v want %v", n, i, v, ref[i])
			}
		}
		if n != 2 && n != 4 && n != 8 {
			continue
		}
		var samples [2][]time.Duration
		for round := range 10 {
			for _, path := range []int{round % 2, 1 - round%2} {
				start := time.Now()
				for range 16 {
					if path == 0 {
						for j := range n {
							mix(x[j*10240:(j+1)*10240], out[j*2560:(j+1)*2560])
						}
					} else {
						mix(x[:n*10240], out)
					}
				}
				if round > 0 {
					samples[path] = append(samples[path], time.Since(start)/16)
				}
			}
		}
		for _, v := range samples {
			slices.Sort(v)
		}
		t.Logf("n=%d serial=%v batch=%v", n, samples[0][4], samples[1][4])
	}
}

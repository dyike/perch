//go:build hip && linux && amd64

package hip

import (
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"
	"time"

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
	if err != nil || words != (255+(maxTokens*8-255+63)/64)*pairWords {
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
			const n = maxTokens
			ids := make([]int, n*8)
			for i := range ids {
				ids[i] = i % 8
			}
			ids[0] = 8
			ids[1] = 9
			for i := 2; i < 18; i++ {
				ids[i*8+1] = 9
			}
			for i := 18; i < 58; i++ {
				ids[i*8+2] = 9
			}
			// 64 槽以内直接读，65 槽开始共享输入。129 槽还会产生单槽尾块。
			const experts = 14
			for j, count := range []int{63, 64, 65, 129} {
				for token := range count {
					ids[token*8+3+j] = 10 + j
				}
			}
			makeWeight := func(seed, format int) compute.PackedMatrix {
				block := map[int]int{12: 144, 13: 176, 14: 210}[format]
				size := 512 * 8 * block
				data := make([]byte, 256*size)
				for i := 0; i < experts*size; i++ {
					data[i] = byte((i*37 + i/113 + seed) % 256)
				}
				for i := 0; i < experts*size; i += block {
					if format == 14 {
						binary.LittleEndian.PutUint16(data[i+208:], 0x0800)
						continue
					}
					binary.LittleEndian.PutUint16(data[i:], 0x0800)
					binary.LittleEndian.PutUint16(data[i+2:], 0x0700)
				}
				return compute.PackedMatrix{Kind: format, Data: data, Rows: 512, Cols: 2048}
			}
			f := compute.ExpertFFN{Gate: makeWeight(3, kind), Up: makeWeight(97, kind), Down: makeWeight(41, kind+1)}
			f.Down.Rows, f.Down.Cols = 2048, 512
			if _, ok, err := p.PrepareExperts([]compute.PackedMatrix{f.Gate, f.Up, f.Down}, 256); err != nil || !ok {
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
			if used, err := p.pairedGate(f, ids, p.x, p.y, &downPlan{}); err != nil || !used {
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
			// 同一份激活值交给普通 FP32 Down，与半精度直接消费的结果比较。
			ref := make([]float32, len(ids)*2048)
			if err := p.Mul(f.Down.Data, f.Down.Kind, 512, 2048, ids, got, ref); err != nil {
				t.Fatal(err)
			}
			p.HalfDown = true
			var plan downPlan
			if err := p.writeInput(p.x, x); err != nil {
				t.Fatal(err)
			}
			if used, err := p.pairedGate(f, ids, p.x, p.y, &plan); err != nil || !used || plan.kernel == 0 {
				t.Fatalf("half-down %t %v", used, err)
			}
			dst := p.y + workspace
			if err := p.projectHalf(plan, p.y, dst, len(ids)); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, len(ref))
			if err := p.readOutput(dst, out); err != nil {
				t.Fatal(err)
			}
			diff, norm = 0, 0
			for i, v := range ref {
				d := float64(v - out[i])
				diff += d * d
				norm += float64(v) * float64(v)
			}
			rel = math.Sqrt(diff / norm)
			t.Logf("Down kind=%d relative error=%g", f.Down.Kind, rel)
			if !(rel < 0.003) {
				t.Fatal("half down projection mismatch")
			}
			// 改由 GPU 收集槽号。原子加不保证处理顺序，输出仍按原始槽号逐位一致。
			if os.Getenv("PERCH_COMPARE_GATE") == "1" && (p.gate128[kind-12] == 0 || p.prefillRoutes == 0) {
				t.Fatal("missing GPU gate kernels")
			}
			if p.prefillRoutes == 0 {
				t.Skip("missing device route kernels")
			}
			inject := make([]float32, n*(4+16))
			for slot, id := range ids {
				inject[4*n+(slot/8)*16+slot%8] = float32(id)
			}
			if err := p.writeInput(p.y+n*2048*4, inject); err != nil {
				t.Fatal(err)
			}
			clear(ref)
			if err := p.writeInput(dst, ref); err != nil {
				t.Fatal(err)
			}
			p.mixedTokens, p.mixedRows = n, 256
			if err := p.devicePairs(f, n, p.x+n*2048*4, p.y, dst, false, p.deviceDown, 0, 0); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(dst, ref); err != nil {
				t.Fatal(err)
			}
			for i, v := range out {
				if math.Float32bits(v) != math.Float32bits(ref[i]) {
					t.Fatalf("slot=%d col=%d host=%g device=%g", i/2048, i%2048, v, ref[i])
				}
			}
			// 半精度路径把每 16 列的奇偶项分开写回，合并后必须恢复原列序。
			if p.mixHalf == 0 {
				t.Fatal("missing half output kernels")
			}
			coeff := p.x + n*2048*4
			runWide := func(kernels *Packed) {
				t.Helper()
				if err := p.writeInput(p.y+n*2048*4, inject); err != nil {
					t.Fatal(err)
				}
				p.mixedTokens, p.mixedRows = n, 256
				gate, down := p.wideGate, p.wideDown
				p.wideGate, p.wideDown = kernels.wideGate, kernels.wideDown
				err := p.devicePairs(f, n, coeff, p.y, dst, false, p.wideDown, 0, 0)
				p.wideGate, p.wideDown = gate, down
				if err != nil {
					t.Fatal(err)
				}
			}
			// 两个 FP16 槽值打包在一个字里。复用 FP32 参考区的两半比较全部原始位。
			before, after := ref[:len(ref)/2], ref[len(ref)/2:]
			module := os.Getenv("PERCH_COMPARE_HOT")
			old := p
			if module != "" {
				var err error
				old, err = OpenPacked(module)
				if err != nil {
					t.Fatal(err)
				}
				defer old.Close()
			}
			runWide(old)
			if err := p.readOutput(dst, before); err != nil {
				t.Fatal(err)
			}
			clear(after)
			if err := p.writeInput(dst, after); err != nil {
				t.Fatal(err)
			}
			if _, err := p.PrepareGatePanels([]compute.PackedMatrix{f.Gate, f.Up, f.Down}); err != nil {
				t.Fatal(err)
			}
			runWide(p)
			if err := p.readOutput(dst, after); err != nil {
				t.Fatal(err)
			}
			for i, v := range after {
				if math.Float32bits(v) != math.Float32bits(before[i]) {
					t.Fatalf("wide projection word %d: got %08x want %08x", i, math.Float32bits(v), math.Float32bits(before[i]))
				}
			}
			weights := make([]float32, len(ids))
			for i := range weights {
				weights[i] = float32(i%8+1) / 32
			}
			combined := make([]float32, n*2048)
			shared, scalar := p.y, p.y+n*2048*4
			for addr, values := range map[uintptr][]float32{coeff: weights, shared: combined, scalar: make([]float32, n)} {
				if err := p.writeInput(addr, values); err != nil {
					t.Fatal(err)
				}
			}
			if err := p.launchPairMix(p.mixHalf, 4, n, dst, coeff, shared, scalar); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(shared, combined); err != nil {
				t.Fatal(err)
			}
			for i, got := range combined {
				var want float32
				for j := range 8 {
					slot := i/2048*8 + j
					v := float64(out[slot*2048+i%2048])
					// IEEE binary16 有 11 位有效数，最小步长为 2^-24。
					_, exp := math.Frexp(v)
					unit := math.Ldexp(1, max(exp-11, -24))
					rounded := float32(math.RoundToEven(v/unit) * unit)
					want += rounded * weights[slot]
				}
				if got != want {
					t.Fatalf("half mix index=%d got=%g want=%g", i, got, want)
				}
			}
			if p.lastRoutes == 0 {
				t.Fatal("missing last_routes")
			}
			if err := p.writeInput(p.y+n*2048*4, inject); err != nil {
				t.Fatal(err)
			}
			for i := range ref {
				ref[i] = -1
			}
			if err := p.writeInput(dst, ref); err != nil {
				t.Fatal(err)
			}
			p.mixedTokens, p.mixedRows = n, 256
			if err := p.devicePairs(f, n, p.x+n*2048*4, p.y, dst, true, p.deviceDown, 0, 0); err != nil {
				t.Fatal(err)
			}
			if err := p.readOutput(dst, ref); err != nil {
				t.Fatal(err)
			}
			for i, v := range out {
				if i < (n-1)*8*2048 {
					v = -1
				}
				if math.Float32bits(v) != math.Float32bits(ref[i]) {
					t.Fatalf("last route slot=%d col=%d want=%g got=%g", i/2048, i%2048, v, ref[i])
				}
			}

			// 一行命中八个不同专家。32 行刚好产生 256 个单行尾块，
			// 检查按原始槽数分配会覆盖的共享专家区。
			const small = 32
			routes := make([]float32, small*20)
			for j := range small * 8 {
				routes[4*small+j/8*16+j%8] = float32(j)
			}
			guard := p.y + uintptr(widePairTiles(small*8)*128*512*2)
			sentinel := []float32{13, 17, 19, 23}
			if err := p.writeInput(guard, sentinel); err != nil {
				t.Fatal(err)
			}
			if err := p.writeInput(p.y+small*2048*4, routes); err != nil {
				t.Fatal(err)
			}
			p.mixedTokens, p.mixedRows = small, 256
			if err := p.devicePairs(f, small, p.x+small*2048*4, p.y, dst, false, p.wideDown, 0, 0); err != nil {
				t.Fatal(err)
			}
			var check [4]float32
			if err := p.readOutput(guard, check[:]); err != nil {
				t.Fatal(err)
			}
			for j, v := range check {
				if v != sentinel[j] {
					t.Fatalf("wide projection overwrote shared workspace: %v", check)
				}
			}

		})
	}
}

// 两个半精度元素作为一个原始 32 位字读回，同时检查共享门的 FP32 累加顺序。
func TestPairKernelInputGate(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("run scripts/test-mixed")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	testInputGate(t, p, p.pairInputGate, 129, 2048)
	for _, n := range []int{48, 96, 325, 1024, 2049, 4096} {
		testInputGate(t, p, p.flashInputGate, n, 2560)
	}
}

func testInputGate(t *testing.T, p *Packed, fn uintptr, n, cols int) {
	t.Helper()
	if fn == 0 {
		t.Fatalf("missing input gate for %d columns", cols)
	}
	w := compute.PackedMatrix{Kind: 0, Rows: 1, Cols: cols, Data: make([]byte, cols*4)}
	for k := range cols {
		binary.LittleEndian.PutUint32(w.Data[k*4:], math.Float32bits(float32(k%73-36)/37))
	}
	if err := p.PreparePacked(w.Data); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, n*cols)
	for i := range x {
		x[i] = float32((i*17+i/389)%211-105) / 103
	}
	if err := p.writeInput(p.x, x); err != nil {
		t.Fatal(err)
	}
	words := n*cols/2 + n
	scalar := p.y + uintptr(n*cols*2)
	run := func(fused bool) {
		if fused {
			if err := p.decodeKernel(fn, uint32(n), p.x, p.y, p.cache[&w.Data[0]], scalar); err != nil {
				t.Fatal(err)
			}
			return
		}
		if err := p.dense(w, p.x, scalar, n, cols, 1); err != nil {
			t.Fatal(err)
		}
		if err := p.decodeKernel(p.pairInput, uint32(n*cols/128), p.x, p.y); err != nil {
			t.Fatal(err)
		}
	}
	run(false)
	want, got := make([]float32, words), make([]float32, words)
	if err := p.readOutput(p.y, want); err != nil {
		t.Fatal(err)
	}
	if err := p.writeInput(p.y, got); err != nil {
		t.Fatal(err)
	}
	run(true)
	if err := p.readOutput(p.y, got); err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if math.Float32bits(v) != math.Float32bits(want[i]) {
			t.Fatalf("word %d: got %08x want %08x", i, math.Float32bits(v), math.Float32bits(want[i]))
		}
	}
	if cols != 2560 {
		return
	}
	// Time both launches together and alternate the order on each round.
	const repeats = 10
	var times [2][]time.Duration
	for round := range 16 {
		for _, path := range []int{round % 2, 1 - round%2} {
			start := time.Now()
			for range repeats {
				run(path == 1)
			}
			if err := p.check("sync", p.mapped.sync(p.stream)); err != nil {
				t.Fatal(err)
			}
			if round > 0 {
				times[path] = append(times[path], time.Since(start)/repeats)
			}
		}
	}
	for _, v := range times {
		slices.Sort(v)
	}
	t.Logf("n=%d separate=%v fused=%v", n, times[0][7], times[1][7])
}

// Flash-Next down projection reads pairs of interleaved FP16 values.
// Compare their raw bits, including signed zero, against the two launches.
func TestFlashNextSwiGLUPack(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashSwiGLUPack == 0 {
		t.Fatal("missing fn_swiglu_pack")
	}
	const n = 2048 * 11 * 640
	gate, up := make([]float32, n), make([]float32, n)
	for i := range gate {
		gate[i] = float32((i*17)%4093-2046) / 111
		up[i] = float32((i*31)%4099-2049) / 333
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(p.writeInput(p.y, up))
	var times [2][]time.Duration
	ref := make([]float32, n/2)
	got := make([]float32, n/2)
	for i := range 16 {
		check(p.writeInput(p.x, gate))
		start := time.Now()
		if i%2 == 0 {
			check(p.decodeKernel(p.swiglu, n/32, p.x, p.y))
			check(p.decodeKernel(p.pairInput, n/128, p.x, p.scratch))
		} else {
			check(p.decodeKernel(p.flashSwiGLUPack, n/32, p.x, p.y, p.scratch))
		}
		check(p.readOutput(p.scratch, got[:1]))
		if i >= 2 {
			times[i%2] = append(times[i%2], time.Since(start))
		}
		if i == 0 {
			check(p.readOutput(p.scratch, ref))
		}
	}
	check(p.readOutput(p.scratch, got))
	for i, x := range got {
		if math.Float32bits(x) != math.Float32bits(ref[i]) {
			t.Fatalf("packed word %d got %08x want %08x", i, math.Float32bits(x), math.Float32bits(ref[i]))
		}
	}
	for _, v := range times {
		slices.Sort(v)
	}
	t.Logf("2048 rows median separate=%v fused=%v", times[0][3], times[1][3])
}

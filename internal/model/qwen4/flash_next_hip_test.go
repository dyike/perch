//go:build hip && linux && amd64

package qwen4

import (
	"cmp"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

func TestFlashNextExperts(t *testing.T) {
	path := os.Getenv("PERCH_FLASH_NEXT_MTP")
	if path == "" {
		t.Skip("set PERCH_FLASH_NEXT_MTP")
	}
	w, err := OpenFlashNextMTP(path)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	checkFlashNextExperts(t, w.Experts, w.Router)
}

func TestFlashNextTrunkExperts(t *testing.T) {
	w := openTestFlashNext(t)
	layers := []int{0, 2, 4, 47}
	if os.Getenv("PERCH_FLASH_NEXT_ALL") == "1" {
		layers = make([]int, 48)
		for i := range layers {
			layers[i] = i
		}
	}
	for _, layer := range layers {
		t.Run(strconv.Itoa(layer), func(t *testing.T) {
			e, router, err := w.Experts(layer)
			if err != nil {
				t.Fatal(err)
			}
			checkFlashNextExperts(t, e, router)
		})
	}
}

func checkFlashNextExperts(t *testing.T, e compute.ExpertWeights, router compute.PackedMatrix) {
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()

	for _, f := range []compute.ExpertFFN{e.Shared, e.Routed} {
		for _, m := range []compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			check(p.PreparePacked(m.Data))
		}
	}
	check(p.PreparePacked(e.SharedGate.Data))
	x := make([]float32, 2560)
	for i := range x {
		x[i] = float32((i*17+i/31)%97-48) / 32
	}
	ids := []int{511, 0, 257, 256, 34, 91, 313, 77, 456, 8}
	weights := []float32{.2, .18, .15, .12, .1, .08, .07, .05, .03, .02}
	ref := make([]float32, len(x))
	for slot, id := range append(slices.Clone(ids), 0) {
		f := e.Routed
		var scale float32
		if slot == len(ids) {
			f = e.Shared
			scale = 1 / (1 + float32(math.Exp(-float64(denseReference(e.SharedGate, x)[0]))))
		} else {
			scale = weights[slot]
		}
		mul := func(m compute.PackedMatrix, in []float32) []float32 {
			size := rowBytes(m.Kind, m.Cols) * m.Rows
			m.Data = m.Data[id*size : (id+1)*size]
			return denseReference(m, in)
		}
		g, u := mul(f.Gate, x), mul(f.Up, x)
		for i, v := range g {
			g[i] = v / (1 + float32(math.Exp(-float64(v)))) * u[i]
		}
		for i, v := range mul(f.Down, g) {
			ref[i] += scale * v
		}
	}
	got := make([]float32, len(x))
	bad := slices.Clone(ids)
	bad[0] = 512
	if err := p.FlashNextExperts(e, bad, weights, x, got); err == nil {
		t.Fatal("accepted expert 512")
	}
	for _, mapped := range []bool{false, true} {
		check(p.SetMapped(mapped))
		times := [2][]time.Duration{}
		for r := range 32 {
			for j := range 2 {
				k := (r + j) % 2
				p.SplitDecodeExperts = k == 0
				start := time.Now()
				check(p.FlashNextExperts(e, ids, weights, x, got))
				elapsed := time.Since(start)
				if r > 0 {
					times[k] = append(times[k], elapsed)
					continue
				}
				var diff, norm float64
				for i, v := range got {
					d := float64(v - ref[i])
					diff += d * d
					norm += float64(ref[i]) * float64(ref[i])
				}
				rel := math.Sqrt(diff / norm)
				t.Logf("variant=%d relative L2=%g", k, rel)
				if !(rel < 0.0001) {
					t.Fatal("expert output mismatch")
				}
			}
		}
		for i, v := range times {
			slices.Sort(v)
			t.Logf("mapped=%t generic=%t median=%v", mapped, i == 0, v[len(v)/2])
		}
	}

	check(p.PreparePacked(router.Data))
	for _, tie := range []bool{false, true} {
		if tie {
			router.Data = make([]byte, len(router.Data))
			check(p.PreparePacked(router.Data))
		}
		scores := denseReference(router, x)
		sorted := make([]int, len(scores))
		for j := range sorted {
			sorted[j] = j
		}
		slices.SortStableFunc(sorted, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
		ids = sorted[:10]
		for i, id := range ids {
			weights[i] = scores[id]
		}
		softmax(weights)
		p.SplitDecodeExperts = false
		check(p.FlashNextExperts(e, ids, weights, x, ref))
		for _, mapped := range []bool{false, true} {
			check(p.SetMapped(mapped))
			check(p.FlashNextMoE(e, router, x, got))
			var diff, norm float64
			for i, v := range got {
				d := float64(v - ref[i])
				diff += d * d
				norm += float64(ref[i]) * float64(ref[i])
			}
			rel := math.Sqrt(diff / norm)
			t.Logf("router mapped=%t tie=%t relative L2=%g", mapped, tie, rel)
			if !(rel < 0.0001) {
				t.Fatal("routing mismatch")
			}
			if !tie && mapped {
				var times [2][]time.Duration
				for r := range 32 {
					for j := range 2 {
						k := (r + j) % 2
						p.SplitDecodeExperts = k == 0
						start := time.Now()
						check(p.FlashNextMoE(e, router, x, got))
						elapsed := time.Since(start)
						if r > 0 {
							times[k] = append(times[k], elapsed)
						}
					}
				}
				for i, v := range times {
					slices.Sort(v)
					t.Logf("MoE with router generic=%t median=%v", i == 0, v[len(v)/2])
				}
			}
		}
	}
}

// Exercise independent cold prompts at the model limit. Keep the dense
// regression test separate because its reference retains FP32 KV.
func TestFlashNextLongKV(t *testing.T) {
	capacity := compute.FlashNextContext
	counts := []int{8804, 17070}
	scale := os.Getenv("PERCH_FLASH_NEXT_SCALE")
	switch scale {
	case "1":
		// Allow the short lookup cases to use the same FP16 KV allocation.
		if os.Getenv("PERCH_FLASH_NEXT_32K") == "1" {
			counts = append([]int{320, 2250}, counts...)
		}
	case "history":
		// Warm up, compare full and KV-only in ABBA order, then check 128K.
		counts = []int{320, 2250, 2250, 2250, 2250, 8804}
	case "tail":
		// One short batch and one full batch followed by a short tail.
		capacity, counts = 32768, []int{30, 320}
	default:
		t.Skip("set PERCH_FLASH_NEXT_SCALE=1 for 128K and 256K or tail for short batches, history for KV-only A/B")
	}
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err := gpu.EnableHalfKV(); err != nil {
		t.Fatal(err)
	}
	gpu.WMMA, gpu.TiledKV = true, true
	gpu.HalfOutput = os.Getenv("PERCH_FLASH_NEXT_HALF_OUTPUT") == "1"
	if os.Getenv("PERCH_FLASH_NEXT_GUFO") == "1" {
		if err := gpu.SetFlashNextGufo(true); err != nil {
			t.Fatal(err)
		}
	}
	gpu.FlashRouterFP16 = os.Getenv("PERCH_FLASH_NEXT_ROUTER_F16") == "1"
	start := time.Now()
	s, err := w.NewSessionWithContext(gpu, capacity)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("load", time.Since(start))
	// Report only completed batches. The span already synchronizes to
	// expose its output, so this does not add a device barrier.
	span := s.spans[1]
	forceFull := false
	s.spans[1] = func(pos int, res []float32) error {
		if forceFull {
			s.verify[1].KVOnly = false
		}
		if pos == 0 {
			start = time.Now()
		}
		err := span(pos, res)
		end := pos + len(res)/(4*flashWidth)
		if err == nil && end%32768 == 0 {
			t.Logf("prefilled %d tokens in %v", end, time.Since(start))
		}
		return err
	}
	for i, records := range counts {
		name := strconv.Itoa(records)
		if scale == "history" {
			forceFull = i == 1 || i == 4
			if forceFull {
				name += "/full"
			} else {
				name += "/kv"
			}
		}
		t.Run(name, func(t *testing.T) { checkFlashNextLookup(t, w, s, records) })
	}
}

func TestFlashNextSession(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_SESSION") != "1" {
		t.Skip("set PERCH_FLASH_NEXT_SESSION=1 for resident trunk")
	}
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	size := compute.QwenDenseContext
	if os.Getenv("PERCH_FLASH_NEXT_LONG") == "1" {
		size = 16384
		if os.Getenv("PERCH_FLASH_NEXT_32K") == "1" {
			size = 32768
		}
	}
	s, err := w.NewSessionWithContext(gpu, size)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("load", time.Since(start))
	gpu.WMMA = true
	checkFlashNextSpans(t, w, gpu)
	if os.Getenv("PERCH_FLASH_NEXT_PREFILL") == "1" {
		benchmarkFlashNextPrefill(t, w, gpu, s, []int{36, 512, 1024, 1920}, false)
	}
	if os.Getenv("PERCH_FLASH_NEXT_LONG") == "1" {
		benchmarkFlashNextPrefill(t, w, gpu, s, []int{512, 1920, 4096, 8449}, true)
		counts := []int{320, 1100}
		if size == 32768 {
			counts = append(counts, 2250)
		}
		for _, records := range counts {
			checkFlashNextLookup(t, w, s, records)
		}
	}
	if os.Getenv("PERCH_FLASH_NEXT_AB") == "1" {
		benchmarkFlashNextPaths(t, w, gpu, s)
	}
	for _, tc := range []struct{ prompt, want string }{
		{"只回答一个整数。17乘以23是多少？", "391"},
		{"甲比乙高，乙比丙高，三个人中谁最矮？只答一个字。", "丙"},
	} {
		ids, err := w.UserPrompt(tc.prompt)
		if err != nil {
			t.Fatal(err)
		}
		if len(ids) == 0 {
			t.Fatal("empty user prompt")
		}
		start = time.Now()
		next, err := s.Next(true, ids)
		if err != nil {
			t.Fatal(err)
		}
		first := time.Since(start)
		var out []int
		start = time.Now()
		for next != 248046 && next != 248044 && len(out) < 8 {
			out = append(out, next)
			next, err = s.Next(false, []int{next})
			if err != nil {
				t.Fatal(err)
			}
		}
		elapsed := time.Since(start)
		got := w.Decode(out)
		t.Logf("prompt=%d first=%v prefill=%.2f decode=%.2f text=%q tokens=%v", len(ids), first, float64(len(ids))/first.Seconds(), float64(len(out))/elapsed.Seconds(), got, out)
		if got != tc.want {
			t.Errorf("want %q, got %q", tc.want, got)
		}
	}
}

func TestFlashNextBlocks(t *testing.T) {
	m := openTestFlashNext(t).file
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer gpu.Close()
	compare := func(name string, got, want vector) {
		t.Helper()
		var d, n float64
		for i, v := range got {
			x := float64(v - want[i])
			d += x * x
			n += float64(want[i]) * float64(want[i])
		}
		rel := math.Sqrt(d / n)
		t.Logf("%s relative L2 %.3g", name, rel)
		if !(rel < 2e-5) {
			t.Fatalf("%s mismatch", name)
		}
	}
	x := make(vector, 4*flashWidth)
	for i := range x {
		x[i] = float32((i*71+i/23)%503-251) / 128
	}
	g := flashGDNWeights(m, "blk.0.")
	forward, err := gpu.NewFlashNextGDN(g)
	check(err)
	ref, _, _ := gdn48Reference(g, x, sigmoid)
	down, up, inject := m.matrix("blk.0.hc_attn_down"), m.matrix("blk.0.hc_attn_up"), m.matrix("blk.0.hc_attn_inject")
	check(gpu.PreparePackedBatch([][]byte{down.Data, up.Data, inject.Data}))
	low := denseReference(down, x)
	for i, v := range low {
		low[i] = silu(v / 4)
	}
	gates := denseReference(up, low)
	mixed := make(vector, flashWidth)
	for i, v := range x {
		mixed[i%flashWidth] += v * sigmoid(gates[i]) / 4
	}
	logits := denseReference(inject, x)
	for _, mapped := range []bool{false, true} {
		check(gpu.SetMapped(mapped))
		got := make(vector, len(ref))
		for j := range 4 {
			a, b := j*flashWidth, (j+1)*flashWidth
			check(forward(j == 0, x[a:b], got[a:b]))
		}
		compare("GDN", got, ref)
		result := make(vector, flashWidth+4)
		check(gpu.FlashNextMix(down, up, inject, x, result))
		compare("mixed", result[:flashWidth], mixed)
		compare("injection", result[flashWidth:], logits)
	}
}

// Hide the span implementation to exercise the host fallback with the
// same resident weights but independent KV, convolution and DeltaNet state.
type flashHostBackend struct{ FlashNextBackend }

func checkFlashNextSpans(t *testing.T, w *FlashNextWeights, gpu *hip.Packed) {
	host, err := w.NewSession(flashHostBackend{gpu})
	if err != nil {
		t.Fatal(err)
	}
	angles := ropeTable(compute.QwenDenseContext)[:64*compute.QwenDenseContext]
	var worst float64
	for i := range 48 {
		block := flashBlockWeights(w.file, i)
		run, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}
		n := 4
		if block.Attention != nil {
			n = 67
		}
		for step := range n + 1 {
			pos := step % n
			host.seq.pos = pos
			ref := make(vector, 4*flashWidth)
			for j := range ref {
				ref[j] = float32((j*71+j/23+pos*31)%503-251) / 128
			}
			got := slices.Clone(ref)
			if err := host.hostBlock(i, ref); err != nil {
				t.Fatal(err)
			}
			if err := run(pos, got); err != nil {
				t.Fatal(err)
			}
			var d, norm float64
			for j, v := range got {
				diff := float64(v - ref[j])
				d += diff * diff
				norm += float64(ref[j]) * float64(ref[j])
			}
			rel := math.Sqrt(d / norm)
			worst = max(worst, rel)
			if !(rel < 2e-5) {
				t.Errorf("layer %d position %d relative L2 %.6g", i, pos, rel)
				break
			}
		}
	}
	t.Logf("max relative L2 %.6g", worst)
}

// Replay identical inputs to isolate throughput from different greedy choices.
func benchmarkFlashNextPaths(t *testing.T, w *FlashNextWeights, gpu *hip.Packed, device *FlashNextSession) {
	// Isolate GPU span scheduling from the separate prefill benchmark.
	old := device.seq.SerialPrefill
	device.seq.SerialPrefill = true
	defer func() { device.seq.SerialPrefill = old }()
	host, err := w.NewSession(flashHostBackend{gpu})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := w.UserPrompt("请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。")
	if err != nil {
		t.Fatal(err)
	}
	const steps = 255
	var tokens [steps + 1]int
	for i, s := range []*FlashNextSession{host, device} {
		syncs := gpu.MappedSyncs
		start := time.Now()
		next, err := s.Next(true, ids)
		if err != nil {
			t.Fatal(err)
		}
		first := time.Since(start)
		before := gpu.MappedSyncs
		mismatch := 0
		start = time.Now()
		for j := range steps + 1 {
			if i == 0 {
				tokens[j] = next
			} else if next != tokens[j] {
				mismatch++
			}
			if j == steps {
				break
			}
			next, err = s.Next(false, []int{tokens[j]})
			if err != nil {
				t.Fatal(err)
			}
		}
		elapsed := time.Since(start)
		t.Logf("device=%t prompt=%d first=%v prefill_syncs=%d decode=%.2f tok/s syncs/step=%.1f mismatched predictions=%d", i == 1, len(ids), first, before-syncs, steps/elapsed.Seconds(), float64(gpu.MappedSyncs-before)/steps, mismatch)
	}
}

// Compare independent serial and batched histories, including partial tiles,
// both down formats and the attention split transition at position 64.
func TestFlashNextBatch(t *testing.T) {
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	denseAngles := ropeTable(compute.FlashNextBatch)[:64*compute.FlashNextBatch]
	for _, i := range []int{0, 2, 3, 4} {
		block := flashBlockWeights(w.file, i)
		angles := denseAngles
		if i == 3 {
			const capacity = compute.FlashNextBatch + 256
			angles = ropeTable(capacity)[:capacity*64]
			block.Index = w.file.attentionIndexWeights("blk.3.", angles)
		}
		var data [][]byte
		for name, m := range w.file.tensors {
			if strings.HasPrefix(name, "blk."+strconv.Itoa(i)+".") {
				data = append(data, m.data)
			}
		}
		if err := gpu.PreparePackedBatch(data); err != nil {
			t.Fatal(err)
		}
		serial, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}
		batch, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}
		const wide = 4 * flashWidth
		// Below 16 rows the ordinary batch uses independent expert slots.
		// Compare verification against it for mixed and repeated inputs.
		if i != 3 {
			verify, err := gpu.FlashNextSpan([]compute.FlashNextBlock{block}, angles, &compute.FlashNextVerify{Active: true})
			if err != nil {
				t.Fatal(err)
			}
			for n := 2; n <= compute.FlashNextVerifyRows; n++ {
				for _, repeat := range []bool{false, true} {
					want := make(vector, n*wide)
					for j := range want {
						k := j
						if repeat {
							k %= wide
						}
						want[j] = float32((k*71+k/23+(k>>5)*101)%503-251) / 128
					}
					got := slices.Clone(want)
					if err := batch(0, want); err != nil {
						t.Fatal(err)
					}
					if err := verify(0, got); err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got, want) {
						t.Fatalf("layer %d verification mismatch n=%d repeat=%t", i, n, repeat)
					}
				}
			}
		}
		// Exercise both expert formats with a partial job and a full batch.
		// Direct, panel and fused paths must agree exactly, including SwiGLU.
		if i != 3 {
			// 129 leaves only one live row in the shared expert's last tile.
			sizes := []int{96, 128, 129, 255, 325}
			if i == 2 {
				// Exercise Q5_K high bits with both a tail and a full batch.
				sizes = append(sizes, 2049)
			}
			for _, n := range append(sizes, compute.FlashNextBatch) {
				direct := make(vector, n*wide)
				for j := range direct {
					direct[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
				}
				paired := slices.Clone(direct)
				gpu.WMMA = true
				gpu.DisableFlashPair, gpu.DisableFlashPanel = true, true
				if err := serial(0, direct); err != nil {
					t.Fatal(err)
				}
				gpu.DisableFlashPanel = false
				if n >= 2048 {
					panel := slices.Clone(paired)
					if err := batch(0, panel); err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(direct, panel) {
						t.Fatalf("layer %d: packed expert input differs at n=%d", i, n)
					}
				}
				gpu.DisableFlashPair = false
				if err := batch(0, paired); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(direct, paired) {
					t.Fatalf("layer %d: fused expert output differs at n=%d", i, n)
				}
				if n == 255 || n >= 2048 {
					for _, gufo := range []bool{false, true} {
						gpu.HalfOutput = !gufo
						if err := gpu.SetFlashNextGufo(gufo); err != nil {
							t.Fatal(err)
						}
						for j := range paired {
							paired[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
						}
						if err := batch(0, paired); err != nil {
							t.Fatal(err)
						}
						worst := flashWorstRowError(direct, paired, wide)
						t.Logf("FP16 Down gufo=%t layer=%d n=%d worst relative L2 %.6g", gufo, i, n, worst)
						if !(worst > 0 && worst < 0.0001) {
							t.Fatalf("layer %d: missing or inaccurate FP16 Down gufo=%t at n=%d", i, gufo, n)
						}
					}
					if err := gpu.SetFlashNextGufo(false); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
		// Isolate the mixed-precision path under test. For attention,
		// cover both the dense prefix and an incomplete final query group.
		// Include both sides of the grouped-expert threshold, a typical
		// 4421-token prompt's final batch, and the previous 512-row boundary.
		lengths := []int{47, 48, 64, 95, 96, 127, 128, 255, 256, 325, 511, 512, 513}
		if i == 0 {
			lengths = []int{compute.FlashNextBatch}
		}
		if i == 3 {
			lengths = []int{compute.FlashNextBatch, 253}
		}
		startPos := 0
		for _, n := range lengths {
			ref := make(vector, n*wide)
			for j := range ref {
				ref[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
			}
			got := slices.Clone(ref)
			gpu.WMMA = true
			gpu.DisableFlashGrouped = i != 3
			gpu.DisableLongAttention = i == 3
			start := time.Now()
			if err := serial(startPos, ref); err != nil {
				t.Fatal(err)
			}
			before := time.Since(start)
			gpu.DisableFlashGrouped, gpu.DisableLongAttention = false, false
			start = time.Now()
			if err := batch(startPos, got); err != nil {
				t.Fatal(err)
			}
			after := time.Since(start)
			gpu.WMMA = false
			worst := flashWorstRowError(ref, got, wide)
			t.Logf("mixed layer=%d pos=%d n=%d worst relative L2 %.6g reference=%v optimized=%v", i, startPos, n, worst, before, after)
			startPos += n
			limit := 0.0001
			if i == 3 {
				limit = 0.005
			}
			if !(worst < limit) {
				t.Errorf("mixed batch mismatch at layer %d", i)
			}
		}
		pos := 0
		sizes := []int{3, 7, 54, 5, 128, 1, 17}
		if i == 3 {
			// Seed the same history up to 2045. The next batch straddles
			// the first sparse block and the following decode uses split heads.
			for pos < 2045 {
				n := min(128, 2045-pos)
				x := make(vector, wide*n)
				for j := range x {
					x[j] = float32((j*71+j/23+pos*31)%503-251) / 128
				}
				if err := serial(pos, slices.Clone(x)); err != nil {
					t.Fatal(err)
				}
				if err := batch(pos, x); err != nil {
					t.Fatal(err)
				}
				pos += n
			}
			sizes = []int{19, 1, 3, 127, 1}
		}
		for _, n := range sizes {
			ref := make(vector, wide*n)
			for j := range ref {
				ref[j] = float32((j*71+j/23+pos*31)%503-251) / 128
			}
			got := slices.Clone(ref)
			for j := range n {
				if err := serial(pos+j, ref[j*wide:(j+1)*wide]); err != nil {
					t.Fatal(err)
				}
			}
			if err := batch(pos, got); err != nil {
				t.Fatal(err)
			}
			worst := flashWorstRowError(ref, got, wide)
			t.Logf("layer=%d pos=%d n=%d max relative L2 %.6g", i, pos, n, worst)
			if !(worst < 2e-5) {
				t.Errorf("batch mismatch at layer %d pos %d", i, pos)
			}
			pos += n
		}
	}
}

func flashWorstRowError(ref, got vector, wide int) float64 {
	n := len(ref) / wide
	var worst float64
	for j := range n {
		var d, norm float64
		for k, v := range got[j*wide : (j+1)*wide] {
			r := float64(ref[j*wide+k])
			diff := float64(v) - r
			d += diff * diff
			norm += r * r
		}
		worst = max(worst, math.Sqrt(d/norm))
	}
	return worst
}

func benchmarkFlashNextPrefill(t *testing.T, w *FlashNextWeights, gpu *hip.Packed, s *FlashNextSession, lengths []int, mixedOnly bool) {
	old := gpu.WMMA
	defer func() { s.seq.SerialPrefill = false; gpu.WMMA = old }()
	for _, n := range lengths {
		prompt := "请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。"
		if n > 36 {
			var list strings.Builder
			for i := 1; i <= n/10; i++ {
				fmt.Fprintf(&list, "第%d号记录，编号%04d。\n", i, (i*7717+341)%10000)
			}
			prompt = list.String() + "请只输出第17号记录的四位编号。"
		}
		ids, err := w.UserPrompt(prompt)
		if err != nil || len(ids) < n {
			t.Fatalf("prompt: len=%d err=%v", len(ids), err)
		}
		if n > 36 {
			ids = append(ids[:n-32:n-32], ids[len(ids)-32:]...)
		}
		var ref []int
		for _, mode := range []string{"serial", "batch", "wmma"} {
			if mixedOnly && mode != "wmma" || mode == "serial" && n > 512 {
				continue
			}
			gpu.WMMA = mode == "wmma"
			s.seq.SerialPrefill = mode == "serial"
			before := gpu.MappedSyncs
			start := time.Now()
			next, err := s.Next(true, ids)
			if err != nil {
				t.Fatal(err)
			}
			first := time.Since(start)
			syncs := gpu.MappedSyncs - before
			out := []int{next}
			for len(out) < 16 && next != 248044 && next != 248046 {
				next, err = s.Next(false, []int{next})
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, next)
			}
			comparison := ""
			if ref == nil {
				ref = out
			} else {
				same := slices.Equal(ref, out)
				comparison = fmt.Sprintf(" same=%t", same)
				if mode == "batch" && !same {
					t.Errorf("FP32 batch differs from serial for %d tokens", n)
				}
			}
			if n > 36 && (len(out) < 4 || w.Decode(out[:4]) != "1530") {
				t.Errorf("lookup failed: %q", w.Decode(out))
			}
			t.Logf("mode=%s n=%d first=%v rate=%.2f syncs=%d%s text=%q", mode, n, first, float64(n)/first.Seconds(), syncs, comparison, w.Decode(out))
		}
	}
}

// Same three lookups as the Gufo cold runs, without truncating records.
func checkFlashNextLookup(t *testing.T, w *FlashNextWeights, s *FlashNextSession, records int) {
	t.Helper()
	middle, last := records/2-1, records-17
	code := func(i int) int { return (i*7717 + 341) % 10000 }
	var list strings.Builder
	list.WriteString("查阅以下清单，最后按要求回答。\n")
	for i := 1; i <= records; i++ {
		fmt.Fprintf(&list, "第%d号记录，编号%04d。\n", i, code(i))
	}
	fmt.Fprintf(&list, "请依次列出第17、%d、%d号记录的编号，只输出用逗号隔开的三个四位数。", middle, last)
	ids, err := w.UserPrompt(list.String())
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	next, err := s.Next(true, ids)
	if err != nil {
		t.Fatal(err)
	}
	first := time.Since(start)
	decode := time.Now()
	var out []int
	for len(out) < 64 && next != 248044 && next != 248046 {
		out = append(out, next)
		next, err = s.Next(false, []int{next})
		if err != nil {
			t.Fatal(err)
		}
	}
	elapsed := time.Since(decode)
	got := w.Decode(out)
	want := fmt.Sprintf("%04d,%04d,%04d", code(17), code(middle), code(last))
	t.Logf("records=%d n=%d first=%v rate=%.2f decode=%.2f text=%q", records, len(ids), first, float64(len(ids))/first.Seconds(), float64(len(out))/elapsed.Seconds(), got)
	if strings.ReplaceAll(strings.TrimSpace(got), "，", ",") != want {
		t.Errorf("lookup got %q want %q", got, want)
	}
}

func TestFlashNextPLE(t *testing.T) {
	w := openTestFlashNext(t)
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	p.WMMA = true
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	m := w.file
	for _, name := range []string{"blk.1.ple_key", "blk.1.ple_value"} {
		if err := p.PreparePacked(m.matrix(name).Data); err != nil {
			t.Fatal(err)
		}
	}
	model := &Model{gpu: p, tensors: m.tensors, mult: m.mult, mod: m.mod, offset: m.offset}
	ref, fast := &session{Model: model}, &session{Model: model}
	for _, n := range []int{17, 63, 64, 129, compute.FlashNextBatch, 1, 128} {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = 100 + i%150
		}
		const wide = flashWidth * 4
		x := make(vector, n*wide)
		for i := range x {
			x[i] = float32(i%113-56) / 128
		}
		y := slices.Clone(x)
		p.HostPLE = true
		start := time.Now()
		ref.pleWidth(ids, x, nil, flashWidth)
		host := time.Since(start)
		p.HostPLE = false
		buf, err := p.FlashNextResidual(n)
		if err != nil || (buf != nil) != (n >= 64) {
			t.Fatalf("n=%d mapped residual length=%d err=%v", n, len(buf), err)
		}
		if buf != nil {
			copy(buf, y)
			y = buf
		}
		start = time.Now()
		fast.pleWidth(ids, y, nil, flashWidth)
		device := time.Since(start)
		if ref.err != nil || fast.err != nil {
			t.Fatalf("reference=%v gpu=%v", ref.err, fast.err)
		}
		for name, pair := range map[string][2]vector{"residual": {x, y}, "history": {ref.pleHistory, fast.pleHistory}} {
			worst := flashWorstRowError(pair[0], pair[1], wide)
			t.Logf("n=%d %s worst L2=%g host=%v device=%v", n, name, worst, host, device)
			if !(worst < 1e-5) {
				t.Errorf("%s mismatch", name)
			}
		}
	}
}

type forcedFlashDraft struct {
	flashNextDevice
	token int
}

func (f forcedFlashDraft) DraftToken(compute.PackedMatrix, []float32, int, []int) (int, float32, error) {
	return f.token, 0, nil
}

// Compare against autoregressive decoding on exactly the same prompt.
// Force both decisions before measuring real draft acceptance.
func TestFlashNextPrediction(t *testing.T) {
	if os.Getenv("PERCH_FLASH_NEXT_PREDICT") != "1" {
		t.Skip("set PERCH_FLASH_NEXT_PREDICT=1 for resident trunk and MTP")
	}
	w := openTestFlashNext(t)
	mtp, err := OpenFlashNextMTP(os.Getenv("PERCH_FLASH_NEXT_MTP"))
	if err != nil {
		t.Fatal(err)
	}
	defer mtp.Close()
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	gpu.WMMA = true
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	message := "请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。"
	if text := os.Getenv("PERCH_FLASH_NEXT_PREDICT_PROMPT"); text != "" {
		message = text
	}
	long := os.Getenv("PERCH_FLASH_NEXT_PREDICT_LONG") == "1"
	if long {
		message = strings.Repeat("矩阵乘法的分块有助于提高缓存命中率。\n", 420) + message
		gpu.TiledKV = true
		if err := gpu.EnableHalfKV(); err != nil {
			t.Fatal(err)
		}
	}
	prompt, err := w.UserPrompt(message)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt=%d", len(prompt))
	if long && len(prompt) <= compute.FlashNextBatch {
		t.Fatal("long prediction test must cross a prefill batch")
	}
	const n = 256
	s, err := w.NewSessionWithContext(gpu, len(prompt)+n+1)
	if err != nil {
		t.Fatal(err)
	}
	var ref [n]int
	ref[0], err = s.Next(true, prompt)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	for i := 1; i < n; i++ {
		ref[i], err = s.Next(false, []int{ref[i-1]})
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("AR %.2f tok/s", float64(n-1)/time.Since(start).Seconds())
	if err := s.EnableMTP(mtp); err != nil {
		t.Fatal(err)
	}
	first, err := s.Next(true, prompt)
	if err != nil || first != ref[0] {
		t.Fatalf("prefill=%d want %d err=%v", first, ref[0], err)
	}
	// Seed only the lookup table with a false continuation. Keep the
	// actual prompt and both models' KV unchanged. The next neural step
	// must use the corrected history after the target rejects the copy.
	d := s.draft
	prefix := []int{31, 32, 33, 34, 35, ref[0]}
	wrong := (ref[1] + 1) % 248044
	d.resetHistory(append(slices.Clone(prefix), wrong, 36, 37))
	d.history = append(d.history, prefix...)
	if tail := d.continuation(3, w.file.tokens); len(tail) != 3 || tail[0] != wrong {
		t.Fatalf("missing forced continuation: %v", tail)
	}
	ids, err := s.StepMTP()
	if err != nil || d.proposed != 3 || !slices.Equal(ids, ref[1:2]) || d.history[len(d.history)-1] != ref[1] {
		t.Fatalf("rejected copy: %v proposed=%d err=%v", ids, d.proposed, err)
	}
	ids, err = s.StepMTP()
	if err != nil || len(ids) == 0 || !slices.Equal(ids, ref[2:2+len(ids)]) {
		t.Fatalf("neural step after rejected copy: %v err=%v", ids, err)
	}
	first, err = s.Next(true, prompt)
	if err != nil || first != ref[0] || !slices.Equal(d.history, append(slices.Clone(prompt), first)) {
		t.Fatalf("reset after rejected copy: %d err=%v", first, err)
	}
	// A low-confidence neural guess completes a six-token match. Accept
	// that guess but reject the copied suffix, then continue normally.
	if ref[1] < 248044 {
		key := []int{31, 32, 33, 34, ref[0]}
		d.resetHistory(append(slices.Clone(key), ref[1], (ref[2]+1)%248044, 36))
		d.history = append(d.history, key...)
		device := d.device
		d.device = forcedFlashDraft{device, ref[1]}
		ids, err = s.StepMTP()
		d.device = device
		if err != nil || d.proposed != 3 || d.lookup.resume != 0 || !slices.Equal(ids, ref[1:3]) {
			t.Fatalf("mixed rejection: %v proposed=%d resume=%d err=%v", ids, d.proposed, d.lookup.resume, err)
		}
		ids, err = s.StepMTP()
		if err != nil || len(ids) == 0 || !slices.Equal(ids, ref[3:3+len(ids)]) {
			t.Fatalf("after mixed rejection: %v err=%v", ids, err)
		}
		if first, err = s.Next(true, prompt); err != nil || first != ref[0] {
			t.Fatalf("reset after mixed rejection: %d err=%v", first, err)
		}
	}
	// Force every possible accepted prefix and continue without a reset.
	i := 1
	for width := 2; width <= compute.FlashNextVerifyRows; width++ {
		for count := 1; count <= width; count++ {
			chain := slices.Clone(ref[i-1 : i-1+width])
			if count < width {
				chain[count] = (chain[count] + 1) % len(w.file.tokens)
			}
			ids, err := s.verifyPrediction(chain...)
			if err != nil || !slices.Equal(ids, ref[i:i+count]) {
				t.Fatalf("forced verification width=%d at %d got %v want %v err=%v", width, i, ids, ref[i:i+count], err)
			}
			i += count
		}
	}
	t.Log("forced acceptance and rollback passed")
	// Simulate a long request falling back to span verification. A rejected
	// suffix swaps convolution buffers. The next prompt must still rewind
	// through the graph table allocated by the earlier short request.
	if s.engine != nil && s.engine.CanGraph(len(prompt), 2) {
		if _, err := s.Next(true, prompt); err != nil {
			t.Fatal(err)
		}
		gpu.DisableFlashGraph = true
		ids, err := s.verifyPrediction(ref[0], wrong)
		gpu.DisableFlashGraph = false
		if err != nil || !slices.Equal(ids, ref[1:2]) {
			t.Fatalf("span rollback: got %v want %v err=%v", ids, ref[1:2], err)
		}
	}
	for _, depth := range []int{1, 3, 5, 7, 0} {
		if err := s.SetMTPDepth(depth); err != nil {
			t.Fatal(err)
		}
		first, err = s.Next(true, prompt)
		if err != nil || first != ref[0] {
			t.Fatalf("reset=%d want %d err=%v", first, ref[0], err)
		}
		start = time.Now()
		calls, accepted, proposed := 0, 0, 0
		for i := 1; i < n; {
			limit := depth
			if depth == 0 {
				limit = compute.FlashNextVerifyRows - 1
			}
			ids, err := s.StepMTP()
			if err != nil || len(ids) < 1 || len(ids) > limit+1 {
				t.Fatalf("step %d: %v %v", i, ids, err)
			}
			calls++
			accepted += len(ids) - 1
			proposed += s.draft.proposed
			end := min(n, i+len(ids))
			if !slices.Equal(ids[:end-i], ref[i:end]) {
				t.Fatalf("target mismatch at %d: got %v want %v", i, ids, ref[i:end])
			}
			i = end
		}
		t.Logf("MTP depth=%d %.2f tok/s accepted=%d/%d calls=%d", depth, float64(n-1)/time.Since(start).Seconds(), accepted, proposed, calls)
	}
	// A single free position must not launch a pair past the context.
	s.capacity = len(prompt) + 1
	if _, err := s.Next(true, prompt); err != nil {
		t.Fatal(err)
	}
	ids, err = s.StepMTP()
	if err != nil || !slices.Equal(ids, ref[1:2]) {
		t.Fatalf("last position got %v want %v err=%v", ids, ref[1:2], err)
	}
	if _, err := s.StepMTP(); err == nil {
		t.Fatal("prediction past context")
	}
}

// A history-only call discards the residual, but the following tile and
// decode must see exactly the keys, values and index of a complete call.
func TestFlashNextHistoryOnly(t *testing.T) {
	w := openTestFlashNext(t)
	const tile = compute.FlashNextBatch
	const capacity = 2*tile + 256
	angles := ropeTable(capacity)[:capacity*64]
	block := flashBlockWeights(w.file, 47)
	block.Index = w.file.attentionIndexWeights("blk.47.", angles)
	var data [][]byte
	for name, m := range w.file.tensors {
		if strings.HasPrefix(name, "blk.47.") {
			data = append(data, m.data)
		}
	}
	for _, half := range []bool{false, true} {
		t.Run(fmt.Sprintf("half=%t", half), func(t *testing.T) {
			gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
			if err != nil {
				t.Fatal(err)
			}
			defer gpu.Close()
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			check(gpu.SetMapped(true))
			if half {
				check(gpu.EnableHalfKV())
			}
			gpu.WMMA, gpu.TiledKV = true, true
			check(gpu.PreparePackedBatch(data))
			var mode compute.FlashNextVerify
			full, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
			check(err)
			history, err := gpu.FlashNextSpan([]compute.FlashNextBlock{block}, angles, &mode)
			check(err)
			const wide = 4 * flashWidth
			x := make(vector, tile*wide)
			for j := range x {
				x[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
			}
			buf := make(vector, 129*wide)
			var times [2][]time.Duration
			var ref vector
			for r := range 6 {
				for _, path := range []int{r % 2, 1 - r%2} {
					run := full
					if path == 1 {
						run = history
					}
					pos := 0
					for _, n := range []int{tile, tile, 129, 1} {
						var in vector
						if n == tile {
							in, err = gpu.FlashNextResidual(n)
							check(err)
							if in == nil {
								t.Fatal("missing mapped residual")
							}
						} else {
							in = buf[:n*wide]
						}
						copy(in, x)
						mode.KVOnly = path == 1 && n == tile
						start := time.Now()
						check(run(pos, in))
						elapsed := time.Since(start)
						if n == tile && pos > 0 && r > 0 {
							times[path] = append(times[path], elapsed)
						}
						if n < tile {
							if r == 0 && path == 0 {
								ref = append(ref, in...)
							} else {
								offset := (pos - 2*tile) * wide
								if !slices.Equal(ref[offset:offset+len(in)], in) {
									t.Fatalf("history mismatch at %d (path %d)", pos, path)
								}
							}
						}
						pos += n
					}
				}
			}
			for _, v := range times {
				slices.Sort(v)
			}
			t.Logf("second tile full=%v KV-only=%v", times[0][2], times[1][2])
		})
	}
}

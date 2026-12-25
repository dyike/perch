//go:build hip && linux && amd64

package qwen4

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// TestFlashDecodeQ8 validates numerical accuracy against FP32, bitwise
// invariance between serial n=1 and batched n=2..8 (required for MTP),
// and measures A/B latency across real Flash-Next GDN, Attention, Q4_K,
// Q5_K, Q5_1 and Q8_0 layers.
func TestFlashDecodeQ8(t *testing.T) {
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	const wide = 4 * flashWidth
	angles := ropeTable(compute.QwenDenseContext)[:64*compute.QwenDenseContext]

	for _, layer := range []int{0, 2, 3, 4} {
		block := flashBlockWeights(w.file, layer)
		var data [][]byte
		prefix := "blk." + strconv.Itoa(layer) + "."
		for name, m := range w.file.tensors {
			if strings.HasPrefix(name, prefix) {
				data = append(data, m.data)
			}
		}
		if err := gpu.PreparePackedBatch(data); err != nil {
			t.Fatal(err)
		}
		refSpan, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}
		serSpan, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}
		batSpan, err := gpu.NewFlashNextSpan([]compute.FlashNextBlock{block}, angles)
		if err != nil {
			t.Fatal(err)
		}

		// 1. Check accuracy vs FP32 and bitwise equality of serial n=1 vs batched n=2..8.
		for n := 1; n <= compute.FlashNextVerifyRows; n++ {
			for _, repeat := range []bool{false, true} {
				if n == 1 && repeat {
					continue
				}
				in := make(vector, n*wide)
				for j := range in {
					k := j
					if repeat {
						k %= wide
					}
					in[j] = float32((k*71+k/23+(k>>5)*101)%503-251) / 128
				}
				ref := slices.Clone(in)
				gpu.WMMA = false
				if err := refSpan(0, ref); err != nil {
					t.Fatal(err)
				}
				ser := slices.Clone(in)
				gpu.WMMA = true
				gpu.DisableFlashQ8 = false
				for row := range n {
					if err := serSpan(row, ser[row*wide:(row+1)*wide]); err != nil {
						t.Fatal(err)
					}
				}
				bat := slices.Clone(in)
				if err := batSpan(0, bat); err != nil {
					t.Fatal(err)
				}
				rel := flashWorstRowError(ref, bat, wide)
				if !(rel < 0.01) {
					t.Fatalf("layer=%d n=%d repeat=%t relative L2=%g too high", layer, n, repeat, rel)
				}
				if !slices.Equal(ser, bat) {
					maxDiff := 0.0
					for j := range ser {
						if d := math.Abs(float64(ser[j] - bat[j])); d > maxDiff {
							maxDiff = d
						}
					}
					t.Fatalf("layer=%d n=%d repeat=%t serial vs batch not bit-identical (maxDiff=%g, relL2=%g)", layer, n, repeat, maxDiff, rel)
				}
			}
		}

		// 2. A/B latency benchmark for n=1, 4, 8 (verify mode for GDN/Attention).
		for _, n := range []int{1, 4, 8} {
			in := make(vector, n*wide)
			for j := range in {
				in[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
			}
			var samples [2][]time.Duration
			buf := make(vector, n*wide)
			for r := range 16 {
				for _, path := range []int{r % 2, 1 - r%2} {
					gpu.WMMA = true
					gpu.DisableFlashQ8 = path == 0
					copy(buf, in)
					start := time.Now()
					if err := batSpan(0, buf); err != nil {
						t.Fatal(err)
					}
					d := time.Since(start)
					if r > 0 {
						samples[path] = append(samples[path], d)
					}
				}
			}
			slices.Sort(samples[0])
			slices.Sort(samples[1])
			oldMed := samples[0][len(samples[0])/2]
			newMed := samples[1][len(samples[1])/2]
			t.Logf("layer=%d n=%d old=%v new=%v speedup=%.2fx", layer, n, oldMed, newMed, float64(oldMed)/float64(newMed))
		}
	}
}

func TestFlashDecodeVerifyDiff(t *testing.T) {
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	gpu.WMMA = true
	gpu.TiledKV = true
	if err := gpu.EnableHalfKV(); err != nil {
		t.Fatal(err)
	}
	const wide = 4 * flashWidth
	// Test multi-layer span (layers 0..5) for n=1 serial vs n=6 batch!
	angles := ropeTable(compute.QwenDenseContext)[:64*compute.QwenDenseContext]
	var blocks []compute.FlashNextBlock
	var data [][]byte
	for l := 0; l < 6; l++ {
		blocks = append(blocks, flashBlockWeights(w.file, l))
		prefix := "blk." + strconv.Itoa(l) + "."
		for name, m := range w.file.tensors {
			if strings.HasPrefix(name, prefix) {
				data = append(data, m.data)
			}
		}
	}
	if err := gpu.PreparePackedBatch(data); err != nil {
		t.Fatal(err)
	}
	serSpan, err := gpu.NewFlashNextSpan(blocks, angles)
	if err != nil {
		t.Fatal(err)
	}
	var verify compute.FlashNextVerify
	batSpan, err := gpu.FlashNextSpan(blocks, angles, &verify)
	if err != nil {
		t.Fatal(err)
	}
	// Run 80 tokens prefix to reach pos=80 (split attention!)
	prefix := make(vector, 80*wide)
	for j := range prefix {
		prefix[j] = float32((j*71+j/23+(j>>5)*101)%503-251) / 128
	}
	serPre := slices.Clone(prefix)
	batPre := slices.Clone(prefix)
	if err := serSpan(0, serPre); err != nil {
		t.Fatal(err)
	}
	if err := batSpan(0, batPre); err != nil {
		t.Fatal(err)
	}
	in := make(vector, 6*wide)
	for j := range in {
		in[j] = float32((j*37+j/17+(j>>4)*89)%503-251) / 128
	}
	ser := slices.Clone(in)
	for row := range 6 {
		if err := serSpan(80+row, ser[row*wide:(row+1)*wide]); err != nil {
			t.Fatal(err)
		}
	}
	bat := slices.Clone(in)
	verify.Active = true
	if err := batSpan(80, bat); err != nil {
		t.Fatal(err)
	}
	verify.Active = false
	if !slices.Equal(ser, bat) {
		for row := range 6 {
			maxDiff := 0.0
			for j := 0; j < wide; j++ {
				if d := math.Abs(float64(ser[row*wide+j] - bat[row*wide+j])); d > maxDiff {
					maxDiff = d
				}
			}
			t.Logf("6-layer pos=80 row=%d maxDiff=%g", row, maxDiff)
		}
		t.Fatalf("6-layer pos=80 serial vs verify n=6 NOT bit-identical!")
	}
	t.Log("6-layer pos=80 serial vs verify n=6: 100% BIT-IDENTICAL!")

	// Now test Rewind(4) -> verify(width=6) bit-exactness!
	if err := verify.Rewind(4); err != nil {
		t.Fatal(err)
	}
	// Reset serSpan to same state by re-running 0..84? Easier: run 4 more rows on batSpan vs a fresh serSpan2!
	serSpan2, err := gpu.NewFlashNextSpan(blocks, angles)
	if err != nil {
		t.Fatal(err)
	}
	p2 := slices.Clone(prefix)
	if err := serSpan2(0, p2); err != nil {
		t.Fatal(err)
	}
	for row := range 4 {
		r := slices.Clone(in[row*wide : (row+1)*wide])
		if err := serSpan2(80+row, r); err != nil {
			t.Fatal(err)
		}
	}
	in2 := make(vector, 6*wide)
	for j := range in2 {
		in2[j] = float32((j*53+j/13+(j>>3)*79)%503-251) / 128
	}
	ser2 := slices.Clone(in2)
	for row := range 6 {
		if err := serSpan2(84+row, ser2[row*wide:(row+1)*wide]); err != nil {
			t.Fatal(err)
		}
	}
	bat2 := slices.Clone(in2)
	verify.Active = true
	if err := batSpan(84, bat2); err != nil {
		t.Fatal(err)
	}
	verify.Active = false
	if !slices.Equal(ser2, bat2) {
		for row := range 6 {
			maxDiff := 0.0
			for j := 0; j < wide; j++ {
				if d := math.Abs(float64(ser2[row*wide+j] - bat2[row*wide+j])); d > maxDiff {
					maxDiff = d
				}
			}
			t.Logf("after rewind(4) row=%d maxDiff=%g", row, maxDiff)
		}
		t.Fatalf("after rewind(4) NOT bit-identical!")
	}
	t.Log("after rewind(4) serial vs verify n=6: 100% BIT-IDENTICAL!")

	// Also check Greedy vs GreedyBatch(n=6) and FlashNextMix(n=1 vs n=6)!
	head := w.file.matrix("output")
	down, up := w.file.matrix("output_hc_down"), w.file.matrix("output_hc_up")
	if err := gpu.PreparePackedBatch([][]byte{head.Data, down.Data, up.Data}); err != nil {
		t.Fatal(err)
	}
	mixSer := make(vector, 6*2560)
	mixBat := make(vector, 6*2560)
	for r := range 6 {
		if err := gpu.FlashNextMix(down, up, compute.PackedMatrix{}, in2[r*wide:(r+1)*wide], mixSer[r*2560:(r+1)*2560]); err != nil {
			t.Fatal(err)
		}
	}
	if err := gpu.FlashNextMix(down, up, compute.PackedMatrix{}, in2, mixBat); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mixSer, mixBat) {
		t.Fatalf("output_hc FlashNextMix n=1 vs n=6 NOT bit-identical!")
	}
	t.Log("output_hc FlashNextMix n=1 vs n=6: 100% BIT-IDENTICAL!")
	idsBat, err := gpu.GreedyBatch(head, mixBat)
	if err != nil {
		t.Fatal(err)
	}
	for r := range 6 {
		idSer, err := gpu.Greedy(head, mixSer[r*2560:(r+1)*2560])
		if err != nil {
			t.Fatal(err)
		}
		if idSer != idsBat[r] {
			t.Fatalf("Greedy vs GreedyBatch row=%d: ser=%d bat=%d", r, idSer, idsBat[r])
		}
	}
	t.Log("Greedy vs GreedyBatch n=6: 100% BIT-IDENTICAL!")
}

func TestFlashGraphBench(t *testing.T) {
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	gpu.WMMA = true
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	prompt, err := w.UserPrompt("请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。")
	if err != nil {
		t.Fatal(err)
	}
	s, err := w.NewSessionWithContext(gpu, len(prompt)+200)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []struct {
		name         string
		disableGraph bool
		directStream bool
	}{
		{"graph-cold", false, false},
		{"direct-vram", false, true},
		{"graph-vram", false, false},
		{"legacy-6sync", true, false},
	} {
		gpu.DisableFlashGraph = mode.disableGraph
		gpu.FlashDirectStream = mode.directStream
		tok, err := s.Next(true, prompt)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		for i := 0; i < 35; i++ {
			tok, err = s.Next(false, []int{tok})
			if err != nil {
				t.Fatal(err)
			}
		}
		warmup := time.Since(t0)
		start := time.Now()
		for i := 0; i < 64; i++ {
			tok, err = s.Next(false, []int{tok})
			if err != nil {
				t.Fatal(err)
			}
		}
		elapsed := time.Since(start)
		t.Logf("%-12s warmup35=%v steady64=%v (%.2f ms/tok, %.2f tok/s)",
			mode.name, warmup, elapsed, float64(elapsed.Microseconds())/64000.0, 64.0/elapsed.Seconds())
	}
}

func TestFlashSketchUnit(t *testing.T) {
	w := openTestFlashNext(t)
	gpu, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	gpu.WMMA = true
	if err := gpu.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	head := w.file.matrix("output")
	if err := gpu.PreparePacked(head.Data); err != nil {
		t.Fatal(err)
	}
	if err := gpu.PrepareFlashSketch(head); err != nil {
		t.Fatal(err)
	}
	// Verify 20 vectors: sketch+rescore top-1 & prob vs exact 131K Q8_0, and time both!
	x := make([]float32, 2560)
	var sketchT, fullT time.Duration
	matches := 0
	for k := 0; k < 20; k++ {
		for i := range x {
			x[i] = float32(((i*37+k*101+i/13)%251)-125) / 64.0
		}
		// Exact 131K Q8_0 reference (anchor=0, SplitDraft=false, without sketch? Use SplitDraft=true on 131K prefix? Or Greedy!)
		gpu.SplitDraft = false
		t0 := time.Now()
		idS, probS, err := gpu.DraftToken(head, x, 100, nil)
		if err != nil {
			t.Fatal(err)
		}
		if k > 0 {
			sketchT += time.Since(t0)
		}
		gpu.SplitDraft = true
		t1 := time.Now()
		idF, probF, err := gpu.DraftToken(head, x, 100, nil)
		if err != nil {
			t.Fatal(err)
		}
		if k > 0 {
			fullT += time.Since(t1)
		}
		if idF < 131072 && idS == idF {
			matches++
		}
		if k < 5 {
			t.Logf("k=%d sketch=(id=%d p=%.4f) full248k=(id=%d p=%.4f)", k, idS, probS, idF, probF)
		}
	}
	t.Logf("sketch131k=%.2f ms vs full248k=%.2f ms (speedup=%.2fx) in-prefix matches=%d",
		float64(sketchT.Microseconds())/19000.0, float64(fullT.Microseconds())/19000.0,
		float64(fullT)/float64(sketchT), matches)
}

//go:build hip && linux && amd64

package hip

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

func quantizeQ8_0Row(src []float32, dst []byte) {
	nBlocks := len(src) / 32
	for b := 0; b < nBlocks; b++ {
		blk := src[b*32 : (b+1)*32]
		amax := float32(0)
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		d := amax / 127.0
		var inv float32
		if amax > 0 {
			inv = 127.0 / amax
		}
		h := float32ToF16(d)
		off := b * 34
		dst[off] = byte(h)
		dst[off+1] = byte(h >> 8)
		for i := 0; i < 32; i++ {
			q := int(math.Round(float64(blk[i] * inv)))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			dst[off+2+i] = byte(int8(q))
		}
	}
}

func float32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func TestFlashW8A8Unit(t *testing.T) {
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatalf("OpenPacked: %v", err)
	}
	defer p.Close()
	p.WMMA = true
	if p.flashW8A8.gemm128x128 == 0 || p.flashW8A8.gemm64x128 == 0 || p.flashW8A8.quantF32 == 0 {
		t.Fatalf("flash_w8a8 kernels not loaded")
	}

	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		name    string
		n, m, k int
	}{
		{"hc_down_320x10240_n128", 128, 320, 10240},
		{"hc_down_320x10240_n325", 325, 320, 10240},
		{"attn_kv_512x2560_n197", 197, 512, 2560},
		{"gdn_qkv_10240x2560_n256", 256, 10240, 2560},
		{"gdn_out_2560x6144_n141", 141, 2560, 6144},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := make([]float32, tc.n*tc.k)
			for i := range x {
				x[i] = (rng.Float32()*2 - 1) * 0.5
			}
			wF32 := make([]float32, tc.m*tc.k)
			for i := range wF32 {
				wF32[i] = (rng.Float32()*2 - 1) * 0.25
			}
			rowBytes := (tc.k / 32) * 34
			wBytes := make([]byte, tc.m*rowBytes)
			for r := 0; r < tc.m; r++ {
				quantizeQ8_0Row(wF32[r*tc.k:(r+1)*tc.k], wBytes[r*rowBytes:(r+1)*rowBytes])
			}
			if err := p.PreparePacked(wBytes); err != nil {
				t.Fatalf("PreparePacked: %v", err)
			}
			mat := compute.PackedMatrix{Kind: 8, Rows: tc.m, Cols: tc.k, Data: wBytes}

			if err := p.writeInput(p.x, x); err != nil {
				t.Fatalf("writeInput: %v", err)
			}
			if err := p.flashQuantQ8T(p.x, p.halfWorkspace, tc.n, tc.k); err != nil {
				t.Fatalf("flashQuantQ8T: %v", err)
			}
			if err := p.flashW8A8DensePreQ(mat, p.halfWorkspace, p.y, tc.n); err != nil {
				t.Fatalf("flashW8A8DensePreQ: %v", err)
			}
			got := make([]float32, tc.n*tc.m)
			if err := p.readOutput(p.y, got); err != nil {
				t.Fatalf("readOutput: %v", err)
			}

			// Also test Direct-Q8_0 FP16 WMMA if m >= 512
			var gotF16 []float32
			if tc.m >= 512 {
				if err := p.flashNarrowF16(p.x, p.halfWorkspace, tc.n, tc.k); err != nil {
					t.Fatalf("flashNarrowF16: %v", err)
				}
				if err := p.flashF16Q8DensePreF16(mat, p.halfWorkspace, p.y, tc.n); err != nil {
					t.Fatalf("flashF16Q8DensePreF16: %v", err)
				}
				gotF16 = make([]float32, tc.n*tc.m)
				if err := p.readOutput(p.y, gotF16); err != nil {
					t.Fatalf("readOutput f16: %v", err)
				}
			}

			// Reference using FP32 dense kernel (p.WMMA=false)
			p.WMMA = false
			if err := p.dense(mat, p.x, p.y, tc.n, tc.k, tc.m); err != nil {
				t.Fatalf("ref dense: %v", err)
			}
			want := make([]float32, tc.n*tc.m)
			if err := p.readOutput(p.y, want); err != nil {
				t.Fatalf("readOutput want: %v", err)
			}
			p.WMMA = true

			var maxAbs, sumSqErr, sumSqRef float64
			for i := range got {
				d := float64(got[i] - want[i])
				if ad := math.Abs(d); ad > maxAbs {
					maxAbs = ad
				}
				sumSqErr += d * d
				sumSqRef += float64(want[i]) * float64(want[i])
			}
			relRMSE := math.Sqrt(sumSqErr / math.Max(sumSqRef, 1e-12))
			t.Logf("%s W8A8: maxAbs=%.5f relRMSE=%.5f", tc.name, maxAbs, relRMSE)
			if relRMSE > 0.015 {
				t.Fatalf("%s W8A8: relRMSE too large: %.5f (maxAbs=%.5f)", tc.name, relRMSE, maxAbs)
			}
			if gotF16 != nil {
				var fMax, fSq float64
				for i := range gotF16 {
					d := float64(gotF16[i] - want[i])
					if ad := math.Abs(d); ad > fMax {
						fMax = ad
					}
					fSq += d * d
				}
				fRel := math.Sqrt(fSq / math.Max(sumSqRef, 1e-12))
				t.Logf("%s F16Q8: maxAbs=%.5f relRMSE=%.5f", tc.name, fMax, fRel)
				if fRel > 0.005 {
					t.Fatalf("%s F16Q8: relRMSE too large: %.5f (maxAbs=%.5f)", tc.name, fRel, fMax)
				}
			}
		})
	}
}

func TestFlashW8A8Bench4096(t *testing.T) {
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatalf("OpenPacked: %v", err)
	}
	defer p.Close()
	p.WMMA = true

	shapes := []struct {
		name    string
		n, m, k int
		layers  int
	}{
		{"hc_down_320x10240", 4096, 320, 10240, 96},
		{"gdn_qkv_10240x2560", 4096, 10240, 2560, 36},
		{"gdn_gate_6144x2560", 4096, 6144, 2560, 36},
		{"gdn_out_2560x6144", 4096, 2560, 6144, 36},
		{"attn_q_12288x2560", 4096, 12288, 2560, 12},
		{"attn_kv_512x2560", 4096, 512, 2560, 24},
		{"attn_out_2560x6144", 4096, 2560, 6144, 12},
	}

	for _, sc := range shapes {
		rowBytes := (sc.k / 32) * 34
		wBytes := make([]byte, sc.m*rowBytes)
		if err := p.PreparePacked(wBytes); err != nil {
			t.Fatal(err)
		}
		mat := compute.PackedMatrix{Kind: 8, Rows: sc.m, Cols: sc.k, Data: wBytes}

		// Warmup
		_ = p.flashQuantQ8T(p.x, p.halfWorkspace, sc.n, sc.k)
		_ = p.flashW8A8DensePreQ(mat, p.halfWorkspace, p.y, sc.n)
		_ = p.dense(mat, p.x, p.y, sc.n, sc.k, sc.m)
		_ = p.mapped.sync(p.stream)

		const iters = 5
		t1 := time.Now()
		for i := 0; i < iters; i++ {
			_ = p.flashW8A8DensePreQ(mat, p.halfWorkspace, p.y, sc.n)
		}
		_ = p.mapped.sync(p.stream)
		w8Dur := time.Since(t1) / iters

		t2 := time.Now()
		for i := 0; i < iters; i++ {
			_ = p.dense(mat, p.x, p.y, sc.n, sc.k, sc.m)
		}
		_ = p.mapped.sync(p.stream)
		oldDur := time.Since(t2) / iters

		_ = p.flashNarrowF16(p.x, p.halfWorkspace, sc.n, sc.k)
		_ = p.flashF16Q8DensePreF16(mat, p.halfWorkspace, p.y, sc.n)
		_ = p.mapped.sync(p.stream)
		t3 := time.Now()
		for i := 0; i < iters; i++ {
			_ = p.flashF16Q8DensePreF16(mat, p.halfWorkspace, p.y, sc.n)
		}
		_ = p.mapped.sync(p.stream)
		f16Dur := time.Since(t3) / iters

		flops := 2.0 * float64(sc.n) * float64(sc.m) * float64(sc.k)
		tflopsW8 := flops / (w8Dur.Seconds() * 1e12)
		tflopsOld := flops / (oldDur.Seconds() * 1e12)
		tflopsF16 := flops / (f16Dur.Seconds() * 1e12)
		t.Logf("%-20s f16q8=%5.2fms (%5.1f TF) w8a8=%5.2fms (%5.1f TOPS) old=%5.2fms (%5.1f TF) f16_delta×%d=%+6.1fms",
			sc.name,
			float64(f16Dur.Microseconds())/1000, tflopsF16,
			float64(w8Dur.Microseconds())/1000, tflopsW8,
			float64(oldDur.Microseconds())/1000, tflopsOld,
			sc.layers, float64((f16Dur-oldDur).Microseconds()*int64(sc.layers))/1000)
	}

	// Benchmark fn_f32_ab_prefill + fn_narrow_f16 + fn_f16_q8_qkv_conv + fn_conv_boundary32
	wAB := make([]byte, 48*2560*4)
	if err := p.PreparePacked(wAB); err != nil {
		t.Fatal(err)
	}
	matAB := compute.PackedMatrix{Kind: 0, Rows: 48, Cols: 2560, Data: wAB}
	_ = p.flashF32ABPrefill(p.x, matAB, matAB, p.y, p.y+4096*48*4, 4096)
	_ = p.mapped.sync(p.stream)
	tAB := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashF32ABPrefill(p.x, matAB, matAB, p.y, p.y+4096*48*4, 4096)
	}
	_ = p.mapped.sync(p.stream)
	abDur := time.Since(tAB) / 5
	t.Logf("fn_f32_ab_prefill (n=4096): %6.2fms (×36 = %.1fms)",
		float64(abDur.Microseconds())/1000, float64(abDur.Microseconds()*36)/1000)

	wQKV := make([]byte, 10240*(2560/32)*34)
	if err := p.PreparePacked(wQKV); err != nil {
		t.Fatal(err)
	}
	matQKV := compute.PackedMatrix{Kind: 8, Rows: 10240, Cols: 2560, Data: wQKV}
	rawOut := p.y + 4096*16500*4
	_ = p.flashF16Q8QKVConv(matQKV, p.halfWorkspace, rawOut, p.scratch, p.y, 4096)
	_ = p.flashConvBoundary32(rawOut, p.scratch, p.scratch+10240*16, p.y, true, 4096)
	_ = p.mapped.sync(p.stream)
	tQC := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashF16Q8QKVConv(matQKV, p.halfWorkspace, rawOut, p.scratch, p.y, 4096)
		_ = p.flashConvBoundary32(rawOut, p.scratch, p.scratch+10240*16, p.y, true, 4096)
	}
	_ = p.mapped.sync(p.stream)
	qcDur := time.Since(tQC) / 5
	t.Logf("fn_f16_q8_qkv_conv + boundary32 (n=4096): %6.2fms (×36 = %.1fms)",
		float64(qcDur.Microseconds())/1000, float64(qcDur.Microseconds()*36)/1000)

	// Benchmark delta27_three_rows8 + fn_gdn_head_f16 at n=4096
	gdnState := p.scratch + (128 << 20) // 3 MiB state
	gdnQKV := p.y
	gdnGate := gdnQKV + 4096*10240*4
	gdnCoeff := gdnGate + 4096*6144*4
	gdnOut := gdnCoeff + 4096*96*4
	_ = p.decodeKernel(p.gdn27.tripleRows8, uint32(gdnValues/4/6), gdnState, gdnQKV, gdnOut, 1, gdnCoeff, 4096)
	_ = p.flashGDNHeadF16(gdnOut, gdnGate, p.scratch, p.halfWorkspace, 4096)
	_ = p.mapped.sync(p.stream)
	tDelta := time.Now()
	for i := 0; i < 3; i++ {
		_ = p.decodeKernel(p.gdn27.tripleRows8, uint32(gdnValues/4/6), gdnState, gdnQKV, gdnOut, 1, gdnCoeff, 4096)
	}
	_ = p.mapped.sync(p.stream)
	deltaDur := time.Since(tDelta) / 3
	tHead := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashGDNHeadF16(gdnOut, gdnGate, p.scratch, p.halfWorkspace, 4096)
	}
	_ = p.mapped.sync(p.stream)
	headDur := time.Since(tHead) / 5
	t.Logf("delta27_three_rows8=%6.2fms (×36=%.1fms) + fn_gdn_head_f16=%6.2fms (×36=%.1fms) total=%.1fms",
		float64(deltaDur.Microseconds())/1000, float64(deltaDur.Microseconds()*36)/1000,
		float64(headDur.Microseconds())/1000, float64(headDur.Microseconds()*36)/1000,
		float64((deltaDur+headDur).Microseconds()*36)/1000)

	// Benchmark fn_gdn_prefill_f16 (replaces gates27 + delta27_three_rows8 + fn_gdn_head_f16!)
	_ = p.flashGDNPrefillF16(gdnQKV, gdnCoeff, gdnCoeff+4096*48*4, p.scratch, p.scratch+48*4, gdnGate, p.scratch+96*4, gdnState, p.halfWorkspace, 0, 0, true, 4096)
	_ = p.mapped.sync(p.stream)
	tFusedGDN := time.Now()
	for i := 0; i < 3; i++ {
		_ = p.flashGDNPrefillF16(gdnQKV, gdnCoeff, gdnCoeff+4096*48*4, p.scratch, p.scratch+48*4, gdnGate, p.scratch+96*4, gdnState, p.halfWorkspace, 0, 0, true, 4096)
	}
	_ = p.mapped.sync(p.stream)
	fusedGDNDur := time.Since(tFusedGDN) / 3
	t.Logf("fn_gdn_prefill_f16=%6.2fms (×36=%.1fms) vs old total=%.1fms (delta=%+.1fms)",
		float64(fusedGDNDur.Microseconds())/1000, float64(fusedGDNDur.Microseconds()*36)/1000,
		float64((deltaDur+headDur).Microseconds()*36)/1000,
		float64((fusedGDNDur-deltaDur-headDur).Microseconds()*36)/1000)

	// Benchmark HC up path: flash_activate_pack + packQ8(up) + flash_hc_inject at n=4096
	wUp := make([]byte, 10240*(320/32)*34)
	if err := p.PreparePacked(wUp); err != nil {
		t.Fatal(err)
	}
	wUpAddr := p.cache[&wUp[0]]
	wInj := make([]byte, 4*10240*4)
	if err := p.PreparePacked(wInj); err != nil {
		t.Fatal(err)
	}
	wInjAddr := p.cache[&wInj[0]]
	raw := p.x + 4096*10240*4
	coeff := raw + 4096*10240*4
	rms := coeff + 4096*16
	low := p.scratch
	panel := p.scratch + (192 << 20)
	_ = p.kernelGrid(p.flashActivatePack, 320/32, 64*4, 32, low, p.halfWorkspace, 4096)
	_ = p.kernelGrid(p.packQ8, 320/32, 10240/16, 32, wUpAddr, panel, 320/32*34, 10240)
	_ = p.kernelGrid(p.flashHCInject, 2560/16+32/4, 4096/32, 32, panel, p.halfWorkspace, raw, p.x, 4096, rms, p.scratch, wInjAddr, coeff)
	_ = p.mapped.sync(p.stream)
	tHCUp := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.kernelGrid(p.flashActivatePack, 320/32, 64*4, 32, low, p.halfWorkspace, 4096)
		_ = p.kernelGrid(p.packQ8, 320/32, 10240/16, 32, wUpAddr, panel, 320/32*34, 10240)
		_ = p.kernelGrid(p.flashHCInject, 2560/16+32/4, 4096/32, 32, panel, p.halfWorkspace, raw, p.x, 4096, rms, p.scratch, wInjAddr, coeff)
	}
	_ = p.mapped.sync(p.stream)
	hcUpDur := time.Since(tHCUp) / 5
	t.Logf("hc_up (actPack+packQ8+hcInject): %6.2fms (×96 = %.1fms)",
		float64(hcUpDur.Microseconds())/1000, float64(hcUpDur.Microseconds()*96)/1000)

	// Benchmark fn_res_q8t_compact and fn_combine_moe_q8t at n=4096
	_ = p.flashResQ8TCompact(raw, p.x, coeff, p.scratch, rms, p.halfWorkspace, 4096)
	_ = p.flashCombineQ8T(true, p.y, p.scratch, p.scratch+4096*128, raw, coeff, p.scratch, rms, p.halfWorkspace, 4096)
	_ = p.mapped.sync(p.stream)
	tRes := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashResQ8TCompact(raw, p.x, coeff, p.scratch, rms, p.halfWorkspace, 4096)
	}
	_ = p.mapped.sync(p.stream)
	resDur := time.Since(tRes) / 5
	tComb := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashCombineQ8T(true, p.y, p.scratch, p.scratch+4096*128, raw, coeff, p.scratch, rms, p.halfWorkspace, 4096)
	}
	_ = p.mapped.sync(p.stream)
	combDur := time.Since(tComb) / 5
	t.Logf("fn_res_q8t_compact=%6.2fms (×48=%.1fms)  fn_combine_moe_q8t=%6.2fms (×48=%.1fms)",
		float64(resDur.Microseconds())/1000, float64(resDur.Microseconds()*48)/1000,
		float64(combDur.Microseconds())/1000, float64(combDur.Microseconds()*48)/1000)

	// Benchmark Bomb A: BF16 residual + fused inject + fn_w8a8_hc_down + fn_hc_up_bf16!
	rawBF16 := rms + 256*1024
	wDown := make([]byte, 320*(10240/32)*34)
	if err := p.PreparePacked(wDown); err != nil {
		t.Fatal(err)
	}
	wDownAddr := p.cache[&wDown[0]]
	_ = p.flashResBF16Q8T(rawBF16, p.x, coeff, p.scratch, wInjAddr, rms, coeff, p.halfWorkspace, 4096)
	_ = p.flashCombineMoeBF16Q8T(p.y, p.scratch, p.scratch+4096*128, rawBF16, coeff, p.scratch, wInjAddr, rms, coeff, p.halfWorkspace, 4096, true)
	_ = p.flashW8A8HcDown(wDownAddr, p.halfWorkspace, low, 4096)
	_ = p.flashHcUpBF16(wUpAddr, low, rawBF16, rms, p.scratch, p.x, 4096)
	_ = p.mapped.sync(p.stream)

	tB1 := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashResBF16Q8T(rawBF16, p.x, coeff, p.scratch, wInjAddr, rms, coeff, p.halfWorkspace, 4096)
	}
	_ = p.mapped.sync(p.stream)
	bResDur := time.Since(tB1) / 5

	tB2 := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashCombineMoeBF16Q8T(p.y, p.scratch, p.scratch+4096*128, rawBF16, coeff, p.scratch, wInjAddr, rms, coeff, p.halfWorkspace, 4096, true)
	}
	_ = p.mapped.sync(p.stream)
	bCombDur := time.Since(tB2) / 5

	tB3 := time.Now()
	for i := 0; i < 5; i++ {
		_ = p.flashW8A8HcDown(wDownAddr, p.halfWorkspace, low, 4096)
		_ = p.flashHcUpBF16(wUpAddr, low, rawBF16, rms, p.scratch, p.x, 4096)
	}
	_ = p.mapped.sync(p.stream)
	bHCDur := time.Since(tB3) / 5

	t.Logf("BOMB A: resBF16=%.2fms (×48=%.1fms) combBF16=%.2fms (×48=%.1fms) hcDown+Up=%.2fms (×96=%.1fms) TOTAL=%.1fms",
		float64(bResDur.Microseconds())/1000, float64(bResDur.Microseconds()*48)/1000,
		float64(bCombDur.Microseconds())/1000, float64(bCombDur.Microseconds()*48)/1000,
		float64(bHCDur.Microseconds())/1000, float64(bHCDur.Microseconds()*96)/1000,
		float64((bResDur*48+bCombDur*48+bHCDur*96).Microseconds())/1000)
}

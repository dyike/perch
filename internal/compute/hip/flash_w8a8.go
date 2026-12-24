//go:build hip && linux && amd64

package hip

import (
	"errors"
	"runtime"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

type flashW8A8Kernels struct {
	quantF32        uintptr
	resQ8TCompact   uintptr
	combineExactQ8T uintptr
	combineMoeQ8T   uintptr
	gdnHeadQ8T      uintptr
	gemm128x128     uintptr
	gemm64x128      uintptr
	narrowF16       uintptr
	gdnHeadF16      uintptr
	f32ABPrefill    uintptr
	f16Q8256x128    uintptr
	f16Q8128x128    uintptr
	f16Q8QKVConv      uintptr
	convBoundary32    uintptr
	gdnPrefillF16     uintptr
	f32ToBF16         uintptr
	bf16ToF32         uintptr
	resBF16Q8T        uintptr
	combineMoeBF16Q8T uintptr
	w8a8HcDown        uintptr
	hcUpBF16          uintptr
	jobs128           uintptr
}

func (p *Packed) loadFlashW8A8(getFunction func(*uintptr, uintptr, string) int32) {
	k := &p.flashW8A8
	for name, fn := range map[string]*uintptr{
		"fn_quant_q8t_f32":        &k.quantF32,
		"fn_res_q8t_compact":      &k.resQ8TCompact,
		"fn_combine_exact_q8t":    &k.combineExactQ8T,
		"fn_combine_moe_q8t":      &k.combineMoeQ8T,
		"fn_gdn_head_q8t":         &k.gdnHeadQ8T,
		"fn_w8a8_128x128":         &k.gemm128x128,
		"fn_w8a8_64x128":          &k.gemm64x128,
		"fn_f16_q8_hc_down":       &k.w8a8HcDown,
		"fn_narrow_f16":           &k.narrowF16,
		"fn_gdn_head_f16":         &k.gdnHeadF16,
		"fn_f32_ab_prefill":       &k.f32ABPrefill,
		"fn_f16_q8_256x128":       &k.f16Q8256x128,
		"fn_f16_q8_128x128":       &k.f16Q8128x128,
		"fn_f16_q8_qkv_conv":      &k.f16Q8QKVConv,
		"fn_conv_boundary32":      &k.convBoundary32,
		"fn_gdn_prefill_f16":      &k.gdnPrefillF16,
		"fn_f32_to_bf16":          &k.f32ToBF16,
		"fn_bf16_to_f32":          &k.bf16ToF32,
		"fn_res_bf16_q8t":         &k.resBF16Q8T,
		"fn_combine_moe_bf16_q8t": &k.combineMoeBF16Q8T,
		"fn_hc_up_bf16":           &k.hcUpBF16,
		"fn_jobs128":              &k.jobs128,
	} {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
		}
	}
}

func (p *Packed) useFlashW8A8(n int) bool {
	return n >= 96 && n <= compute.FlashNextBatch &&
		p.WMMA && !p.DisableDensePanel && !p.DisableFlashW8A8 && !p.Generic && !p.mixed &&
		p.Probe == 0 && p.stream == 0 &&
		p.flashW8A8.quantF32 != 0 && p.flashW8A8.gemm128x128 != 0 && p.flashW8A8.gemm64x128 != 0
}

func (p *Packed) useFlashF16Q8(n int) bool {
	return p.useFlashW8A8(n) &&
		p.flashW8A8.narrowF16 != 0 && p.flashW8A8.f16Q8256x128 != 0 && p.flashW8A8.f16Q8128x128 != 0
}

// flashQuantQ8T quantizes FP32 [n][k] into tiled Q8 [padded(n)/16][k/32 * 576]
// (with zero-padded tail rows up to a multiple of 16).
func (p *Packed) flashQuantQ8T(x, dst uintptr, n, k int) error {
	padded := (n + 15) &^ 15
	threads := padded * (k / 32) * 8
	groups := uint32((threads + 255) / 256)
	nu, ku := uint32(n), uint32(k)
	args := [4]unsafe.Pointer{
		unsafe.Pointer(&x),
		unsafe.Pointer(&dst),
		unsafe.Pointer(&nu),
		unsafe.Pointer(&ku),
	}
	rc := p.launch(p.flashW8A8.quantF32, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_quant_q8t_f32", rc)
}

// flashW8A8MatMul launches Direct-Q8_0 Int8 W8A8 Blocked WMMA GEMM:
// wAddr: raw Q8_0 [m][k/32 * 34], xQ8T: tiled Q8 [padded(n)/16][k/32 * 576], y: FP32 [n][m].
func (p *Packed) flashW8A8MatMul(wAddr, xQ8T, y uintptr, n, m, k int) error {
	fn := p.flashW8A8.gemm128x128
	bm := 128
	if m <= 640 || m%128 != 0 {
		fn = p.flashW8A8.gemm64x128
		bm = 64
	}
	gridX := uint32((n + 127) / 128)
	gridY := uint32((m + bm - 1) / bm)
	nu, mu, ku := uint32(n), uint32(m), uint32(k)
	args := [8]unsafe.Pointer{
		unsafe.Pointer(&wAddr),
		unsafe.Pointer(&xQ8T),
		unsafe.Pointer(&y),
		unsafe.Pointer(&nu),
		unsafe.Pointer(&mu),
		unsafe.Pointer(&ku),
		unsafe.Pointer(&gridX),
		unsafe.Pointer(&gridY),
	}
	rc := p.launch(fn, gridX, gridY, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_w8a8", rc)
}

func (p *Packed) flashW8A8DensePreQ(m compute.PackedMatrix, xQ8T, y uintptr, n int) error {
	if m.Kind != 8 || len(m.Data) == 0 {
		return errors.New("flash W8A8 requires Q8_0 weights")
	}
	wAddr := p.cache[&m.Data[0]]
	if wAddr == 0 {
		if err := p.PreparePacked(m.Data); err != nil {
			return err
		}
		wAddr = p.cache[&m.Data[0]]
	}
	return p.flashW8A8MatMul(wAddr, xQ8T, y, n, m.Rows, m.Cols)
}

func (p *Packed) flashResQ8TCompact(raw, delta, coeff, gamma, rmsOut, q8tDst uintptr, n int) error {
	padded := uint32((n + 15) &^ 15)
	nu := uint32(n)
	args := [7]unsafe.Pointer{
		unsafe.Pointer(&raw),
		unsafe.Pointer(&delta),
		unsafe.Pointer(&coeff),
		unsafe.Pointer(&gamma),
		unsafe.Pointer(&rmsOut),
		unsafe.Pointer(&q8tDst),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.resQ8TCompact, 4, padded, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_res_q8t_compact", rc)
}

func (p *Packed) flashCombineQ8T(moe bool, parts, weights, gate, res, inject, gamma, rms, q8tDst uintptr, n int) error {
	fn := p.flashW8A8.combineExactQ8T
	if moe {
		fn = p.flashW8A8.combineMoeQ8T
	}
	padded := uint32((n + 15) &^ 15)
	nu := uint32(n)
	args := [9]unsafe.Pointer{
		unsafe.Pointer(&parts),
		unsafe.Pointer(&weights),
		unsafe.Pointer(&gate),
		unsafe.Pointer(&res),
		unsafe.Pointer(&inject),
		unsafe.Pointer(&gamma),
		unsafe.Pointer(&rms),
		unsafe.Pointer(&q8tDst),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(fn, padded, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_combine_q8t", rc)
}

func (p *Packed) flashGDNHeadQ8T(x, gate, weight, q8tDst uintptr, n int) error {
	padded := uint32((n + 15) &^ 15)
	nu := uint32(n)
	args := [5]unsafe.Pointer{
		unsafe.Pointer(&x),
		unsafe.Pointer(&gate),
		unsafe.Pointer(&weight),
		unsafe.Pointer(&q8tDst),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.gdnHeadQ8T, 48, padded, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_gdn_head_q8t", rc)
}

func flashF16RowStride(k int) uint32 {
	if k%1024 == 0 {
		return uint32(k + 64)
	}
	return uint32(k)
}

func (p *Packed) flashNarrowF16(src, dst uintptr, n, k int) error {
	totalF4 := uint32((n * k) / 4)
	groups := (totalF4 + 255) / 256
	nu, ku, stride := uint32(n), uint32(k), flashF16RowStride(k)
	args := [5]unsafe.Pointer{
		unsafe.Pointer(&src),
		unsafe.Pointer(&dst),
		unsafe.Pointer(&nu),
		unsafe.Pointer(&ku),
		unsafe.Pointer(&stride),
	}
	rc := p.launch(p.flashW8A8.narrowF16, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_narrow_f16", rc)
}

func (p *Packed) flashGDNHeadF16(x, gate, weight, dst uintptr, n int) error {
	stride := flashF16RowStride(6144)
	args := [5]unsafe.Pointer{
		unsafe.Pointer(&x),
		unsafe.Pointer(&gate),
		unsafe.Pointer(&weight),
		unsafe.Pointer(&dst),
		unsafe.Pointer(&stride),
	}
	rc := p.launch(p.flashW8A8.gdnHeadF16, 48, uint32(n), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_gdn_head_f16", rc)
}

func (p *Packed) flashF32ABPrefill(x uintptr, a, b compute.PackedMatrix, ya, yb uintptr, n int) error {
	wa, wb := p.cache[&a.Data[0]], p.cache[&b.Data[0]]
	if wa == 0 || wb == 0 {
		return errors.New("flash F32 alpha/beta weights not resident")
	}
	nu := uint32(n)
	args := [6]unsafe.Pointer{
		unsafe.Pointer(&x),
		unsafe.Pointer(&wa),
		unsafe.Pointer(&wb),
		unsafe.Pointer(&ya),
		unsafe.Pointer(&yb),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.f32ABPrefill, 12, uint32((n+15)/16), 1, 128, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_f32_ab_prefill", rc)
}

func (p *Packed) flashF16Q8MatMul(wAddr, xF16, y uintptr, n, m, k int) error {
	fn := p.flashW8A8.f16Q8256x128
	bm := 256
	if m <= 1024 || m%256 != 0 {
		fn = p.flashW8A8.f16Q8128x128
		bm = 128
	}
	gridX := uint32((n + 127) / 128)
	gridY := uint32((m + bm - 1) / bm)
	nu, mu, ku, stride := uint32(n), uint32(m), uint32(k), flashF16RowStride(k)
	args := [9]unsafe.Pointer{
		unsafe.Pointer(&wAddr),
		unsafe.Pointer(&xF16),
		unsafe.Pointer(&y),
		unsafe.Pointer(&nu),
		unsafe.Pointer(&mu),
		unsafe.Pointer(&ku),
		unsafe.Pointer(&stride),
		unsafe.Pointer(&gridX),
		unsafe.Pointer(&gridY),
	}
	rc := p.launch(fn, gridX, gridY, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_f16_q8", rc)
}

func (p *Packed) flashF16Q8DensePreF16(m compute.PackedMatrix, xF16, y uintptr, n int) error {
	if m.Kind != 8 || len(m.Data) == 0 {
		return errors.New("flash F16 Q8 requires Q8_0 weights")
	}
	wAddr := p.cache[&m.Data[0]]
	if wAddr == 0 {
		if err := p.PreparePacked(m.Data); err != nil {
			return err
		}
		wAddr = p.cache[&m.Data[0]]
	}
	return p.flashF16Q8MatMul(wAddr, xF16, y, n, m.Rows, m.Cols)
}

func (p *Packed) flashF16Q8QKVConv(m compute.PackedMatrix, xF16, rawOut, convW, convOut uintptr, n int) error {
	wAddr := p.cache[&m.Data[0]]
	if wAddr == 0 {
		return errors.New("flash QKV weights not resident")
	}
	gridX := uint32((n + 127) / 128)
	gridY := uint32(10240 / 256)
	nu, stride := uint32(n), flashF16RowStride(2560)
	args := [9]unsafe.Pointer{
		unsafe.Pointer(&wAddr),
		unsafe.Pointer(&xF16),
		unsafe.Pointer(&rawOut),
		unsafe.Pointer(&convW),
		unsafe.Pointer(&convOut),
		unsafe.Pointer(&nu),
		unsafe.Pointer(&stride),
		unsafe.Pointer(&gridX),
		unsafe.Pointer(&gridY),
	}
	rc := p.launch(p.flashW8A8.f16Q8QKVConv, gridX, gridY, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_f16_q8_qkv_conv", rc)
}

func (p *Packed) flashConvBoundary32(rawOut, convW, history, convOut uintptr, reset bool, n int) error {
	var r uint32
	if reset {
		r = 1
	}
	nu := uint32(n)
	args := [6]unsafe.Pointer{
		unsafe.Pointer(&rawOut),
		unsafe.Pointer(&convW),
		unsafe.Pointer(&history),
		unsafe.Pointer(&convOut),
		unsafe.Pointer(&r),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.convBoundary32, 80, uint32((n+31)/32), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_conv_boundary32", rc)
}

func (p *Packed) flashGDNPrefillF16(convOut, alpha, beta, a, dt, gate, normW, state, outHalf, rawOut, history uintptr, reset bool, n int) error {
	var r uint32
	if reset {
		r = 1
	}
	stride := flashF16RowStride(6144)
	nu := uint32(n)
	args := [14]unsafe.Pointer{
		unsafe.Pointer(&convOut),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(&beta),
		unsafe.Pointer(&a),
		unsafe.Pointer(&dt),
		unsafe.Pointer(&gate),
		unsafe.Pointer(&normW),
		unsafe.Pointer(&state),
		unsafe.Pointer(&outHalf),
		unsafe.Pointer(&rawOut),
		unsafe.Pointer(&history),
		unsafe.Pointer(&stride),
		unsafe.Pointer(&r),
		unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.gdnPrefillF16, 48, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_gdn_prefill_f16", rc)
}

func (p *Packed) flashF32ToBF16(src, dst uintptr, count int) error {
	totalF4 := uint32(count / 4)
	groups := (totalF4 + 255) / 256
	args := [3]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&totalF4)}
	rc := p.launch(p.flashW8A8.f32ToBF16, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_f32_to_bf16", rc)
}

func (p *Packed) flashBF16ToF32(src, dst uintptr, count int) error {
	totalF4 := uint32(count / 4)
	groups := (totalF4 + 255) / 256
	args := [3]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&totalF4)}
	rc := p.launch(p.flashW8A8.bf16ToF32, groups, 1, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_bf16_to_f32", rc)
}

func (p *Packed) flashResBF16Q8T(rawF32, delta, coeffIn, gamma, injectW, rmsOut, coeffOut, normF16Dst uintptr, n int) error {
	nu := uint32(n)
	args := [9]unsafe.Pointer{
		unsafe.Pointer(&rawF32), unsafe.Pointer(&delta), unsafe.Pointer(&coeffIn),
		unsafe.Pointer(&gamma), unsafe.Pointer(&injectW), unsafe.Pointer(&rmsOut),
		unsafe.Pointer(&coeffOut), unsafe.Pointer(&normF16Dst), unsafe.Pointer(&nu),
	}
	rc := p.launch(p.flashW8A8.resBF16Q8T, nu, 1, 1, 320, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_res_bf16_q8t", rc)
}

func (p *Packed) flashCombineMoeBF16Q8T(parts, weights, gate, rawF32, coeffIn, gamma, injectW, rmsOut, coeffOut, normF16Dst uintptr, n int, halfParts bool) error {
	nu := uint32(n)
	var hp uint32
	if halfParts {
		hp = 1
	}
	args := [12]unsafe.Pointer{
		unsafe.Pointer(&parts), unsafe.Pointer(&weights), unsafe.Pointer(&gate),
		unsafe.Pointer(&rawF32), unsafe.Pointer(&coeffIn), unsafe.Pointer(&gamma),
		unsafe.Pointer(&injectW), unsafe.Pointer(&rmsOut), unsafe.Pointer(&coeffOut),
		unsafe.Pointer(&normF16Dst), unsafe.Pointer(&nu), unsafe.Pointer(&hp),
	}
	rc := p.launch(p.flashW8A8.combineMoeBF16Q8T, nu, 1, 1, 320, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_combine_moe_bf16_q8t", rc)
}

func (p *Packed) flashW8A8HcDown(wAddr, normF16, lowF16 uintptr, n int) error {
	gridX := uint32((n + 127) / 128)
	gridY := uint32((320 + 255) / 256)
	nu := uint32(n)
	args := [6]unsafe.Pointer{
		unsafe.Pointer(&wAddr), unsafe.Pointer(&normF16), unsafe.Pointer(&lowF16),
		unsafe.Pointer(&nu), unsafe.Pointer(&gridX), unsafe.Pointer(&gridY),
	}
	rc := p.launch(p.flashW8A8.w8a8HcDown, gridX, gridY, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_f16_q8_hc_down", rc)
}

func (p *Packed) flashHcUpBF16(wAddr, lowF16, rawFP16, rms, gamma, mixedOut uintptr, n int) error {
	gridX := uint32((n + 127) / 128)
	gridY := uint32(10240 / 256)
	nu := uint32(n)
	args := [9]unsafe.Pointer{
		unsafe.Pointer(&wAddr), unsafe.Pointer(&lowF16), unsafe.Pointer(&rawFP16),
		unsafe.Pointer(&rms), unsafe.Pointer(&gamma), unsafe.Pointer(&mixedOut),
		unsafe.Pointer(&nu), unsafe.Pointer(&gridX), unsafe.Pointer(&gridY),
	}
	rc := p.launch(p.flashW8A8.hcUpBF16, gridX, gridY, 1, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("fn_hc_up_bf16", rc)
}

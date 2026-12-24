; One wave owns a 2048-wide residual stream. Add the preceding block output
; and normalize before the next mixer, keeping all four streams on device.
declare double @llvm.sqrt.f64(double)

define internal double @peer64(double %v, i32 %lane, i32 %mask) alwaysinline {
  %other = xor i32 %lane, %mask
  %addr = shl i32 %other, 2
  %words = bitcast double %v to <2 x i32>
  %l = extractelement <2 x i32> %words, i32 0
  %h = extractelement <2 x i32> %words, i32 1
  %lo = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %l)
  %hi = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %h)
  %a = insertelement <2 x i32> poison, i32 %lo, i32 0
  %b = insertelement <2 x i32> %a, i32 %hi, i32 1
  %peer = bitcast <2 x i32> %b to double
  %sum = fadd double %peer, %v
  ret double %sum
}

define amdgpu_kernel void @residual_norm(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out) #0 {
  call void @residual_body(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) null, i1 false, i1 false, ptr addrspace(1) null, i1 false, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @residual_w8a8(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile) #0 {
  call void @residual_body(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, i1 true, i1 false, ptr addrspace(1) null, i1 false, i1 false, i1 false)
  ret void
}

; The paired HC kernel only needs one RMS factor per row.
define amdgpu_kernel void @residual_factors(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile) #0 {
  call void @residual_body(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, i1 true, i1 true, ptr addrspace(1) null, i1 false, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @residual_norm16(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf) #0 {
  call void @residual_fast16(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) null, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 false, i1 false, i1 true, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @residual_load16(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf) #0 {
  call void @residual_fast16(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) null, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 false, i1 true, i1 true, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @residual_save16(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf) #0 {
  call void @residual_fast16(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) null, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 true, i1 false, i1 false, i1 false, i1 false)
  ret void
}

@moe_delta = internal addrspace(3) global [512 x <4 x float>] undef, align 16
@attn_delta = internal addrspace(3) global [512 x <4 x float>] undef, align 16

define internal void @res_lds_store4(ptr addrspace(3) %buf, i32 %k, <4 x float> %v) alwaysinline {
  %hi = lshr i32 %k, 3
  %mask = and i32 %hi, 7
  %swz = xor i32 %k, %mask
  %p = getelementptr <4 x float>, ptr addrspace(3) %buf, i32 %swz
  store <4 x float> %v, ptr addrspace(3) %p, align 16
  ret void
}

define internal <4 x float> @res_lds_load4(ptr addrspace(3) %buf, i32 %k) alwaysinline {
  %hi = lshr i32 %k, 3
  %mask = and i32 %hi, 7
  %swz = xor i32 %k, %mask
  %p = getelementptr <4 x float>, ptr addrspace(3) %buf, i32 %swz
  %v = load <4 x float>, ptr addrspace(3) %p, align 16
  ret <4 x float> %v
}

define internal void @res_lds_store16(ptr addrspace(3) %buf, i32 %tid, <16 x float> %v) alwaysinline {
  %base = shl i32 %tid, 2
  %v0 = shufflevector <16 x float> %v, <16 x float> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %v1 = shufflevector <16 x float> %v, <16 x float> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %v2 = shufflevector <16 x float> %v, <16 x float> poison, <4 x i32> <i32 8,i32 9,i32 10,i32 11>
  %v3 = shufflevector <16 x float> %v, <16 x float> poison, <4 x i32> <i32 12,i32 13,i32 14,i32 15>
  call void @res_lds_store4(ptr addrspace(3) %buf, i32 %base, <4 x float> %v0)
  %k1 = add i32 %base, 1
  call void @res_lds_store4(ptr addrspace(3) %buf, i32 %k1, <4 x float> %v1)
  %k2 = add i32 %base, 2
  call void @res_lds_store4(ptr addrspace(3) %buf, i32 %k2, <4 x float> %v2)
  %k3 = add i32 %base, 3
  call void @res_lds_store4(ptr addrspace(3) %buf, i32 %k3, <4 x float> %v3)
  ret void
}

define internal void @res_stage_global(ptr addrspace(3) %dst, ptr addrspace(1) %src, i32 %t, i32 %tid) alwaysinline {
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %wbase = shl i32 %wave, 7
  %k0 = add i32 %wbase, %lane
  %k1 = add i32 %k0, 32
  %k2 = add i32 %k0, 64
  %k3 = add i32 %k0, 96
  %tbase = shl i32 %t, 9
  %g0 = add i32 %tbase, %k0
  %g1 = add i32 %tbase, %k1
  %g2 = add i32 %tbase, %k2
  %g3 = add i32 %tbase, %k3
  %p0 = getelementptr <4 x float>, ptr addrspace(1) %src, i32 %g0
  %p1 = getelementptr <4 x float>, ptr addrspace(1) %src, i32 %g1
  %p2 = getelementptr <4 x float>, ptr addrspace(1) %src, i32 %g2
  %p3 = getelementptr <4 x float>, ptr addrspace(1) %src, i32 %g3
  %v0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  call void @res_lds_store4(ptr addrspace(3) %dst, i32 %k0, <4 x float> %v0)
  call void @res_lds_store4(ptr addrspace(3) %dst, i32 %k1, <4 x float> %v1)
  call void @res_lds_store4(ptr addrspace(3) %dst, i32 %k2, <4 x float> %v2)
  call void @res_lds_store4(ptr addrspace(3) %dst, i32 %k3, <4 x float> %v3)
  ret void
}

; Four waves share one weighted expert result, then normalize one stream each.
define amdgpu_kernel void @residual_moe(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, ptr addrspace(1) %parts, ptr addrspace(1) %routes, ptr addrspace(1) %gate) #60 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %i = call i32 @llvm.amdgcn.workitem.id.x()
  %v = call <16 x float> @mix_half_value(ptr addrspace(1) %parts, ptr addrspace(1) %routes, ptr addrspace(1) %delta, ptr addrspace(1) %gate, i32 %t, i32 %i)
  call void @res_lds_store16(ptr addrspace(3) @moe_delta, i32 %i, <16 x float> %v)
  call void @wide_lds_sync()
  call void @residual_fast16(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) null, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 true, i1 false, i1 false, i1 true, i1 false)
  ret void
}

; Defer writing the intermediate post-attention residual: share block_out once
; across the 4 stream waves, save the 4 stream coefficients, and emit xn + q8.
define amdgpu_kernel void @residual_defer16(ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, ptr addrspace(1) %deferCoeff) #60 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  call void @res_stage_global(ptr addrspace(3) @moe_delta, ptr addrspace(1) %delta, i32 %t, i32 %tid)
  %low4 = icmp ult i32 %tid, 4
  br i1 %low4, label %save_coeff, label %sync
save_coeff:
  %ci = shl i32 %t, 2
  %cidx = add i32 %ci, %tid
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %cidx
  %cv = load float, ptr addrspace(1) %cp, align 4
  %dp = getelementptr float, ptr addrspace(1) %deferCoeff, i32 %cidx
  store float %cv, ptr addrspace(1) %dp, align 4
  br label %sync
sync:
  call void @wide_lds_sync()
  call void @residual_fast16(ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %coeff, ptr addrspace(1) null, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 false, i1 true, i1 false, i1 true, i1 false)
  ret void
}

; Settle the deferred post-attention update together with the fused MoE update,
; reading BF16 res_0 + saved block_out once and writing BF16 res_2 directly.
define amdgpu_kernel void @residual_moe_defer(ptr addrspace(1) %priorDelta, ptr addrspace(1) %priorCoeff, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, ptr addrspace(1) %parts, ptr addrspace(1) %routes, ptr addrspace(1) %shared, ptr addrspace(1) %gate) #60 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %v = call <16 x float> @mix_half_value(ptr addrspace(1) %parts, ptr addrspace(1) %routes, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 %t, i32 %tid)
  call void @res_lds_store16(ptr addrspace(3) @moe_delta, i32 %tid, <16 x float> %v)
  call void asm sideeffect "", "~{memory}"()
  call void @res_stage_global(ptr addrspace(3) @attn_delta, ptr addrspace(1) %priorDelta, i32 %t, i32 %tid)
  call void @wide_lds_sync()
  call void @residual_fast16(ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %coeff, ptr addrspace(1) %priorCoeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, ptr addrspace(1) %bf, i1 true, i1 true, i1 false, i1 true, i1 true)
  ret void
}

define internal void @residual_fast16(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %priorCoeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %packed, ptr addrspace(1) %bf, i1 %save16, i1 %load16, i1 %save32, i1 %fused, i1 %hasPrior) alwaysinline {
entry:
  %cache = alloca [16 x <4 x float>], align 16, addrspace(5)
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %rows = shl i32 %group, 2
  %localRow = add i32 %rows, %wave
  %row = select i1 %fused, i32 %localRow, i32 %group
  %lane = and i32 %tid, 31
  %token = lshr i32 %row, 2
  %stream = and i32 %row, 3
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %row
  %a = load float, ptr addrspace(1) %cp
  %av0 = insertelement <4 x float> poison, float %a, i32 0
  %av = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer
  br i1 %hasPrior, label %load_prior, label %prior_ready
load_prior:
  %pcp = getelementptr float, ptr addrspace(1) %priorCoeff, i32 %row
  %pa = load float, ptr addrspace(1) %pcp
  %pav0 = insertelement <4 x float> poison, float %pa, i32 0
  %pav_loaded = shufflevector <4 x float> %pav0, <4 x float> poison, <4 x i32> zeroinitializer
  br label %prior_ready
prior_ready:
  %pav = phi <4 x float> [zeroinitializer,%entry],[%pav_loaded,%load_prior]
  %base = shl i32 %row, 9
  %db = shl i32 %token, 9
  %wb = shl i32 %stream, 9
  br label %combine
combine:
  %ii = phi i32 [0,%prior_ready],[%next,%accum]
  %sum = phi <4 x float> [zeroinitializer,%prior_ready],[%acc,%accum]
  %i = add i32 %ii, %lane
  %r = add i32 %base, %i
  %d = add i32 %db, %i
  %bp = getelementptr <4 x i16>, ptr addrspace(1) %bf, i32 %r
  br i1 %load16, label %expand, label %read32
expand:
  %short = load <4 x i16>, ptr addrspace(1) %bp, align 8
  %ext = zext <4 x i16> %short to <4 x i32>
  %bits = shl <4 x i32> %ext, <i32 16,i32 16,i32 16,i32 16>
  %expanded = bitcast <4 x i32> %bits to <4 x float>
  br label %add_prior
read32:
  %rp_read = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %r
  %full = load <4 x float>, ptr addrspace(1) %rp_read, align 16
  br label %add_prior
add_prior:
  %old0 = phi <4 x float> [%full,%read32],[%expanded,%expand]
  br i1 %hasPrior, label %apply_prior, label %after_prior
apply_prior:
  %pv = call <4 x float> @res_lds_load4(ptr addrspace(3) @attn_delta, i32 %i)
  %pmul = fmul <4 x float> %pv, %pav
  %padded = fadd <4 x float> %old0, %pmul
  br label %after_prior
after_prior:
  %old = phi <4 x float> [%old0,%add_prior],[%padded,%apply_prior]
  br i1 %fused, label %local, label %global
local:
  %lv = call <4 x float> @res_lds_load4(ptr addrspace(3) @moe_delta, i32 %i)
  br label %apply
global:
  %dp = getelementptr <4 x float>, ptr addrspace(1) %delta, i32 %d
  %gv = load <4 x float>, ptr addrspace(1) %dp, align 16
  br label %apply
apply:
  %update = phi <4 x float> [%lv,%local],[%gv,%global]
  %mul = fmul <4 x float> %update, %av
  %val = fadd <4 x float> %old, %mul
  br i1 %save16, label %narrow, label %check_save32
narrow:
  %u = bitcast <4 x float> %val to <4 x i32>
  %high = lshr <4 x i32> %u, <i32 16,i32 16,i32 16,i32 16>
  %lsb = and <4 x i32> %high, <i32 1,i32 1,i32 1,i32 1>
  %bias = add <4 x i32> %lsb, <i32 32767,i32 32767,i32 32767,i32 32767>
  %rounded = add <4 x i32> %u, %bias
  %upper = lshr <4 x i32> %rounded, <i32 16,i32 16,i32 16,i32 16>
  %bfval = trunc <4 x i32> %upper to <4 x i16>
  store <4 x i16> %bfval, ptr addrspace(1) %bp, align 8
  br label %accum
check_save32:
  br i1 %save32, label %do_save32, label %accum
do_save32:
  %rp_write = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %r
  store <4 x float> %val, ptr addrspace(1) %rp_write, align 16
  br label %accum
accum:
  %ci = lshr i32 %ii, 5
  %cell = getelementptr [16 x <4 x float>], ptr addrspace(5) %cache, i32 0, i32 %ci
  store <4 x float> %val, ptr addrspace(5) %cell, align 16
  %sq = fmul contract <4 x float> %val, %val
  %acc = fadd contract <4 x float> %sum, %sq
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %next = add i32 %ii, 32
  %more = icmp ult i32 %next, 512
  br i1 %more, label %combine, label %reduce, !llvm.loop !64
reduce:
  %e0 = extractelement <4 x float> %acc, i32 0
  %e1 = extractelement <4 x float> %acc, i32 1
  %e2 = extractelement <4 x float> %acc, i32 2
  %e3 = extractelement <4 x float> %acc, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %s0 = fadd float %s01, %s23
  %v16 = call float @add_peer(float %s0, i32 %lane, i32 16)
  %v8 = call float @add_peer(float %v16, i32 %lane, i32 8)
  %v4 = call float @add_peer(float %v8, i32 %lane, i32 4)
  %v2 = call float @add_peer(float %v4, i32 %lane, i32 2)
  %v1 = call float @add_peer(float %v2, i32 %lane, i32 1)
  %mean = fmul float %v1, 0.00048828125
  %eps = fadd float %mean, 0x3EB0C6F7A0000000
  %root = call float @llvm.sqrt.f32(float %eps)
  %scale = fdiv float 1.0, %root
  %sv0 = insertelement <4 x float> poison, float %scale, i32 0
  %sv = shufflevector <4 x float> %sv0, <4 x float> poison, <4 x i32> zeroinitializer
  br label %normalize
normalize:
  %normTokBase = mul i32 %token, 2064
  %normBase = add i32 %normTokBase, %wb
  br label %norm_loop
norm_loop:
  %jj = phi i32 [0,%normalize],[%inc,%norm_loop]
  %j = add i32 %jj, %lane
  %ri = add i32 %normBase, %j
  %wi = add i32 %wb, %j
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %wi
  %cj = lshr i32 %jj, 5
  %ptr = getelementptr [16 x <4 x float>], ptr addrspace(5) %cache, i32 0, i32 %cj
  %rv = load <4 x float>, ptr addrspace(5) %ptr, align 16
  %w = load <4 x float>, ptr addrspace(1) %wp, align 16
  %gamma = fmul <4 x float> %w, %sv
  %y = fmul <4 x float> %rv, %gamma
  %hptr = getelementptr <4 x half>, ptr addrspace(1) %out, i32 %ri
  %hval = fptrunc <4 x float> %y to <4 x half>
  store <4 x half> %hval, ptr addrspace(1) %hptr, align 8
  %si = shl i32 %wi, 2
  call void @w8a8_quant(ptr addrspace(1) %packed, <4 x float> %y, i32 %lane, i32 %token, i32 8192, i32 %si)
  %inc = add i32 %jj, 32
  %again = icmp ult i32 %inc, 512
  br i1 %again, label %norm_loop, label %done, !llvm.loop !64
done:
  ret void
}

define internal void @residual_body(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %packed, i1 %quant, i1 %compact, ptr addrspace(1) %bf, i1 %save16, i1 %load16, i1 %fused) alwaysinline {
entry:
  %halfNorm = icmp ne ptr addrspace(1) %bf, null
  %cache = alloca [16 x <4 x float>], align 16, addrspace(5)
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %rows = shl i32 %group, 2
  %localRow = add i32 %rows, %wave
  %row = select i1 %fused, i32 %localRow, i32 %group
  %lane = and i32 %tid, 31
  %token = lshr i32 %row, 2
  %stream = and i32 %row, 3
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %row
  %a = load float, ptr addrspace(1) %cp
  %av0 = insertelement <4 x float> poison, float %a, i32 0
  %av = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer
  %base = shl i32 %row, 9
  %db = shl i32 %token, 9
  %wb = shl i32 %stream, 9
  br label %combine
combine:
  %ii = phi i32 [0,%entry],[%next,%accum]
  %sum = phi <4 x double> [zeroinitializer,%entry],[%acc,%accum]
  %i = add i32 %ii, %lane
  %r = add i32 %base, %i
  %d = add i32 %db, %i
  %rp = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %r
  %dp = getelementptr <4 x float>, ptr addrspace(1) %delta, i32 %d
  %bp = getelementptr <4 x i16>, ptr addrspace(1) %bf, i32 %r
  br i1 %load16, label %expand, label %read32
expand:
  %short = load <4 x i16>, ptr addrspace(1) %bp, align 8
  %ext = zext <4 x i16> %short to <4 x i32>
  %bits = shl <4 x i32> %ext, <i32 16,i32 16,i32 16,i32 16>
  %expanded = bitcast <4 x i32> %bits to <4 x float>
  br label %add
read32:
  %full = load <4 x float>, ptr addrspace(1) %rp, align 16
  br label %add
add:
  %old = phi <4 x float> [%full,%read32],[%expanded,%expand]
  br i1 %fused, label %local, label %global
local:
  %lp = getelementptr <4 x float>, ptr addrspace(3) @moe_delta, i32 %i
  %lv = load <4 x float>, ptr addrspace(3) %lp, align 16
  br label %apply
global:
  %gv = load <4 x float>, ptr addrspace(1) %dp, align 16
  br label %apply
apply:
  %update = phi <4 x float> [%lv,%local],[%gv,%global]
  %mul = fmul <4 x float> %update, %av
  %val = fadd <4 x float> %old, %mul
  br i1 %save16, label %narrow, label %save32
narrow:
  ; Round BF16 ties to even. The current normalization still uses FP32.
  %u = bitcast <4 x float> %val to <4 x i32>
  %high = lshr <4 x i32> %u, <i32 16,i32 16,i32 16,i32 16>
  %lsb = and <4 x i32> %high, <i32 1,i32 1,i32 1,i32 1>
  %bias = add <4 x i32> %lsb, <i32 32767,i32 32767,i32 32767,i32 32767>
  %rounded = add <4 x i32> %u, %bias
  %upper = lshr <4 x i32> %rounded, <i32 16,i32 16,i32 16,i32 16>
  %bfval = trunc <4 x i32> %upper to <4 x i16>
  store <4 x i16> %bfval, ptr addrspace(1) %bp, align 8
  br label %accum
save32:
  store <4 x float> %val, ptr addrspace(1) %rp, align 16
  br label %accum
accum:
  %ci = lshr i32 %ii, 5
  %cell = getelementptr [16 x <4 x float>], ptr addrspace(5) %cache, i32 0, i32 %ci
  store <4 x float> %val, ptr addrspace(5) %cell, align 16
  %xd = fpext <4 x float> %val to <4 x double>
  ; FP32 squares fit exactly in FP64, so contracting preserves the sum.
  %sq = fmul contract <4 x double> %xd, %xd
  %acc = fadd contract <4 x double> %sum, %sq
  %next = add i32 %ii, 32
  %more = icmp ult i32 %next, 512
  br i1 %more, label %combine, label %reduce, !llvm.loop !64
reduce:
  %e0 = extractelement <4 x double> %acc, i32 0
  %e1 = extractelement <4 x double> %acc, i32 1
  %e2 = extractelement <4 x double> %acc, i32 2
  %e3 = extractelement <4 x double> %acc, i32 3
  %s01 = fadd double %e0, %e1
  %s23 = fadd double %e2, %e3
  %s0 = fadd double %s01, %s23
  %v16 = call double @peer64(double %s0, i32 %lane, i32 16)
  %v8 = call double @peer64(double %v16, i32 %lane, i32 8)
  %v4 = call double @peer64(double %v8, i32 %lane, i32 4)
  %v2 = call double @peer64(double %v4, i32 %lane, i32 2)
  %v1 = call double @peer64(double %v2, i32 %lane, i32 1)
  %s = fptrunc double %v1 to float
  %mean = fmul float %s, 0.00048828125
  %eps = fadd float %mean, 0x3EB0C6F7A0000000
  %fp = fpext float %eps to double
  %root = call double @llvm.sqrt.f64(double %fp)
  %inv = fdiv double 1.0, %root
  %scale = fptrunc double %inv to float
  %sv0 = insertelement <4 x float> poison, float %scale, i32 0
  %sv = shufflevector <4 x float> %sv0, <4 x float> poison, <4 x i32> zeroinitializer
  %first = icmp eq i32 %lane, 0
  %write = and i1 %compact, %first
  br i1 %write, label %factor, label %start
factor:
  %fpout = getelementptr float, ptr addrspace(1) %out, i32 %row
  store float %scale, ptr addrspace(1) %fpout
  br label %start
start:
  br label %normalize
normalize:
  %jj = phi i32 [0,%start],[%inc,%advance]
  %j = add i32 %jj, %lane
  %ri = add i32 %base, %j
  %wi = add i32 %wb, %j
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %wi
  %dst = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %ri
  %cj = lshr i32 %jj, 5
  %ptr = getelementptr [16 x <4 x float>], ptr addrspace(5) %cache, i32 0, i32 %cj
  %rv = load <4 x float>, ptr addrspace(5) %ptr, align 16
  %w = load <4 x float>, ptr addrspace(1) %wp, align 16
  %scaled = fmul <4 x float> %rv, %sv
  %normal = fmul <4 x float> %scaled, %w
  %gamma = fmul <4 x float> %w, %sv
  %aligned = fmul <4 x float> %rv, %gamma
  %y = select i1 %halfNorm, <4 x float> %aligned, <4 x float> %normal
  br i1 %compact, label %pack, label %save
save:
  br i1 %halfNorm, label %savehalf, label %savefull
savehalf:
  %hptr = getelementptr <4 x half>, ptr addrspace(1) %out, i32 %ri
  %hval = fptrunc <4 x float> %y to <4 x half>
  store <4 x half> %hval, ptr addrspace(1) %hptr, align 8
  br label %pack
savefull:
  store <4 x float> %y, ptr addrspace(1) %dst, align 16
  br i1 %quant, label %pack, label %advance
pack:
  %si = shl i32 %wi, 2
  call void @w8a8_quant(ptr addrspace(1) %packed, <4 x float> %y, i32 %lane, i32 %token, i32 8192, i32 %si)
  br label %advance
advance:
  %inc = add i32 %jj, 32
  %again = icmp ult i32 %inc, 512
  br i1 %again, label %normalize, label %done, !llvm.loop !64
done:
  ret void
}

!64 = distinct !{!64, !65}
!65 = !{!"llvm.loop.unroll.count", i32 16}

; Apply the first expert output before PLE consumes all four residual streams.
define amdgpu_kernel void @add_delta(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff) #0 {
  %i = call i32 @feature()
  %stream = lshr i32 %i, 11
  %token = lshr i32 %i, 13
  %base = shl i32 %token, 11
  %col = and i32 %i, 2047
  %j = add i32 %base, %col
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %stream
  %dp = getelementptr float, ptr addrspace(1) %delta, i32 %j
  %rp = getelementptr float, ptr addrspace(1) %res, i32 %i
  %a = load float, ptr addrspace(1) %cp
  %v = load float, ptr addrspace(1) %dp
  %old = load float, ptr addrspace(1) %rp
  %add = fmul float %a, %v
  %next = fadd float %old, %add
  store float %next, ptr addrspace(1) %rp
  ret void
}

; One wave per Flash-Next residual stream. First mixer has no prior
; delta. At a span boundary scatter only, leaving the raw streams for PLE.
define amdgpu_kernel void @flash_next_residual(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out) #0 {
entry:
  %tokenFN = call i32 @llvm.amdgcn.workgroup.id.y()
  %resOffFN = mul i32 %tokenFN, 10240
  %res = getelementptr float, ptr addrspace(1) %resFN, i32 %resOffFN
  %coeffOffFN = mul i32 %tokenFN, 4
  %coeff = getelementptr float, ptr addrspace(1) %coeffFN, i32 %coeffOffFN
  %h = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %row = mul i32 %h, 640
  %has = icmp ne ptr addrspace(1) %delta, null
  br i1 %has, label %apply, label %start
apply:
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %h
  %c = load float, ptr addrspace(1) %cp
  %logit = fmul float %c, 0.25
  %sig = call float @sigmoid(float %logit)
  %a = fmul float %sig, 2.0
  %one = insertelement <4 x float> poison, float %a, i32 0
  %gain = shufflevector <4 x float> %one, <4 x float> poison, <4 x i32> zeroinitializer
  br label %start
start:
  %factor = phi <4 x float> [%gain,%apply],[zeroinitializer,%entry]
  br label %read
read:
  %i = phi i32 [%lane,%start],[%next,%accumulate]
  %sum = phi <4 x float> [zeroinitializer,%start],[%total,%accumulate]
  %idx = add i32 %row, %i
  %src = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %idx
  %v = load <4 x float>, ptr addrspace(1) %src
  br i1 %has, label %add, label %accumulate
add:
  %dv = mul i32 %tokenFN, 640
  %di = add i32 %dv, %i
  %dp = getelementptr <4 x float>, ptr addrspace(1) %delta, i32 %di
  %d = load <4 x float>, ptr addrspace(1) %dp
  %term = fmul <4 x float> %d, %factor
  %updated = fadd <4 x float> %v, %term
  store <4 x float> %updated, ptr addrspace(1) %src
  br label %accumulate
accumulate:
  %r = phi <4 x float> [%updated,%add],[%v,%read]
  %total = call <4 x float> @llvm.fma.v4f32(<4 x float> %r, <4 x float> %r, <4 x float> %sum)
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, 640
  br i1 %more, label %read, label %finish
finish:
  %normalize = icmp ne ptr addrspace(1) %weight, null
  br i1 %normalize, label %reduce, label %done
reduce:
  %s = call float @dot128(<4 x float> %total, <4 x float> splat (float 1.0), i32 %lane)
  %mean = fdiv float %s, 2.560000e+03
  %var = fadd float %mean, 0x3EB0C6F7A0000000
  %root = call float @llvm.sqrt.f32(float %var)
  %inv = fdiv float 1.0, %root
  %inv0 = insertelement <4 x float> poison, float %inv, i32 0
  %scale = shufflevector <4 x float> %inv0, <4 x float> poison, <4 x i32> zeroinitializer
  br label %write
write:
  %j = phi i32 [%lane,%reduce],[%inc,%write]
  %index = add i32 %row, %j
  %rp = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %index
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %index
  %ov = mul i32 %tokenFN, 2560
  %oi = add i32 %ov, %index
  %dst = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %oi
  %u = load <4 x float>, ptr addrspace(1) %rp
  %w = load <4 x float>, ptr addrspace(1) %wp
  %norm = fmul <4 x float> %u, %scale
  %result = fmul <4 x float> %norm, %w
  store <4 x float> %result, ptr addrspace(1) %dst
  %inc = add i32 %j, 32
  %again = icmp ult i32 %inc, 640
  br i1 %again, label %write, label %done
done:
  ret void
}

; Full tiles always need a packed Down panel. When both other projections
; can normalize in registers, save four inverse RMS values per token in
; place of 10240 normalized FP32 values.
define amdgpu_kernel void @flash_next_residual_pack(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %packed) #0 {
  call void @flash_pack_body(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %packed, i1 false)
  ret void
}

define amdgpu_kernel void @flash_next_residual_compact(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %packed) #0 {
  call void @flash_pack_body(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %packed, i1 true)
  ret void
}

define internal void @flash_pack_body(ptr addrspace(1) %resFN, ptr addrspace(1) %delta, ptr addrspace(1) %coeffFN, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %packed, i1 %compact) alwaysinline {
entry:
  %cache = alloca [20 x <4 x float>], align 16, addrspace(5)
  %tokenFN = call i32 @llvm.amdgcn.workgroup.id.y()
  %resOffFN = mul i32 %tokenFN, 10240
  %res = getelementptr float, ptr addrspace(1) %resFN, i32 %resOffFN
  %coeffOffFN = mul i32 %tokenFN, 4
  %coeff = getelementptr float, ptr addrspace(1) %coeffFN, i32 %coeffOffFN
  %h = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %row = mul i32 %h, 640
  %has = icmp ne ptr addrspace(1) %delta, null
  br i1 %has, label %apply, label %start
apply:
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %h
  %c = load float, ptr addrspace(1) %cp
  %logit = fmul float %c, 0.25
  %sig = call float @sigmoid(float %logit)
  %a = fmul float %sig, 2.0
  %one = insertelement <4 x float> poison, float %a, i32 0
  %gain = shufflevector <4 x float> %one, <4 x float> poison, <4 x i32> zeroinitializer
  br label %start
start:
  %factor = phi <4 x float> [%gain,%apply],[zeroinitializer,%entry]
  br label %read
read:
  %ri = phi i32 [0,%start],[%next,%accumulate]
  %sum = phi <4 x float> [zeroinitializer,%start],[%total,%accumulate]
  %offseti = shl i32 %ri, 5
  %i = add i32 %lane, %offseti
  %idx = add i32 %row, %i
  %src = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %idx
  %v = load <4 x float>, ptr addrspace(1) %src
  br i1 %has, label %add, label %accumulate
add:
  %dv = mul i32 %tokenFN, 640
  %di = add i32 %dv, %i
  %dp = getelementptr <4 x float>, ptr addrspace(1) %delta, i32 %di
  %d = load <4 x float>, ptr addrspace(1) %dp
  %term = fmul <4 x float> %d, %factor
  %updated = fadd <4 x float> %v, %term
  store <4 x float> %updated, ptr addrspace(1) %src
  br label %accumulate
accumulate:
  %r = phi <4 x float> [%updated,%add],[%v,%read]
  %save = getelementptr <4 x float>, ptr addrspace(5) %cache, i32 %ri
  store <4 x float> %r, ptr addrspace(5) %save
  %total = call <4 x float> @llvm.fma.v4f32(<4 x float> %r, <4 x float> %r, <4 x float> %sum)
  %next = add i32 %ri, 1
  %more = icmp ult i32 %next, 20
  br i1 %more, label %read, label %finish, !llvm.loop !904
finish:
  %s = call float @dot128(<4 x float> %total, <4 x float> splat (float 1.0), i32 %lane)
  %mean = fdiv float %s, 2.560000e+03
  %var = fadd float %mean, 0x3EB0C6F7A0000000
  %root = call float @llvm.sqrt.f32(float %var)
  %inv = fdiv float 1.0, %root
  %inv0 = insertelement <4 x float> poison, float %inv, i32 0
  %scale = shufflevector <4 x float> %inv0, <4 x float> poison, <4 x i32> zeroinitializer
  %firstLane = icmp eq i32 %lane, 0
  %saveScale = and i1 %compact, %firstLane
  br i1 %saveScale, label %saveRMS, label %write0
saveRMS:
  %rmsidx = add i32 %coeffOffFN, %h
  %rmsptr = getelementptr float, ptr addrspace(1) %out, i32 %rmsidx
  store float %inv, ptr addrspace(1) %rmsptr
  br label %write0
write0:
  br label %write
write:
  %rj = phi i32 [0,%write0],[%inc,%pack]
  %offsetj = shl i32 %rj, 5
  %j = add i32 %lane, %offsetj
  %index = add i32 %row, %j
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %index
  %ov = mul i32 %tokenFN, 2560
  %oi = add i32 %ov, %index
  %dst = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %oi
  %load = getelementptr <4 x float>, ptr addrspace(5) %cache, i32 %rj
  %u = load <4 x float>, ptr addrspace(5) %load
  %w = load <4 x float>, ptr addrspace(1) %wp
  %norm = fmul <4 x float> %u, %scale
  %result = fmul <4 x float> %norm, %w
  br i1 %compact, label %pack, label %materialize
materialize:
  store <4 x float> %result, ptr addrspace(1) %dst
  br label %pack
pack:
  ; pack_half order: [token/16, column/16, token%16, column%16].
  %panel = lshr i32 %tokenFN, 4
  %base = mul i32 %panel, 40960
  %inpanel = and i32 %tokenFN, 15
  %toff = shl i32 %inpanel, 2
  %chunk = and i32 %index, -4
  %koff = shl i32 %chunk, 4
  %sub = and i32 %index, 3
  %p0 = add i32 %base, %toff
  %p1 = add i32 %p0, %koff
  %p2 = add i32 %p1, %sub
  %hp = getelementptr <4 x half>, ptr addrspace(1) %packed, i32 %p2
  ; Force an FP32 rounding point before the half conversion, matching
  ; a separate store and reload of the normalized vector.
  %rounded = call <4 x float> asm sideeffect "", "=v,0"(<4 x float> %result)
  %half = fptrunc <4 x float> %rounded to <4 x half>
  store <4 x half> %half, ptr addrspace(1) %hp
  %inc = add i32 %rj, 1
  %again = icmp ult i32 %inc, 20
  br i1 %again, label %write, label %done, !llvm.loop !904
done:
  ret void
}

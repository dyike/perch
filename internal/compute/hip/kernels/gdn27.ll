; Qwen3.8-27B has three banks of 16 value heads, with separate gate and
; QKV projections. Keep each 128x128 state resident across the batch.
define amdgpu_kernel void @delta27(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) null, ptr addrspace(1) %state)
  ret void
}

declare float @llvm.log2.f32(float)

; One thread per value head. softplus(x) = max(x,0) + log1p(exp(-abs(x))).
define amdgpu_kernel void @gates27(ptr addrspace(1) %alpha, ptr addrspace(1) %beta, ptr addrspace(1) %a, ptr addrspace(1) %dt, ptr addrspace(1) %out, i32 %tokens) #0 {
  %i = call i32 @feature()
  %t = udiv i32 %i, 48
  %valid = icmp ult i32 %t, %tokens
  br i1 %valid, label %compute, label %done
compute:
  %h = urem i32 %i, 48
  %ap = getelementptr float, ptr addrspace(1) %alpha, i32 %i
  %bp = getelementptr float, ptr addrspace(1) %beta, i32 %i
  %wp = getelementptr float, ptr addrspace(1) %a, i32 %h
  %dp = getelementptr float, ptr addrspace(1) %dt, i32 %h
  %av = load float, ptr addrspace(1) %ap
  %bv = load float, ptr addrspace(1) %bp
  %w = load float, ptr addrspace(1) %wp
  %bias = load float, ptr addrspace(1) %dp
  %sig = call float @sigmoid(float %bv)
  %x = fadd float %av, %bias
  %abs = call float @llvm.fabs.f32(float %x)
  %neg = fmul float %abs, 0xBFF7154760000000
  %e = call float @llvm.exp2.f32(float %neg)
  %plus = fadd float %e, 1.0
  %lg = call float @llvm.log2.f32(float %plus)
  %ln = fmul float %lg, 0x3FE62E4300000000
  %small = fcmp olt float %e, 0x3F30000000000000
  %correction = select i1 %small, float %e, float %ln
  %positive = fcmp ogt float %x, 0.0
  %relu = select i1 %positive, float %x, float 0.0
  %softplus = fadd float %relu, %correction
  %z = fmul float %w, %softplus
  %power = fmul float %z, 0x3FF7154760000000
  %decay = call float @llvm.exp2.f32(float %power)
  %offset = mul i32 %t, 96
  %idx = add i32 %offset, %h
  %decayPtr = getelementptr float, ptr addrspace(1) %out, i32 %idx
  %sigPtr = getelementptr float, ptr addrspace(1) %decayPtr, i32 48
  store float %decay, ptr addrspace(1) %decayPtr
  store float %sig, ptr addrspace(1) %sigPtr
  br label %done
done:
  ret void
}

; The query scale 1/sqrt(128) is folded into head_norm's RMS epsilon.
; Unlike Qwen4-35B the output gate is SiLU, not sigmoid.
define amdgpu_kernel void @head27(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight) #0 {
  %out = call <4 x float> @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 true)
  %i = call i32 @feature()
  %dst = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %i
  store <4 x float> %out, ptr addrspace(1) %dst
  ret void
}

define amdgpu_kernel void @flash_next_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight) #0 {
  %out = call <4 x float> @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 false)
  %i = call i32 @feature()
  %dst = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %i
  store <4 x float> %out, ptr addrspace(1) %dst
  ret void
}

define internal <4 x float> @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 %useSilu) alwaysinline {
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %xp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %i
  %gp = getelementptr <4 x float>, ptr addrspace(1) %gate, i32 %i
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %lane
  %v = load <4 x float>, ptr addrspace(1) %xp
  %g = load <4 x float>, ptr addrspace(1) %gp
  %w = load <4 x float>, ptr addrspace(1) %wp
  %norm = call <4 x float> @head_norm(<4 x float> %v, i32 %lane, i1 true)
  %neg = fmul <4 x float> %g, splat (float 0xBFF7154760000000)
  %e = call <4 x float> @llvm.exp2.v4f32(<4 x float> %neg)
  %den = fadd <4 x float> %e, splat (float 1.0)
  %num = select i1 %useSilu, <4 x float> %g, <4 x float> splat (float 1.0)
  %activation = fdiv <4 x float> %num, %den
  %weighted = fmul <4 x float> %norm, %w
  %out = fmul <4 x float> %weighted, %activation
  ret <4 x float> %out
}

; One wave per 5120-wide row. Keep the residual in a separate slice of
; the workspace, both before GDN and after adding the projected update.
define amdgpu_kernel void @rms27(ptr addrspace(1) %x, ptr addrspace(1) %res, ptr addrspace(1) %w, i32 %add) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  ; Each lane retains 40 float4 residuals for normalization. Unroll both
  ; loops so that the private array can be promoted to registers.
  %cache = alloca [40 x <4 x float>], align 16, addrspace(5)
  %row = mul i32 %t, 1280
  %base = add i32 %row, %lane
  %accumulate = icmp ne i32 %add, 0
  br label %read
read:
  %i = phi i32 [0,%entry],[%next,%sum]
  %acc = phi <4 x float> [zeroinitializer,%entry],[%total,%sum]
  %off = shl i32 %i, 5
  %idx = add i32 %base, %off
  %xp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx
  %rp = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %idx
  %v = load <4 x float>, ptr addrspace(1) %xp
  br i1 %accumulate, label %plus, label %sum
plus:
  %old = load <4 x float>, ptr addrspace(1) %rp
  %added = fadd <4 x float> %old, %v
  br label %sum
sum:
  %r = phi <4 x float> [%v,%read],[%added,%plus]
  store <4 x float> %r, ptr addrspace(1) %rp
  %save = getelementptr <4 x float>, ptr addrspace(5) %cache, i32 %i
  store <4 x float> %r, ptr addrspace(5) %save
  %total = call <4 x float> @llvm.fma.v4f32(<4 x float> %r, <4 x float> %r, <4 x float> %acc)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 40
  br i1 %more, label %read, label %reduce, !llvm.loop !904
reduce:
  %s = call float @dot128(<4 x float> %total, <4 x float> splat (float 1.0), i32 %lane)
  %mean = fdiv float %s, 5.120000e+03
  %var = fadd float %mean, 0x3EB0C6F7A0000000
  %root = call float @llvm.sqrt.f32(float %var)
  %inv = fdiv float 1.0, %root
  %inv0 = insertelement <4 x float> poison, float %inv, i32 0
  %scale = shufflevector <4 x float> %inv0, <4 x float> poison, <4 x i32> zeroinitializer
  br label %write
write:
  %j = phi i32 [0,%reduce],[%inc,%write]
  %col = shl i32 %j, 5
  %wj = add i32 %col, %lane
  %index = add i32 %base, %col
  %src = getelementptr <4 x float>, ptr addrspace(5) %cache, i32 %j
  %dst = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %index
  %wp = getelementptr <4 x float>, ptr addrspace(1) %w, i32 %wj
  %u = load <4 x float>, ptr addrspace(5) %src
  %weight = load <4 x float>, ptr addrspace(1) %wp
  %norm = fmul <4 x float> %u, %scale
  %out = fmul <4 x float> %norm, %weight
  store <4 x float> %out, ptr addrspace(1) %dst
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 40
  br i1 %again, label %write, label %done, !llvm.loop !904
done:
  ret void
}

!904 = distinct !{!904, !905}
!905 = !{!"llvm.loop.unroll.full"}

define amdgpu_kernel void @add27(ptr addrspace(1) %x, ptr addrspace(1) %res) #0 {
  %i = call i32 @feature()
  %xp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %i
  %rp = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %i
  %v = load <4 x float>, ptr addrspace(1) %xp
  %r = load <4 x float>, ptr addrspace(1) %rp
  %y = fadd <4 x float> %v, %r
  store <4 x float> %y, ptr addrspace(1) %xp
  ret void
}

; Keep the input matrix intact until Flash-Next accepts the batch.
define amdgpu_kernel void @flash_delta_to(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, ptr addrspace(1) %dest) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) null, ptr addrspace(1) %dest)
  ret void
}

define amdgpu_kernel void @verify_delta27(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, ptr addrspace(1) %snap) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) %snap, ptr addrspace(1) %state)
  ret void
}

; The main history gets the last position. Save up to three shorter prefixes.
define amdgpu_kernel void @verify_conv27(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third) #0 {
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, i32 2560, i32 2560)
  ret void
}

; Flash-Next can verify seven drafts plus one confirmed token.
define amdgpu_kernel void @verify_conv27_8(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh) #0 {
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh, i32 2560, i32 2560)
  ret void
}

; Process 4 GDN coefficients across 4 positions with the original FP32 reduction.
define amdgpu_kernel void @gdn_q8_4_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
entry:
  %rx = call i32 @llvm.amdgcn.workgroup.id.x()
  %ty = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %rb = mul i32 %rx, 4
  %tb = mul i32 %ty, 4
  %last = sub i32 %n, 1
  %r0 = add i32 %rb, 0
  %off0 = mul i32 %r0, 5440
  %w0 = getelementptr i8, ptr addrspace(1) %w, i32 %off0
  %r1 = add i32 %rb, 1
  %off1 = mul i32 %r1, 5440
  %w1 = getelementptr i8, ptr addrspace(1) %w, i32 %off1
  %r2 = add i32 %rb, 2
  %off2 = mul i32 %r2, 5440
  %w2 = getelementptr i8, ptr addrspace(1) %w, i32 %off2
  %r3 = add i32 %rb, 3
  %off3 = mul i32 %r3, 5440
  %w3 = getelementptr i8, ptr addrspace(1) %w, i32 %off3
  %t0 = add i32 %tb, 0
  %o0 = mul i32 %t0, 5120
  %t1 = add i32 %tb, 1
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %o1 = mul i32 %k1, 5120
  %t2 = add i32 %tb, 2
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %o2 = mul i32 %k2, 5120
  %t3 = add i32 %tb, 3
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %o3 = mul i32 %k3, 5120
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a00 = phi float [0.0,%entry],[%s00,%loop]
  %a01 = phi float [0.0,%entry],[%s01,%loop]
  %a02 = phi float [0.0,%entry],[%s02,%loop]
  %a03 = phi float [0.0,%entry],[%s03,%loop]
  %a10 = phi float [0.0,%entry],[%s10,%loop]
  %a11 = phi float [0.0,%entry],[%s11,%loop]
  %a12 = phi float [0.0,%entry],[%s12,%loop]
  %a13 = phi float [0.0,%entry],[%s13,%loop]
  %a20 = phi float [0.0,%entry],[%s20,%loop]
  %a21 = phi float [0.0,%entry],[%s21,%loop]
  %a22 = phi float [0.0,%entry],[%s22,%loop]
  %a23 = phi float [0.0,%entry],[%s23,%loop]
  %a30 = phi float [0.0,%entry],[%s30,%loop]
  %a31 = phi float [0.0,%entry],[%s31,%loop]
  %a32 = phi float [0.0,%entry],[%s32,%loop]
  %a33 = phi float [0.0,%entry],[%s33,%loop]
  %base = shl i32 %i, 5
  %col = add i32 %base, %lane
  %v0 = call float @dense_unpack(ptr addrspace(1) %w0, i32 %lane, i32 8, i32 %i)
  %s00 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v0, float %a00)
  %s01 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v0, float %a01)
  %s02 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v0, float %a02)
  %s03 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v0, float %a03)
  %v1 = call float @dense_unpack(ptr addrspace(1) %w1, i32 %lane, i32 8, i32 %i)
  %s10 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v1, float %a10)
  %s11 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v1, float %a11)
  %s12 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v1, float %a12)
  %s13 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v1, float %a13)
  %v2 = call float @dense_unpack(ptr addrspace(1) %w2, i32 %lane, i32 8, i32 %i)
  %s20 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v2, float %a20)
  %s21 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v2, float %a21)
  %s22 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v2, float %a22)
  %s23 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v2, float %a23)
  %v3 = call float @dense_unpack(ptr addrspace(1) %w3, i32 %lane, i32 8, i32 %i)
  %s30 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v3, float %a30)
  %s31 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v3, float %a31)
  %s32 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v3, float %a32)
  %s33 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v3, float %a33)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 160
  br i1 %more, label %loop, label %save, !llvm.loop !40
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 48, i32 %t0, i32 %n, i32 %lane, float %s00)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 48, i32 %t1, i32 %n, i32 %lane, float %s01)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 48, i32 %t2, i32 %n, i32 %lane, float %s02)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 48, i32 %t3, i32 %n, i32 %lane, float %s03)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 48, i32 %t0, i32 %n, i32 %lane, float %s10)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 48, i32 %t1, i32 %n, i32 %lane, float %s11)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 48, i32 %t2, i32 %n, i32 %lane, float %s12)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 48, i32 %t3, i32 %n, i32 %lane, float %s13)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 48, i32 %t0, i32 %n, i32 %lane, float %s20)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 48, i32 %t1, i32 %n, i32 %lane, float %s21)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 48, i32 %t2, i32 %n, i32 %lane, float %s22)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 48, i32 %t3, i32 %n, i32 %lane, float %s23)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 48, i32 %t0, i32 %n, i32 %lane, float %s30)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 48, i32 %t1, i32 %n, i32 %lane, float %s31)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 48, i32 %t2, i32 %n, i32 %lane, float %s32)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 48, i32 %t3, i32 %n, i32 %lane, float %s33)
  ret void
}

; 48 value heads are three banks sharing 16 Q/K heads. Each of 512 waves
; keeps four matching rows of each bank in registers. Load Q and K once
; per token and use the same FP32 prediction and update order as delta27.
; Bank offsets are 2048 floats in V/output and 65536 float4s in state.
define amdgpu_kernel void @delta27_three(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
entry:
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %rbA = shl i32 %wave, 2
  %head = lshr i32 %wave, 5
  %rid = lshr i32 %tid, 3
  %lane = and i32 %tid, 7
  %rA = add i32 %rbA, %rid

  %off = shl i32 %head, 5
  %idx0 = add i32 %off, %lane
  %idx1 = add i32 %idx0, 8
  %idx2 = add i32 %idx0, 16
  %idx3 = add i32 %idx0, 24

  %sBaseA = shl i32 %rA, 5
  %cA = add i32 %sBaseA, %lane
  %spA_0 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %cA
  %spA_1 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 8
  %spA_2 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 16
  %spA_3 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 24
  %spB_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 65536
  %spC_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 131072
  %spB_1 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 8
  %spC_1 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 8
  %spB_2 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 16
  %spC_2 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 16
  %spB_3 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 24
  %spC_3 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 24

  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %steps, label %history

history:
  %iA_0 = load <4 x float>, ptr addrspace(1) %spA_0, align 16
  %iA_1 = load <4 x float>, ptr addrspace(1) %spA_1, align 16
  %iA_2 = load <4 x float>, ptr addrspace(1) %spA_2, align 16
  %iA_3 = load <4 x float>, ptr addrspace(1) %spA_3, align 16
  %iB_0 = load <4 x float>, ptr addrspace(1) %spB_0, align 16
  %iC_0 = load <4 x float>, ptr addrspace(1) %spC_0, align 16
  %iB_1 = load <4 x float>, ptr addrspace(1) %spB_1, align 16
  %iC_1 = load <4 x float>, ptr addrspace(1) %spC_1, align 16
  %iB_2 = load <4 x float>, ptr addrspace(1) %spB_2, align 16
  %iC_2 = load <4 x float>, ptr addrspace(1) %spC_2, align 16
  %iB_3 = load <4 x float>, ptr addrspace(1) %spB_3, align 16
  %iC_3 = load <4 x float>, ptr addrspace(1) %spC_3, align 16
  br label %steps

steps:
  %t = phi i32 [0,%entry],[0,%history],[%next,%advance]
  %sA_0 = phi <4 x float> [zeroinitializer,%entry],[%iA_0,%history],[%nA_0,%advance]
  %sA_1 = phi <4 x float> [zeroinitializer,%entry],[%iA_1,%history],[%nA_1,%advance]
  %sA_2 = phi <4 x float> [zeroinitializer,%entry],[%iA_2,%history],[%nA_2,%advance]
  %sA_3 = phi <4 x float> [zeroinitializer,%entry],[%iA_3,%history],[%nA_3,%advance]
  %sB_0 = phi <4 x float> [zeroinitializer,%entry],[%iB_0,%history],[%nB_0,%advance]
  %sC_0 = phi <4 x float> [zeroinitializer,%entry],[%iC_0,%history],[%nC_0,%advance]
  %sB_1 = phi <4 x float> [zeroinitializer,%entry],[%iB_1,%history],[%nB_1,%advance]
  %sC_1 = phi <4 x float> [zeroinitializer,%entry],[%iC_1,%history],[%nC_1,%advance]
  %sB_2 = phi <4 x float> [zeroinitializer,%entry],[%iB_2,%history],[%nB_2,%advance]
  %sC_2 = phi <4 x float> [zeroinitializer,%entry],[%iC_2,%history],[%nC_2,%advance]
  %sB_3 = phi <4 x float> [zeroinitializer,%entry],[%iB_3,%history],[%nB_3,%advance]
  %sC_3 = phi <4 x float> [zeroinitializer,%entry],[%iC_3,%history],[%nC_3,%advance]

  %t64 = zext i32 %t to i64
  %xo = mul i64 %t64, 10240
  %yo = mul i64 %t64, 6144
  %po = mul i32 %t, 96
  %x = getelementptr float, ptr addrspace(1) %inputs, i64 %xo
  %y = getelementptr float, ptr addrspace(1) %outputs, i64 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po

  %qp0 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx0
  %kp0 = getelementptr float, ptr addrspace(1) %qp0, i32 2048
  %q0 = load <4 x float>, ptr addrspace(1) %qp0, align 16
  %k0 = load <4 x float>, ptr addrspace(1) %kp0, align 16
  %qp1 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx1
  %kp1 = getelementptr float, ptr addrspace(1) %qp1, i32 2048
  %q1 = load <4 x float>, ptr addrspace(1) %qp1, align 16
  %k1 = load <4 x float>, ptr addrspace(1) %kp1, align 16
  %qp2 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx2
  %kp2 = getelementptr float, ptr addrspace(1) %qp2, i32 2048
  %q2 = load <4 x float>, ptr addrspace(1) %qp2, align 16
  %k2 = load <4 x float>, ptr addrspace(1) %kp2, align 16
  %qp3 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx3
  %kp3 = getelementptr float, ptr addrspace(1) %qp3, i32 2048
  %q3 = load <4 x float>, ptr addrspace(1) %qp3, align 16
  %k3 = load <4 x float>, ptr addrspace(1) %kp3, align 16

  %dpA = getelementptr float, ptr addrspace(1) %params, i32 %head
  %dpB = getelementptr float, ptr addrspace(1) %dpA, i32 16
  %dpC = getelementptr float, ptr addrspace(1) %dpA, i32 32
  %bpA = getelementptr float, ptr addrspace(1) %dpA, i32 48
  %bpB = getelementptr float, ptr addrspace(1) %dpA, i32 64
  %bpC = getelementptr float, ptr addrspace(1) %dpA, i32 80
  %dA = load float, ptr addrspace(1) %dpA, align 4
  %dB = load float, ptr addrspace(1) %dpB, align 4
  %dC = load float, ptr addrspace(1) %dpC, align 4
  %betaA = load float, ptr addrspace(1) %bpA, align 4
  %betaB = load float, ptr addrspace(1) %bpB, align 4
  %betaC = load float, ptr addrspace(1) %bpC, align 4
  %dA0 = insertelement <4 x float> poison, float %dA, i32 0
  %decA = shufflevector <4 x float> %dA0, <4 x float> poison, <4 x i32> zeroinitializer
  %dB0 = insertelement <4 x float> poison, float %dB, i32 0
  %dC0 = insertelement <4 x float> poison, float %dC, i32 0
  %decB = shufflevector <4 x float> %dB0, <4 x float> poison, <4 x i32> zeroinitializer
  %decC = shufflevector <4 x float> %dC0, <4 x float> poison, <4 x i32> zeroinitializer

  %viA = add i32 %rA, 4096
  %vpA = getelementptr float, ptr addrspace(1) %x, i32 %viA
  %vpB = getelementptr float, ptr addrspace(1) %vpA, i32 2048
  %vpC = getelementptr float, ptr addrspace(1) %vpA, i32 4096
  %vA = load float, ptr addrspace(1) %vpA, align 4
  %vB = load float, ptr addrspace(1) %vpB, align 4
  %vC = load float, ptr addrspace(1) %vpC, align 4

  %stepA = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %sA_0, <4 x float> %sA_1, <4 x float> %sA_2, <4 x float> %sA_3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %dA, <4 x float> %decA, float %betaA, float %vA, i32 %lane)
  %nA_0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 0
  %nA_1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 1
  %nA_2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 2
  %nA_3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 3
  %scA = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 4
  %stepB = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %sB_0, <4 x float> %sB_1, <4 x float> %sB_2, <4 x float> %sB_3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %dB, <4 x float> %decB, float %betaB, float %vB, i32 %lane)
  %nB_0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 0
  %nB_1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 1
  %nB_2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 2
  %nB_3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 3
  %scB = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 4
  %stepC = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %sC_0, <4 x float> %sC_1, <4 x float> %sC_2, <4 x float> %sC_3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %dC, <4 x float> %decC, float %betaC, float %vC, i32 %lane)
  %nC_0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepC, 0
  %nC_1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepC, 1
  %nC_2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepC, 2
  %nC_3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepC, 3
  %scC = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepC, 4
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dstA = getelementptr float, ptr addrspace(1) %y, i32 %rA
  %dstB = getelementptr float, ptr addrspace(1) %dstA, i32 2048
  %dstC = getelementptr float, ptr addrspace(1) %dstA, i32 4096
  store float %scA, ptr addrspace(1) %dstA, align 4
  store float %scB, ptr addrspace(1) %dstB, align 4
  store float %scC, ptr addrspace(1) %dstC, align 4
  br label %advance

advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %steps, label %done, !llvm.loop !9682

done:
  store <4 x float> %nA_0, ptr addrspace(1) %spA_0, align 16
  store <4 x float> %nA_1, ptr addrspace(1) %spA_1, align 16
  store <4 x float> %nA_2, ptr addrspace(1) %spA_2, align 16
  store <4 x float> %nA_3, ptr addrspace(1) %spA_3, align 16
  store <4 x float> %nB_0, ptr addrspace(1) %spB_0, align 16
  store <4 x float> %nC_0, ptr addrspace(1) %spC_0, align 16
  store <4 x float> %nB_1, ptr addrspace(1) %spB_1, align 16
  store <4 x float> %nC_1, ptr addrspace(1) %spC_1, align 16
  store <4 x float> %nB_2, ptr addrspace(1) %spB_2, align 16
  store <4 x float> %nC_2, ptr addrspace(1) %spC_2, align 16
  store <4 x float> %nB_3, ptr addrspace(1) %spB_3, align 16
  store <4 x float> %nC_3, ptr addrspace(1) %spC_3, align 16
  ret void
}

; Four lanes per row. Each lane owns float4 chunks lane + 4*j. Pair
; j with j+4, then combine even and odd chunks separately as in dot128_8.
; Adding even to odd replaces xor-4. The final xor-2 and xor-1 are unchanged.
define internal float @dot128_4(<4 x float> %a0, <4 x float> %a1, <4 x float> %a2, <4 x float> %a3, <4 x float> %a4, <4 x float> %a5, <4 x float> %a6, <4 x float> %a7, <4 x float> %b0, <4 x float> %b1, <4 x float> %b2, <4 x float> %b3, <4 x float> %b4, <4 x float> %b5, <4 x float> %b6, <4 x float> %b7, i32 %lane, i1 %fused) alwaysinline {
  %sum32_0 = call float @delta_dot4(<4 x float> %a0, <4 x float> %b0, i1 %fused)
  %sum32_1 = call float @delta_dot4(<4 x float> %a1, <4 x float> %b1, i1 %fused)
  %sum32_2 = call float @delta_dot4(<4 x float> %a2, <4 x float> %b2, i1 %fused)
  %sum32_3 = call float @delta_dot4(<4 x float> %a3, <4 x float> %b3, i1 %fused)
  %sum32_4 = call float @delta_dot4(<4 x float> %a4, <4 x float> %b4, i1 %fused)
  %sum32_5 = call float @delta_dot4(<4 x float> %a5, <4 x float> %b5, i1 %fused)
  %sum32_6 = call float @delta_dot4(<4 x float> %a6, <4 x float> %b6, i1 %fused)
  %sum32_7 = call float @delta_dot4(<4 x float> %a7, <4 x float> %b7, i1 %fused)
  %s0 = fadd float %sum32_0, %sum32_4
  %s1 = fadd float %sum32_1, %sum32_5
  %s2 = fadd float %sum32_2, %sum32_6
  %s3 = fadd float %sum32_3, %sum32_7
  %s02 = fadd float %s0, %s2
  %s13 = fadd float %s1, %s3
  %sum4_0 = fadd float %s02, %s13
  %sum2_0 = call float @add_peer(float %sum4_0, i32 %lane, i32 2)
  %sum1_0 = call float @add_peer(float %sum2_0, i32 %lane, i32 1)
  ret float %sum1_0
}

%deltaRow4 = type {<4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, float}

define internal %deltaRow4 @delta_step_row4(
    <4 x float> %s0, <4 x float> %s1, <4 x float> %s2, <4 x float> %s3, <4 x float> %s4, <4 x float> %s5, <4 x float> %s6, <4 x float> %s7,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, <4 x float> %q4, <4 x float> %q5, <4 x float> %q6, <4 x float> %q7,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, <4 x float> %k4, <4 x float> %k5, <4 x float> %k6, <4 x float> %k7,
    float %d, <4 x float> %decay, float %beta, float %v, i32 %lane) alwaysinline {
  %raw = call float @dot128_4(<4 x float> %s0, <4 x float> %s1, <4 x float> %s2, <4 x float> %s3, <4 x float> %s4, <4 x float> %s5, <4 x float> %s6, <4 x float> %s7, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, <4 x float> %k4, <4 x float> %k5, <4 x float> %k6, <4 x float> %k7, i32 %lane, i1 true)
  %r0 = fmul <4 x float> %s0, %decay
  %r1 = fmul <4 x float> %s1, %decay
  %r2 = fmul <4 x float> %s2, %decay
  %r3 = fmul <4 x float> %s3, %decay
  %r4 = fmul <4 x float> %s4, %decay
  %r5 = fmul <4 x float> %s5, %decay
  %r6 = fmul <4 x float> %s6, %decay
  %r7 = fmul <4 x float> %s7, %decay
  %pred = fmul float %raw, %d
  %err = fsub float %v, %pred
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %n0 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k0, <4 x float> %f, <4 x float> %r0)
  %n1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k1, <4 x float> %f, <4 x float> %r1)
  %n2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k2, <4 x float> %f, <4 x float> %r2)
  %n3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k3, <4 x float> %f, <4 x float> %r3)
  %n4 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k4, <4 x float> %f, <4 x float> %r4)
  %n5 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k5, <4 x float> %f, <4 x float> %r5)
  %n6 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k6, <4 x float> %f, <4 x float> %r6)
  %n7 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k7, <4 x float> %f, <4 x float> %r7)
  %sc = call float @dot128_4(<4 x float> %n0, <4 x float> %n1, <4 x float> %n2, <4 x float> %n3, <4 x float> %n4, <4 x float> %n5, <4 x float> %n6, <4 x float> %n7, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, <4 x float> %q4, <4 x float> %q5, <4 x float> %q6, <4 x float> %q7, i32 %lane, i1 true)
  %t0 = insertvalue %deltaRow4 poison, <4 x float> %n0, 0
  %t1 = insertvalue %deltaRow4 %t0, <4 x float> %n1, 1
  %t2 = insertvalue %deltaRow4 %t1, <4 x float> %n2, 2
  %t3 = insertvalue %deltaRow4 %t2, <4 x float> %n3, 3
  %t4 = insertvalue %deltaRow4 %t3, <4 x float> %n4, 4
  %t5 = insertvalue %deltaRow4 %t4, <4 x float> %n5, 5
  %t6 = insertvalue %deltaRow4 %t5, <4 x float> %n6, 6
  %t7 = insertvalue %deltaRow4 %t6, <4 x float> %n7, 7
  %t8 = insertvalue %deltaRow4 %t7, float %sc, 8
  ret %deltaRow4 %t8
}

; As in delta27_three, reuse Q/K across all three banks. With eight
; rows per wave, 256 waves cover the matrix. Each lane holds 96 state
; floats. Unroll by three to balance load overlap and register pressure.
!9782 = distinct !{!9782, !9783}
!9783 = !{!"llvm.loop.unroll.count", i32 3}

define amdgpu_kernel void @delta27_three_rows8(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) noalias %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
entry:
  ; Interleave heads 0..7 with 8..15. The grid has 16 heads and
  ; 16 waves per head, so rotating the low bit preserves all 256 tiles.
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %high = lshr i32 %id, 1
  %low = and i32 %id, 1
  %shift = shl i32 %low, 7
  %wave = or i32 %high, %shift
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %rbA = shl i32 %wave, 3
  %head = lshr i32 %wave, 4
  %rid = lshr i32 %tid, 2
  %lane = and i32 %tid, 3
  %rA = add i32 %rbA, %rid

  %off = shl i32 %head, 5
  %idx0 = add i32 %off, %lane
  %idx1 = add i32 %idx0, 4
  %idx2 = add i32 %idx0, 8
  %idx3 = add i32 %idx0, 12
  %idx4 = add i32 %idx0, 16
  %idx5 = add i32 %idx0, 20
  %idx6 = add i32 %idx0, 24
  %idx7 = add i32 %idx0, 28

  %sBaseA = shl i32 %rA, 5
  %cA = add i32 %sBaseA, %lane
  %spA_0 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %cA
  %spA_1 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 4
  %spA_2 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 8
  %spA_3 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 12
  %spA_4 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 16
  %spA_5 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 20
  %spA_6 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 24
  %spA_7 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 28
  %spB_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 65536
  %spC_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 131072
  %spB_1 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 4
  %spC_1 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 4
  %spB_2 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 8
  %spC_2 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 8
  %spB_3 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 12
  %spB_4 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 16
  %spB_5 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 20
  %spB_6 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 24
  %spB_7 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 28
  %spC_3 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 12
  %spC_4 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 16
  %spC_5 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 20
  %spC_6 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 24
  %spC_7 = getelementptr <4 x float>, ptr addrspace(1) %spC_0, i32 28

  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %steps, label %history

history:
  %iA_0 = load <4 x float>, ptr addrspace(1) %spA_0, align 16
  %iA_1 = load <4 x float>, ptr addrspace(1) %spA_1, align 16
  %iA_2 = load <4 x float>, ptr addrspace(1) %spA_2, align 16
  %iA_3 = load <4 x float>, ptr addrspace(1) %spA_3, align 16
  %iA_4 = load <4 x float>, ptr addrspace(1) %spA_4, align 16
  %iA_5 = load <4 x float>, ptr addrspace(1) %spA_5, align 16
  %iA_6 = load <4 x float>, ptr addrspace(1) %spA_6, align 16
  %iA_7 = load <4 x float>, ptr addrspace(1) %spA_7, align 16
  %iB_0 = load <4 x float>, ptr addrspace(1) %spB_0, align 16
  %iC_0 = load <4 x float>, ptr addrspace(1) %spC_0, align 16
  %iB_1 = load <4 x float>, ptr addrspace(1) %spB_1, align 16
  %iC_1 = load <4 x float>, ptr addrspace(1) %spC_1, align 16
  %iB_2 = load <4 x float>, ptr addrspace(1) %spB_2, align 16
  %iC_2 = load <4 x float>, ptr addrspace(1) %spC_2, align 16
  %iB_3 = load <4 x float>, ptr addrspace(1) %spB_3, align 16
  %iB_4 = load <4 x float>, ptr addrspace(1) %spB_4, align 16
  %iB_5 = load <4 x float>, ptr addrspace(1) %spB_5, align 16
  %iB_6 = load <4 x float>, ptr addrspace(1) %spB_6, align 16
  %iB_7 = load <4 x float>, ptr addrspace(1) %spB_7, align 16
  %iC_3 = load <4 x float>, ptr addrspace(1) %spC_3, align 16
  %iC_4 = load <4 x float>, ptr addrspace(1) %spC_4, align 16
  %iC_5 = load <4 x float>, ptr addrspace(1) %spC_5, align 16
  %iC_6 = load <4 x float>, ptr addrspace(1) %spC_6, align 16
  %iC_7 = load <4 x float>, ptr addrspace(1) %spC_7, align 16
  br label %steps

steps:
  %t = phi i32 [0,%entry],[0,%history],[%next,%advance]
  %sA_0 = phi <4 x float> [zeroinitializer,%entry],[%iA_0,%history],[%nA_0,%advance]
  %sA_1 = phi <4 x float> [zeroinitializer,%entry],[%iA_1,%history],[%nA_1,%advance]
  %sA_2 = phi <4 x float> [zeroinitializer,%entry],[%iA_2,%history],[%nA_2,%advance]
  %sA_3 = phi <4 x float> [zeroinitializer,%entry],[%iA_3,%history],[%nA_3,%advance]
  %sA_4 = phi <4 x float> [zeroinitializer,%entry],[%iA_4,%history],[%nA_4,%advance]
  %sA_5 = phi <4 x float> [zeroinitializer,%entry],[%iA_5,%history],[%nA_5,%advance]
  %sA_6 = phi <4 x float> [zeroinitializer,%entry],[%iA_6,%history],[%nA_6,%advance]
  %sA_7 = phi <4 x float> [zeroinitializer,%entry],[%iA_7,%history],[%nA_7,%advance]
  %sB_0 = phi <4 x float> [zeroinitializer,%entry],[%iB_0,%history],[%nB_0,%advance]
  %sC_0 = phi <4 x float> [zeroinitializer,%entry],[%iC_0,%history],[%nC_0,%advance]
  %sB_1 = phi <4 x float> [zeroinitializer,%entry],[%iB_1,%history],[%nB_1,%advance]
  %sC_1 = phi <4 x float> [zeroinitializer,%entry],[%iC_1,%history],[%nC_1,%advance]
  %sB_2 = phi <4 x float> [zeroinitializer,%entry],[%iB_2,%history],[%nB_2,%advance]
  %sC_2 = phi <4 x float> [zeroinitializer,%entry],[%iC_2,%history],[%nC_2,%advance]
  %sB_3 = phi <4 x float> [zeroinitializer,%entry],[%iB_3,%history],[%nB_3,%advance]
  %sB_4 = phi <4 x float> [zeroinitializer,%entry],[%iB_4,%history],[%nB_4,%advance]
  %sB_5 = phi <4 x float> [zeroinitializer,%entry],[%iB_5,%history],[%nB_5,%advance]
  %sB_6 = phi <4 x float> [zeroinitializer,%entry],[%iB_6,%history],[%nB_6,%advance]
  %sB_7 = phi <4 x float> [zeroinitializer,%entry],[%iB_7,%history],[%nB_7,%advance]
  %sC_3 = phi <4 x float> [zeroinitializer,%entry],[%iC_3,%history],[%nC_3,%advance]
  %sC_4 = phi <4 x float> [zeroinitializer,%entry],[%iC_4,%history],[%nC_4,%advance]
  %sC_5 = phi <4 x float> [zeroinitializer,%entry],[%iC_5,%history],[%nC_5,%advance]
  %sC_6 = phi <4 x float> [zeroinitializer,%entry],[%iC_6,%history],[%nC_6,%advance]
  %sC_7 = phi <4 x float> [zeroinitializer,%entry],[%iC_7,%history],[%nC_7,%advance]

  %t64 = zext i32 %t to i64
  %xo = mul i64 %t64, 10240
  %yo = mul i64 %t64, 6144
  %po = mul i32 %t, 96
  %x = getelementptr float, ptr addrspace(1) %inputs, i64 %xo
  %y = getelementptr float, ptr addrspace(1) %outputs, i64 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po

  %qp0 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx0
  %kp0 = getelementptr float, ptr addrspace(1) %qp0, i32 2048
  %q0 = load <4 x float>, ptr addrspace(1) %qp0, align 16
  %k0 = load <4 x float>, ptr addrspace(1) %kp0, align 16
  %qp1 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx1
  %kp1 = getelementptr float, ptr addrspace(1) %qp1, i32 2048
  %q1 = load <4 x float>, ptr addrspace(1) %qp1, align 16
  %k1 = load <4 x float>, ptr addrspace(1) %kp1, align 16
  %qp2 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx2
  %kp2 = getelementptr float, ptr addrspace(1) %qp2, i32 2048
  %q2 = load <4 x float>, ptr addrspace(1) %qp2, align 16
  %k2 = load <4 x float>, ptr addrspace(1) %kp2, align 16
  %qp3 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx3
  %qp4 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx4
  %qp5 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx5
  %qp6 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx6
  %qp7 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx7
  %kp3 = getelementptr float, ptr addrspace(1) %qp3, i32 2048
  %kp4 = getelementptr float, ptr addrspace(1) %qp4, i32 2048
  %kp5 = getelementptr float, ptr addrspace(1) %qp5, i32 2048
  %kp6 = getelementptr float, ptr addrspace(1) %qp6, i32 2048
  %kp7 = getelementptr float, ptr addrspace(1) %qp7, i32 2048
  %q3 = load <4 x float>, ptr addrspace(1) %qp3, align 16
  %q4 = load <4 x float>, ptr addrspace(1) %qp4, align 16
  %q5 = load <4 x float>, ptr addrspace(1) %qp5, align 16
  %q6 = load <4 x float>, ptr addrspace(1) %qp6, align 16
  %q7 = load <4 x float>, ptr addrspace(1) %qp7, align 16
  %k3 = load <4 x float>, ptr addrspace(1) %kp3, align 16
  %k4 = load <4 x float>, ptr addrspace(1) %kp4, align 16
  %k5 = load <4 x float>, ptr addrspace(1) %kp5, align 16
  %k6 = load <4 x float>, ptr addrspace(1) %kp6, align 16
  %k7 = load <4 x float>, ptr addrspace(1) %kp7, align 16

  %dpA = getelementptr float, ptr addrspace(1) %params, i32 %head
  %dpB = getelementptr float, ptr addrspace(1) %dpA, i32 16
  %dpC = getelementptr float, ptr addrspace(1) %dpA, i32 32
  %bpA = getelementptr float, ptr addrspace(1) %dpA, i32 48
  %bpB = getelementptr float, ptr addrspace(1) %dpA, i32 64
  %bpC = getelementptr float, ptr addrspace(1) %dpA, i32 80
  %dA = load float, ptr addrspace(1) %dpA, align 4
  %dB = load float, ptr addrspace(1) %dpB, align 4
  %dC = load float, ptr addrspace(1) %dpC, align 4
  %betaA = load float, ptr addrspace(1) %bpA, align 4
  %betaB = load float, ptr addrspace(1) %bpB, align 4
  %betaC = load float, ptr addrspace(1) %bpC, align 4
  %dA0 = insertelement <4 x float> poison, float %dA, i32 0
  %decA = shufflevector <4 x float> %dA0, <4 x float> poison, <4 x i32> zeroinitializer
  %dB0 = insertelement <4 x float> poison, float %dB, i32 0
  %dC0 = insertelement <4 x float> poison, float %dC, i32 0
  %decB = shufflevector <4 x float> %dB0, <4 x float> poison, <4 x i32> zeroinitializer
  %decC = shufflevector <4 x float> %dC0, <4 x float> poison, <4 x i32> zeroinitializer

  %viA = add i32 %rA, 4096
  %vpA = getelementptr float, ptr addrspace(1) %x, i32 %viA
  %vpB = getelementptr float, ptr addrspace(1) %vpA, i32 2048
  %vpC = getelementptr float, ptr addrspace(1) %vpA, i32 4096
  %vA = load float, ptr addrspace(1) %vpA, align 4
  %vB = load float, ptr addrspace(1) %vpB, align 4
  %vC = load float, ptr addrspace(1) %vpC, align 4

  %stepA = call %deltaRow4 @delta_step_row4(
    <4 x float> %sA_0, <4 x float> %sA_1, <4 x float> %sA_2, <4 x float> %sA_3, <4 x float> %sA_4, <4 x float> %sA_5, <4 x float> %sA_6, <4 x float> %sA_7,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, <4 x float> %q4, <4 x float> %q5, <4 x float> %q6, <4 x float> %q7,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, <4 x float> %k4, <4 x float> %k5, <4 x float> %k6, <4 x float> %k7,
    float %dA, <4 x float> %decA, float %betaA, float %vA, i32 %lane)
  %nA_0 = extractvalue %deltaRow4 %stepA, 0
  %nA_1 = extractvalue %deltaRow4 %stepA, 1
  %nA_2 = extractvalue %deltaRow4 %stepA, 2
  %nA_3 = extractvalue %deltaRow4 %stepA, 3
  %nA_4 = extractvalue %deltaRow4 %stepA, 4
  %nA_5 = extractvalue %deltaRow4 %stepA, 5
  %nA_6 = extractvalue %deltaRow4 %stepA, 6
  %nA_7 = extractvalue %deltaRow4 %stepA, 7
  %scA = extractvalue %deltaRow4 %stepA, 8
  %stepB = call %deltaRow4 @delta_step_row4(
    <4 x float> %sB_0, <4 x float> %sB_1, <4 x float> %sB_2, <4 x float> %sB_3, <4 x float> %sB_4, <4 x float> %sB_5, <4 x float> %sB_6, <4 x float> %sB_7,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, <4 x float> %q4, <4 x float> %q5, <4 x float> %q6, <4 x float> %q7,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, <4 x float> %k4, <4 x float> %k5, <4 x float> %k6, <4 x float> %k7,
    float %dB, <4 x float> %decB, float %betaB, float %vB, i32 %lane)
  %nB_0 = extractvalue %deltaRow4 %stepB, 0
  %nB_1 = extractvalue %deltaRow4 %stepB, 1
  %nB_2 = extractvalue %deltaRow4 %stepB, 2
  %nB_3 = extractvalue %deltaRow4 %stepB, 3
  %nB_4 = extractvalue %deltaRow4 %stepB, 4
  %nB_5 = extractvalue %deltaRow4 %stepB, 5
  %nB_6 = extractvalue %deltaRow4 %stepB, 6
  %nB_7 = extractvalue %deltaRow4 %stepB, 7
  %scB = extractvalue %deltaRow4 %stepB, 8
  %stepC = call %deltaRow4 @delta_step_row4(
    <4 x float> %sC_0, <4 x float> %sC_1, <4 x float> %sC_2, <4 x float> %sC_3, <4 x float> %sC_4, <4 x float> %sC_5, <4 x float> %sC_6, <4 x float> %sC_7,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, <4 x float> %q4, <4 x float> %q5, <4 x float> %q6, <4 x float> %q7,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, <4 x float> %k4, <4 x float> %k5, <4 x float> %k6, <4 x float> %k7,
    float %dC, <4 x float> %decC, float %betaC, float %vC, i32 %lane)
  %nC_0 = extractvalue %deltaRow4 %stepC, 0
  %nC_1 = extractvalue %deltaRow4 %stepC, 1
  %nC_2 = extractvalue %deltaRow4 %stepC, 2
  %nC_3 = extractvalue %deltaRow4 %stepC, 3
  %nC_4 = extractvalue %deltaRow4 %stepC, 4
  %nC_5 = extractvalue %deltaRow4 %stepC, 5
  %nC_6 = extractvalue %deltaRow4 %stepC, 6
  %nC_7 = extractvalue %deltaRow4 %stepC, 7
  %scC = extractvalue %deltaRow4 %stepC, 8
  ; Both XOR reductions broadcast the dot to all four lanes.
  ; Write the three value banks with a single masked store.
  %writer = icmp ult i32 %lane, 3
  br i1 %writer, label %write, label %advance
write:
  %rowoff = shl i32 %lane, 11
  %dstRow = add i32 %rowoff, %rA
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %dstRow
  %isA = icmp eq i32 %lane, 0
  %isB = icmp eq i32 %lane, 1
  %bc = select i1 %isB, float %scB, float %scC
  %score = select i1 %isA, float %scA, float %bc
  store float %score, ptr addrspace(1) %dst, align 4
  br label %advance

advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %steps, label %done, !llvm.loop !9782

done:
  store <4 x float> %nA_0, ptr addrspace(1) %spA_0, align 16
  store <4 x float> %nA_1, ptr addrspace(1) %spA_1, align 16
  store <4 x float> %nA_2, ptr addrspace(1) %spA_2, align 16
  store <4 x float> %nA_3, ptr addrspace(1) %spA_3, align 16
  store <4 x float> %nA_4, ptr addrspace(1) %spA_4, align 16
  store <4 x float> %nA_5, ptr addrspace(1) %spA_5, align 16
  store <4 x float> %nA_6, ptr addrspace(1) %spA_6, align 16
  store <4 x float> %nA_7, ptr addrspace(1) %spA_7, align 16
  store <4 x float> %nB_0, ptr addrspace(1) %spB_0, align 16
  store <4 x float> %nC_0, ptr addrspace(1) %spC_0, align 16
  store <4 x float> %nB_1, ptr addrspace(1) %spB_1, align 16
  store <4 x float> %nC_1, ptr addrspace(1) %spC_1, align 16
  store <4 x float> %nB_2, ptr addrspace(1) %spB_2, align 16
  store <4 x float> %nC_2, ptr addrspace(1) %spC_2, align 16
  store <4 x float> %nB_3, ptr addrspace(1) %spB_3, align 16
  store <4 x float> %nB_4, ptr addrspace(1) %spB_4, align 16
  store <4 x float> %nB_5, ptr addrspace(1) %spB_5, align 16
  store <4 x float> %nB_6, ptr addrspace(1) %spB_6, align 16
  store <4 x float> %nB_7, ptr addrspace(1) %spB_7, align 16
  store <4 x float> %nC_3, ptr addrspace(1) %spC_3, align 16
  store <4 x float> %nC_4, ptr addrspace(1) %spC_4, align 16
  store <4 x float> %nC_5, ptr addrspace(1) %spC_5, align 16
  store <4 x float> %nC_6, ptr addrspace(1) %spC_6, align 16
  store <4 x float> %nC_7, ptr addrspace(1) %spC_7, align 16
  ret void
}

; Complete tiles only. Store the gated head directly in pack_half order.
define amdgpu_kernel void @flash_next_head_pack(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %packed) #0 {
  %out = call <4 x float> @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 false)
  %rounded = call <4 x float> asm sideeffect "", "=v,0"(<4 x float> %out)
  %value = fptrunc <4 x float> %rounded to <4 x half>
  %i = call i32 @feature()
  %token = udiv i32 %i, 1536
  %col = urem i32 %i, 1536
  %tile = lshr i32 %token, 4
  %base = mul i32 %tile, 24576
  %row = and i32 %token, 15
  %r = shl i32 %row, 2
  %chunk = and i32 %col, -4
  %c = shl i32 %chunk, 4
  %sub = and i32 %col, 3
  %a = add i32 %base, %r
  %b = add i32 %a, %c
  %idx = add i32 %b, %sub
  %dst = getelementptr <4 x half>, ptr addrspace(1) %packed, i32 %idx
  store <4 x half> %value, ptr addrspace(1) %dst
  ret void
}

; Graph-capturable indirect GDN conv+norm: reads reset from ctrl[1] and
; active/snapshot history pointers from gdnPtrs[2..9].
define amdgpu_kernel void @flash_gdn_conv_ind(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %gdnPtrs, ptr addrspace(1) %ctrl, i32 %tokens, i32 %verify) #0 {
  %rp = getelementptr i32, ptr addrspace(1) %ctrl, i32 1
  %reset = load i32, ptr addrspace(1) %rp
  %hp = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 2
  %history = load ptr addrspace(1), ptr addrspace(1) %hp
  %isV = icmp ne i32 %verify, 0
  %p3 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 3
  %p4 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 4
  %p5 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 5
  %p6 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 6
  %p7 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 7
  %p8 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 8
  %p9 = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 9
  %h0r = load ptr addrspace(1), ptr addrspace(1) %p3
  %h1r = load ptr addrspace(1), ptr addrspace(1) %p4
  %h2r = load ptr addrspace(1), ptr addrspace(1) %p5
  %h3r = load ptr addrspace(1), ptr addrspace(1) %p6
  %h4r = load ptr addrspace(1), ptr addrspace(1) %p7
  %h5r = load ptr addrspace(1), ptr addrspace(1) %p8
  %h6r = load ptr addrspace(1), ptr addrspace(1) %p9
  %h0 = select i1 %isV, ptr addrspace(1) %h0r, ptr addrspace(1) null
  %h1 = select i1 %isV, ptr addrspace(1) %h1r, ptr addrspace(1) null
  %h2 = select i1 %isV, ptr addrspace(1) %h2r, ptr addrspace(1) null
  %h3 = select i1 %isV, ptr addrspace(1) %h3r, ptr addrspace(1) null
  %h4 = select i1 %isV, ptr addrspace(1) %h4r, ptr addrspace(1) null
  %h5 = select i1 %isV, ptr addrspace(1) %h5r, ptr addrspace(1) null
  %h6 = select i1 %isV, ptr addrspace(1) %h6r, ptr addrspace(1) null
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %h0, ptr addrspace(1) %h1, ptr addrspace(1) %h2, ptr addrspace(1) %h3, ptr addrspace(1) %h4, ptr addrspace(1) %h5, ptr addrspace(1) %h6, i32 2560, i32 2560)
  ret void
}

; Graph-capturable indirect GDN recurrence: reads state/prior from gdnPtrs[0..1]
; and reset from ctrl[1].
define amdgpu_kernel void @flash_gdn_delta_ind(ptr addrspace(1) %gdnPtrs, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, ptr addrspace(1) %ctrl, ptr addrspace(1) %coeffs, i32 %tokens, i32 %verify) #0 {
  %rp = getelementptr i32, ptr addrspace(1) %ctrl, i32 1
  %reset = load i32, ptr addrspace(1) %rp
  %state = load ptr addrspace(1), ptr addrspace(1) %gdnPtrs
  %pp = getelementptr ptr addrspace(1), ptr addrspace(1) %gdnPtrs, i32 1
  %prior = load ptr addrspace(1), ptr addrspace(1) %pp
  %isV = icmp ne i32 %verify, 0
  %dest = select i1 %isV, ptr addrspace(1) %prior, ptr addrspace(1) %state
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) null, ptr addrspace(1) %dest)
  ret void
}

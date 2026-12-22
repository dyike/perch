; Qwen3.8-27B has three banks of 16 value heads, with separate gate and
; QKV projections. Keep each 128x128 state resident across the batch.
define amdgpu_kernel void @delta27(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) null)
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
  call void @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 true)
  ret void
}

define amdgpu_kernel void @flash_next_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight) #0 {
  call void @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 false)
  ret void
}

define internal void @gdn48_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, i1 %useSilu) alwaysinline {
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
  store <4 x float> %out, ptr addrspace(1) %xp
  ret void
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

define amdgpu_kernel void @verify_delta27(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, ptr addrspace(1) %snap) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 48, i32 10240, ptr addrspace(1) %snap)
  ret void
}

; The main history gets the last position. Save up to three shorter prefixes.
define amdgpu_kernel void @verify_conv27(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third) #0 {
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %first, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, i32 2560, i32 2560)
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

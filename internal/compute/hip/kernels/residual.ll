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
  call void @residual_body(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) null, i1 false)
  ret void
}

define amdgpu_kernel void @residual_w8a8(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %tile) #0 {
  call void @residual_body(ptr addrspace(1) %res, ptr addrspace(1) %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) %out, ptr addrspace(1) %tile, i1 true)
  ret void
}

define internal void @residual_body(ptr addrspace(1) noalias %res, ptr addrspace(1) noalias %delta, ptr addrspace(1) %coeff, ptr addrspace(1) %weight, ptr addrspace(1) noalias %out, ptr addrspace(1) %packed, i1 %quant) alwaysinline {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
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
  %i = phi i32 [%lane,%entry],[%next,%combine]
  %sum = phi <4 x double> [zeroinitializer,%entry],[%acc,%combine]
  %r = add i32 %base, %i
  %d = add i32 %db, %i
  %rp = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %r
  %dp = getelementptr <4 x float>, ptr addrspace(1) %delta, i32 %d
  %old = load <4 x float>, ptr addrspace(1) %rp, align 16
  %update = load <4 x float>, ptr addrspace(1) %dp, align 16
  %mul = fmul <4 x float> %update, %av
  %val = fadd <4 x float> %old, %mul
  store <4 x float> %val, ptr addrspace(1) %rp, align 16
  %xd = fpext <4 x float> %val to <4 x double>
  %sq = fmul <4 x double> %xd, %xd
  %acc = fadd <4 x double> %sum, %sq
  %next = add i32 %i, 32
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
  br label %normalize
normalize:
  %j = phi i32 [%lane,%reduce],[%inc,%advance]
  %ri = add i32 %base, %j
  %wi = add i32 %wb, %j
  %src = getelementptr <4 x float>, ptr addrspace(1) %res, i32 %ri
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %wi
  %dst = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %ri
  %rv = load <4 x float>, ptr addrspace(1) %src, align 16
  %w = load <4 x float>, ptr addrspace(1) %wp, align 16
  %scaled = fmul <4 x float> %rv, %sv
  %y = fmul <4 x float> %scaled, %w
  store <4 x float> %y, ptr addrspace(1) %dst, align 16
  br i1 %quant, label %pack, label %advance
pack:
  %si = shl i32 %wi, 2
  call void @w8a8_quant(ptr addrspace(1) %packed, <4 x float> %y, i32 %lane, i32 %token, i32 8192, i32 %si)
  br label %advance
advance:
  %inc = add i32 %j, 32
  %again = icmp ult i32 %inc, 512
  br i1 %again, label %normalize, label %done
done:
  ret void
}

!64 = distinct !{!64, !65}
!65 = !{!"llvm.loop.unroll.count", i32 8}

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

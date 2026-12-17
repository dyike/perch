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
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %token = lshr i32 %row, 2
  %stream = and i32 %row, 3
  %cp = getelementptr float, ptr addrspace(1) %coeff, i32 %row
  %a = load float, ptr addrspace(1) %cp
  %base = shl i32 %row, 11
  %db = shl i32 %token, 11
  %wb = shl i32 %stream, 11
  br label %combine
combine:
  %i = phi i32 [%lane,%entry],[%next,%combine]
  %sum = phi double [0.0,%entry],[%acc,%combine]
  %r = add i32 %base, %i
  %d = add i32 %db, %i
  %rp = getelementptr float, ptr addrspace(1) %res, i32 %r
  %dp = getelementptr float, ptr addrspace(1) %delta, i32 %d
  %old = load float, ptr addrspace(1) %rp
  %update = load float, ptr addrspace(1) %dp
  %mul = fmul float %update, %a
  %val = fadd float %old, %mul
  store float %val, ptr addrspace(1) %rp
  %x = fpext float %val to double
  %sq = fmul double %x, %x
  %acc = fadd double %sum, %sq
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %combine, label %reduce, !llvm.loop !62
reduce:
  %v16 = call double @peer64(double %acc, i32 %lane, i32 16)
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
  br label %normalize
normalize:
  %j = phi i32 [%lane,%reduce],[%inc,%normalize]
  %ri = add i32 %base, %j
  %wi = add i32 %wb, %j
  %src = getelementptr float, ptr addrspace(1) %res, i32 %ri
  %wp = getelementptr float, ptr addrspace(1) %weight, i32 %wi
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %ri
  %rv = load float, ptr addrspace(1) %src
  %w = load float, ptr addrspace(1) %wp
  %scaled = fmul float %rv, %scale
  %y = fmul float %scaled, %w
  store float %y, ptr addrspace(1) %dst
  %inc = add i32 %j, 32
  %again = icmp ult i32 %inc, 2048
  br i1 %again, label %normalize, label %done, !llvm.loop !62
done:
  ret void
}

!62 = distinct !{!62, !63}
!63 = !{!"llvm.loop.unroll.count", i32 32}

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

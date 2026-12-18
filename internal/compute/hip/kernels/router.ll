; One wave per token, eight contiguous router scores per lane. Ties go
; to the first matching lane, then to the lowest index in that lane.
declare float @llvm.vector.reduce.fmax.v8f32(<8 x float>)
declare i32 @llvm.amdgcn.ballot.i32(i1)
declare i32 @llvm.cttz.i32(i32, i1 immarg)

define amdgpu_kernel void @route_top8(ptr addrspace(1) %scores, ptr addrspace(1) %out) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %group = shl i32 %t, 5
  %idx = add i32 %group, %lane
  %src = getelementptr <8 x float>, ptr addrspace(1) %scores, i32 %idx
  %values = load <8 x float>, ptr addrspace(1) %src, align 16
  %base = shl i32 %t, 4
  %first = shl i32 %lane, 3
  br label %rank
rank:
  %r = phi i32 [0,%entry],[%next,%advance]
  %v = phi <8 x float> [%values,%entry],[%remaining,%advance]
  %local = call float @llvm.vector.reduce.fmax.v8f32(<8 x float> %v)
  %a = call float @max_peer(float %local, i32 %lane, i32 16)
  %b = call float @max_peer(float %a, i32 %lane, i32 8)
  %c = call float @max_peer(float %b, i32 %lane, i32 4)
  %d = call float @max_peer(float %c, i32 %lane, i32 2)
  %best = call float @max_peer(float %d, i32 %lane, i32 1)
  %match = fcmp oeq float %best, %local
  %mask = call i32 @llvm.amdgcn.ballot.i32(i1 %match)
  %winner = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %take = icmp eq i32 %winner, %lane
  br i1 %take, label %emit, label %advance
emit:
  %single = insertelement <8 x float> poison, float %best, i32 0
  %broadcast = shufflevector <8 x float> %single, <8 x float> poison, <8 x i32> zeroinitializer
  %matches = fcmp oeq <8 x float> %v, %broadcast
  %bits = bitcast <8 x i1> %matches to i8
  %wide = zext i8 %bits to i32
  %j = call i32 @llvm.cttz.i32(i32 %wide, i1 true)
  %id = add i32 %first, %j
  %f = uitofp i32 %id to float
  %at = add i32 %base, %r
  %ip = getelementptr float, ptr addrspace(1) %out, i32 %at
  %vp = getelementptr float, ptr addrspace(1) %ip, i32 8
  store float %f, ptr addrspace(1) %ip
  store float %best, ptr addrspace(1) %vp
  %updated = insertelement <8 x float> %v, float 0xFFF0000000000000, i32 %j
  br label %advance
advance:
  %remaining = phi <8 x float> [%v,%rank],[%updated,%emit]
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %rank, label %done
done:
  ret void
}

; Router projection: share every input across adjacent experts and every
; weight across several tokens, keeping the exact FP32 lane reduction order.
define amdgpu_kernel void @router_block(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0)
  ret void
}

define amdgpu_kernel void @bf16_block(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 30)
  ret void
}

define internal void @block4x4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind) alwaysinline {
entry:
  %rx = call i32 @llvm.amdgcn.workgroup.id.x()
  %ty = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %last = sub i32 %n, 1
  %rb = mul i32 %rx, 4
  %tb = mul i32 %ty, 4
  %r0 = add i32 %rb, 0
  %w0 = mul i32 %r0, %stride
  %r1 = add i32 %rb, 1
  %w1 = mul i32 %r1, %stride
  %r2 = add i32 %rb, 2
  %w2 = mul i32 %r2, %stride
  %r3 = add i32 %rb, 3
  %w3 = mul i32 %r3, %stride
  %t0 = add i32 %tb, 0
  %k0 = call i32 @llvm.umin.i32(i32 %t0, i32 %last)
  %o0 = mul i32 %k0, %pitch
  %t1 = add i32 %tb, 1
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %o1 = mul i32 %k1, %pitch
  %t2 = add i32 %tb, 2
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %o2 = mul i32 %k2, %pitch
  %t3 = add i32 %tb, 3
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %o3 = mul i32 %k3, %pitch
  br label %loop
loop:
  %col = phi i32 [%lane,%entry],[%next,%loop]
  %a00 = phi float [0.0,%entry],[%v00,%loop]
  %a01 = phi float [0.0,%entry],[%v01,%loop]
  %a02 = phi float [0.0,%entry],[%v02,%loop]
  %a03 = phi float [0.0,%entry],[%v03,%loop]
  %a10 = phi float [0.0,%entry],[%v10,%loop]
  %a11 = phi float [0.0,%entry],[%v11,%loop]
  %a12 = phi float [0.0,%entry],[%v12,%loop]
  %a13 = phi float [0.0,%entry],[%v13,%loop]
  %a20 = phi float [0.0,%entry],[%v20,%loop]
  %a21 = phi float [0.0,%entry],[%v21,%loop]
  %a22 = phi float [0.0,%entry],[%v22,%loop]
  %a23 = phi float [0.0,%entry],[%v23,%loop]
  %a30 = phi float [0.0,%entry],[%v30,%loop]
  %a31 = phi float [0.0,%entry],[%v31,%loop]
  %a32 = phi float [0.0,%entry],[%v32,%loop]
  %a33 = phi float [0.0,%entry],[%v33,%loop]
  %base0 = getelementptr i8, ptr addrspace(1) %w, i32 %w0
  %f0 = call float @unpack(ptr addrspace(1) %base0, i32 %col, i32 %kind, i32 0)
  %v00 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %f0, float %a00)
  %v01 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %f0, float %a01)
  %v02 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %f0, float %a02)
  %v03 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %f0, float %a03)
  %base1 = getelementptr i8, ptr addrspace(1) %w, i32 %w1
  %f1 = call float @unpack(ptr addrspace(1) %base1, i32 %col, i32 %kind, i32 0)
  %v10 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %f1, float %a10)
  %v11 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %f1, float %a11)
  %v12 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %f1, float %a12)
  %v13 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %f1, float %a13)
  %base2 = getelementptr i8, ptr addrspace(1) %w, i32 %w2
  %f2 = call float @unpack(ptr addrspace(1) %base2, i32 %col, i32 %kind, i32 0)
  %v20 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %f2, float %a20)
  %v21 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %f2, float %a21)
  %v22 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %f2, float %a22)
  %v23 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %f2, float %a23)
  %base3 = getelementptr i8, ptr addrspace(1) %w, i32 %w3
  %f3 = call float @unpack(ptr addrspace(1) %base3, i32 %col, i32 %kind, i32 0)
  %v30 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %f3, float %a30)
  %v31 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %f3, float %a31)
  %v32 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %f3, float %a32)
  %v33 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %f3, float %a33)
  %next = add i32 %col, 32
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %loop, label %save, !llvm.loop !90
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v00)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v01)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v02)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v03)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v10)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v11)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v12)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v13)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v20)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v21)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v22)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v23)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v30)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v31)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v32)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v33)
  ret void
}
!90 = distinct !{!90, !91}
!91 = !{!"llvm.loop.unroll.count", i32 4}

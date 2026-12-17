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

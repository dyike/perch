; A wave normalizes an embedding (2048), a whole trunk row (8192),
; or one of the four streams (2048 with four separate weight rows).
define amdgpu_kernel void @draft_norm(ptr addrspace(1) %src, ptr addrspace(1) %dst, ptr addrspace(1) %weights, i64 %size, i64 %mask) #0 {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %cols = trunc i64 %size to i32
  %m = trunc i64 %mask to i32
  %wr = and i32 %row, %m
  %off = mul i32 %row, %cols
  %wo = mul i32 %wr, %cols
  %x = getelementptr float, ptr addrspace(1) %src, i32 %off
  %y = getelementptr float, ptr addrspace(1) %dst, i32 %off
  %w = getelementptr float, ptr addrspace(1) %weights, i32 %wo
  br label %loop
loop:
  %i = phi i32 [%lane,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%acc,%loop]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p
  %d = fpext float %v to double
  %sq = fmul double %d, %d
  %acc = fadd double %sum, %sq
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, %cols
  br i1 %more, label %loop, label %reduce, !llvm.loop !0
reduce:
  %s = call float @ple_reduce(double %acc, i32 %lane)
  %n = uitofp i32 %cols to float
  %avg = fdiv float %s, %n
  %eps = fadd float %avg, 0x3EB0C6F7A0000000
  %fp = fpext float %eps to double
  %root = call double @llvm.sqrt.f64(double %fp)
  %inv = fdiv double 1.0, %root
  %scale = fptrunc double %inv to float
  br label %write
write:
  %j = phi i32 [%lane,%reduce],[%inc,%write]
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %j
  %wp = getelementptr float, ptr addrspace(1) %w, i32 %j
  %yp = getelementptr float, ptr addrspace(1) %y, i32 %j
  %a = load float, ptr addrspace(1) %xp
  %b = load float, ptr addrspace(1) %wp
  %scaled = fmul float %a, %scale
  %res = fmul float %scaled, %b
  store float %res, ptr addrspace(1) %yp
  %inc = add i32 %j, 32
  %again = icmp ult i32 %inc, %cols
  br i1 %again, label %write, label %exit, !llvm.loop !0
exit:
  ret void
}

; Expand the Q5_K matrix into scratch once per wide projection.
define amdgpu_kernel void @draft_half(ptr addrspace(1) %w, ptr addrspace(1) %dst) #0 {
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %v = call float @unpack(ptr addrspace(1) %w, i32 %lane, i32 13, i32 %group)
  %h = fptrunc float %v to half
  %i = call i32 @feature()
  %p = getelementptr half, ptr addrspace(1) %dst, i32 %i
  store half %h, ptr addrspace(1) %p
  ret void
}

define amdgpu_kernel void @draft_add(ptr addrspace(1) %emb, ptr addrspace(1) %h) #0 {
  %i = call i32 @feature()
  %row = lshr i32 %i, 13
  %start = shl i32 %row, 11
  %col = and i32 %i, 2047
  %j = add i32 %start, %col
  %ep = getelementptr float, ptr addrspace(1) %emb, i32 %j
  %hp = getelementptr float, ptr addrspace(1) %h, i32 %i
  %e = load float, ptr addrspace(1) %ep
  %v = load float, ptr addrspace(1) %hp
  %y = fadd float %v, %e
  store float %y, ptr addrspace(1) %hp
  ret void
}

; One wave computes one selected Q6_K vocabulary row (8 blocks of 210 bytes).
define amdgpu_kernel void @draft_extra(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %ids, ptr addrspace(1) %dst) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr float, ptr addrspace(1) %ids, i32 %r
  %f = load float, ptr addrspace(1) %ip
  %id = fptoui float %f to i32
  %off = mul i32 %id, 1680
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %off
  %v = call float @mv_dot(ptr addrspace(1) %wp, ptr addrspace(1) %x, i32 14, i32 64, i32 %lane)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %store, label %done
store:
  %out = getelementptr float, ptr addrspace(1) %dst, i32 %r
  store float %v, ptr addrspace(1) %out
  br label %done
done:
  ret void
}

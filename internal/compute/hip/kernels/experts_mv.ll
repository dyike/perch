; In two-row verification, interleave 64-row chunks across 16 route slots.
; Adjacent chunks of a repeated expert can then reuse the same weight lines.
define internal i32 @expert_row(i32 %raw, i32 %n, i32 %shift) alwaysinline {
  %two = icmp eq i32 %n, 2
  %end = shl i32 16, %shift
  %route = icmp ult i32 %raw, %end
  %enabled = and i1 %two, %route
  %slot0 = lshr i32 %raw, 6
  %slot = and i32 %slot0, 15
  %base = shl i32 %slot, %shift
  %low = and i32 %raw, 63
  %tile = lshr i32 %raw, 10
  %high = shl i32 %tile, 6
  %row = or i32 %high, %low
  %dest = or i32 %base, %row
  %result = select i1 %enabled, i32 %dest, i32 %raw
  ret i32 %result
}

; One to eight positions, each with eight routed FFNs and one shared FFN. Keep the exact
; lane-wise FP32 accumulation and butterfly order of the single GEMV.
define internal float @mv_reduce(float %v, i32 %lane) alwaysinline {
  %a = call float @add_peer(float %v, i32 %lane, i32 16)
  %b = call float @add_peer(float %a, i32 %lane, i32 8)
  %c = call float @add_peer(float %b, i32 %lane, i32 4)
  %d = call float @add_peer(float %c, i32 %lane, i32 2)
  %e = call float @add_peer(float %d, i32 %lane, i32 1)
  ret float %e
}

define internal float @mv_dot(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 %kind, i32 %groups, i32 %lane) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %sum = call float @group(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %acc)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  %result = call float @mv_reduce(float %sum, i32 %lane)
  ret float %result
}

define internal float @mv_pair(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a = phi float [0.0,%entry],[%g,%loop]
  %b = phi float [0.0,%entry],[%u,%loop]
  %g = call float @group(ptr addrspace(1) %gate, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %a)
  %u = call float @group(ptr addrspace(1) %up, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %b)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 64
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  %gr = call float @mv_reduce(float %g, i32 %lane)
  %ur = call float @mv_reduce(float %u, i32 %lane)
  %sig = call float @sigmoid(float %gr)
  %act = fmul float %gr, %sig
  %result = fmul float %act, %ur
  ret float %result
}

; The last wave of each position computes the shared expert's scalar gate. Store it just
; before the 9 x 512 activations, next to the final shared output.
define internal void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %inputs, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 %kind, i32 %stride, i32 %n) alwaysinline {
entry:
  ; First 8*N routed activations, then N shared activations.
  %raw = call i32 @llvm.amdgcn.workgroup.id.x()
  %r = call i32 @expert_row(i32 %raw, i32 %n, i32 9)
  %nr = mul i32 %n, 4096
  %endrows = mul i32 %n, 4608
  %slots = mul i32 %n, 8
  %rt = lshr i32 %r, 12
  %sr = sub i32 %r, %nr
  %st = lshr i32 %sr, 9
  %ct = sub i32 %r, %endrows
  %last = icmp uge i32 %r, %endrows
  %otherpos = select i1 %last, i32 %ct, i32 %st
  %isroute = icmp ult i32 %r, %nr
  %pos = select i1 %isroute, i32 %rt, i32 %otherpos
  %offset = shl i32 %pos, 11
  %x = getelementptr float, ptr addrspace(1) %inputs, i32 %offset
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  br i1 %isroute, label %routed, label %other
routed:
  %expert = lshr i32 %r, 9
  %slot = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %expert
  %slotu = getelementptr ptr addrspace(1), ptr addrspace(1) %slot, i32 %slots
  %g = load ptr addrspace(1), ptr addrspace(1) %slot
  %u = load ptr addrspace(1), ptr addrspace(1) %slotu
  %row = and i32 %r, 511
  %off = mul i32 %row, %stride
  %gp = getelementptr i8, ptr addrspace(1) %g, i32 %off
  %up = getelementptr i8, ptr addrspace(1) %u, i32 %off
  %v = call float @mv_pair(ptr addrspace(1) %gp, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane)
  br label %join
other:
  br i1 %last, label %control, label %shared
control:
  %scalarindex = sub i32 %ct, %n
  %s = call float @mv_dot(ptr addrspace(1) %scalar, ptr addrspace(1) %x, i32 0, i32 64, i32 %lane)
  br label %join
shared:
  %j = and i32 %r, 511
  %so = mul i32 %j, 2176
  %sgp = getelementptr i8, ptr addrspace(1) %sg, i32 %so
  %sup = getelementptr i8, ptr addrspace(1) %su, i32 %so
  %sv = call float @mv_pair(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %x, i32 8, i32 %lane)
  br label %join
join:
  %val = phi float [%v,%routed],[%s,%control],[%sv,%shared]
  %index = phi i32 [%r,%routed],[%scalarindex,%control],[%r,%shared]
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %index
  store float %val, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

define internal void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 %kind, i32 %stride, i32 %n) alwaysinline {
entry:
  %raw = call i32 @llvm.amdgcn.workgroup.id.x()
  %r = call i32 @expert_row(i32 %raw, i32 %n, i32 11)
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %expert = lshr i32 %r, 11
  %row = and i32 %r, 2047
  %base = shl i32 %expert, 9
  %input = getelementptr float, ptr addrspace(1) %x, i32 %base
  %slots = mul i32 %n, 8
  %isroute = icmp ult i32 %expert, %slots
  br i1 %isroute, label %routed, label %common
routed:
  %downbase = mul i32 %n, 16
  %j = add i32 %expert, %downbase
  %slot = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %j
  %w = load ptr addrspace(1), ptr addrspace(1) %slot
  %off = mul i32 %row, %stride
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %off
  %v = call float @mv_dot(ptr addrspace(1) %wp, ptr addrspace(1) %input, i32 %kind, i32 16, i32 %lane)
  br label %join
common:
  %so = mul i32 %row, 544
  %sp = getelementptr i8, ptr addrspace(1) %shared, i32 %so
  %sv = call float @mv_dot(ptr addrspace(1) %sp, ptr addrspace(1) %input, i32 8, i32 16, i32 %lane)
  br label %join
join:
  %val = phi float [%v,%routed],[%sv,%common]
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %r
  store float %val, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

define amdgpu_kernel void @mv_gate_up_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n)
  ret void
}

define amdgpu_kernel void @mv_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n)
  ret void
}

define amdgpu_kernel void @mv_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 13, i32 352, i32 %n)
  ret void
}

define amdgpu_kernel void @mv_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 14, i32 420, i32 %n)
  ret void
}

; Sum exp(logit - best) for the draft confidence. First reduce 512
; disjoint stripes, then reduce the partial sums into the second result word.
define amdgpu_kernel void @draft_mass(ptr addrspace(1) %scores, ptr addrspace(1) %result, ptr addrspace(1) %partial, i64 %rows) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %start = call i32 @feature()
  %size = trunc i64 %rows to i32
  %id = load i32, ptr addrspace(1) %result
  ; Non-finite logits have a negative error code. Do not index with it.
  %valid = icmp ult i32 %id, %size
  %safe = select i1 %valid, i32 %id, i32 0
  %bestptr = getelementptr float, ptr addrspace(1) %scores, i32 %safe
  %best = load float, ptr addrspace(1) %bestptr
  br label %loop
loop:
  %i = phi i32 [%start,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %ptr = getelementptr float, ptr addrspace(1) %scores, i32 %i
  %v = load float, ptr addrspace(1) %ptr
  %d = fsub float %v, %best
  %base2 = fmul float %d, 0x3FF7154760000000
  %e = call float @llvm.exp2.f32(float %base2)
  %sum = fadd float %acc, %e
  %next = add i32 %i, 16384
  %more = icmp ult i32 %next, %size
  br i1 %more, label %loop, label %reduce
reduce:
  %mass = call float @mv_reduce(float %sum, i32 %lane)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %partial, i32 %group
  store float %mass, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

define amdgpu_kernel void @draft_probability(ptr addrspace(1) %partial, ptr addrspace(1) %result) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  br label %loop
loop:
  %i = phi i32 [%lane,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %ptr = getelementptr float, ptr addrspace(1) %partial, i32 %i
  %v = load float, ptr addrspace(1) %ptr
  %sum = fadd float %acc, %v
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, 512
  br i1 %more, label %loop, label %reduce
reduce:
  %mass = call float @mv_reduce(float %sum, i32 %lane)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %write, label %end
write:
  %prob = fdiv float 1.0, %mass
  %dst = getelementptr float, ptr addrspace(1) %result, i32 1
  store float %prob, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

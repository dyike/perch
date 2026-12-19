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

; A matched slot with a smaller index owns both outputs.
define internal i32 @partner(ptr addrspace(1) %table, i32 %slot) alwaysinline {
  %pairs = getelementptr i64, ptr addrspace(1) %table, i32 1536
  %p = getelementptr i32, ptr addrspace(1) %pairs, i32 %slot
  %v = load i32, ptr addrspace(1) %p
  ret i32 %v
}

define internal <2 x float> @two_swiglu(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 %distance) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a = phi float [0.0,%entry],[%a1,%loop]
  %b = phi float [0.0,%entry],[%b1,%loop]
  %c = phi float [0.0,%entry],[%c1,%loop]
  %d = phi float [0.0,%entry],[%d1,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %g = call float @unpack(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %i)
  %u = call float @unpack(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %i)
  %a1 = call float @mac(ptr addrspace(1) %x, i32 0, i32 %col, float %g, float %a)
  %b1 = call float @mac(ptr addrspace(1) %x, i32 0, i32 %col, float %u, float %b)
  %c1 = call float @mac(ptr addrspace(1) %x, i32 %distance, i32 %col, float %g, float %c)
  %d1 = call float @mac(ptr addrspace(1) %x, i32 %distance, i32 %col, float %u, float %d)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 64
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  %a2 = call float @mv_reduce(float %a1, i32 %lane)
  %b2 = call float @mv_reduce(float %b1, i32 %lane)
  %c2 = call float @mv_reduce(float %c1, i32 %lane)
  %d2 = call float @mv_reduce(float %d1, i32 %lane)
  %sig0 = call float @sigmoid(float %a2)
  %act0 = fmul float %a2, %sig0
  %res0 = fmul float %act0, %b2
  %v0 = insertelement <2 x float> poison, float %res0, i32 0
  %sig1 = call float @sigmoid(float %c2)
  %act1 = fmul float %c2, %sig1
  %res1 = fmul float %act1, %d2
  %v1 = insertelement <2 x float> %v0, float %res1, i32 1
  ret <2 x float> %v1
}

; The last wave of each position computes the shared expert's scalar gate. Store it just
; before the 9 x 512 activations, next to the final shared output.
define internal void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %inputs, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 %kind, i32 %stride, i32 %n, i1 %reuse) alwaysinline {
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
  br i1 %reuse, label %check, label %single
check:
  %peer = call i32 @partner(ptr addrspace(1) %table, i32 %expert)
  %alone = icmp eq i32 %peer, -1
  br i1 %alone, label %single, label %matched
matched:
  %owner = icmp ult i32 %expert, %peer
  br i1 %owner, label %dual, label %end
dual:
  %peerToken = lshr i32 %peer, 3
  %gap = sub i32 %peerToken, %rt
  %distance = shl i32 %gap, 11
  %both = call <2 x float> @two_swiglu(ptr addrspace(1) %gp, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 %distance)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %put, label %end
put:
  %pbase = shl i32 %peer, 9
  %pr = add i32 %pbase, %row
  %p0 = getelementptr float, ptr addrspace(1) %out, i32 %r
  %p1 = getelementptr float, ptr addrspace(1) %out, i32 %pr
  %v0 = extractelement <2 x float> %both, i32 0
  %v1 = extractelement <2 x float> %both, i32 1
  store float %v0, ptr addrspace(1) %p0
  store float %v1, ptr addrspace(1) %p1
  br label %end
single:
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
  br i1 %reuse, label %shared_check, label %shared_single
shared_check:
  %shared_other = xor i32 %st, 1
  %shared_alone = icmp uge i32 %shared_other, %n
  br i1 %shared_alone, label %shared_single, label %shared_matched
shared_matched:
  %shared_owner = icmp ult i32 %st, %shared_other
  br i1 %shared_owner, label %shared_dual, label %end
shared_dual:
  %shared_peer = add i32 %slots, %shared_other
  %shared_both = call <2 x float> @two_swiglu(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %x, i32 8, i32 %lane, i32 2048)
  %shared_leader = icmp eq i32 %lane, 0
  br i1 %shared_leader, label %shared_put, label %end
shared_put:
  %shared_pbase = shl i32 %shared_peer, 9
  %shared_pr = add i32 %shared_pbase, %j
  %shared_p0 = getelementptr float, ptr addrspace(1) %out, i32 %r
  %shared_p1 = getelementptr float, ptr addrspace(1) %out, i32 %shared_pr
  %shared_v0 = extractelement <2 x float> %shared_both, i32 0
  %shared_v1 = extractelement <2 x float> %shared_both, i32 1
  store float %shared_v0, ptr addrspace(1) %shared_p0
  store float %shared_v1, ptr addrspace(1) %shared_p1
  br label %end
shared_single:
  %sv = call float @mv_pair(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %x, i32 8, i32 %lane)
  br label %join
join:
  %val = phi float [%v,%single],[%s,%control],[%sv,%shared_single]
  %index = phi i32 [%r,%single],[%scalarindex,%control],[%r,%shared_single]
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %index
  store float %val, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

define internal void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 %kind, i32 %stride, i32 %n, i1 %reuse) alwaysinline {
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
  br i1 %reuse, label %check, label %single
check:
  %peer = call i32 @partner(ptr addrspace(1) %table, i32 %expert)
  %alone = icmp eq i32 %peer, -1
  br i1 %alone, label %single, label %matched
matched:
  %owner = icmp ult i32 %expert, %peer
  br i1 %owner, label %dual, label %end
dual:
  %poff = shl i32 %peer, 9
  call void @dot4rows(ptr addrspace(1) %wp, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 2048, i32 512, i32 %kind, i32 %lane, i32 %slots, i32 %expert, i32 %peer, i32 %slots, i32 %slots, i32 %base, i32 %poff, i32 0, i32 0)
  br label %end
single:
  %v = call float @mv_dot(ptr addrspace(1) %wp, ptr addrspace(1) %input, i32 %kind, i32 16, i32 %lane)
  br label %join
common:
  %so = mul i32 %row, 544
  %sp = getelementptr i8, ptr addrspace(1) %shared, i32 %so
  br i1 %reuse, label %shared_check, label %shared_single
shared_check:
  %shared_pos = sub i32 %expert, %slots
  %shared_other = xor i32 %shared_pos, 1
  %shared_alone = icmp uge i32 %shared_other, %n
  br i1 %shared_alone, label %shared_single, label %shared_matched
shared_matched:
  %shared_owner = icmp ult i32 %shared_pos, %shared_other
  br i1 %shared_owner, label %shared_dual, label %end
shared_dual:
  %shared_peer = add i32 %slots, %shared_other
  %shared_poff = shl i32 %shared_peer, 9
  %total = mul i32 %n, 9
  call void @dot4rows(ptr addrspace(1) %sp, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 2048, i32 512, i32 8, i32 %lane, i32 %total, i32 %expert, i32 %shared_peer, i32 %total, i32 %total, i32 %base, i32 %shared_poff, i32 0, i32 0)
  br label %end
shared_single:
  %sv = call float @mv_dot(ptr addrspace(1) %sp, ptr addrspace(1) %input, i32 8, i32 16, i32 %lane)
  br label %join
join:
  %val = phi float [%v,%single],[%sv,%shared_single]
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
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @mv_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @mv_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 13, i32 352, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @mv_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 14, i32 420, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @reuse_gate_up_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n, i1 true)
  ret void
}

define amdgpu_kernel void @reuse_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n, i1 true)
  ret void
}

define amdgpu_kernel void @reuse_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 13, i32 352, i32 %n, i1 true)
  ret void
}

define amdgpu_kernel void @reuse_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %shared, i32 14, i32 420, i32 %n, i1 true)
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

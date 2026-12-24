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
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  br i1 %kquant, label %kpre, label %loop
kpre:
  %blocks = lshr i32 %groups, 3
  br label %kloop
kloop:
  %kb = phi i32 [0,%kpre],[%kb_next,%kloop]
  %kacc = phi float [0.0,%kpre],[%ksum,%kloop]
  %kw = call <8 x float> @unpack_k_block(ptr addrspace(1) %w, i32 %lane, i32 %kind, i32 %kb)
  %kstart = shl i32 %kb, 8
  %kcol = add i32 %kstart, %lane
  %ksum = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %kcol, <8 x float> %kw, float %kacc)
  %kb_next = add i32 %kb, 1
  %kb_more = icmp ult i32 %kb_next, %blocks
  br i1 %kb_more, label %kloop, label %done, !llvm.loop !725
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %sum = call float @group(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %acc)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %done, !llvm.loop !725
done:
  %total = phi float [%ksum,%kloop],[%sum,%loop]
  %result = call float @mv_reduce(float %total, i32 %lane)
  ret float %result
}

define internal float @swiglu_pair(float %g, float %u, i32 %lane) alwaysinline {
  %gr = call float @mv_reduce(float %g, i32 %lane)
  %ur = call float @mv_reduce(float %u, i32 %lane)
  %sig = call float @sigmoid(float %gr)
  %act = fmul float %gr, %sig
  %res = fmul float %act, %ur
  ret float %res
}

define internal float @mv_pair(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 %blocks) alwaysinline {
entry:
  %groups = shl i32 %blocks, 3
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  br i1 %kquant, label %kloop, label %loop
kloop:
  %kb = phi i32 [0,%entry],[%kb_next,%kloop]
  %ka = phi float [0.0,%entry],[%kg,%kloop]
  %kb_acc = phi float [0.0,%entry],[%ku,%kloop]
  %kstart = shl i32 %kb, 8
  %kcol = add i32 %kstart, %lane
  %gw = call <8 x float> @unpack_k_block(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %kb)
  %kg = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %kcol, <8 x float> %gw, float %ka)
  %uw = call <8 x float> @unpack_k_block(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %kb)
  %ku = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %kcol, <8 x float> %uw, float %kb_acc)
  %kb_next = add i32 %kb, 1
  %kb_more = icmp ult i32 %kb_next, %blocks
  br i1 %kb_more, label %kloop, label %done, !llvm.loop !725
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a = phi float [0.0,%entry],[%g,%loop]
  %b = phi float [0.0,%entry],[%u,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %col
  %xf = load float, ptr addrspace(1) %xp
  %gw1 = call float @unpack(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %i)
  %g = call float @llvm.fma.f32(float %xf, float %gw1, float %a)
  %uw1 = call float @unpack(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %i)
  %u = call float @llvm.fma.f32(float %xf, float %uw1, float %b)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %done, !llvm.loop !725
done:
  %gf = phi float [%kg,%kloop],[%g,%loop]
  %uf = phi float [%ku,%kloop],[%u,%loop]
  %result = call float @swiglu_pair(float %gf, float %uf, i32 %lane)
  ret float %result
}

; A matched slot with a smaller index owns up to four outputs.
define internal i32 @partner(ptr addrspace(1) %table, i32 %slot) alwaysinline {
  %pairs = getelementptr i64, ptr addrspace(1) %table, i32 1536
  %p = getelementptr i32, ptr addrspace(1) %pairs, i32 %slot
  %v = load i32, ptr addrspace(1) %p
  ret i32 %v
}

define internal <2 x float> @two_swiglu(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 %distance, i32 %blocks) alwaysinline {
entry:
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  br i1 %kquant, label %kloop, label %loop
kloop:
  %kb = phi i32 [0,%entry],[%kb_next,%kloop]
  %ka = phi float [0.0,%entry],[%ka1,%kloop]
  %kb_acc = phi float [0.0,%entry],[%kb1,%kloop]
  %kc = phi float [0.0,%entry],[%kc1,%kloop]
  %kd = phi float [0.0,%entry],[%kd1,%kloop]
  %kstart = shl i32 %kb, 8
  %kcol = add i32 %kstart, %lane
  %gw = call <8 x float> @unpack_k_block(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %kb)
  %ka1 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %kcol, <8 x float> %gw, float %ka)
  %kc1 = call float @mac8(ptr addrspace(1) %x, i32 %distance, i32 %kcol, <8 x float> %gw, float %kc)
  %uw = call <8 x float> @unpack_k_block(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %kb)
  %kb1 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %kcol, <8 x float> %uw, float %kb_acc)
  %kd1 = call float @mac8(ptr addrspace(1) %x, i32 %distance, i32 %kcol, <8 x float> %uw, float %kd)
  %kb_next = add i32 %kb, 1
  %kb_more = icmp ult i32 %kb_next, %blocks
  br i1 %kb_more, label %kloop, label %done, !llvm.loop !725
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a = phi float [0.0,%entry],[%a1,%loop]
  %b = phi float [0.0,%entry],[%b1,%loop]
  %c = phi float [0.0,%entry],[%c1,%loop]
  %d = phi float [0.0,%entry],[%d1,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %xp0 = getelementptr float, ptr addrspace(1) %x, i32 %col
  %xf0 = load float, ptr addrspace(1) %xp0
  %c1Idx = add i32 %distance, %col
  %xp1 = getelementptr float, ptr addrspace(1) %x, i32 %c1Idx
  %xf1 = load float, ptr addrspace(1) %xp1
  %g = call float @unpack(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %i)
  %a1 = call float @llvm.fma.f32(float %xf0, float %g, float %a)
  %c1 = call float @llvm.fma.f32(float %xf1, float %g, float %c)
  %u = call float @unpack(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %i)
  %b1 = call float @llvm.fma.f32(float %xf0, float %u, float %b)
  %d1 = call float @llvm.fma.f32(float %xf1, float %u, float %d)
  %next = add i32 %i, 1
  %groups = shl i32 %blocks, 3
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %done, !llvm.loop !725
done:
  %fa = phi float [%ka1,%kloop],[%a1,%loop]
  %fb = phi float [%kb1,%kloop],[%b1,%loop]
  %fc = phi float [%kc1,%kloop],[%c1,%loop]
  %fd = phi float [%kd1,%kloop],[%d1,%loop]
  %res0 = call float @swiglu_pair(float %fa, float %fb, i32 %lane)
  %v0 = insertelement <2 x float> poison, float %res0, i32 0
  %res1 = call float @swiglu_pair(float %fc, float %fd, i32 %lane)
  %v1 = insertelement <2 x float> %v0, float %res1, i32 1
  ret <2 x float> %v1
}

define internal <4 x float> @four_swiglu(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %inputs, i32 %kind, i32 %lane, i32 %o0, i32 %o1, i32 %o2, i32 %o3) alwaysinline {
entry:
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  br i1 %kquant, label %kloop, label %loop
kloop:
  %kb = phi i32 [0,%entry],[%kb_next,%kloop]
  %kg0 = phi float [0.0,%entry],[%kg0_n,%kloop]
  %ku0 = phi float [0.0,%entry],[%ku0_n,%kloop]
  %kg1 = phi float [0.0,%entry],[%kg1_n,%kloop]
  %ku1 = phi float [0.0,%entry],[%ku1_n,%kloop]
  %kg2 = phi float [0.0,%entry],[%kg2_n,%kloop]
  %ku2 = phi float [0.0,%entry],[%ku2_n,%kloop]
  %kg3 = phi float [0.0,%entry],[%kg3_n,%kloop]
  %ku3 = phi float [0.0,%entry],[%ku3_n,%kloop]
  %kstart = shl i32 %kb, 8
  %kcol = add i32 %kstart, %lane
  %gw = call <8 x float> @unpack_k_block(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %kb)
  %kg0_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o0, i32 %kcol, <8 x float> %gw, float %kg0)
  %kg1_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o1, i32 %kcol, <8 x float> %gw, float %kg1)
  %kg2_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o2, i32 %kcol, <8 x float> %gw, float %kg2)
  %kg3_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o3, i32 %kcol, <8 x float> %gw, float %kg3)
  %uw = call <8 x float> @unpack_k_block(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %kb)
  %ku0_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o0, i32 %kcol, <8 x float> %uw, float %ku0)
  %ku1_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o1, i32 %kcol, <8 x float> %uw, float %ku1)
  %ku2_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o2, i32 %kcol, <8 x float> %uw, float %ku2)
  %ku3_n = call float @mac8(ptr addrspace(1) %inputs, i32 %o3, i32 %kcol, <8 x float> %uw, float %ku3)
  %kb_next = add i32 %kb, 1
  %kb_more = icmp ult i32 %kb_next, 8
  br i1 %kb_more, label %kloop, label %done, !llvm.loop !725
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %g0 = phi float [0.0,%entry],[%g0_n,%loop]
  %u0 = phi float [0.0,%entry],[%u0_n,%loop]
  %g1 = phi float [0.0,%entry],[%g1_n,%loop]
  %u1 = phi float [0.0,%entry],[%u1_n,%loop]
  %g2 = phi float [0.0,%entry],[%g2_n,%loop]
  %u2 = phi float [0.0,%entry],[%u2_n,%loop]
  %g3 = phi float [0.0,%entry],[%g3_n,%loop]
  %u3 = phi float [0.0,%entry],[%u3_n,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %i0 = add i32 %o0, %col
  %i1 = add i32 %o1, %col
  %i2 = add i32 %o2, %col
  %i3 = add i32 %o3, %col
  %p0 = getelementptr float, ptr addrspace(1) %inputs, i32 %i0
  %p1 = getelementptr float, ptr addrspace(1) %inputs, i32 %i1
  %p2 = getelementptr float, ptr addrspace(1) %inputs, i32 %i2
  %p3 = getelementptr float, ptr addrspace(1) %inputs, i32 %i3
  %x0 = load float, ptr addrspace(1) %p0
  %x1 = load float, ptr addrspace(1) %p1
  %x2 = load float, ptr addrspace(1) %p2
  %x3 = load float, ptr addrspace(1) %p3
  %g = call float @unpack(ptr addrspace(1) %gate, i32 %lane, i32 %kind, i32 %i)
  %g0_n = call float @llvm.fma.f32(float %x0, float %g, float %g0)
  %g1_n = call float @llvm.fma.f32(float %x1, float %g, float %g1)
  %g2_n = call float @llvm.fma.f32(float %x2, float %g, float %g2)
  %g3_n = call float @llvm.fma.f32(float %x3, float %g, float %g3)
  %u = call float @unpack(ptr addrspace(1) %up, i32 %lane, i32 %kind, i32 %i)
  %u0_n = call float @llvm.fma.f32(float %x0, float %u, float %u0)
  %u1_n = call float @llvm.fma.f32(float %x1, float %u, float %u1)
  %u2_n = call float @llvm.fma.f32(float %x2, float %u, float %u2)
  %u3_n = call float @llvm.fma.f32(float %x3, float %u, float %u3)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 64
  br i1 %more, label %loop, label %done, !llvm.loop !725
done:
  %fg0 = phi float [%kg0_n,%kloop],[%g0_n,%loop]
  %fu0 = phi float [%ku0_n,%kloop],[%u0_n,%loop]
  %fg1 = phi float [%kg1_n,%kloop],[%g1_n,%loop]
  %fu1 = phi float [%ku1_n,%kloop],[%u1_n,%loop]
  %fg2 = phi float [%kg2_n,%kloop],[%g2_n,%loop]
  %fu2 = phi float [%ku2_n,%kloop],[%u2_n,%loop]
  %fg3 = phi float [%kg3_n,%kloop],[%g3_n,%loop]
  %fu3 = phi float [%ku3_n,%kloop],[%u3_n,%loop]
  %r0 = call float @swiglu_pair(float %fg0, float %fu0, i32 %lane)
  %v0 = insertelement <4 x float> poison, float %r0, i32 0
  %r1 = call float @swiglu_pair(float %fg1, float %fu1, i32 %lane)
  %v1 = insertelement <4 x float> %v0, float %r1, i32 1
  %r2 = call float @swiglu_pair(float %fg2, float %fu2, i32 %lane)
  %v2 = insertelement <4 x float> %v1, float %r2, i32 2
  %r3 = call float @swiglu_pair(float %fg3, float %fu3, i32 %lane)
  %v3 = insertelement <4 x float> %v2, float %r3, i32 3
  ret <4 x float> %v3
}

; The last wave of each position computes the shared expert's scalar gate. Store it just
; before the 9 x 512 activations, next to the final shared output.
define internal void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %inputs, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 %kind, i32 %stride, i32 %n, i1 %reuse, i1 %allowQuad) alwaysinline {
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
  %code = call i32 @partner(ptr addrspace(1) %table, i32 %expert)
  %owned = icmp eq i32 %code, -2
  br i1 %owned, label %end, label %check_single
check_single:
  %alone = icmp eq i32 %code, -1
  br i1 %alone, label %single, label %matched
matched:
  %peer1 = and i32 %code, 1023
  %c2 = lshr i32 %code, 10
  %peer2 = and i32 %c2, 1023
  %peer3 = lshr i32 %code, 20
  %noQuad = xor i1 %allowQuad, true
  %is2 = icmp eq i32 %peer2, 1023
  %only2 = or i1 %noQuad, %is2
  br i1 %only2, label %dual, label %quad
dual:
  %peerToken = lshr i32 %peer1, 3
  %gap = sub i32 %peerToken, %rt
  %distance = shl i32 %gap, 11
  %both = call <2 x float> @two_swiglu(ptr addrspace(1) %gp, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 %distance, i32 8)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %put2, label %end
put2:
  %pbase = shl i32 %peer1, 9
  %pr = add i32 %pbase, %row
  %p0 = getelementptr float, ptr addrspace(1) %out, i32 %r
  %p1 = getelementptr float, ptr addrspace(1) %out, i32 %pr
  %v0 = extractelement <2 x float> %both, i32 0
  %v1 = extractelement <2 x float> %both, i32 1
  store float %v0, ptr addrspace(1) %p0
  store float %v1, ptr addrspace(1) %p1
  br label %end
quad:
  %tok1 = lshr i32 %peer1, 3
  %tok2 = lshr i32 %peer2, 3
  %tok3 = lshr i32 %peer3, 3
  %has3 = icmp ult i32 %peer3, 1023
  %o1 = shl i32 %tok1, 11
  %o2 = shl i32 %tok2, 11
  %raw_o3 = shl i32 %tok3, 11
  %o3 = select i1 %has3, i32 %raw_o3, i32 %offset
  %four = call <4 x float> @four_swiglu(ptr addrspace(1) %gp, ptr addrspace(1) %up, ptr addrspace(1) %inputs, i32 %kind, i32 %lane, i32 %offset, i32 %o1, i32 %o2, i32 %o3)
  %qleader = icmp eq i32 %lane, 0
  br i1 %qleader, label %put4, label %end
put4:
  %qp0 = getelementptr float, ptr addrspace(1) %out, i32 %r
  %qb1 = shl i32 %peer1, 9
  %qr1 = add i32 %qb1, %row
  %qp1 = getelementptr float, ptr addrspace(1) %out, i32 %qr1
  %qb2 = shl i32 %peer2, 9
  %qr2 = add i32 %qb2, %row
  %qp2 = getelementptr float, ptr addrspace(1) %out, i32 %qr2
  %qv0 = extractelement <4 x float> %four, i32 0
  %qv1 = extractelement <4 x float> %four, i32 1
  %qv2 = extractelement <4 x float> %four, i32 2
  store float %qv0, ptr addrspace(1) %qp0
  store float %qv1, ptr addrspace(1) %qp1
  store float %qv2, ptr addrspace(1) %qp2
  br i1 %has3, label %put4_last, label %end
put4_last:
  %qb3 = shl i32 %peer3, 9
  %qr3 = add i32 %qb3, %row
  %qp3 = getelementptr float, ptr addrspace(1) %out, i32 %qr3
  %qv3 = extractelement <4 x float> %four, i32 3
  store float %qv3, ptr addrspace(1) %qp3
  br label %end
single:
  %v = call float @mv_pair(ptr addrspace(1) %gp, ptr addrspace(1) %up, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 8)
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
  %srem = and i32 %st, 3
  %sowner = icmp eq i32 %srem, 0
  br i1 %sowner, label %shared_group, label %end
shared_group:
  %st1 = add i32 %st, 1
  %shared_alone = icmp uge i32 %st1, %n
  br i1 %shared_alone, label %shared_single, label %shared_multi
shared_multi:
  %st2 = add i32 %st, 2
  %snoQuad = xor i1 %allowQuad, true
  %sis2 = icmp uge i32 %st2, %n
  %shared_only2 = or i1 %snoQuad, %sis2
  br i1 %shared_only2, label %shared_dual, label %shared_quad
shared_dual:
  %shared_peer = add i32 %slots, %st1
  %shared_both = call <2 x float> @two_swiglu(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %x, i32 8, i32 %lane, i32 2048, i32 8)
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
shared_quad:
  %st3 = add i32 %st, 3
  %shas3 = icmp ult i32 %st3, %n
  %so1 = add i32 %offset, 2048
  %so2 = add i32 %offset, 4096
  %sraw3 = add i32 %offset, 6144
  %so3 = select i1 %shas3, i32 %sraw3, i32 %offset
  %sfour = call <4 x float> @four_swiglu(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %inputs, i32 8, i32 %lane, i32 %offset, i32 %so1, i32 %so2, i32 %so3)
  %sqleader = icmp eq i32 %lane, 0
  br i1 %sqleader, label %shared_put4, label %end
shared_put4:
  %sp0 = getelementptr float, ptr addrspace(1) %out, i32 %r
  %sr1 = add i32 %r, 512
  %sr2 = add i32 %r, 1024
  %sp_1 = getelementptr float, ptr addrspace(1) %out, i32 %sr1
  %sp_2 = getelementptr float, ptr addrspace(1) %out, i32 %sr2
  %sv0 = extractelement <4 x float> %sfour, i32 0
  %sv1 = extractelement <4 x float> %sfour, i32 1
  %sv2 = extractelement <4 x float> %sfour, i32 2
  store float %sv0, ptr addrspace(1) %sp0
  store float %sv1, ptr addrspace(1) %sp_1
  store float %sv2, ptr addrspace(1) %sp_2
  br i1 %shas3, label %shared_put4_last, label %end
shared_put4_last:
  %sr3 = add i32 %r, 1536
  %sp_3 = getelementptr float, ptr addrspace(1) %out, i32 %sr3
  %sv3 = extractelement <4 x float> %sfour, i32 3
  store float %sv3, ptr addrspace(1) %sp_3
  br label %end
shared_single:
  %sv = call float @mv_pair(ptr addrspace(1) %sgp, ptr addrspace(1) %sup, ptr addrspace(1) %x, i32 8, i32 %lane, i32 8)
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
  %code = call i32 @partner(ptr addrspace(1) %table, i32 %expert)
  %owned = icmp eq i32 %code, -2
  br i1 %owned, label %end, label %check_single
check_single:
  %alone = icmp eq i32 %code, -1
  br i1 %alone, label %single, label %dual
dual:
  %peer1 = and i32 %code, 1023
  %c2 = lshr i32 %code, 10
  %peer2 = and i32 %c2, 1023
  %peer3 = lshr i32 %code, 20
  %poff1 = shl i32 %peer1, 9
  %has2 = icmp ult i32 %peer2, %slots
  %s2 = shl i32 %peer2, 9
  %poff2 = select i1 %has2, i32 %s2, i32 %base
  %has3 = icmp ult i32 %peer3, %slots
  %s3 = shl i32 %peer3, 9
  %poff3 = select i1 %has3, i32 %s3, i32 %base
  call void @dot4rows(ptr addrspace(1) %wp, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 2048, i32 512, i32 %kind, i32 %lane, i32 %slots, i32 %expert, i32 %peer1, i32 %peer2, i32 %peer3, i32 %base, i32 %poff1, i32 %poff2, i32 %poff3)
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
  %srem = and i32 %shared_pos, 3
  %sowner = icmp eq i32 %srem, 0
  br i1 %sowner, label %shared_group, label %end
shared_group:
  %sp1 = add i32 %shared_pos, 1
  %shared_alone = icmp uge i32 %sp1, %n
  br i1 %shared_alone, label %shared_single, label %shared_dual
shared_dual:
  %total = mul i32 %n, 9
  %t1 = add i32 %expert, 1
  %o1 = add i32 %base, 512
  %sp2 = add i32 %shared_pos, 2
  %has2s = icmp ult i32 %sp2, %n
  %e2 = add i32 %expert, 2
  %t2 = select i1 %has2s, i32 %e2, i32 %total
  %b2 = add i32 %base, 1024
  %o2 = select i1 %has2s, i32 %b2, i32 %base
  %sp3 = add i32 %shared_pos, 3
  %has3s = icmp ult i32 %sp3, %n
  %e3 = add i32 %expert, 3
  %t3 = select i1 %has3s, i32 %e3, i32 %total
  %b3 = add i32 %base, 1536
  %o3 = select i1 %has3s, i32 %b3, i32 %base
  call void @dot4rows(ptr addrspace(1) %sp, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 2048, i32 512, i32 8, i32 %lane, i32 %total, i32 %expert, i32 %t1, i32 %t2, i32 %t3, i32 %base, i32 %o1, i32 %o2, i32 %o3)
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
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @mv_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n, i1 false, i1 false)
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

define amdgpu_kernel void @pair_gate_up_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n, i1 true, i1 false)
  ret void
}

define amdgpu_kernel void @pair_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n, i1 true, i1 false)
  ret void
}

define amdgpu_kernel void @reuse_gate_up_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 12, i32 1152, i32 %n, i1 true, i1 true)
  ret void
}

define amdgpu_kernel void @reuse_gate_up_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i64 %positions) #0 {
  %n = trunc i64 %positions to i32
  call void @mv_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %sg, ptr addrspace(1) %su, ptr addrspace(1) %scalar, i32 13, i32 1408, i32 %n, i1 true, i1 true)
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

; Flash-Next MTP. Grid Y indexes ten selected experts and the shared
; expert. Gate and up use the same input, down uses one vector per slot.
define amdgpu_kernel void @flash_next_gate_up(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  %slot = call i32 @llvm.amdgcn.workgroup.id.y()
  %ptr = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %slot
  %w = load ptr addrspace(1), ptr addrspace(1) %ptr
  %off = mul i32 %slot, 640
  %out = getelementptr float, ptr addrspace(1) %y, i32 %off
  call void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 2560, i32 2720, i32 8)
  ret void
}

define amdgpu_kernel void @flash_next_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  %slot = call i32 @llvm.amdgcn.workgroup.id.y()
  %t = udiv i32 %slot, 11
  %extra = mul i32 %t, 22
  %index = add i32 %slot, %extra
  %ptr = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %index
  %w = load ptr addrspace(1), ptr addrspace(1) %ptr
  %src = mul i32 %slot, 640
  %dst = mul i32 %slot, 2560
  %in = getelementptr float, ptr addrspace(1) %x, i32 %src
  %out = getelementptr float, ptr addrspace(1) %y, i32 %dst
  call void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %in, ptr addrspace(1) %out, i32 640, i32 680, i32 8)
  ret void
}

; Sort slots by gate address, breaking ties by original position. One
; wave computes one rank. Only execution order changes, not accumulation.
define internal i64 @flash_slot_key(ptr addrspace(1) %table, i32 %slot) alwaysinline {
  %t = udiv i32 %slot, 11
  %extra = mul i32 %t, 22
  %index = add i32 %slot, %extra
  %p = getelementptr i64, ptr addrspace(1) %table, i32 %index
  %key = load i64, ptr addrspace(1) %p
  ret i64 %key
}

define amdgpu_kernel void @flash_next_order(ptr addrspace(1) %table, ptr addrspace(1) %order, i32 %count) #0 {
entry:
  %slot = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %key = call i64 @flash_slot_key(ptr addrspace(1) %table, i32 %slot)
  br label %loop
loop:
  %base = phi i32 [0,%entry],[%next,%loop]
  %local = phi i32 [0,%entry],[%ordinal,%loop]
  %sum = phi i32 [0,%entry],[%rank,%loop]
  %i = add i32 %base, %lane
  %valid = icmp ult i32 %i, %count
  %at = select i1 %valid, i32 %i, i32 %slot
  %other = call i64 @flash_slot_key(ptr addrspace(1) %table, i32 %at)
  %less = icmp ult i64 %other, %key
  %equal = icmp eq i64 %other, %key
  %earlier = icmp ult i32 %at, %slot
  %tie = and i1 %equal, %earlier
  %tied = call i32 @llvm.amdgcn.ballot.i32(i1 %tie)
  %matches = call i32 @llvm.ctpop.i32(i32 %tied)
  %ordinal = add i32 %local, %matches
  %before = or i1 %less, %tie
  %bits = call i32 @llvm.amdgcn.ballot.i32(i1 %before)
  %hits = call i32 @llvm.ctpop.i32(i32 %bits)
  %rank = add i32 %sum, %hits
  %next = add i32 %base, 32
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %finish
finish:
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %store, label %done
store:
  %dst = getelementptr i32, ptr addrspace(1) %order, i32 %rank
  ; Odd ordinal slots are consumed by the preceding wave. The final
  ; entry also carries a stop bit so lookahead never crosses the array.
  %odd = and i32 %ordinal, 1
  %tag = shl i32 %odd, 16
  %last = sub i32 %count, 1
  %end = icmp eq i32 %rank, %last
  %stop = select i1 %end, i32 131072, i32 0
  %marks = or i32 %tag, %stop
  %item = or i32 %marks, %slot
  store i32 %item, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; Flash-Next has ten routed slots and a final Q8_0 shared slot.
define internal void @flash_next_gate(ptr addrspace(1) %tableFN, ptr addrspace(1) %xFN, ptr addrspace(1) %outFN, i32 %kind, i32 %stride, i32 %tokenFN, i32 %raw) alwaysinline {
  %tableOffFN = mul i32 %tokenFN, 33
  %table = getelementptr i64, ptr addrspace(1) %tableFN, i32 %tableOffFN
  %xOffFN = mul i32 %tokenFN, 2560
  %x = getelementptr float, ptr addrspace(1) %xFN, i32 %xOffFN
  %outOffFN = mul i32 %tokenFN, 7040
  %out = getelementptr float, ptr addrspace(1) %outFN, i32 %outOffFN
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %slot = udiv i32 %raw, 640
  %row = urem i32 %raw, 640
  %last = icmp eq i32 %slot, 10
  %bytes = select i1 %last, i32 2720, i32 %stride
  %off = mul i32 %bytes, %row
  %gt = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %slot
  %ut = getelementptr ptr addrspace(1), ptr addrspace(1) %gt, i32 11
  %gb = load ptr addrspace(1), ptr addrspace(1) %gt
  %ub = load ptr addrspace(1), ptr addrspace(1) %ut
  %g = getelementptr i8, ptr addrspace(1) %gb, i32 %off
  %u = getelementptr i8, ptr addrspace(1) %ub, i32 %off
  br i1 %last, label %shared, label %routed
shared:
  %s = call float @mv_pair(ptr addrspace(1) %g, ptr addrspace(1) %u, ptr addrspace(1) %x, i32 8, i32 %lane, i32 10)
  br label %join
routed:
  %r = call float @mv_pair(ptr addrspace(1) %g, ptr addrspace(1) %u, ptr addrspace(1) %x, i32 %kind, i32 %lane, i32 10)
  br label %join
join:
  %value = phi float [%s,%shared],[%r,%routed]
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %put, label %done
put:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %raw
  store float %value, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

define amdgpu_kernel void @flash_next_gate_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out) #0 {
  %token = call i32 @llvm.amdgcn.workgroup.id.y()
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  call void @flash_next_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 12, i32 1440, i32 %token, i32 %row)
  ret void
}

define amdgpu_kernel void @flash_next_gate_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out) #0 {
  %token = call i32 @llvm.amdgcn.workgroup.id.y()
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  call void @flash_next_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 13, i32 1760, i32 %token, i32 %row)
  ret void
}

; A zero pair descriptor skips the follower. Otherwise each half is
; a one-based slot, with the upper half zero for an unpaired row.
define internal i32 @flash_pair_slots(ptr addrspace(1) %order) alwaysinline {
  %xid = call i32 @llvm.amdgcn.workgroup.id.x()
  %index = lshr i32 %xid, 6
  %p = getelementptr i32, ptr addrspace(1) %order, i32 %index
  %item = load i32, ptr addrspace(1) %p
  %covered = and i32 %item, 65536
  %skip = icmp ne i32 %covered, 0
  br i1 %skip, label %covered_slot, label %active
covered_slot:
  ret i32 0
active:
  %stop = lshr i32 %item, 17
  %advance = xor i32 %stop, 1
  %np = getelementptr i32, ptr addrspace(1) %p, i32 %advance
  %next = load i32, ptr addrspace(1) %np
  %tag = and i32 %next, 65536
  %paired = icmp ne i32 %tag, 0
  %slot = and i32 %item, 65535
  %slot2 = and i32 %next, 65535
  %hi = add i32 %slot2, 1
  %bits = shl i32 %hi, 16
  %upper = select i1 %paired, i32 %bits, i32 0
  %lo = add i32 %slot, 1
  %desc = or i32 %upper, %lo
  ret i32 %desc
}

; Each 640-column row has exactly twenty Q5_1 or Q8_0 blocks.
; Schedule their loads ahead of the serial FMAs without reordering the sum.
!8104 = distinct !{!8104, !8105}
!8105 = !{!"llvm.loop.unroll.count", i32 20}

define internal float @flash_dot_640(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 %kind, i32 %lane) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%j,%loop]
  %a = phi float [0.0,%entry],[%s,%loop]
  %s = call float @group(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %a)
  %j = add i32 %i, 1
  %more = icmp ult i32 %j, 20
  br i1 %more, label %loop, label %join, !llvm.loop !8104
join:
  %v = call float @mv_reduce(float %s, i32 %lane)
  ret float %v
}

define internal void @flash_next_down_51_body(ptr addrspace(1) %tableFN, ptr addrspace(1) %xFN, ptr addrspace(1) %outFN, i32 %tokenFN, i32 %raw) alwaysinline {
  %tableOffFN = mul i32 %tokenFN, 33
  %table = getelementptr i64, ptr addrspace(1) %tableFN, i32 %tableOffFN
  %xOffFN = mul i32 %tokenFN, 7040
  %x = getelementptr float, ptr addrspace(1) %xFN, i32 %xOffFN
  %outOffFN = mul i32 %tokenFN, 28160
  %out = getelementptr float, ptr addrspace(1) %outFN, i32 %outOffFN
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %slot = udiv i32 %raw, 2560
  %row = urem i32 %raw, 2560
  %last = icmp eq i32 %slot, 10
  %bytes = select i1 %last, i32 680, i32 480
  %off = mul i32 %bytes, %row
  %t = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %slot
  %base = load ptr addrspace(1), ptr addrspace(1) %t
  %w = getelementptr i8, ptr addrspace(1) %base, i32 %off
  %start = mul i32 %slot, 640
  %in = getelementptr float, ptr addrspace(1) %x, i32 %start
  br i1 %last, label %shared, label %routed
shared:
  %s = call float @flash_dot_640(ptr addrspace(1) %w, ptr addrspace(1) %in, i32 8, i32 %lane)
  br label %join
routed:
  %r = call float @flash_dot_640(ptr addrspace(1) %w, ptr addrspace(1) %in, i32 7, i32 %lane)
  br label %join
join:
  %value = phi float [%s,%shared],[%r,%routed]
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %put, label %done
put:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %raw
  store float %value, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

define internal void @flash_ordered_gate_body(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order, i32 %kind, i32 %bytes) alwaysinline {
  %desc = call i32 @flash_pair_slots(ptr addrspace(1) %order)
  %skip = icmp eq i32 %desc, 0
  br i1 %skip, label %done, label %active
active:
  %xid = call i32 @llvm.amdgcn.workgroup.id.x()
  %yid = call i32 @llvm.amdgcn.workgroup.id.y()
  %lo = and i32 %desc, 65535
  %slot = sub i32 %lo, 1
  %hi = lshr i32 %desc, 16
  %paired = icmp ne i32 %hi, 0
  %base = mul i32 %slot, 640
  %block = shl i32 %yid, 6
  %low = and i32 %xid, 63
  %r = or i32 %block, %low
  %flat = add i32 %base, %r
  br i1 %paired, label %pair, label %single
single:
  %token = udiv i32 %flat, 7040
  %row = urem i32 %flat, 7040
  call void @flash_next_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %kind, i32 %bytes, i32 %token, i32 %row)
  br label %done
pair:
  %slot2 = sub i32 %hi, 1
  %base2 = mul i32 %slot2, 640
  %flat2 = add i32 %base2, %r
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %t = udiv i32 %slot, 11
  %extra = mul i32 %t, 22
  %idx = add i32 %slot, %extra
  %tp = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %idx
  %w = load ptr addrspace(1), ptr addrspace(1) %tp
  %local = urem i32 %slot, 11
  %shared = icmp eq i32 %local, 10
  %stride = select i1 %shared, i32 2720, i32 %bytes
  %offset = mul i32 %r, %stride
  %ut = getelementptr ptr addrspace(1), ptr addrspace(1) %tp, i32 11
  %ub = load ptr addrspace(1), ptr addrspace(1) %ut
  %g = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %u = getelementptr i8, ptr addrspace(1) %ub, i32 %offset
  %t2 = udiv i32 %slot2, 11
  %dt = sub i32 %t2, %t
  %dist = mul i32 %dt, 2560
  %start = mul i32 %t, 2560
  %in = getelementptr float, ptr addrspace(1) %x, i32 %start
  br i1 %shared, label %q8, label %routed
q8:
  %a = call <2 x float> @two_swiglu(ptr addrspace(1) %g, ptr addrspace(1) %u, ptr addrspace(1) %in, i32 8, i32 %lane, i32 %dist, i32 10)
  br label %join
routed:
  %b = call <2 x float> @two_swiglu(ptr addrspace(1) %g, ptr addrspace(1) %u, ptr addrspace(1) %in, i32 %kind, i32 %lane, i32 %dist, i32 10)
  br label %join
join:
  %both = phi <2 x float> [%a,%q8],[%b,%routed]
  %v = extractelement <2 x float> %both, i32 0
  %v2 = extractelement <2 x float> %both, i32 1
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %put, label %done
put:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %flat
  %dst2 = getelementptr float, ptr addrspace(1) %out, i32 %flat2
  store float %v, ptr addrspace(1) %dst
  store float %v2, ptr addrspace(1) %dst2
  br label %done
done:
  ret void
}

define amdgpu_kernel void @flash_ordered_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order) #0 {
  call void @flash_ordered_gate_body(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order, i32 12, i32 1440)
  ret void
}

define amdgpu_kernel void @flash_ordered_gate_q5k(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order) #0 {
  call void @flash_ordered_gate_body(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order, i32 13, i32 1760)
  ret void
}

define amdgpu_kernel void @flash_next_down_51(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out) #0 {
  %token = call i32 @llvm.amdgcn.workgroup.id.y()
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  call void @flash_next_down_51_body(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %token, i32 %row)
  ret void
}

; Each half-wave owns one output row. Compute columns 0..15 and
; 16..31 separately, then perform the original XOR-16 add locally.
; A matched slot shares the decoded weights of all twenty blocks.
!8110 = distinct !{!8110, !8111}
!8111 = !{!"llvm.loop.unroll.count", i32 10}

define internal float @flash_sum16(float %lo, float %hi, i32 %lane) alwaysinline {
  %a = fadd float %lo, %hi
  %b = call float @add_peer(float %a, i32 %lane, i32 8)
  %c = call float @add_peer(float %b, i32 %lane, i32 4)
  %d = call float @add_peer(float %c, i32 %lane, i32 2)
  %e = call float @add_peer(float %d, i32 %lane, i32 1)
  ret float %e
}

define internal void @flash_down_rows(ptr addrspace(1) %weights, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %slot, i32 %slot2, i32 %row, i32 %lane, i32 %kind, i1 %pair) alwaysinline {
entry:
  %sub = and i32 %lane, 15
  %upper = add i32 %sub, 16
  %start = mul i32 %slot, 640
  %start2 = mul i32 %slot2, 640
  %in1 = getelementptr float, ptr addrspace(1) %x, i32 %start
  %in2 = getelementptr float, ptr addrspace(1) %x, i32 %start2
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%j,%loop]
  %a = phi float [0.0,%entry],[%nextA,%loop]
  %b = phi float [0.0,%entry],[%nextB,%loop]
  %c = phi float [0.0,%entry],[%nextC,%loop]
  %d = phi float [0.0,%entry],[%nextD,%loop]
  %nextA = call float @group(ptr addrspace(1) %weights, ptr addrspace(1) %in1, i32 0, i32 %sub, i32 %kind, i32 %i, float %a)
  %nextB = call float @group(ptr addrspace(1) %weights, ptr addrspace(1) %in1, i32 0, i32 %upper, i32 %kind, i32 %i, float %b)
  %nextC = call float @group(ptr addrspace(1) %weights, ptr addrspace(1) %in2, i32 0, i32 %sub, i32 %kind, i32 %i, float %c)
  %nextD = call float @group(ptr addrspace(1) %weights, ptr addrspace(1) %in2, i32 0, i32 %upper, i32 %kind, i32 %i, float %d)
  %j = add i32 %i, 1
  %more = icmp ult i32 %j, 20
  br i1 %more, label %loop, label %join, !llvm.loop !8110
join:
  %v = call float @flash_sum16(float %nextA, float %nextB, i32 %lane)
  %v2 = call float @flash_sum16(float %nextC, float %nextD, i32 %lane)
  %first = icmp eq i32 %sub, 0
  br i1 %first, label %put, label %done
put:
  %base = mul i32 %slot, 2560
  %index = add i32 %base, %row
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %index
  store float %v, ptr addrspace(1) %dst
  br i1 %pair, label %second, label %done
second:
  %base2 = mul i32 %slot2, 2560
  %index2 = add i32 %base2, %row
  %dst2 = getelementptr float, ptr addrspace(1) %out, i32 %index2
  store float %v2, ptr addrspace(1) %dst2
  br label %done
done:
  ret void
}

define amdgpu_kernel void @flash_ordered_down_51x2(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %order) #0 {
entry:
  %desc = call i32 @flash_pair_slots(ptr addrspace(1) %order)
  %skip = icmp eq i32 %desc, 0
  br i1 %skip, label %done, label %active
active:
  %xid = call i32 @llvm.amdgcn.workgroup.id.x()
  %yid = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %lo = and i32 %desc, 65535
  %slot = sub i32 %lo, 1
  %hi = lshr i32 %desc, 16
  %paired = icmp ne i32 %hi, 0
  %slot2 = sub i32 %hi, 1
  %block = shl i32 %yid, 6
  %low = and i32 %xid, 63
  %wave = or i32 %block, %low
  %base = mul i32 %wave, 2
  %minor = udiv i32 %lane, 16
  %r = add i32 %base, %minor
  %t = udiv i32 %slot, 11
  %extra = mul i32 %t, 22
  %idx = add i32 %slot, %extra
  %tp = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i32 %idx
  %w = load ptr addrspace(1), ptr addrspace(1) %tp
  %local = urem i32 %slot, 11
  %shared = icmp eq i32 %local, 10
  %stride = select i1 %shared, i32 680, i32 480
  %offset = mul i32 %r, %stride
  %weights = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  br i1 %shared, label %q8, label %q7
q8:
  br i1 %paired, label %pair8, label %one8
one8:
  call void @flash_down_rows(ptr addrspace(1) %weights, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %slot, i32 %slot, i32 %r, i32 %lane, i32 8, i1 false)
  br label %done
pair8:
  call void @flash_down_rows(ptr addrspace(1) %weights, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %slot, i32 %slot2, i32 %r, i32 %lane, i32 8, i1 true)
  br label %done
q7:
  br i1 %paired, label %pair7, label %one7
one7:
  call void @flash_down_rows(ptr addrspace(1) %weights, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %slot, i32 %slot, i32 %r, i32 %lane, i32 7, i1 false)
  br label %done
pair7:
  call void @flash_down_rows(ptr addrspace(1) %weights, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %slot, i32 %slot2, i32 %r, i32 %lane, i32 7, i1 true)
  br label %done
done:
  ret void
}

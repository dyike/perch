declare i32 @llvm.amdgcn.workgroup.id.z()
; Each half-wave quantizes 16 activations. Two separate arrays keep
; the four packed i32 words aligned and the scale / sum pair adjacent.
declare i32 @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1)
declare float @llvm.rint.f32(float)
define internal float @max_peer(float %s, i32 %lane, i32 %mask) alwaysinline {
  %peer = xor i32 %lane, %mask
  %addr = shl i32 %peer, 2
  %bits = bitcast float %s to i32
  %other = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %bits)
  %val = bitcast i32 %other to float
  %peak = call float @llvm.maxnum.f32(float %s, float %val)
  ret float %peak
}

define amdgpu_kernel void @pack_x8(ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %stats) #0 {
  %i = call i32 @feature()
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %xp
  call void @pack_value(float %v, i32 %i, ptr addrspace(1) %out, ptr addrspace(1) %stats)
  ret void
}

; Down consumes only quantized activations. Keep the float product in registers.
define amdgpu_kernel void @pack_swiglu(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %out, ptr addrspace(1) %stats) #0 {
  %i = call i32 @feature()
  %v = call float @swiglu_value(ptr addrspace(1) %gate, ptr addrspace(1) %up, i32 %i)
  call void @pack_value(float %v, i32 %i, ptr addrspace(1) %out, ptr addrspace(1) %stats)
  ret void
}

define internal void @pack_value(float %v, i32 %i, ptr addrspace(1) %out, ptr addrspace(1) %stats) alwaysinline {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %mag = call float @llvm.fabs.f32(float %v)
  %a = call float @max_peer(float %mag, i32 %lane, i32 8)
  %b = call float @max_peer(float %a, i32 %lane, i32 4)
  %c = call float @max_peer(float %b, i32 %lane, i32 2)
  %peak = call float @max_peer(float %c, i32 %lane, i32 1)
  %zero = fcmp oeq float %peak, 0.0
  %safe = select i1 %zero, float 1.0, float %peak
  %scale = fdiv arcp float %peak, 127.0
  %unit = fdiv arcp float %v, %safe
  %norm = fmul float %unit, 127.0
  %q = call float @llvm.rint.f32(float %norm)
  %byte = fptosi float %q to i8
  %dst = getelementptr i8, ptr addrspace(1) %out, i32 %i
  store i8 %byte, ptr addrspace(1) %dst
  %s0 = call float @add_peer(float %q, i32 %lane, i32 8)
  %s1 = call float @add_peer(float %s0, i32 %lane, i32 4)
  %s2 = call float @add_peer(float %s1, i32 %lane, i32 2)
  %sum = call float @add_peer(float %s2, i32 %lane, i32 1)
  %l = and i32 %lane, 15
  %leader = icmp eq i32 %l, 0
  br i1 %leader, label %write, label %done
write:
  %k = lshr i32 %i, 4
  %p = getelementptr <2 x float>, ptr addrspace(1) %stats, i32 %k
  %v0 = insertelement <2 x float> poison, float %scale, i32 0
  %pair = insertelement <2 x float> %v0, float %sum, i32 1
  store <2 x float> %pair, ptr addrspace(1) %p
  br label %done
done:
  ret void
}

; A lane consumes 16 adjacent GGUF values, two K blocks per wave.
; Q4/Q5 use a subtracted minimum; Q6 unsigned codes have zero point 32.
define internal float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx, <4 x i32> %w, float %scale, float %bias, float %acc) alwaysinline {
  %xp = getelementptr <4 x i32>, ptr addrspace(1) %x, i32 %idx
  %sp = getelementptr <2 x float>, ptr addrspace(1) %stats, i32 %idx
  %u = load <4 x i32>, ptr addrspace(1) %xp, align 16
  %pair = load <2 x float>, ptr addrspace(1) %sp
  %d = extractelement <2 x float> %pair, i32 0
  %sum = extractelement <2 x float> %pair, i32 1
  %u0 = extractelement <4 x i32> %u, i32 0
  %w0 = extractelement <4 x i32> %w, i32 0
  %v0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %u0, i1 true, i32 %w0, i32 0, i1 false)
  %u1 = extractelement <4 x i32> %u, i32 1
  %w1 = extractelement <4 x i32> %w, i32 1
  %v1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %u1, i1 true, i32 %w1, i32 %v0, i1 false)
  %u2 = extractelement <4 x i32> %u, i32 2
  %w2 = extractelement <4 x i32> %w, i32 2
  %v2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %u2, i1 true, i32 %w2, i32 %v1, i1 false)
  %u3 = extractelement <4 x i32> %u, i32 3
  %w3 = extractelement <4 x i32> %w, i32 3
  %v3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %u3, i1 true, i32 %w3, i32 %v2, i1 false)
  %f = sitofp i32 %v3 to float
  %prod = fmul contract float %scale, %f
  %sub = fmul contract float %bias, %sum
  %diff = fsub contract float %prod, %sub
  %scaled = fmul contract float %d, %diff
  %result = fadd contract float %acc, %scaled
  ret float %result
}

; For each XOR pair, the lower lane sums a, the upper lane sums b.
; This halves the number of independent partials at each exchange.
define internal float @pair_sum(float %a, float %b, i1 %upper, i32 %mask) alwaysinline {
  %keep = select i1 %upper, float %b, float %a
  %send = select i1 %upper, float %a, float %b
  %recv = call float @xor_peer(float %send, i32 %mask)
  %sum = fadd float %keep, %recv
  ret float %sum
}

define internal float @route_dot(ptr addrspace(1) %table, ptr addrspace(1) %x, i32 %cols, i32 %stride, i32 %shift, ptr addrspace(1) %stats, i32 %kind, i32 %width, i32 %r) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %desc = getelementptr <4 x i64>, ptr addrspace(1) %table, i32 %tile
  %w = load ptr addrspace(1), ptr addrspace(1) %desc
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %pp = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %slots = load <4 x i16>, ptr addrspace(1) %pp
  %u0 = extractelement <4 x i16> %slots, i32 0
  %t0 = zext i16 %u0 to i32
  %u1 = extractelement <4 x i16> %slots, i32 1
  %t1 = zext i16 %u1 to i32
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %t0)
  %u2 = extractelement <4 x i16> %slots, i32 2
  %t2 = zext i16 %u2 to i32
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %t0)
  %u3 = extractelement <4 x i16> %slots, i32 3
  %t3 = zext i16 %u3 to i32
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %t0)
  %pp2 = getelementptr i64, ptr addrspace(1) %desc, i32 2
  %extra = load <4 x i16>, ptr addrspace(1) %pp2
  %u4 = extractelement <4 x i16> %extra, i32 0
  %t4 = zext i16 %u4 to i32
  %k4 = call i32 @llvm.umin.i32(i32 %t4, i32 %t0)
  %u5 = extractelement <4 x i16> %extra, i32 1
  %t5 = zext i16 %u5 to i32
  %k5 = call i32 @llvm.umin.i32(i32 %t5, i32 %t0)
  %u6 = extractelement <4 x i16> %extra, i32 2
  %t6 = zext i16 %u6 to i32
  %k6 = call i32 @llvm.umin.i32(i32 %t6, i32 %t0)
  %u7 = extractelement <4 x i16> %extra, i32 3
  %t7 = zext i16 %u7 to i32
  %k7 = call i32 @llvm.umin.i32(i32 %t7, i32 %t0)
  %slot0 = lshr i32 %t0, %shift
  %o0 = mul i32 %slot0, %cols
  %slot1 = lshr i32 %k1, %shift
  %o1 = mul i32 %slot1, %cols
  %slot2 = lshr i32 %k2, %shift
  %o2 = mul i32 %slot2, %cols
  %slot3 = lshr i32 %k3, %shift
  %o3 = mul i32 %slot3, %cols

  %slot4 = lshr i32 %k4, %shift
  %o4 = mul i32 %slot4, %cols
  %slot5 = lshr i32 %k5, %shift
  %o5 = mul i32 %slot5, %cols
  %slot6 = lshr i32 %k6, %shift
  %o6 = mul i32 %slot6, %cols
  %slot7 = lshr i32 %k7, %shift
  %o7 = mul i32 %slot7, %cols
  %g0 = lshr i32 %lane, 1
  %g = and i32 %g0, 7
  %half = and i32 %lane, 1
  %lh = shl i32 %half, 4
  %six = icmp eq i32 %kind, 14
  %five = icmp eq i32 %kind, 13
  %blocksize = select i1 %five, i32 176, i32 144
  %bs = select i1 %six, i32 210, i32 %blocksize
  %step = shl i32 %bs, 1
  %block = lshr i32 %lane, 4
  %bo = mul i32 %block, %bs
  %start = getelementptr i8, ptr addrspace(1) %base, i32 %bo
  %loops = lshr i32 %cols, 9
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%compute]
  %acc0 = phi float [0.0,%entry],[%sum0,%compute]
  %acc1 = phi float [0.0,%entry],[%sum1,%compute]
  %acc2 = phi float [0.0,%entry],[%sum2,%compute]
  %acc3 = phi float [0.0,%entry],[%sum3,%compute]
  %acc4 = phi float [0.0,%entry],[%sum4,%compute]
  %acc5 = phi float [0.0,%entry],[%sum5,%compute]
  %acc6 = phi float [0.0,%entry],[%sum6,%compute]
  %acc7 = phi float [0.0,%entry],[%sum7,%compute]
  %off = mul i32 %i, %step
  %p = getelementptr i8, ptr addrspace(1) %start, i32 %off
  br i1 %six, label %q6, label %q45
q6:
  %d6 = call float @scale(ptr addrspace(1) %p, i32 208)
  %subgroup = and i32 %lane, 15
  %si = add i32 %subgroup, 192
  %sp = getelementptr i8, ptr addrspace(1) %p, i32 %si
  %sv = load i8, ptr addrspace(1) %sp
  %sf = sitofp i8 %sv to float
  %ds6 = fmul float %sf, %d6
  %bias6 = fmul float %ds6, 32.0
  %h = lshr i32 %g, 2
  %a = shl i32 %h, 6
  %odd = and i32 %g, 1
  %c = shl i32 %odd, 5
  %ac = add i32 %a, %c
  %li = add i32 %ac, %lh
  %lp = getelementptr i8, ptr addrspace(1) %p, i32 %li
  %low = load <4 x i32>, ptr addrspace(1) %lp, align 2
  %h0 = shl i32 %h, 5
  %h1 = add i32 %h0, 128
  %hi = add i32 %h1, %lh
  %hp = getelementptr i8, ptr addrspace(1) %p, i32 %hi
  %high = load <4 x i32>, ptr addrspace(1) %hp, align 2
  %twice = shl i32 %g, 1
  %ls6 = and i32 %twice, 4
  %hs6 = and i32 %twice, 6
  %sl60 = insertelement <4 x i32> poison, i32 %ls6, i32 0
  %sl6 = shufflevector <4 x i32> %sl60, <4 x i32> poison, <4 x i32> zeroinitializer
  %sh60 = insertelement <4 x i32> poison, i32 %hs6, i32 0
  %sh6 = shufflevector <4 x i32> %sh60, <4 x i32> poison, <4 x i32> zeroinitializer
  %l6 = lshr <4 x i32> %low, %sl6
  %lbits = and <4 x i32> %l6, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %h6 = lshr <4 x i32> %high, %sh6
  %hbits = and <4 x i32> %h6, <i32 50529027, i32 50529027, i32 50529027, i32 50529027>
  %top = shl <4 x i32> %hbits, <i32 4, i32 4, i32 4, i32 4>
  %q6v = or <4 x i32> %lbits, %top
  br label %compute
q45:
  %d = call float @scale(ptr addrspace(1) %p, i32 0)
  %dm = call float @scale(ptr addrspace(1) %p, i32 2)
  %j = and i32 %g, 3
  %ja = add i32 %j, 4
  %jb = add i32 %j, 8
  %jc = add i32 %j, 12
  %sa = call i32 @byte(ptr addrspace(1) %p, i32 %ja)
  %sb = call i32 @byte(ptr addrspace(1) %p, i32 %jb)
  %sc = call i32 @byte(ptr addrspace(1) %p, i32 %jc)
  %s0 = and i32 %sa, 63
  %m0 = and i32 %sb, 63
  %s1 = lshr i32 %sa, 6
  %m1 = lshr i32 %sb, 6
  %s2 = shl i32 %s1, 4
  %m2 = shl i32 %m1, 4
  %s3 = and i32 %sc, 15
  %m3 = lshr i32 %sc, 4
  %s4 = or i32 %s2, %s3
  %m4 = or i32 %m2, %m3
  %first = icmp ult i32 %g, 4
  %su = select i1 %first, i32 %s0, i32 %s4
  %mu = select i1 %first, i32 %m0, i32 %m4
  %s = uitofp i32 %su to float
  %m = uitofp i32 %mu to float
  %pair = lshr i32 %g, 1
  %pg = shl i32 %pair, 5

  %idx = add i32 %pg, %lh
  %qs = select i1 %five, i32 48, i32 16
  %idx2 = add i32 %idx, %qs
  %qp = getelementptr i8, ptr addrspace(1) %p, i32 %idx2
  %bits = load <4 x i32>, ptr addrspace(1) %qp, align 16
  %o = and i32 %g, 1
  %ls = shl i32 %o, 2
  %sl0 = insertelement <4 x i32> poison, i32 %ls, i32 0
  %sl = shufflevector <4 x i32> %sl0, <4 x i32> poison, <4 x i32> zeroinitializer
  %lb = lshr <4 x i32> %bits, %sl
  %ln = and <4 x i32> %lb, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %hbidx = add i32 %lh, 16
  %fp = getelementptr i8, ptr addrspace(1) %p, i32 %hbidx
  %flags = load <4 x i32>, ptr addrspace(1) %fp, align 16
  %sh0 = insertelement <4 x i32> poison, i32 %g, i32 0
  %sh = shufflevector <4 x i32> %sh0, <4 x i32> poison, <4 x i32> zeroinitializer
  %fl = lshr <4 x i32> %flags, %sh
  %flag = and <4 x i32> %fl, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %bit = shl <4 x i32> %flag, <i32 4, i32 4, i32 4, i32 4>
  %bit5 = select i1 %five, <4 x i32> %bit, <4 x i32> zeroinitializer
  %raw = or <4 x i32> %ln, %bit5
  %ds = fmul float %d, %s
  %bias = fmul float %dm, %m
  br label %compute
compute:
  %factor = phi float [%ds,%q45],[%ds6,%q6]
  %adj = phi float [%bias,%q45],[%bias6,%q6]
  %codes = phi <4 x i32> [%raw,%q45],[%q6v,%q6]
  %group = shl i32 %i, 5
  %col = add i32 %group, %lane
  %off0 = lshr i32 %o0, 4
  %idx0x = add i32 %off0, %col
  %sum0 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx0x, <4 x i32> %codes, float %factor, float %adj, float %acc0)
  %off1 = lshr i32 %o1, 4
  %idx1x = add i32 %off1, %col
  %sum1 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx1x, <4 x i32> %codes, float %factor, float %adj, float %acc1)
  %off2 = lshr i32 %o2, 4
  %idx2x = add i32 %off2, %col
  %sum2 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx2x, <4 x i32> %codes, float %factor, float %adj, float %acc2)
  %off3 = lshr i32 %o3, 4
  %idx3x = add i32 %off3, %col
  %sum3 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx3x, <4 x i32> %codes, float %factor, float %adj, float %acc3)
  %off4 = lshr i32 %o4, 4
  %idx4x = add i32 %off4, %col
  %sum4 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx4x, <4 x i32> %codes, float %factor, float %adj, float %acc4)
  %off5 = lshr i32 %o5, 4
  %idx5x = add i32 %off5, %col
  %sum5 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx5x, <4 x i32> %codes, float %factor, float %adj, float %acc5)
  %off6 = lshr i32 %o6, 4
  %idx6x = add i32 %off6, %col
  %sum6 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx6x, <4 x i32> %codes, float %factor, float %adj, float %acc6)
  %off7 = lshr i32 %o7, 4
  %idx7x = add i32 %off7, %col
  %sum7 = call float @intdot(ptr addrspace(1) %x, ptr addrspace(1) %stats, i32 %idx7x, <4 x i32> %codes, float %factor, float %adj, float %acc7)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %loops
  br i1 %more, label %loop, label %finish, !llvm.loop !40
finish:
  %full = icmp eq i32 %width, 8
  %mask16 = and i32 %lane, 16
  %hi16 = icmp ne i32 %mask16, 0
  %mask8 = and i32 %lane, 8
  %hi8 = icmp ne i32 %mask8, 0
  %mask4 = and i32 %lane, 4
  %hi4 = icmp ne i32 %mask4, 0
  br i1 %full, label %eight, label %smaller
eight:
  %a0 = call float @pair_sum(float %sum0, float %sum4, i1 %hi16, i32 16)
  %a1 = call float @pair_sum(float %sum1, float %sum5, i1 %hi16, i32 16)
  %a2 = call float @pair_sum(float %sum2, float %sum6, i1 %hi16, i32 16)
  %a3 = call float @pair_sum(float %sum3, float %sum7, i1 %hi16, i32 16)
  %b0 = call float @pair_sum(float %a0, float %a2, i1 %hi8, i32 8)
  %b1 = call float @pair_sum(float %a1, float %a3, i1 %hi8, i32 8)
  %eightSum = call float @pair_sum(float %b0, float %b1, i1 %hi4, i32 4)
  br label %last
smaller:
  %four = icmp eq i32 %width, 4
  br i1 %four, label %quad, label %short
quad:
  %c0 = call float @pair_sum(float %sum0, float %sum2, i1 %hi16, i32 16)
  %c1 = call float @pair_sum(float %sum1, float %sum3, i1 %hi16, i32 16)
  %fourSum = call float @pair_sum(float %c0, float %c1, i1 %hi8, i32 8)
  br label %fourLeft
short:
  %two = icmp eq i32 %width, 2
  %other = select i1 %two, float %sum1, float %sum0
  %d0 = call float @pair_sum(float %sum0, float %other, i1 %hi16, i32 16)
  %shortSum = call float @add_peer(float %d0, i32 %lane, i32 8)
  br label %fourLeft
fourLeft:
  %partial = phi float [%fourSum,%quad],[%shortSum,%short]
  %smallSum = call float @add_peer(float %partial, i32 %lane, i32 4)
  br label %last
last:
  %result = phi float [%smallSum,%fourLeft],[%eightSum,%eight]
  %reduce2 = call float @add_peer(float %result, i32 %lane, i32 2)
  ret float %reduce2
}

; A wave covers 512 columns per iteration. Fully unroll the four Gate/Up
; iterations so adjacent rows can reuse activation loads. Down has only one.
!40 = distinct !{!40, !50}
!50 = !{!"llvm.loop.unroll.count", i32 4}

; Each wave keeps the same input slots for multiple output rows.
; Gate and Up span two stripes of 128 waves. Down uses one stripe.
; The high bits of the lane select the slot. The last XOR exchange
; leaves an adjacent pair of lanes to store two consecutive output rows.
define internal void @route_rows(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind, i32 %width) alwaysinline {
entry:
  %xgroup = call i32 @llvm.amdgcn.workgroup.id.x()
  %stripe = call i32 @llvm.amdgcn.workgroup.id.z()
  %offset = shl i32 %stripe, 7
  %group = add i32 %offset, %xgroup
  %down = icmp eq i32 %cols, 512
  %batch = select i1 %down, i32 8, i32 2
  %base = mul i32 %group, %batch
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %desc = getelementptr <4 x i64>, ptr addrspace(1) %table, i32 %tile
  %stepOut = udiv i32 32, %width
  %index = udiv i32 %lane, %stepOut
  %offOut = urem i32 %lane, %stepOut
  %leader = icmp ult i32 %offOut, 2
  %slots = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %ptr = getelementptr i16, ptr addrspace(1) %slots, i32 %index
  %id = load i16, ptr addrspace(1) %ptr
  %slot = zext i16 %id to i32
  %valid = icmp ult i32 %slot, %n
  %write = and i1 %valid, %leader
  %yo = mul i32 %slot, %rows
  %b1 = and i32 %lane, 1
  %hi1 = icmp ne i32 %b1, 0
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%advance]
  %r = add i32 %base, %i
  %s0 = call float @route_dot(ptr addrspace(1) %table, ptr addrspace(1) %x, i32 %cols, i32 %stride, i32 %shift, ptr addrspace(1) %stats, i32 %kind, i32 %width, i32 %r)
  %r1 = add i32 %r, 1
  %s1 = call float @route_dot(ptr addrspace(1) %table, ptr addrspace(1) %x, i32 %cols, i32 %stride, i32 %shift, ptr addrspace(1) %stats, i32 %kind, i32 %width, i32 %r1)
  %value = call float @pair_sum(float %s0, float %s1, i1 %hi1, i32 1)
  br i1 %write, label %store, label %advance
store:
  %dst = add i32 %yo, %r
  %row = add i32 %dst, %offOut
  %yp = getelementptr float, ptr addrspace(1) %y, i32 %row
  store float %value, ptr addrspace(1) %yp
  br label %advance
advance:
  %next = add i32 %i, 2
  %more = icmp ult i32 %next, %batch
  br i1 %more, label %loop, label %done, !llvm.loop !60
done:
  ret void
}
!60 = distinct !{!60, !61}
!61 = !{!"llvm.loop.unroll.full"}

define internal void @dot_width(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind) alwaysinline {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %desc = getelementptr <4 x i64>, ptr addrspace(1) %table, i32 %tile
  %p = getelementptr i16, ptr addrspace(1) %desc, i32 5
  %s = load i16, ptr addrspace(1) %p
  %one = icmp eq i16 %s, -1
  br i1 %one, label %single, label %check
check:
  %p2 = getelementptr i16, ptr addrspace(1) %desc, i32 6
  %s2 = load i16, ptr addrspace(1) %p2
  %two = icmp eq i16 %s2, -1
  br i1 %two, label %pair, label %multi
single:
  call void @route_rows(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind, i32 1)
  ret void
pair:
  call void @route_rows(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind, i32 2)
  ret void
multi:
  %pp = getelementptr i64, ptr addrspace(1) %desc, i32 2
  %s4 = load i16, ptr addrspace(1) %pp
  %short = icmp eq i16 %s4, -1
  br i1 %short, label %small, label %wide
small:
  call void @route_rows(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind, i32 4)
  ret void
wide:
  call void @route_rows(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i32 %kind, i32 8)
  ret void
}

define amdgpu_kernel void @dot_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @dot_width(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 %stride, i32 %rows, i32 3, i32 %n, ptr addrspace(1) %stats, i32 12)
  ret void
}

define amdgpu_kernel void @dot_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @dot_width(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 %stride, i32 %rows, i32 3, i32 %n, ptr addrspace(1) %stats, i32 13)
  ret void
}

define amdgpu_kernel void @dot_13_down(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @dot_width(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 512, i32 %stride, i32 %rows, i32 0, i32 %n, ptr addrspace(1) %stats, i32 13)
  ret void
}

define amdgpu_kernel void @dot_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @dot_width(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 512, i32 %stride, i32 %rows, i32 0, i32 %n, ptr addrspace(1) %stats, i32 14)
  ret void
}

; Diagnostic: apply Q8_1 activation rounding but leave accumulation unchanged.
declare float @llvm.round.f32(float)
define amdgpu_kernel void @probe_q8(ptr addrspace(1) %src, ptr addrspace(1) %dst, i64 %cols, i64 %pitch) #0 {
  call void @probe_quant(ptr addrspace(1) %src, ptr addrspace(1) %dst, i64 %cols, i64 %pitch, i1 false)
  ret void
}

define amdgpu_kernel void @probe_pack8(ptr addrspace(1) %src, ptr addrspace(1) %dst, i64 %cols, i64 %pitch) #0 {
  call void @probe_quant(ptr addrspace(1) %src, ptr addrspace(1) %dst, i64 %cols, i64 %pitch, i1 true)
  ret void
}

define internal void @probe_quant(ptr addrspace(1) %src, ptr addrspace(1) %dst, i64 %cols, i64 %pitch, i1 %packed) alwaysinline {
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %c = trunc i64 %cols to i32
  %p = trunc i64 %pitch to i32
  %row = udiv i32 %i, %c
  %pad = sub i32 %p, %c
  %skip = mul i32 %row, %pad
  %j = add i32 %i, %skip
  %xp = getelementptr float, ptr addrspace(1) %src, i32 %j
  %x = load float, ptr addrspace(1) %xp
  %m = call float @llvm.fabs.f32(float %x)
  %a = call float @max_peer(float %m, i32 %lane, i32 16)
  %b = call float @max_peer(float %a, i32 %lane, i32 8)
  %e = call float @max_peer(float %b, i32 %lane, i32 4)
  %f = call float @max_peer(float %e, i32 %lane, i32 2)
  %peak = call float @max_peer(float %f, i32 %lane, i32 1)
  %scale = fdiv float %peak, 127.0
  %zero = fcmp oeq float %scale, 0.0
  %safe = select i1 %zero, float 1.0, float %scale
  %unit = fdiv float %x, %safe
  %q = call float @llvm.round.f32(float %unit)
  %h = fptrunc float %scale to half
  br i1 %packed, label %codes, label %restore
codes:
  ; 32 signed bytes and a half scale. Pad to 36 for aligned dword loads.
  %block = call i32 @llvm.amdgcn.workgroup.id.x()
  %offset = mul i32 %block, 36
  %base = getelementptr i8, ptr addrspace(1) %dst, i32 %offset
  %byte = fptosi float %q to i8
  %bp = getelementptr i8, ptr addrspace(1) %base, i32 %lane
  store i8 %byte, ptr addrspace(1) %bp
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %factor, label %done
factor:
  %sp = getelementptr i8, ptr addrspace(1) %base, i32 32
  store half %h, ptr addrspace(1) %sp
  br label %done
done:
  ret void
restore:
  %d = fpext half %h to float
  %y = fmul float %q, %d
  %yp = getelementptr float, ptr addrspace(1) %dst, i32 %j
  store float %y, ptr addrspace(1) %yp
  ret void
}

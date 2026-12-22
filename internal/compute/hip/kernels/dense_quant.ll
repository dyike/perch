; Read one 32-element group from a dense GGUF row. The format and short
; batch width are constants after inlining. Existing formats use @unpack.
define internal float @dense_unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i) alwaysinline {
entry:
  %block = lshr i32 %i, 3
  %group = and i32 %i, 7
  %half_lane = lshr i32 %lane, 4
  %shift4 = shl i32 %half_lane, 2
  switch i32 %kind, label %other [i32 11, label %q3 i32 20, label %nl i32 23, label %xs]
other:
  %plain = call float @unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i)
  ret float %plain
q3:
  ; 32 sign masks, 64 bytes of low pairs, 16 packed scales and one half.
  %pos = mul i32 %block, 110
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %pos
  %d = call float @scale(ptr addrspace(1) %p, i32 108)
  %signs = call i32 @byte(ptr addrspace(1) %p, i32 %lane)
  %sign = lshr i32 %signs, %group
  %positive = and i32 %sign, 1
  %bit = shl i32 %positive, 2
  %upper = and i32 %group, 4
  %bank = shl i32 %upper, 3
  %idx = add i32 %bank, %lane
  %qi = add i32 %idx, 32
  %pairs = call i32 @byte(ptr addrspace(1) %p, i32 %qi)
  %twice = shl i32 %group, 1
  %s2 = and i32 %twice, 6
  %pair = lshr i32 %pairs, %s2
  %low = and i32 %pair, 3
  %raw = or i32 %low, %bit
  %signed = sub i32 %raw, 4
  %si = or i32 %twice, %half_lane
  %sl = and i32 %si, 7
  %sh = and i32 %si, 3
  %il = add i32 %sl, 96
  %ih = add i32 %sh, 104
  %lo = call i32 @byte(ptr addrspace(1) %p, i32 %il)
  %hi = call i32 @byte(ptr addrspace(1) %p, i32 %ih)
  %ls = lshr i32 %lo, %upper
  %hs = and i32 %group, 6
  %high = lshr i32 %hi, %hs
  %a = and i32 %ls, 15
  %b = and i32 %high, 3
  %c = shl i32 %b, 4
  %u = or i32 %a, %c
  %s = sub i32 %u, 32
  %sf = sitofp i32 %s to float
  %qf = sitofp i32 %signed to float
  %ds = fmul float %d, %sf
  %w = fmul float %ds, %qf
  ret float %w
nl:
  %no = mul i32 %i, 18
  %np = getelementptr i8, ptr addrspace(1) %base, i32 %no
  %nd = call float @scale(ptr addrspace(1) %np, i32 0)
  %nq = getelementptr i8, ptr addrspace(1) %np, i32 2
  br label %iq
xs:
  %xo = mul i32 %block, 136
  %xp = getelementptr i8, ptr addrspace(1) %base, i32 %xo
  %xd = call float @scale(ptr addrspace(1) %xp, i32 0)
  %hp = getelementptr i8, ptr addrspace(1) %xp, i32 2
  %h16 = load i16, ptr addrspace(1) %hp, align 2
  %h = zext i16 %h16 to i32
  %shift = shl i32 %group, 1
  %ht = lshr i32 %h, %shift
  %hb = and i32 %ht, 3
  %hu = shl i32 %hb, 4
  %li = lshr i32 %group, 1
  %lp = add i32 %li, 4
  %l = call i32 @byte(ptr addrspace(1) %xp, i32 %lp)
  %odd = and i32 %group, 1
  %lshift = shl i32 %odd, 2
  %lt = lshr i32 %l, %lshift
  %lb = and i32 %lt, 15
  %xu = or i32 %hu, %lb
  %xsigned = sub i32 %xu, 32
  %xf = sitofp i32 %xsigned to float
  %xscale = fmul float %xd, %xf
  %xoff = shl i32 %group, 4
  %xidx = add i32 %xoff, 8
  %xq = getelementptr i8, ptr addrspace(1) %xp, i32 %xidx
  br label %iq
iq:
  %qs = phi ptr addrspace(1) [%nq,%nl],[%xq,%xs]
  %scale = phi float [%nd,%nl],[%xscale,%xs]
  %j = and i32 %lane, 15
  %packed = call i32 @byte(ptr addrspace(1) %qs, i32 %j)
  %code = lshr i32 %packed, %shift4
  ; Two eight-byte lookups in the signed IQ4 codebook, little endian:
  ; -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113.
  %sel = and i32 %code, 7
  %v0 = call i32 @llvm.amdgcn.perm(i32 -152379953, i32 -1079142271, i32 %sel)
  %v1 = call i32 @llvm.amdgcn.perm(i32 1901675829, i32 639175937, i32 %sel)
  %is_hi = and i32 %code, 8
  %first = icmp eq i32 %is_hi, 0
  %val = select i1 %first, i32 %v0, i32 %v1
  %v8 = trunc i32 %val to i8
  %vf = sitofp i8 %v8 to float
  %out = fmul float %vf, %scale
  ret float %out
}

define amdgpu_kernel void @dense_quant_11(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 11, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_20(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 20, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_23(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 23, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_11_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_11_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_11_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 3)
  ret void
}

define amdgpu_kernel void @dense_quant_20_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_20_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_20_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 3)
  ret void
}

define amdgpu_kernel void @dense_quant_23_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_23_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_23_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 3)
  ret void
}

; Four independent byte selectors share both halves of the IQ4 codebook.
; 0x07070707 selects within each half. Expand bit 3 to a byte mask.
define internal i32 @iq4_lookup4(i32 %bits) alwaysinline {
  %sel = and i32 %bits, 117901063
  %low = call i32 @llvm.amdgcn.perm(i32 -152379953, i32 -1079142271, i32 %sel)
  %high = call i32 @llvm.amdgcn.perm(i32 1901675829, i32 639175937, i32 %sel)
  %hi = lshr i32 %bits, 3
  %one = and i32 %hi, 16843009
  %mask = mul i32 %one, 255
  %diff = xor i32 %low, %high
  %masked = and i32 %mask, %diff
  %result = xor i32 %low, %masked
  ret i32 %result
}

define amdgpu_kernel void @dense_mv_xs(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @dense_iq4_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i1 true)
  ret void
}

define amdgpu_kernel void @dense_mv_nl(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @dense_iq4_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i1 false)
  ret void
}

; Eight groups per iteration, preserving the original FP32 FMA order.
define internal void @dense_iq4_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i1 %xs) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %blocks = lshr i32 %cols, 8
  %size = select i1 %xs, i32 136, i32 144
  %start = select i1 %xs, i32 8, i32 2
  %step = select i1 %xs, i32 32, i32 36
  %oddOffset = select i1 %xs, i32 0, i32 2
  %first = icmp ult i32 %lane, 16
  %pad = select i1 %first, i32 0, i32 %oddOffset
  %lo = add i32 %lane, %pad
  %idx = add i32 %lo, %start
  %step2 = shl i32 %step, 1
  %step3 = mul i32 %step, 3
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%compute]
  %acc = phi float [0.0,%entry],[%sum,%compute]
  %wo = mul nuw nsw i32 %i, %size
  %src = getelementptr i8, ptr addrspace(1) %base, i32 %wo
  %xo = shl nuw nsw i32 %i, 8
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xo
  ; Lanes 0..15 own even groups, lanes 16..31 own odd groups.
  %q = getelementptr i8, ptr addrspace(1) %src, i32 %idx
  %p0 = call i32 @byte(ptr addrspace(1) %q, i32 0)
  %u1 = call i32 @byte(ptr addrspace(1) %q, i32 %step)
  %b1 = shl i32 %u1, 8
  %p1 = or i32 %b1, %p0
  %u2 = call i32 @byte(ptr addrspace(1) %q, i32 %step2)
  %b2 = shl i32 %u2, 16
  %p2 = or i32 %b2, %p1
  %u3 = call i32 @byte(ptr addrspace(1) %q, i32 %step3)
  %b3 = shl i32 %u3, 24
  %p3 = or i32 %b3, %p2
  %peer = call i32 @llvm.amdgcn.permlanex16(i32 %p3, i32 %p3, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %even = select i1 %first, i32 %p3, i32 %peer
  %odd = select i1 %first, i32 %peer, i32 %p3
  %shift = select i1 %first, i32 0, i32 4
  %bitseven = lshr i32 %even, %shift
  %codeeven = call i32 @iq4_lookup4(i32 %bitseven)
  %bitsodd = lshr i32 %odd, %shift
  %codeodd = call i32 @iq4_lookup4(i32 %bitsodd)
  %ev = bitcast i32 %codeeven to <4 x i8>
  %od = bitcast i32 %codeodd to <4 x i8>
  %codes = shufflevector <4 x i8> %ev, <4 x i8> %od, <8 x i32> <i32 0,i32 4,i32 1,i32 5,i32 2,i32 6,i32 3,i32 7>
  %values = sitofp <8 x i8> %codes to <8 x float>
  br i1 %xs, label %shared, label %separate
shared:
  ; IQ4_XS packs eight signed six-bit scales behind one FP16 multiplier.
  %d = call float @scale(ptr addrspace(1) %src, i32 0)
  %hp = getelementptr i8, ptr addrspace(1) %src, i32 2
  %high = load i16, ptr addrspace(1) %hp, align 2
  %h = zext i16 %high to i32
  %lp = getelementptr i8, ptr addrspace(1) %src, i32 4
  %l = load i32, ptr addrspace(1) %lp, align 4
  %hv = insertelement <8 x i32> poison, i32 %h, i32 0
  %lv = insertelement <8 x i32> poison, i32 %l, i32 0
  %hi = shufflevector <8 x i32> %hv, <8 x i32> poison, <8 x i32> zeroinitializer
  %low = shufflevector <8 x i32> %lv, <8 x i32> poison, <8 x i32> zeroinitializer
  %hshift = lshr <8 x i32> %hi, <i32 0,i32 2,i32 4,i32 6,i32 8,i32 10,i32 12,i32 14>
  %lshift = lshr <8 x i32> %low, <i32 0,i32 4,i32 8,i32 12,i32 16,i32 20,i32 24,i32 28>
  %h2 = and <8 x i32> %hshift, splat (i32 3)
  %l4 = and <8 x i32> %lshift, splat (i32 15)
  %top = shl <8 x i32> %h2, splat (i32 4)
  %unsigned = or <8 x i32> %top, %l4
  %signed = sub <8 x i32> %unsigned, splat (i32 32)
  %scales = sitofp <8 x i32> %signed to <8 x float>
  %mult = call <8 x float> @broadcast8(float %d)
  %ds = fmul <8 x float> %mult, %scales
  br label %compute
separate:
  ; IQ4_NL uses one FP16 multiplier per 32 values.
  %d0 = call float @scale(ptr addrspace(1) %src, i32 0)
  %s0 = insertelement <8 x float> poison, float %d0, i32 0
  %d1 = call float @scale(ptr addrspace(1) %src, i32 18)
  %s1 = insertelement <8 x float> %s0, float %d1, i32 1
  %d2 = call float @scale(ptr addrspace(1) %src, i32 36)
  %s2 = insertelement <8 x float> %s1, float %d2, i32 2
  %d3 = call float @scale(ptr addrspace(1) %src, i32 54)
  %s3 = insertelement <8 x float> %s2, float %d3, i32 3
  %d4 = call float @scale(ptr addrspace(1) %src, i32 72)
  %s4 = insertelement <8 x float> %s3, float %d4, i32 4
  %d5 = call float @scale(ptr addrspace(1) %src, i32 90)
  %s5 = insertelement <8 x float> %s4, float %d5, i32 5
  %d6 = call float @scale(ptr addrspace(1) %src, i32 108)
  %s6 = insertelement <8 x float> %s5, float %d6, i32 6
  %d7 = call float @scale(ptr addrspace(1) %src, i32 126)
  %s7 = insertelement <8 x float> %s6, float %d7, i32 7
  br label %compute
compute:
  %scale = phi <8 x float> [%ds,%shared],[%s7,%separate]
  %w8 = fmul <8 x float> %scale, %values
  %sum = call float @mac8(ptr addrspace(1) %xp, i32 0, i32 %lane, <8 x float> %w8, float %acc)
  %next = add nuw nsw i32 %i, 1
  %more = icmp ult i32 %next, %blocks
  br i1 %more, label %loop, label %save, !llvm.loop !725
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 0, i32 1, i32 %lane, float %sum)
  ret void
}

; Dense direct projection with a uniform row base and 256-column tiles.
define amdgpu_kernel void @dense_mv_12(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @dense_k_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 12, i32 144)
  ret void
}

define amdgpu_kernel void @dense_mv_13(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @dense_k_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 13, i32 176)
  ret void
}

define amdgpu_kernel void @dense_mv_14(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @dense_k_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 14, i32 210)
  ret void
}

define internal void @dense_k_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %kind, i32 %size) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %blocks = lshr i32 %cols, 8
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %wo = mul nuw nsw i32 %i, %size
  %src = getelementptr i8, ptr addrspace(1) %base, i32 %wo
  %xo = shl nuw nsw i32 %i, 8
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xo
  %w8 = call <8 x float> @unpack_k_block(ptr addrspace(1) %src, i32 %lane, i32 %kind, i32 0)
  %sum = call float @mac8(ptr addrspace(1) %xp, i32 0, i32 %lane, <8 x float> %w8, float %acc)
  %next = add nuw nsw i32 %i, 1
  %more = icmp ult i32 %next, %blocks
  br i1 %more, label %loop, label %save, !llvm.loop !725
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 0, i32 1, i32 %lane, float %sum)
  ret void
}

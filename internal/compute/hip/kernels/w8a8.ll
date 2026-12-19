; Four 32-value groups per wave. The token layout matches pack_q8's
; byte permutation. Each 576-byte tile has 16 scales and 16 x 32 codes.
declare <4 x float> @llvm.round.v4f32(<4 x float>)
declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>)
define amdgpu_kernel void @pack_w8a8(ptr addrspace(1) %x, ptr addrspace(1) %dst, i32 %cols, i32 %pitch, i32 %n) #0 {
entry:
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %col = shl i32 %i, 2
  %cm1 = sub i32 %cols, 1
  %remBits = and i32 %cols, %cm1
  %pow2 = icmp eq i32 %remBits, 0
  br i1 %pow2, label %fast_div, label %slow_div
fast_div:
  %sh = call i32 @llvm.cttz.i32(i32 %cols, i1 true)
  %tf = lshr i32 %col, %sh
  %kf = and i32 %col, %cm1
  br label %load_vec
slow_div:
  %ts = udiv i32 %col, %cols
  %ks = urem i32 %col, %cols
  br label %load_vec
load_vec:
  %t = phi i32 [%tf,%fast_div],[%ts,%slow_div]
  %k = phi i32 [%kf,%fast_div],[%ks,%slow_div]
  %limit = sub i32 %n, 1
  %live = call i32 @llvm.umin.i32(i32 %t, i32 %limit)
  %row = mul i32 %live, %pitch
  %src = add i32 %row, %k
  %sp = getelementptr float, ptr addrspace(1) %x, i32 %src
  %v = load <4 x float>, ptr addrspace(1) %sp, align 4
  call void @w8a8_quant(ptr addrspace(1) %dst, <4 x float> %v, i32 %lane, i32 %t, i32 %cols, i32 %k)
  ret void
}

define internal void @w8a8_quant(ptr addrspace(1) %dst, <4 x float> %v, i32 %lane, i32 %t, i32 %cols, i32 %k) alwaysinline {
  %v0 = extractelement <4 x float> %v, i32 0
  %v1 = extractelement <4 x float> %v, i32 1
  %v2 = extractelement <4 x float> %v, i32 2
  %v3 = extractelement <4 x float> %v, i32 3
  %a0 = call float @llvm.fabs.f32(float %v0)
  %a1 = call float @llvm.fabs.f32(float %v1)
  %a2 = call float @llvm.fabs.f32(float %v2)
  %a3 = call float @llvm.fabs.f32(float %v3)
  %m0 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m1 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %m = call float @llvm.maxnum.f32(float %m0, float %m1)
  %a = call float @max_peer(float %m, i32 %lane, i32 4)
  %b = call float @max_peer(float %a, i32 %lane, i32 2)
  %peak = call float @max_peer(float %b, i32 %lane, i32 1)
  %d = fdiv float %peak, 127.0
  %zero = fcmp oeq float %d, 0.0
  %safe = select i1 %zero, float 1.0, float %d
  %invRaw = fdiv float 1.0, %safe
  %inv = select i1 %zero, float 0.0, float %invRaw
  %dd = insertelement <4 x float> poison, float %inv, i32 0
  %invs = shufflevector <4 x float> %dd, <4 x float> poison, <4 x i32> zeroinitializer
  %norm = fmul <4 x float> %v, %invs
  %round = call <4 x float> @llvm.round.v4f32(<4 x float> %norm)
  %q = fptosi <4 x float> %round to <4 x i8>
  %codes = shufflevector <4 x i8> %q, <4 x i8> poison, <4 x i32> <i32 0,i32 2,i32 1,i32 3>
  %blocks = lshr i32 %cols, 5
  %tile = lshr i32 %t, 4
  %sub = and i32 %t, 15
  %base = mul i32 %tile, %blocks
  %kb = lshr i32 %k, 5
  %block = add i32 %base, %kb
  %offset = mul i32 %block, 576
  %p = getelementptr i8, ptr addrspace(1) %dst, i32 %offset
  %off = and i32 %k, 31
  %tok = shl i32 %sub, 5
  %idx = add i32 %tok, %off
  %j = add i32 %idx, 64
  %yp = getelementptr i8, ptr addrspace(1) %p, i32 %j
  store <4 x i8> %codes, ptr addrspace(1) %yp, align 4
  %first = icmp eq i32 %off, 0
  br i1 %first, label %factor, label %done
factor:
  %dp = getelementptr float, ptr addrspace(1) %p, i32 %sub
  %small = fptrunc float %d to half
  %back = fpext half %small to float
  store float %back, ptr addrspace(1) %dp
  br label %done
done:
  ret void
}

define internal <8 x float> @w8a8_step(ptr addrspace(1) %x, i32 %lane, i32 %code, <4 x i32> %w0, <4 x i32> %w1, <8 x float> %dw, <8 x float> %acc) alwaysinline {
  %xp = getelementptr i8, ptr addrspace(1) %x, i32 %code
  %data = load <8 x i32>, ptr addrspace(1) %xp, align 16
  %x0 = shufflevector <8 x i32> %data, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %x1 = shufflevector <8 x i32> %data, <8 x i32> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %dp = getelementptr float, ptr addrspace(1) %x, i32 %lane
  %d = load float, ptr addrspace(1) %dp
  %u = insertelement <8 x float> poison, float %d, i32 0
  %dx = shufflevector <8 x float> %u, <8 x float> poison, <8 x i32> zeroinitializer
  %a = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w0, i1 true, <4 x i32> %x0, <8 x i32> zeroinitializer, i1 false)
  %b = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w1, i1 true, <4 x i32> %x1, <8 x i32> %a, i1 false)
  %dot = sitofp <8 x i32> %b to <8 x float>
  %prod = fmul <8 x float> %dx, %dot
  %sum = call <8 x float> @llvm.fma.v8f32(<8 x float> %prod, <8 x float> %dw, <8 x float> %acc)
  ret <8 x float> %sum
}

; Two adjacent 16-token tiles share one panel of 16 weight rows.
define amdgpu_kernel void @w8a8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n) #0 {
  call void @w8a8_body(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @w8a8_partial(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n) #0 {
  call void @w8a8_body(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n, i1 true)
  ret void
}

define internal void @w8a8_body(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n, i1 %partial) alwaysinline {
entry:
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %padded = add i32 %rows, 15
  %panels = lshr i32 %padded, 4
  %m = urem i32 %id, %panels
  %b = udiv i32 %id, %panels
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 5
  %t0 = add i32 %tb, %lane
  %t1 = add i32 %t0, 16
  %count = lshr i32 %cols, 5
  %ws = mul i32 %count, 544
  %woff = mul i32 %m, %ws
  %xs = mul i32 %count, 576
  %bt = shl i32 %b, 1
  %xoff = mul i32 %bt, %xs
  %lo = shl i32 %lane, 5
  %wc = add i32 %lo, 32
  ; Residual fusion writes only real tokens. Map missing columns to the
  ; first token of this tile, including a completely absent upper half.
  ; save_tile masks their outputs. Full tiles keep their original indexing.
  %outside0 = icmp uge i32 %t0, %n
  %outside1 = icmp uge i32 %t1, %n
  %pad0 = and i1 %partial, %outside0
  %pad1 = and i1 %partial, %outside1
  %lane0 = select i1 %pad0, i32 0, i32 %lane
  %lane1 = select i1 %pad1, i32 0, i32 %lane
  %offset1 = select i1 %pad1, i32 0, i32 %xs
  %lo0 = shl i32 %lane0, 5
  %lo1 = shl i32 %lane1, 5
  %xc0 = add i32 %lo0, 64
  %xc1 = add i32 %lo1, 64
  %odd = icmp ne i32 %parity, 0
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %s0 = phi <8 x float> [zeroinitializer,%entry],[%a0,%loop]
  %s1 = phi <8 x float> [zeroinitializer,%entry],[%a1,%loop]
  %wo = mul i32 %i, 544
  %wi = add i32 %woff, %wo
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  %pack = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_panel(ptr addrspace(1) %wp, i32 %wc, i1 %odd)
  %w0 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack, 0
  %w1 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack, 1
  %dw = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack, 2
  %xo = mul i32 %i, 576
  %xi = add i32 %xoff, %xo
  %x0 = getelementptr i8, ptr addrspace(1) %x, i32 %xi
  %x1 = getelementptr i8, ptr addrspace(1) %x0, i32 %offset1
  %a0 = call <8 x float> @w8a8_step(ptr addrspace(1) %x0, i32 %lane0, i32 %xc0, <4 x i32> %w0, <4 x i32> %w1, <8 x float> %dw, <8 x float> %s0)
  %a1 = call <8 x float> @w8a8_step(ptr addrspace(1) %x1, i32 %lane1, i32 %xc1, <4 x i32> %w0, <4 x i32> %w1, <8 x float> %dw, <8 x float> %s1)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %done, !llvm.loop !115
done:
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t0, <8 x float> %a0)
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t1, <8 x float> %a1)
  ret void
}
!115 = distinct !{!115, !116}
!116 = !{!"llvm.loop.unroll.count", i32 4}

define internal {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_panel(ptr addrspace(1) %wp, i32 %wc, i1 %odd) alwaysinline {
  %cp = getelementptr i8, ptr addrspace(1) %wp, i32 %wc
  %data = load <8 x i32>, ptr addrspace(1) %cp, align 16
  ; Undo pack_q8's sign-bit flip. Both operands retain the same byte permutation.
  %signed = xor <8 x i32> %data, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %w0 = shufflevector <8 x i32> %signed, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %w1 = shufflevector <8 x i32> %signed, <8 x i32> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %scales = load <16 x half>, ptr addrspace(1) %wp, align 16
  %even = shufflevector <16 x half> %scales, <16 x half> poison, <8 x i32> <i32 0,i32 2,i32 4,i32 6,i32 8,i32 10,i32 12,i32 14>
  %high = shufflevector <16 x half> %scales, <16 x half> poison, <8 x i32> <i32 1,i32 3,i32 5,i32 7,i32 9,i32 11,i32 13,i32 15>
  %h = select i1 %odd, <8 x half> %high, <8 x half> %even
  %dw = fpext <8 x half> %h to <8 x float>
  %a = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} poison, <4 x i32> %w0, 0
  %b = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %a, <4 x i32> %w1, 1
  %c = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %b, <8 x float> %dw, 2
  ret {<4 x i32>,<4 x i32>,<8 x float>} %c
}

@w8a8_lds_out = internal addrspace(3) global [2304 x float] undef, align 16

define internal <4 x i32> @swap_i32x4(<4 x i32> %a) alwaysinline {
  %w0 = extractelement <4 x i32> %a, i32 0
  %v0 = call i32 @llvm.amdgcn.permlanex16(i32 %w0, i32 %w0, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p0 = insertelement <4 x i32> poison, i32 %v0, i32 0
  %w1 = extractelement <4 x i32> %a, i32 1
  %v1 = call i32 @llvm.amdgcn.permlanex16(i32 %w1, i32 %w1, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p1 = insertelement <4 x i32> %p0, i32 %v1, i32 1
  %w2 = extractelement <4 x i32> %a, i32 2
  %v2 = call i32 @llvm.amdgcn.permlanex16(i32 %w2, i32 %w2, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p2 = insertelement <4 x i32> %p1, i32 %v2, i32 2
  %w3 = extractelement <4 x i32> %a, i32 3
  %v3 = call i32 @llvm.amdgcn.permlanex16(i32 %w3, i32 %w3, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p3 = insertelement <4 x i32> %p2, i32 %v3, i32 3
  ret <4 x i32> %p3
}

define internal {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_panel_split(ptr addrspace(1) %wp, i32 %wcSplit, i1 %odd) alwaysinline {
  %cp = getelementptr i8, ptr addrspace(1) %wp, i32 %wcSplit
  %raw = load <4 x i32>, ptr addrspace(1) %cp, align 16
  %w0 = xor <4 x i32> %raw, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %w1 = call <4 x i32> @swap_i32x4(<4 x i32> %w0)
  %scales = load <16 x half>, ptr addrspace(1) %wp, align 16
  %even = shufflevector <16 x half> %scales, <16 x half> poison, <8 x i32> <i32 0,i32 2,i32 4,i32 6,i32 8,i32 10,i32 12,i32 14>
  %high = shufflevector <16 x half> %scales, <16 x half> poison, <8 x i32> <i32 1,i32 3,i32 5,i32 7,i32 9,i32 11,i32 13,i32 15>
  %h = select i1 %odd, <8 x half> %high, <8 x half> %even
  %dw = fpext <8 x half> %h to <8 x float>
  %a = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} poison, <4 x i32> %w0, 0
  %b = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %a, <4 x i32> %w1, 1
  %c = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %b, <8 x float> %dw, 2
  ret {<4 x i32>,<4 x i32>,<8 x float>} %c
}

define internal {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_load_x(ptr addrspace(1) %xp, i32 %lane, i32 %xc) alwaysinline {
  %cp = getelementptr i8, ptr addrspace(1) %xp, i32 %xc
  %data = load <8 x i32>, ptr addrspace(1) %cp, align 16
  %x0 = shufflevector <8 x i32> %data, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %x1 = shufflevector <8 x i32> %data, <8 x i32> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %dp = getelementptr float, ptr addrspace(1) %xp, i32 %lane
  %d = load float, ptr addrspace(1) %dp, align 4
  %u = insertelement <8 x float> poison, float %d, i32 0
  %dx = shufflevector <8 x float> %u, <8 x float> poison, <8 x i32> zeroinitializer
  %r0 = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} poison, <4 x i32> %x0, 0
  %r1 = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %r0, <4 x i32> %x1, 1
  %r2 = insertvalue {<4 x i32>,<4 x i32>,<8 x float>} %r1, <8 x float> %dx, 2
  ret {<4 x i32>,<4 x i32>,<8 x float>} %r2
}

define internal <8 x float> @w8a8_mac(<4 x i32> %w0, <4 x i32> %w1, <8 x float> %dw, <4 x i32> %x0, <4 x i32> %x1, <8 x float> %dx, <8 x float> %acc) alwaysinline {
  %a = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w0, i1 true, <4 x i32> %x0, <8 x i32> zeroinitializer, i1 false)
  %b = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w1, i1 true, <4 x i32> %x1, <8 x i32> %a, i1 false)
  %dot = sitofp <8 x i32> %b to <8 x float>
  %prod = fmul <8 x float> %dx, %dot
  %sum = call <8 x float> @llvm.fma.v8f32(<8 x float> %prod, <8 x float> %dw, <8 x float> %acc)
  ret <8 x float> %sum
}

define internal void @save_w8_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tBase, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc0, <8 x float> %acc1) alwaysinline {
entry:
  %inRange = icmp ult i32 %row0, %rows
  br i1 %inRange, label %stage, label %done
stage:
  %tRow = mul i32 %lane, 36
  %base0 = add i32 %tRow, %parity
  %base1 = add i32 %base0, 16
  br label %scatter
scatter:
  %k = phi i32 [0,%stage],[%knext,%scatter]
  %k2 = shl i32 %k, 1
  %idx0 = add i32 %base0, %k2
  %idx1 = add i32 %base1, %k2
  %p0 = getelementptr float, ptr addrspace(3) %scratch, i32 %idx0
  %p1 = getelementptr float, ptr addrspace(3) %scratch, i32 %idx1
  %v0 = extractelement <8 x float> %acc0, i32 %k
  %v1 = extractelement <8 x float> %acc1, i32 %k
  store float %v0, ptr addrspace(3) %p0, align 4
  store float %v1, ptr addrspace(3) %p1, align 4
  %knext = add i32 %k, 1
  %kmore = icmp ult i32 %knext, 8
  br i1 %kmore, label %scatter, label %flush, !llvm.loop !0
flush:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  %tok = add i32 %tBase, %tokL
  %col = add i32 %row0, %rowL
  %validTok = icmp ult i32 %tok, %n
  %validCol = icmp ult i32 %col, %rows
  %valid = and i1 %validTok, %validCol
  br i1 %valid, label %check_width, label %finish
check_width:
  %sRow = mul i32 %tokL, 36
  %sIdx = add i32 %sRow, %rowL
  %sp = getelementptr float, ptr addrspace(3) %scratch, i32 %sIdx
  %sv0 = load <4 x float>, ptr addrspace(3) %sp, align 16
  %tok64 = zext i32 %tok to i64
  %rows64 = zext i32 %rows to i64
  %yRow = mul i64 %tok64, %rows64
  %col64 = zext i32 %col to i64
  %yIdx = add i64 %yRow, %col64
  %dp = getelementptr float, ptr addrspace(1) %y, i64 %yIdx
  %colEnd = add i32 %col, 16
  %full16 = icmp ule i32 %colEnd, %rows
  br i1 %full16, label %emit16, label %check4
emit16:
  %sp1 = getelementptr float, ptr addrspace(3) %sp, i32 4
  %sv1 = load <4 x float>, ptr addrspace(3) %sp1, align 16
  %sp2 = getelementptr float, ptr addrspace(3) %sp, i32 8
  %sv2 = load <4 x float>, ptr addrspace(3) %sp2, align 16
  %sp3 = getelementptr float, ptr addrspace(3) %sp, i32 12
  %sv3 = load <4 x float>, ptr addrspace(3) %sp3, align 16
  store <4 x float> %sv0, ptr addrspace(1) %dp, align 16
  %dp1 = getelementptr float, ptr addrspace(1) %dp, i64 4
  store <4 x float> %sv1, ptr addrspace(1) %dp1, align 16
  %dp2 = getelementptr float, ptr addrspace(1) %dp, i64 8
  store <4 x float> %sv2, ptr addrspace(1) %dp2, align 16
  %dp3 = getelementptr float, ptr addrspace(1) %dp, i64 12
  store <4 x float> %sv3, ptr addrspace(1) %dp3, align 16
  br label %finish
check4:
  %rem = sub i32 %rows, %col
  %exact4 = icmp eq i32 %rem, 4
  br i1 %exact4, label %emit4, label %emit_tail
emit4:
  store <4 x float> %sv0, ptr addrspace(1) %dp, align 16
  br label %finish
emit_tail:
  %ti = phi i32 [0,%check4],[%tinext,%emit_tail]
  %tp = getelementptr float, ptr addrspace(3) %sp, i32 %ti
  %tv = load float, ptr addrspace(3) %tp, align 4
  %ti64 = zext i32 %ti to i64
  %tdp = getelementptr float, ptr addrspace(1) %dp, i64 %ti64
  store float %tv, ptr addrspace(1) %tdp, align 4
  %tinext = add i32 %ti, 1
  %timore = icmp ult i32 %tinext, %rem
  br i1 %timore, label %emit_tail, label %finish
finish:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  br label %done
done:
  ret void
}

; Zero-barrier 4-wave workgroup (128 channels x 64 tokens per WG; 32 channels x 64 tokens per wave).
; Sweeps M inner so the 64-token slice of X stays hot in L2/GL0 across all row panels,
; loads X0..X3 once per wave and reuses across both weight panels (zero barriers, zero spills),
; and transposes each wave's 16x32 tiles in wave-private LDS for 128-byte coalesced stores.
define amdgpu_kernel void @w8a8_wide(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n) #60 {
entry:
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %l = and i32 %tid, 31
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %odd = icmp ne i32 %parity, 0
  %pairsPad = add i32 %rows, 31
  %totalPairs = lshr i32 %pairsPad, 5
  %rowGroups = add i32 %totalPairs, 3
  %rowBlocks = lshr i32 %rowGroups, 2
  %m = urem i32 %id, %rowBlocks
  %b = udiv i32 %id, %rowBlocks
  %mo = shl i32 %m, 2
  %mp = add i32 %mo, %wave
  %active = icmp ult i32 %mp, %totalPairs
  br i1 %active, label %active_entry, label %exit
exit:
  ret void
active_entry:
  %mb = shl i32 %mp, 5
  %start = shl i32 %b, 6
  %count = lshr i32 %cols, 5
  %ws = mul i32 %count, 544
  %xs = mul i32 %count, 576
  %panelsPad = add i32 %rows, 15
  %totalPanels = lshr i32 %panelsPad, 4
  %lastPanel = sub i32 %totalPanels, 1
  %m2 = shl i32 %mp, 1
  %m2p1 = add i32 %m2, 1
  %m2p1Safe = call i32 @llvm.umin.i32(i32 %m2p1, i32 %lastPanel)
  %woff0 = mul i32 %m2, %ws
  %woff1 = mul i32 %m2p1Safe, %ws
  %wBase0 = getelementptr i8, ptr addrspace(1) %w, i32 %woff0
  %wBase1 = getelementptr i8, ptr addrspace(1) %w, i32 %woff1

  %b4 = shl i32 %b, 2
  %xoff = mul i32 %b4, %xs
  %xBase0 = getelementptr i8, ptr addrspace(1) %x, i32 %xoff
  %xBase1 = getelementptr i8, ptr addrspace(1) %xBase0, i32 %xs
  %xBase2 = getelementptr i8, ptr addrspace(1) %xBase1, i32 %xs
  %xBase3 = getelementptr i8, ptr addrspace(1) %xBase2, i32 %xs
  %lo = shl i32 %lane, 5
  %wc = add i32 %lo, 32
  %xc = add i32 %lo, 64
  br label %loop

loop:
  %i = phi i32 [0,%active_entry],[%next,%loop]
  %s0 = phi <8 x float> [zeroinitializer,%active_entry],[%a0,%loop]
  %s1 = phi <8 x float> [zeroinitializer,%active_entry],[%a1,%loop]
  %s2 = phi <8 x float> [zeroinitializer,%active_entry],[%a2,%loop]
  %s3 = phi <8 x float> [zeroinitializer,%active_entry],[%a3,%loop]
  %s4 = phi <8 x float> [zeroinitializer,%active_entry],[%a4,%loop]
  %s5 = phi <8 x float> [zeroinitializer,%active_entry],[%a5,%loop]
  %s6 = phi <8 x float> [zeroinitializer,%active_entry],[%a6,%loop]
  %s7 = phi <8 x float> [zeroinitializer,%active_entry],[%a7,%loop]
  %wo = mul i32 %i, 544
  %wp0 = getelementptr i8, ptr addrspace(1) %wBase0, i32 %wo
  %wp1 = getelementptr i8, ptr addrspace(1) %wBase1, i32 %wo
  %xo = mul i32 %i, 576
  %xp0 = getelementptr i8, ptr addrspace(1) %xBase0, i32 %xo
  %xp1 = getelementptr i8, ptr addrspace(1) %xBase1, i32 %xo
  %xp2 = getelementptr i8, ptr addrspace(1) %xBase2, i32 %xo
  %xp3 = getelementptr i8, ptr addrspace(1) %xBase3, i32 %xo

  %pack0 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_panel(ptr addrspace(1) %wp0, i32 %wc, i1 %odd)
  %w00 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack0, 0
  %w01 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack0, 1
  %dw0 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack0, 2
  %pack1 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_panel(ptr addrspace(1) %wp1, i32 %wc, i1 %odd)
  %w10 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack1, 0
  %w11 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack1, 1
  %dw1 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %pack1, 2

  %xt0 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_load_x(ptr addrspace(1) %xp0, i32 %lane, i32 %xc)
  %x00 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt0, 0
  %x01 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt0, 1
  %dx0 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt0, 2
  %a0 = call <8 x float> @w8a8_mac(<4 x i32> %w00, <4 x i32> %w01, <8 x float> %dw0, <4 x i32> %x00, <4 x i32> %x01, <8 x float> %dx0, <8 x float> %s0)
  %a4 = call <8 x float> @w8a8_mac(<4 x i32> %w10, <4 x i32> %w11, <8 x float> %dw1, <4 x i32> %x00, <4 x i32> %x01, <8 x float> %dx0, <8 x float> %s4)

  %xt1 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_load_x(ptr addrspace(1) %xp1, i32 %lane, i32 %xc)
  %x10 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt1, 0
  %x11 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt1, 1
  %dx1 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt1, 2
  %a1 = call <8 x float> @w8a8_mac(<4 x i32> %w00, <4 x i32> %w01, <8 x float> %dw0, <4 x i32> %x10, <4 x i32> %x11, <8 x float> %dx1, <8 x float> %s1)
  %a5 = call <8 x float> @w8a8_mac(<4 x i32> %w10, <4 x i32> %w11, <8 x float> %dw1, <4 x i32> %x10, <4 x i32> %x11, <8 x float> %dx1, <8 x float> %s5)

  %xt2 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_load_x(ptr addrspace(1) %xp2, i32 %lane, i32 %xc)
  %x20 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt2, 0
  %x21 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt2, 1
  %dx2 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt2, 2
  %a2 = call <8 x float> @w8a8_mac(<4 x i32> %w00, <4 x i32> %w01, <8 x float> %dw0, <4 x i32> %x20, <4 x i32> %x21, <8 x float> %dx2, <8 x float> %s2)
  %a6 = call <8 x float> @w8a8_mac(<4 x i32> %w10, <4 x i32> %w11, <8 x float> %dw1, <4 x i32> %x20, <4 x i32> %x21, <8 x float> %dx2, <8 x float> %s6)

  %xt3 = call {<4 x i32>,<4 x i32>,<8 x float>} @w8a8_load_x(ptr addrspace(1) %xp3, i32 %lane, i32 %xc)
  %x30 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt3, 0
  %x31 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt3, 1
  %dx3 = extractvalue {<4 x i32>,<4 x i32>,<8 x float>} %xt3, 2
  %a3 = call <8 x float> @w8a8_mac(<4 x i32> %w00, <4 x i32> %w01, <8 x float> %dw0, <4 x i32> %x30, <4 x i32> %x31, <8 x float> %dx3, <8 x float> %s3)
  %a7 = call <8 x float> @w8a8_mac(<4 x i32> %w10, <4 x i32> %w11, <8 x float> %dw1, <4 x i32> %x30, <4 x i32> %x31, <8 x float> %dx3, <8 x float> %s7)

  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %done, !llvm.loop !4

done:
  %offset = mul i32 %wave, 576
  %lds = getelementptr float, ptr addrspace(3) @w8a8_lds_out, i32 %offset
  %tokL = lshr i32 %l, 1
  %half = and i32 %l, 1
  %rowL = shl i32 %half, 4
  %t0 = add i32 %start, 0
  call void @save_w8_pair(ptr addrspace(3) %lds, ptr addrspace(1) %y, i32 %mb, i32 %rows, i32 %n, i32 %t0, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %a0, <8 x float> %a4)
  %t1 = add i32 %start, 16
  call void @save_w8_pair(ptr addrspace(3) %lds, ptr addrspace(1) %y, i32 %mb, i32 %rows, i32 %n, i32 %t1, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %a1, <8 x float> %a5)
  %t2 = add i32 %start, 32
  call void @save_w8_pair(ptr addrspace(3) %lds, ptr addrspace(1) %y, i32 %mb, i32 %rows, i32 %n, i32 %t2, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %a2, <8 x float> %a6)
  %t3 = add i32 %start, 48
  call void @save_w8_pair(ptr addrspace(3) %lds, ptr addrspace(1) %y, i32 %mb, i32 %rows, i32 %n, i32 %t3, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %a3, <8 x float> %a7)
  ret void
}

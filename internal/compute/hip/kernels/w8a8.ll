; Four 32-value groups per wave. The token layout matches pack_q8's
; byte permutation. Each 576-byte tile has 16 scales and 16 x 32 codes.
declare <4 x float> @llvm.round.v4f32(<4 x float>)
declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>)
define amdgpu_kernel void @pack_w8a8(ptr addrspace(1) %x, ptr addrspace(1) %dst, i32 %cols, i32 %pitch, i32 %n) #0 {
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %col = shl i32 %i, 2
  %t = udiv i32 %col, %cols
  %k = urem i32 %col, %cols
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
  %dd = insertelement <4 x float> poison, float %d, i32 0
  %ds = shufflevector <4 x float> %dd, <4 x float> poison, <4 x i32> zeroinitializer
  %den = select i1 %zero, <4 x float> <float 1.0,float 1.0,float 1.0,float 1.0>, <4 x float> %ds
  %norm = fdiv <4 x float> %v, %den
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

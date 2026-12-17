; Q4_K/Q5_K bytes in each word are reordered 0,2,1,3 in both operands.
; With exponent 10 each step in the FP16 mantissa is one integer.
define internal <16 x half> @pair_codes(<4 x i32> %raw, half %scale, half %offset) alwaysinline {
  %a = and <4 x i32> %raw, <i32 16711935,i32 16711935,i32 16711935,i32 16711935>
  %b = lshr <4 x i32> %raw, <i32 8,i32 8,i32 8,i32 8>
  %lo = or <4 x i32> %a, <i32 1677747200,i32 1677747200,i32 1677747200,i32 1677747200>
  %h = and <4 x i32> %b, <i32 16711935,i32 16711935,i32 16711935,i32 16711935>
  %hi = or <4 x i32> %h, <i32 1677747200,i32 1677747200,i32 1677747200,i32 1677747200>
  %words = shufflevector <4 x i32> %lo, <4 x i32> %hi, <8 x i32> <i32 0,i32 4,i32 1,i32 5,i32 2,i32 6,i32 3,i32 7>
  %v = bitcast <8 x i32> %words to <16 x half>
  %q = fsub <16 x half> %v, <half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0,half 1024.0>
  %s0 = insertelement <16 x half> poison, half %scale, i32 0
  %s = shufflevector <16 x half> %s0, <16 x half> poison, <16 x i32> zeroinitializer
  %o0 = insertelement <16 x half> poison, half %offset, i32 0
  %o = shufflevector <16 x half> %o0, <16 x half> poison, <16 x i32> zeroinitializer
  %scaled = fmul contract <16 x half> %q, %s
  %w = fsub contract <16 x half> %scaled, %o
  ret <16 x half> %w
}

define amdgpu_kernel void @pair_input(ptr addrspace(1) %x, ptr addrspace(1) %half) #0 {
  %i = call i32 @feature()
  %src = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %i
  %dst = getelementptr <4 x half>, ptr addrspace(1) %half, i32 %i
  %v = load <4 x float>, ptr addrspace(1) %src, align 16
  %h = fptrunc <4 x float> %v to <4 x half>
  %a = shufflevector <4 x half> %h, <4 x half> poison, <4 x i32> <i32 0,i32 2,i32 1,i32 3>
  store <4 x half> %a, ptr addrspace(1) %dst, align 8
  ret void
}

; Each descriptor holds two weight addresses followed by 32 original slots.
define internal void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %wide) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %desc = getelementptr [10 x i64], ptr addrspace(1) %table, i32 %tile
  %uptr = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %gate = load ptr addrspace(1), ptr addrspace(1) %desc
  %up = load ptr addrspace(1), ptr addrspace(1) %uptr
  %si0 = add i32 %lane, 8
  %sp0 = getelementptr i16, ptr addrspace(1) %desc, i32 %si0
  %id0 = load i16, ptr addrspace(1) %sp0
  %slot0 = zext i16 %id0 to i32
  %ok0 = icmp ne i32 %slot0, 65535
  %safe0 = select i1 %ok0, i32 %slot0, i32 0
  %token0 = lshr i32 %safe0, 3
  %xb0 = shl i32 %token0, 6
  %si1 = add i32 %lane, 24
  %sp1 = getelementptr i16, ptr addrspace(1) %desc, i32 %si1
  %id1 = load i16, ptr addrspace(1) %sp1
  %slot1 = zext i16 %id1 to i32
  %ok1 = icmp ne i32 %slot1, 65535
  %safe1 = select i1 %ok1, i32 %slot1, i32 0
  %token1 = lshr i32 %safe1, 3
  %xb1 = shl i32 %token1, 6
  %mb = shl i32 %wave, 3
  %r8 = and i32 %lane, 7
  %row = add i32 %mb, %r8
  ; Rows 0..7 compute Gate, rows 8..15 compute Up for the same features.
  ; Each lane receives four matching pairs in one FP32 accumulator.
  %isgate = icmp ult i32 %lane, 8
  %weight = select i1 %isgate, ptr addrspace(1) %gate, ptr addrspace(1) %up
  %bs = select i1 %five, i32 176, i32 144
  %stride = shl i32 %bs, 3
  %offset = mul i32 %row, %stride
  ; Lane parity picks the half-wave that consumes this weight row.
  %odd = and i32 %row, 1
  %chunk = xor i32 %odd, %parity
  %base = getelementptr i8, ptr addrspace(1) %weight, i32 %offset
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%advance]
  %acc0 = phi <8 x float> [zeroinitializer,%entry],[%y0,%advance]
  %acc1 = phi <8 x float> [zeroinitializer,%entry],[%accnext,%advance]
  %group = call {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %base, i32 %i, i32 %bs, i1 %five, i32 %chunk)
  %raw = extractvalue {<8 x i32>, float, float} %group, 0
  %ds = extractvalue {<8 x i32>, float, float} %group, 1
  %bias = extractvalue {<8 x i32>, float, float} %group, 2
  %s = fptrunc float %ds to half
  %o = fptrunc float %bias to half
  %lo = shufflevector <8 x i32> %raw, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %a = call <16 x half> @pair_codes(<4 x i32> %lo, half %s, half %o)
  ; Each half-wave decodes 16 columns. Swap the eight packed half2 words
  ; with lane xor 16 to obtain the other 16 columns of this K32 group.
  %own = bitcast <16 x half> %a to <8 x i32>
  %w0 = extractelement <8 x i32> %own, i32 0
  %v0 = call i32 @llvm.amdgcn.permlanex16(i32 %w0, i32 %w0, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer0 = insertelement <8 x i32> poison, i32 %v0, i32 0
  %w1 = extractelement <8 x i32> %own, i32 1
  %v1 = call i32 @llvm.amdgcn.permlanex16(i32 %w1, i32 %w1, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer1 = insertelement <8 x i32> %peer0, i32 %v1, i32 1
  %w2 = extractelement <8 x i32> %own, i32 2
  %v2 = call i32 @llvm.amdgcn.permlanex16(i32 %w2, i32 %w2, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer2 = insertelement <8 x i32> %peer1, i32 %v2, i32 2
  %w3 = extractelement <8 x i32> %own, i32 3
  %v3 = call i32 @llvm.amdgcn.permlanex16(i32 %w3, i32 %w3, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer3 = insertelement <8 x i32> %peer2, i32 %v3, i32 3
  %w4 = extractelement <8 x i32> %own, i32 4
  %v4 = call i32 @llvm.amdgcn.permlanex16(i32 %w4, i32 %w4, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer4 = insertelement <8 x i32> %peer3, i32 %v4, i32 4
  %w5 = extractelement <8 x i32> %own, i32 5
  %v5 = call i32 @llvm.amdgcn.permlanex16(i32 %w5, i32 %w5, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer5 = insertelement <8 x i32> %peer4, i32 %v5, i32 5
  %w6 = extractelement <8 x i32> %own, i32 6
  %v6 = call i32 @llvm.amdgcn.permlanex16(i32 %w6, i32 %w6, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer6 = insertelement <8 x i32> %peer5, i32 %v6, i32 6
  %w7 = extractelement <8 x i32> %own, i32 7
  %v7 = call i32 @llvm.amdgcn.permlanex16(i32 %w7, i32 %w7, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %peer7 = insertelement <8 x i32> %peer6, i32 %v7, i32 7
  %b = bitcast <8 x i32> %peer7 to <16 x half>
  %xi0 = add i32 %xb0, %i
  %p00 = getelementptr <32 x half>, ptr addrspace(1) %x, i32 %xi0
  %p10 = getelementptr <16 x half>, ptr addrspace(1) %p00, i32 1
  %x00 = load <16 x half>, ptr addrspace(1) %p00, align 16
  %x10 = load <16 x half>, ptr addrspace(1) %p10, align 16
  %tmp0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x00, <8 x float> %acc0)
  %y0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x10, <8 x float> %tmp0)
  br i1 %wide, label %second, label %advance
second:
  %xi1 = add i32 %xb1, %i
  %p01 = getelementptr <32 x half>, ptr addrspace(1) %x, i32 %xi1
  %p11 = getelementptr <16 x half>, ptr addrspace(1) %p01, i32 1
  %x01 = load <16 x half>, ptr addrspace(1) %p01, align 16
  %x11 = load <16 x half>, ptr addrspace(1) %p11, align 16
  %tmp1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x01, <8 x float> %acc1)
  %y1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x11, <8 x float> %tmp1)
  br label %advance
advance:
  %accnext = phi <8 x float> [%y1,%second],[zeroinitializer,%loop]
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 64
  br i1 %more, label %loop, label %out0, !llvm.loop !82
out0:
  br i1 %ok0, label %store0, label %out1
store0:
  %j0 = phi i32 [0,%out0],[%inc0,%store0]
  %gv0 = extractelement <8 x float> %y0, i32 %j0
  %ju0 = add i32 %j0, 4
  %uv0 = extractelement <8 x float> %y0, i32 %ju0
  %sig0 = call float @sigmoid(float %gv0)
  %act0 = fmul float %gv0, %sig0
  %value0 = fmul float %act0, %uv0
  %base0 = shl i32 %slot0, 9
  %first0 = add i32 %base0, %mb
  %r0 = add i32 %first0, %parity
  %pair0 = shl i32 %j0, 1
  %idx0 = add i32 %r0, %pair0
  %dst0 = getelementptr float, ptr addrspace(1) %y, i32 %idx0
  store float %value0, ptr addrspace(1) %dst0
  %inc0 = add i32 %j0, 1
  %again0 = icmp ult i32 %inc0, 4
  br i1 %again0, label %store0, label %out1, !llvm.loop !0
out1:
  %valid = and i1 %wide, %ok1
  br i1 %valid, label %store1, label %done
store1:
  %j1 = phi i32 [0,%out1],[%inc1,%store1]
  %gv1 = extractelement <8 x float> %accnext, i32 %j1
  %ju1 = add i32 %j1, 4
  %uv1 = extractelement <8 x float> %accnext, i32 %ju1
  %sig1 = call float @sigmoid(float %gv1)
  %act1 = fmul float %gv1, %sig1
  %value1 = fmul float %act1, %uv1
  %base1 = shl i32 %slot1, 9
  %first1 = add i32 %base1, %mb
  %r1 = add i32 %first1, %parity
  %pair1 = shl i32 %j1, 1
  %idx1 = add i32 %r1, %pair1
  %dst1 = getelementptr float, ptr addrspace(1) %y, i32 %idx1
  store float %value1, ptr addrspace(1) %dst1
  %inc1 = add i32 %j1, 1
  %again1 = icmp ult i32 %inc1, 4
  br i1 %again1, label %store1, label %done, !llvm.loop !0
done:
  ret void
}

; Slot 16 starts at byte 48 (two addresses and sixteen uint16 slots).
; A uniform branch allows the short variant to omit the second accumulator.
define amdgpu_kernel void @pair_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %desc = getelementptr [10 x i64], ptr addrspace(1) %table, i32 %tile
  %p = getelementptr i16, ptr addrspace(1) %desc, i32 24
  %slot = load i16, ptr addrspace(1) %p
  %wide = icmp ne i16 %slot, -1
  br i1 %wide, label %two, label %one
two:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 true)
  ret void
one:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @pair_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %desc = getelementptr [10 x i64], ptr addrspace(1) %table, i32 %tile
  %p = getelementptr i16, ptr addrspace(1) %desc, i32 24
  %slot = load i16, ptr addrspace(1) %p
  %wide = icmp ne i16 %slot, -1
  br i1 %wide, label %two, label %one
two:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true)
  ret void
one:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false)
  ret void
}
!82 = distinct !{!82, !83}
!83 = !{!"llvm.loop.unroll.count", i32 8}

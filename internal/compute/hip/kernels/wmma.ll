; gfx1151 WMMA. A wave produces a 16-row x 16-position tile. Both half
; waves present identical operands and receive alternating rows of C.
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)

define amdgpu_kernel void @wmma_q8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @wmma_draft(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 true)
  ret void
}

define internal void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 %halfWeights) alwaysinline {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 4
  %r = add i32 %mb, %lane
  %t = add i32 %tb, %lane
  %rm = sub i32 %rows, 1
  %tm = sub i32 %n, 1
  %rr = call i32 @llvm.umin.i32(i32 %r, i32 %rm)
  %tt = call i32 @llvm.umin.i32(i32 %t, i32 %tm)
  %wi = mul i32 %rr, %stride
  %xi = mul i32 %tt, %pitch
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%compute]
  %sum = phi <8 x float> [zeroinitializer,%entry],[%acc,%compute]
  br i1 %halfWeights, label %half, label %q8
half:
  %halfPair = shl i32 %i, 1
  %hp0 = getelementptr <16 x half>, ptr addrspace(1) %wp, i32 %halfPair
  %hp1 = getelementptr <16 x half>, ptr addrspace(1) %hp0, i32 1
  %f0 = load <16 x half>, ptr addrspace(1) %hp0, align 16
  %f1 = load <16 x half>, ptr addrspace(1) %hp1, align 16
  br label %compute
q8:
  %offset = mul i32 %i, 34
  %block = getelementptr i8, ptr addrspace(1) %wp, i32 %offset
  %d = load half, ptr addrspace(1) %block, align 2
  %f = insertelement <16 x half> poison, half %d, i32 0
  %scale = shufflevector <16 x half> %f, <16 x half> poison, <16 x i32> zeroinitializer
  %p0 = getelementptr i8, ptr addrspace(1) %block, i32 2
  %p1 = getelementptr i8, ptr addrspace(1) %block, i32 18
  %q0 = load <16 x i8>, ptr addrspace(1) %p0, align 2
  %q1 = load <16 x i8>, ptr addrspace(1) %p1, align 2
  %h0 = sitofp <16 x i8> %q0 to <16 x half>
  %h1 = sitofp <16 x i8> %q1 to <16 x half>
  %qv0 = fmul <16 x half> %scale, %h0
  %qv1 = fmul <16 x half> %scale, %h1
  br label %compute
compute:
  %a0 = phi <16 x half> [%f0,%half],[%qv0,%q8]
  %a1 = phi <16 x half> [%f1,%half],[%qv1,%q8]
  %k = shl i32 %i, 5
  %x0 = getelementptr float, ptr addrspace(1) %xp, i32 %k
  %x1 = getelementptr float, ptr addrspace(1) %x0, i32 16
  %v0 = load <16 x float>, ptr addrspace(1) %x0, align 16
  %v1 = load <16 x float>, ptr addrspace(1) %x1, align 16
  %b0 = fptrunc <16 x float> %v0 to <16 x half>
  %b1 = fptrunc <16 x float> %v1 to <16 x half>
  %partial = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0, <8 x float> %sum)
  %acc = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1, <8 x float> %partial)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %output, !llvm.loop !4
output:
  %valid = icmp ult i32 %t, %n
  %yi = mul i32 %t, %rows
  %first = add i32 %mb, %parity
  br label %save
save:
  %j = phi i32 [0,%output],[%inc,%advance]
  %pair = mul i32 %j, 2
  %row = add i32 %first, %pair
  %inside = icmp ult i32 %row, %rows
  %ok = and i1 %inside, %valid
  br i1 %ok, label %store, label %advance
store:
  %idx = add i32 %yi, %row
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %idx
  %val = extractelement <8 x float> %acc, i32 %j
  store float %val, ptr addrspace(1) %dst
  br label %advance
advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 8
  br i1 %again, label %save, label %done, !llvm.loop !0
done:
  ret void
}
!4 = distinct !{!4, !5}
!5 = !{!"llvm.loop.unroll.count", i32 2}

; pack_q8 flips the sign bit and interleaves pairs of bytes. Extract two
; biased codes per word. Half bits 0x6400 | (q + 128) represent 1152 + q
; exactly, so one packed subtraction recovers two signed values.
define internal <16 x half> @unpack_q8(<16 x i8> %codes) alwaysinline {
  %raw = bitcast <16 x i8> %codes to <4 x i32>
  %low = and <4 x i32> %raw, <i32 16711935, i32 16711935, i32 16711935, i32 16711935>
  %high = lshr <4 x i32> %raw, <i32 8, i32 8, i32 8, i32 8>
  %hi = and <4 x i32> %high, <i32 16711935, i32 16711935, i32 16711935, i32 16711935>
  %a = or <4 x i32> %low, <i32 1677747200, i32 1677747200, i32 1677747200, i32 1677747200>
  %b = or <4 x i32> %hi, <i32 1677747200, i32 1677747200, i32 1677747200, i32 1677747200>
  %both = shufflevector <4 x i32> %a, <4 x i32> %b, <8 x i32> <i32 0,i32 4,i32 1,i32 5,i32 2,i32 6,i32 3,i32 7>
  %h = bitcast <8 x i32> %both to <16 x half>
  %v = fsub <16 x half> %h, <half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0>
  ret <16 x half> %v
}
; Each K32 block contains sixteen FP16 scales followed by sixteen
; rows of 32 biased bytes. Each wave reads one, two or four activation tiles.
define internal void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %tiles, i32 %waves) alwaysinline {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %l = and i32 %tid, 31
  %wave = lshr i32 %tid, 5
  %start = mul i32 %group, %waves
  %mx = add i32 %start, %wave
  %mz = call i32 @llvm.amdgcn.workgroup.id.z()
  %strip = mul i32 %mz, 32
  %m = add i32 %mx, %strip
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %wi = mul i32 %mb, %stride
  %sd = shl i32 %lane, 1
  %data = shl i32 %lane, 5
  %code = add i32 %data, 32
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  %bid = mul i32 %b, %tiles
  %tb = shl i32 %bid, 4
  %t_0 = add i32 %tb, %lane
  %t_1 = add i32 %t_0, 16
  %t_2 = add i32 %t_1, 16
  %t_3 = add i32 %t_2, 16
  %panel = mul i32 %bid, %cols
  %xi = add i32 %panel, %lane
  %xp_0 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %pair = icmp uge i32 %tiles, 2
  %quad = icmp eq i32 %tiles, 4
  %skip = select i1 %pair, i32 %cols, i32 0
  %xp_1 = getelementptr <16 x half>, ptr addrspace(1) %xp_0, i32 %skip
  %xp_2 = getelementptr <16 x half>, ptr addrspace(1) %xp_1, i32 %skip
  %xp_3 = getelementptr <16 x half>, ptr addrspace(1) %xp_2, i32 %skip
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %sum_0 = phi <8 x float> [zeroinitializer,%entry],[%acc_0,%loop]
  %sum_1 = phi <8 x float> [zeroinitializer,%entry],[%acc_1,%loop]
  %sum_2 = phi <8 x float> [zeroinitializer,%entry],[%acc_2,%loop]
  %sum_3 = phi <8 x float> [zeroinitializer,%entry],[%acc_3,%loop]
  %offset = mul i32 %i, 544
  %block = getelementptr i8, ptr addrspace(1) %wp, i32 %offset
  %sp = getelementptr i8, ptr addrspace(1) %block, i32 %sd
  %d = load half, ptr addrspace(1) %sp, align 2
  %f = insertelement <16 x half> poison, half %d, i32 0
  %scale = shufflevector <16 x half> %f, <16 x half> poison, <16 x i32> zeroinitializer
  %p0 = getelementptr i8, ptr addrspace(1) %block, i32 %code
  %p1 = getelementptr i8, ptr addrspace(1) %p0, i32 16
  %q0 = load <16 x i8>, ptr addrspace(1) %p0, align 16
  %q1 = load <16 x i8>, ptr addrspace(1) %p1, align 16
  %h0 = call <16 x half> @unpack_q8(<16 x i8> %q0)
  %h1 = call <16 x half> @unpack_q8(<16 x i8> %q1)
  %a0 = fmul <16 x half> %scale, %h0
  %a1 = fmul <16 x half> %scale, %h1
  %k = shl i32 %i, 5
  %x0_0 = getelementptr <16 x half>, ptr addrspace(1) %xp_0, i32 %k
  %x1_0 = getelementptr <16 x half>, ptr addrspace(1) %x0_0, i32 16
  %b0_0 = load <16 x half>, ptr addrspace(1) %x0_0, align 16
  %b1_0 = load <16 x half>, ptr addrspace(1) %x1_0, align 16
  %partial_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0_0, <8 x float> %sum_0)
  %acc_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1_0, <8 x float> %partial_0)
  %x0_1 = getelementptr <16 x half>, ptr addrspace(1) %xp_1, i32 %k
  %x1_1 = getelementptr <16 x half>, ptr addrspace(1) %x0_1, i32 16
  %b0_1 = load <16 x half>, ptr addrspace(1) %x0_1, align 16
  %b1_1 = load <16 x half>, ptr addrspace(1) %x1_1, align 16
  %partial_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0_1, <8 x float> %sum_1)
  %acc_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1_1, <8 x float> %partial_1)
  %x0_2 = getelementptr <16 x half>, ptr addrspace(1) %xp_2, i32 %k
  %x1_2 = getelementptr <16 x half>, ptr addrspace(1) %x0_2, i32 16
  %b0_2 = load <16 x half>, ptr addrspace(1) %x0_2, align 16
  %b1_2 = load <16 x half>, ptr addrspace(1) %x1_2, align 16
  %partial_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0_2, <8 x float> %sum_2)
  %acc_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1_2, <8 x float> %partial_2)
  %x0_3 = getelementptr <16 x half>, ptr addrspace(1) %xp_3, i32 %k
  %x1_3 = getelementptr <16 x half>, ptr addrspace(1) %x0_3, i32 16
  %b0_3 = load <16 x half>, ptr addrspace(1) %x0_3, align 16
  %b1_3 = load <16 x half>, ptr addrspace(1) %x1_3, align 16
  %partial_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0_3, <8 x float> %sum_3)
  %acc_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1_3, <8 x float> %partial_3)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %output, !llvm.loop !702
output:
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t_0, <8 x float> %acc_0)
  br i1 %pair, label %second, label %done
second:
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t_1, <8 x float> %acc_1)
  br i1 %quad, label %extra, label %done
extra:
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t_2, <8 x float> %acc_2)
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t_3, <8 x float> %acc_3)
  br label %done
done:
  ret void
}

define internal <4 x float> @exchange4(<4 x float> %exchange) alwaysinline {
  %send0 = extractelement <4 x float> %exchange, i32 0
  %recv0 = call float @xor_peer(float %send0, i32 16)
  %other0 = insertelement <4 x float> poison, float %recv0, i32 0
  %send1 = extractelement <4 x float> %exchange, i32 1
  %recv1 = call float @xor_peer(float %send1, i32 16)
  %other1 = insertelement <4 x float> %other0, float %recv1, i32 1
  %send2 = extractelement <4 x float> %exchange, i32 2
  %recv2 = call float @xor_peer(float %send2, i32 16)
  %other2 = insertelement <4 x float> %other1, float %recv2, i32 2
  %send3 = extractelement <4 x float> %exchange, i32 3
  %recv3 = call float @xor_peer(float %send3, i32 16)
  %other3 = insertelement <4 x float> %other2, float %recv3, i32 3
  ret <4 x float> %other3
}

define internal <8 x float> @merge_tile(<8 x float> %acc, i32 %parity) alwaysinline {
  ; Exchange the middle halves of a 16-channel row. Each lane then
  ; writes eight contiguous channels instead of eight strided words.
  %upper = icmp ne i32 %parity, 0
  %lo = shufflevector <8 x float> %acc, <8 x float> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %hi = shufflevector <8 x float> %acc, <8 x float> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %exchange = select i1 %upper, <4 x float> %lo, <4 x float> %hi
  %other3 = call <4 x float> @exchange4(<4 x float> %exchange)
  %even = select i1 %upper, <4 x float> %other3, <4 x float> %lo
  %odd = select i1 %upper, <4 x float> %hi, <4 x float> %other3
  %merged = shufflevector <4 x float> %even, <4 x float> %odd, <8 x i32> <i32 0,i32 4,i32 1,i32 5,i32 2,i32 6,i32 3,i32 7>
  ret <8 x float> %merged
}

define internal void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t, <8 x float> %acc) alwaysinline {
output:
  %valid = icmp ult i32 %t, %n
  %yi = mul i32 %t, %rows
  %end = add i32 %mb, 16
  %full = icmp ule i32 %end, %rows
  %write = and i1 %valid, %full
  br i1 %write, label %pack, label %partial
pack:
  %merged = call <8 x float> @merge_tile(<8 x float> %acc, i32 %parity)
  %offset = shl i32 %parity, 3
  %base = add i32 %yi, %mb
  %pos = add i32 %base, %offset
  %ptr = getelementptr float, ptr addrspace(1) %y, i32 %pos
  store <8 x float> %merged, ptr addrspace(1) %ptr, align 4
  ret void
partial:
  %first = add i32 %mb, %parity
  br label %save
save:
  %j = phi i32 [0,%partial],[%inc,%advance]
  %pair = mul i32 %j, 2
  %row = add i32 %first, %pair
  %inside = icmp ult i32 %row, %rows
  %ok = and i1 %inside, %valid
  br i1 %ok, label %store, label %advance
store:
  %idx = add i32 %yi, %row
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %idx
  %val = extractelement <8 x float> %acc, i32 %j
  store float %val, ptr addrspace(1) %dst
  br label %advance
advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 8
  br i1 %again, label %save, label %done, !llvm.loop !0
done:
  ret void
}

; Pack sixteen adjacent positions together, padding the final tile with zero.
define amdgpu_kernel void @pack_half(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n) #0 {
  call void @pack_half_impl(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @pack_half_f16(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n) #0 {
  call void @pack_half_impl(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n, i1 true)
  ret void
}

define internal void @pack_half_impl(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n, i1 %small) alwaysinline {
entry:
  %k = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %base = shl i32 %b, 4
  %t = add i32 %base, %lane
  %valid = icmp ult i32 %t, %n
  %row = mul i32 %t, %pitch
  %col = shl i32 %k, 5
  %half = and i32 %l, 16
  %start = add i32 %row, %col
  %idx = add i32 %start, %half
  br i1 %valid, label %load, label %write
load:
  br i1 %small, label %narrow, label %wide
narrow:
  %hp = getelementptr half, ptr addrspace(1) %src, i32 %idx
  %hv = load <16 x half>, ptr addrspace(1) %hp, align 16
  br label %write
wide:
  %p = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %f = load <16 x float>, ptr addrspace(1) %p, align 16
  %v = fptrunc <16 x float> %f to <16 x half>
  br label %write
write:
  %a = phi <16 x half> [%v,%wide],[%hv,%narrow],[zeroinitializer,%entry]
  %panel = mul i32 %b, %cols
  %j = add i32 %panel, %col
  %index = add i32 %j, %l
  %dst = getelementptr <16 x half>, ptr addrspace(1) %out, i32 %index
  store <16 x half> %a, ptr addrspace(1) %dst, align 16
  ret void
}

define amdgpu_kernel void @pack_q8(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %stride, i32 %rows) #0 {
  %k = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %base = shl i32 %b, 4
  %r = add i32 %base, %lane
  %lim = sub i32 %rows, 1
  %rr = call i32 @llvm.umin.i32(i32 %r, i32 %lim)
  %row = mul i32 %rr, %stride
  %col = mul i32 %k, 34
  %half = and i32 %l, 16
  %start = add i32 %row, %col
  %block = getelementptr i8, ptr addrspace(1) %src, i32 %start
  %off = add i32 %half, 2
  %p = getelementptr i8, ptr addrspace(1) %block, i32 %off
  %codes = load <16 x i8>, ptr addrspace(1) %p, align 2
  %panel = mul i32 %base, %stride
  %ko = shl i32 %col, 4
  %j = add i32 %panel, %ko
  %dst = getelementptr i8, ptr addrspace(1) %out, i32 %j
  %pair = shl i32 %lane, 5
  %o = add i32 %pair, %half
  %index = add i32 %o, 32
  %dp = getelementptr i8, ptr addrspace(1) %dst, i32 %index
  ; [a,c,b,d] puts a,b and c,d in alternate bytes for packed conversion.
  %swapped = shufflevector <16 x i8> %codes, <16 x i8> poison, <16 x i32> <i32 0, i32 2, i32 1, i32 3, i32 4, i32 6, i32 5, i32 7, i32 8, i32 10, i32 9, i32 11, i32 12, i32 14, i32 13, i32 15>
  %signed = bitcast <16 x i8> %swapped to <4 x i32>
  %flip = xor <4 x i32> %signed, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  %biased = bitcast <4 x i32> %flip to <16 x i8>
  store <16 x i8> %biased, ptr addrspace(1) %dp, align 16
  %even = icmp eq i32 %half, 0
  br i1 %even, label %scale, label %done
scale:
  %d = load half, ptr addrspace(1) %block, align 2
  %sp = getelementptr half, ptr addrspace(1) %dst, i32 %lane
  store half %d, ptr addrspace(1) %sp, align 2
  br label %done
done:
  ret void
}

define amdgpu_kernel void @wmma_tile1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1)
  ret void
}

define amdgpu_kernel void @wmma_tile4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1)
  ret void
}

define amdgpu_kernel void @wmma_tile2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1)
  ret void
}

define internal <8 x float> @hc_mix_accum(ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t, i32 %n, i32 %s, <8 x float> %gate, <8 x float> %acc) alwaysinline {
entry:
  %valid = icmp ult i32 %t, %n
  br i1 %valid, label %body, label %done
body:
  %tbase = shl i32 %t, 13
  %sbase = shl i32 %s, 11
  %ts = add i32 %tbase, %sbase
  ; Load contiguous halves of a row, then restore WMMA's even/odd lanes.
  %upper = icmp ne i32 %parity, 0
  %half = shl i32 %parity, 3
  %col = add i32 %mb, %half
  %base = add i32 %ts, %col
  %ptr = getelementptr float, ptr addrspace(1) %norm, i32 %base
  br i1 %halfNorm, label %expand, label %full
expand:
  %hp = getelementptr half, ptr addrspace(1) %norm, i32 %base
  %hv = load <8 x half>, ptr addrspace(1) %hp, align 16
  %expanded = fpext <8 x half> %hv to <8 x float>
  br label %unpack
full:
  %raw = load <8 x float>, ptr addrspace(1) %ptr, align 16
  %compact = icmp ne ptr addrspace(1) %rms, null
  br i1 %compact, label %rebuild, label %unpack
rebuild:
  ; Match residual_body's FP32 multiplication order before lane exchange.
  %row0 = shl i32 %t, 2
  %row = add i32 %row0, %s
  %sp = getelementptr float, ptr addrspace(1) %rms, i32 %row
  %scale = load float, ptr addrspace(1) %sp
  %one = insertelement <8 x float> poison, float %scale, i32 0
  %sc = shufflevector <8 x float> %one, <8 x float> poison, <8 x i32> zeroinitializer
  %wi = add i32 %sbase, %col
  %wp = getelementptr float, ptr addrspace(1) %wt, i32 %wi
  %weight = load <8 x float>, ptr addrspace(1) %wp, align 16
  %scaled = fmul <8 x float> %raw, %sc
  %rebuilt = fmul <8 x float> %scaled, %weight
  br label %unpack
unpack:
  %data = phi <8 x float> [%expanded,%expand],[%raw,%full],[%rebuilt,%rebuild]
  %even = shufflevector <8 x float> %data, <8 x float> poison, <4 x i32> <i32 0,i32 2,i32 4,i32 6>
  %odd = shufflevector <8 x float> %data, <8 x float> poison, <4 x i32> <i32 1,i32 3,i32 5,i32 7>
  %exchange = select i1 %upper, <4 x float> %even, <4 x float> %odd
  %other3 = call <4 x float> @exchange4(<4 x float> %exchange)
  %lo = select i1 %upper, <4 x float> %other3, <4 x float> %even
  %hi = select i1 %upper, <4 x float> %odd, <4 x float> %other3
  %values = shufflevector <4 x float> %lo, <4 x float> %hi, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  br label %loop
loop:
  %j = phi i32 [0,%unpack],[%inc,%loop]
  %cur = phi <8 x float> [%acc,%unpack],[%next,%loop]
  %v = extractelement <8 x float> %values, i32 %j
  %g = extractelement <8 x float> %gate, i32 %j
  %sig = call float @sigmoid(float %g)
  %w = fmul float %v, %sig
  %part = fmul float %w, 0.25
  %old = extractelement <8 x float> %cur, i32 %j
  %sum = fadd float %old, %part
  %next = insertelement <8 x float> %cur, float %sum, i32 %j
  %inc = add i32 %j, 1
  %more = icmp ult i32 %inc, 8
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  %res = phi <8 x float> [%acc,%entry],[%next,%loop]
  ret <8 x float> %res
}

; Fused HC up projection (8192 x 256, Q8_0 tiled) and 4-stream sigmoid mix.
; Eliminates writing and re-reading the 8192-wide intermediate gate tensor.
define amdgpu_kernel void @wmma_hc_mix(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @wmma_hc_factors(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @wmma_hc_half(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i1 true, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define internal void @hc_body(i1 %halfNorm, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n) alwaysinline {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %sd = shl i32 %lane, 1
  %data = shl i32 %lane, 5
  %code = add i32 %data, 32
  %bid = shl i32 %b, 1
  %tb = shl i32 %bid, 4
  %t0 = add i32 %tb, %lane
  %t1 = add i32 %t0, 16
  %panel = shl i32 %bid, 8
  %xi = add i32 %panel, %lane
  %xp0 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %xp1 = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 256
  br label %stream
stream:
  %s = phi i32 [0,%entry],[%snext,%stream_end]
  %out0 = phi <8 x float> [zeroinitializer,%entry],[%mix0,%stream_end]
  %out1 = phi <8 x float> [zeroinitializer,%entry],[%mix1,%stream_end]
  %soff = shl i32 %s, 7
  %tile = add i32 %m, %soff
  %wi = mul i32 %tile, 4352
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  br label %kloop
kloop:
  %i = phi i32 [0,%stream],[%inext,%kloop]
  %g0 = phi <8 x float> [zeroinitializer,%stream],[%a0_next,%kloop]
  %g1 = phi <8 x float> [zeroinitializer,%stream],[%a1_next,%kloop]
  %offset = mul i32 %i, 544
  %block = getelementptr i8, ptr addrspace(1) %wp, i32 %offset
  %sp = getelementptr i8, ptr addrspace(1) %block, i32 %sd
  %d = load half, ptr addrspace(1) %sp, align 2
  %f = insertelement <16 x half> poison, half %d, i32 0
  %scale = shufflevector <16 x half> %f, <16 x half> poison, <16 x i32> zeroinitializer
  %p0 = getelementptr i8, ptr addrspace(1) %block, i32 %code
  %p1 = getelementptr i8, ptr addrspace(1) %p0, i32 16
  %q0 = load <16 x i8>, ptr addrspace(1) %p0, align 16
  %q1 = load <16 x i8>, ptr addrspace(1) %p1, align 16
  %h0 = call <16 x half> @unpack_q8(<16 x i8> %q0)
  %h1 = call <16 x half> @unpack_q8(<16 x i8> %q1)
  %a0 = fmul <16 x half> %scale, %h0
  %a1 = fmul <16 x half> %scale, %h1
  %k = shl i32 %i, 5
  %x00 = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 %k
  %x10 = getelementptr <16 x half>, ptr addrspace(1) %x00, i32 16
  %b00 = load <16 x half>, ptr addrspace(1) %x00, align 16
  %b10 = load <16 x half>, ptr addrspace(1) %x10, align 16
  %p0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b00, <8 x float> %g0)
  %a0_next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b10, <8 x float> %p0_0)
  %x01 = getelementptr <16 x half>, ptr addrspace(1) %xp1, i32 %k
  %x11 = getelementptr <16 x half>, ptr addrspace(1) %x01, i32 16
  %b01 = load <16 x half>, ptr addrspace(1) %x01, align 16
  %b11 = load <16 x half>, ptr addrspace(1) %x11, align 16
  %p0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b01, <8 x float> %g1)
  %a1_next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b11, <8 x float> %p0_1)
  %inext = add i32 %i, 1
  %kmore = icmp ult i32 %inext, 8
  br i1 %kmore, label %kloop, label %stream_end, !llvm.loop !4
stream_end:
  %mix0 = call <8 x float> @hc_mix_accum(ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t0, i32 %n, i32 %s, <8 x float> %a0_next, <8 x float> %out0)
  %mix1 = call <8 x float> @hc_mix_accum(ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t1, i32 %n, i32 %s, <8 x float> %a1_next, <8 x float> %out1)
  %snext = add i32 %s, 1
  %smore = icmp ult i32 %snext, 4
  br i1 %smore, label %stream, label %finish
finish:
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t0, <8 x float> %mix0)
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t1, <8 x float> %mix1)
  ret void
}

; Four adjacent 16-row panels share one workgroup and the activation cache.
define amdgpu_kernel void @wmma_group4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #60 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 4)
  ret void
}

!702 = distinct !{!702, !703}
!703 = !{!"llvm.loop.unroll.count", i32 4}

; Wide input projections: 256 weight rows x 128 tokens per workgroup.
; Eight waves share the input and each accumulates 32 x 128 outputs.
; Keep the two K16 products of every Q8_0 block in wmma_group4 order.
declare void @llvm.amdgcn.sched.barrier(i32 immarg) convergent
@wmma_qkv_x = internal addrspace(3) global [512 x <16 x half>] undef, align 16

define amdgpu_kernel void @wmma_qkv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #93 {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %z = call i32 @llvm.amdgcn.workgroup.id.z()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %tid, 15
  %odd = and i32 %tid, 16
  %parity = lshr i32 %odd, 4
  %wave = lshr i32 %tid, 5
  %first = mul i32 %group, 8
  %idx = add i32 %first, %wave
  %sub = mul i32 %idx, 32
  %stripe = mul i32 %z, 512
  %mb = add i32 %stripe, %sub
  %sd = shl i32 %lane, 1
  %data = shl i32 %lane, 5
  %code0 = add i32 %data, 32
  %code1 = add i32 %data, 48
  %bid = mul i32 %b, 8
  %tb = shl i32 %bid, 4
  %token = add i32 %tb, %lane
  %groups = lshr i32 %cols, 5
  %row0 = add i32 %mb, 0
  %wo0 = mul i32 %row0, %stride
  %wp0 = getelementptr i8, ptr addrspace(1) %w, i32 %wo0
  %row1 = add i32 %mb, 16
  %wo1 = mul i32 %row1, %stride
  %wp1 = getelementptr i8, ptr addrspace(1) %w, i32 %wo1
  %t0 = add i32 %token, 0
  %t1 = add i32 %token, 16
  %t2 = add i32 %token, 32
  %t3 = add i32 %token, 48
  %t4 = add i32 %token, 64
  %t5 = add i32 %token, 80
  %t6 = add i32 %token, 96
  %t7 = add i32 %token, 112
  %bx = add i32 %bid, %wave
  %panel = mul i32 %bx, %cols
  %l = and i32 %tid, 31
  %xi = add i32 %panel, %l
  %xp = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %input_init = load <16 x half>, ptr addrspace(1) %xp, align 16
  %scale0_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %sd
  %d0_init = load half, ptr addrspace(1) %scale0_init, align 2
  %q00_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %code0
  %codes00_init = load <16 x i8>, ptr addrspace(1) %q00_init, align 16
  %q01_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %code1
  %codes01_init = load <16 x i8>, ptr addrspace(1) %q01_init, align 16
  %scale1_init = getelementptr i8, ptr addrspace(1) %wp1, i32 %sd
  %d1_init = load half, ptr addrspace(1) %scale1_init, align 2
  %q10_init = getelementptr i8, ptr addrspace(1) %wp1, i32 %code0
  %codes10_init = load <16 x i8>, ptr addrspace(1) %q10_init, align 16
  %q11_init = getelementptr i8, ptr addrspace(1) %wp1, i32 %code1
  %codes11_init = load <16 x i8>, ptr addrspace(1) %q11_init, align 16
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %sum00 = phi <8 x float> [zeroinitializer,%entry],[%acc00,%loop]
  %sum01 = phi <8 x float> [zeroinitializer,%entry],[%acc01,%loop]
  %sum02 = phi <8 x float> [zeroinitializer,%entry],[%acc02,%loop]
  %sum03 = phi <8 x float> [zeroinitializer,%entry],[%acc03,%loop]
  %sum04 = phi <8 x float> [zeroinitializer,%entry],[%acc04,%loop]
  %sum05 = phi <8 x float> [zeroinitializer,%entry],[%acc05,%loop]
  %sum06 = phi <8 x float> [zeroinitializer,%entry],[%acc06,%loop]
  %sum07 = phi <8 x float> [zeroinitializer,%entry],[%acc07,%loop]
  %sum10 = phi <8 x float> [zeroinitializer,%entry],[%acc10,%loop]
  %sum11 = phi <8 x float> [zeroinitializer,%entry],[%acc11,%loop]
  %sum12 = phi <8 x float> [zeroinitializer,%entry],[%acc12,%loop]
  %sum13 = phi <8 x float> [zeroinitializer,%entry],[%acc13,%loop]
  %sum14 = phi <8 x float> [zeroinitializer,%entry],[%acc14,%loop]
  %sum15 = phi <8 x float> [zeroinitializer,%entry],[%acc15,%loop]
  %sum16 = phi <8 x float> [zeroinitializer,%entry],[%acc16,%loop]
  %sum17 = phi <8 x float> [zeroinitializer,%entry],[%acc17,%loop]
  %input = phi <16 x half> [%input_init,%entry],[%input_next,%loop]
  %d0 = phi half [%d0_init,%entry],[%d0_next,%loop]
  %codes00 = phi <16 x i8> [%codes00_init,%entry],[%codes00_next,%loop]
  %codes01 = phi <16 x i8> [%codes01_init,%entry],[%codes01_next,%loop]
  %d1 = phi half [%d1_init,%entry],[%d1_next,%loop]
  %codes10 = phi <16 x i8> [%codes10_init,%entry],[%codes10_next,%loop]
  %codes11 = phi <16 x i8> [%codes11_init,%entry],[%codes11_next,%loop]
  ; Alternate two 8 KiB LDS panels. The preceding barrier protects the other panel.
  %side = and i32 %i, 1
  %sideOffset = mul i32 %side, 256
  %write = add i32 %sideOffset, %tid
  %read = add i32 %sideOffset, %lane
  %dest = getelementptr <16 x half>, ptr addrspace(3) @wmma_qkv_x, i32 %write
  %local = getelementptr <16 x half>, ptr addrspace(3) @wmma_qkv_x, i32 %read
  store <16 x half> %input, ptr addrspace(3) %dest, align 16
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  ; Wrap the unused final prefetch to the first legal Q8 block.
  %future = select i1 %more, i32 %next, i32 0
  %k_next = shl i32 %future, 5
  %offset_next = mul i32 %future, 544
  %src_next = getelementptr <16 x half>, ptr addrspace(1) %xp, i32 %k_next
  %input_next = load <16 x half>, ptr addrspace(1) %src_next, align 16
  %block0_next = getelementptr i8, ptr addrspace(1) %wp0, i32 %offset_next
  %block1_next = getelementptr i8, ptr addrspace(1) %wp1, i32 %offset_next
  %scale0_next = getelementptr i8, ptr addrspace(1) %block0_next, i32 %sd
  %d0_next = load half, ptr addrspace(1) %scale0_next, align 2
  %q00_next = getelementptr i8, ptr addrspace(1) %block0_next, i32 %code0
  %codes00_next = load <16 x i8>, ptr addrspace(1) %q00_next, align 16
  %q01_next = getelementptr i8, ptr addrspace(1) %block0_next, i32 %code1
  %codes01_next = load <16 x i8>, ptr addrspace(1) %q01_next, align 16
  %scale1_next = getelementptr i8, ptr addrspace(1) %block1_next, i32 %sd
  %d1_next = load half, ptr addrspace(1) %scale1_next, align 2
  %q10_next = getelementptr i8, ptr addrspace(1) %block1_next, i32 %code0
  %codes10_next = load <16 x i8>, ptr addrspace(1) %q10_next, align 16
  %q11_next = getelementptr i8, ptr addrspace(1) %block1_next, i32 %code1
  %codes11_next = load <16 x i8>, ptr addrspace(1) %q11_next, align 16
  ; Keep next-block loads ahead of this block's matrix instructions.
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %s00 = insertelement <16 x half> poison, half %d0, i32 0
  %bcast00 = shufflevector <16 x half> %s00, <16 x half> poison, <16 x i32> zeroinitializer
  %h00 = call <16 x half> @unpack_q8(<16 x i8> %codes00)
  %a00 = fmul <16 x half> %h00, %bcast00
  %s10 = insertelement <16 x half> poison, half %d1, i32 0
  %bcast10 = shufflevector <16 x half> %s10, <16 x half> poison, <16 x i32> zeroinitializer
  %h10 = call <16 x half> @unpack_q8(<16 x i8> %codes10)
  %a10 = fmul <16 x half> %h10, %bcast10
  %ptr00 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 0
  %act00 = load <16 x half>, ptr addrspace(3) %ptr00, align 16
  %partial00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act00, <8 x float> %sum00)
  %partial10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act00, <8 x float> %sum10)
  %ptr10 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 32
  %act10 = load <16 x half>, ptr addrspace(3) %ptr10, align 16
  %partial01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act10, <8 x float> %sum01)
  %partial11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act10, <8 x float> %sum11)
  %ptr20 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 64
  %act20 = load <16 x half>, ptr addrspace(3) %ptr20, align 16
  %partial02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act20, <8 x float> %sum02)
  %partial12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act20, <8 x float> %sum12)
  %ptr30 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 96
  %act30 = load <16 x half>, ptr addrspace(3) %ptr30, align 16
  %partial03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act30, <8 x float> %sum03)
  %partial13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act30, <8 x float> %sum13)
  %ptr40 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 128
  %act40 = load <16 x half>, ptr addrspace(3) %ptr40, align 16
  %partial04 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act40, <8 x float> %sum04)
  %partial14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act40, <8 x float> %sum14)
  %ptr50 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 160
  %act50 = load <16 x half>, ptr addrspace(3) %ptr50, align 16
  %partial05 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act50, <8 x float> %sum05)
  %partial15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act50, <8 x float> %sum15)
  %ptr60 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 192
  %act60 = load <16 x half>, ptr addrspace(3) %ptr60, align 16
  %partial06 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act60, <8 x float> %sum06)
  %partial16 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act60, <8 x float> %sum16)
  %ptr70 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 224
  %act70 = load <16 x half>, ptr addrspace(3) %ptr70, align 16
  %partial07 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act70, <8 x float> %sum07)
  %partial17 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act70, <8 x float> %sum17)
  %s01 = insertelement <16 x half> poison, half %d0, i32 0
  %bcast01 = shufflevector <16 x half> %s01, <16 x half> poison, <16 x i32> zeroinitializer
  %h01 = call <16 x half> @unpack_q8(<16 x i8> %codes01)
  %a01 = fmul <16 x half> %h01, %bcast01
  %s11 = insertelement <16 x half> poison, half %d1, i32 0
  %bcast11 = shufflevector <16 x half> %s11, <16 x half> poison, <16 x i32> zeroinitializer
  %h11 = call <16 x half> @unpack_q8(<16 x i8> %codes11)
  %a11 = fmul <16 x half> %h11, %bcast11
  %ptr01 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 16
  %act01 = load <16 x half>, ptr addrspace(3) %ptr01, align 16
  %acc00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act01, <8 x float> %partial00)
  %acc10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act01, <8 x float> %partial10)
  %ptr11 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 48
  %act11 = load <16 x half>, ptr addrspace(3) %ptr11, align 16
  %acc01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act11, <8 x float> %partial01)
  %acc11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act11, <8 x float> %partial11)
  %ptr21 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 80
  %act21 = load <16 x half>, ptr addrspace(3) %ptr21, align 16
  %acc02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act21, <8 x float> %partial02)
  %acc12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act21, <8 x float> %partial12)
  %ptr31 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 112
  %act31 = load <16 x half>, ptr addrspace(3) %ptr31, align 16
  %acc03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act31, <8 x float> %partial03)
  %acc13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act31, <8 x float> %partial13)
  %ptr41 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 144
  %act41 = load <16 x half>, ptr addrspace(3) %ptr41, align 16
  %acc04 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act41, <8 x float> %partial04)
  %acc14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act41, <8 x float> %partial14)
  %ptr51 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 176
  %act51 = load <16 x half>, ptr addrspace(3) %ptr51, align 16
  %acc05 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act51, <8 x float> %partial05)
  %acc15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act51, <8 x float> %partial15)
  %ptr61 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 208
  %act61 = load <16 x half>, ptr addrspace(3) %ptr61, align 16
  %acc06 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act61, <8 x float> %partial06)
  %acc16 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act61, <8 x float> %partial16)
  %ptr71 = getelementptr <16 x half>, ptr addrspace(3) %local, i32 240
  %act71 = load <16 x half>, ptr addrspace(3) %ptr71, align 16
  %acc07 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act71, <8 x float> %partial07)
  %acc17 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act71, <8 x float> %partial17)
  br i1 %more, label %loop, label %output, !llvm.loop !725
output:
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t0, <8 x float> %acc00)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t1, <8 x float> %acc01)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t2, <8 x float> %acc02)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t3, <8 x float> %acc03)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t4, <8 x float> %acc04)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t5, <8 x float> %acc05)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t6, <8 x float> %acc06)
  call void @save_tile(ptr addrspace(1) %y, i32 %row0, i32 %parity, i32 %rows, i32 %n, i32 %t7, <8 x float> %acc07)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t0, <8 x float> %acc10)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t1, <8 x float> %acc11)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t2, <8 x float> %acc12)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t3, <8 x float> %acc13)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t4, <8 x float> %acc14)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t5, <8 x float> %acc15)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t6, <8 x float> %acc16)
  call void @save_tile(ptr addrspace(1) %y, i32 %row1, i32 %parity, i32 %rows, i32 %n, i32 %t7, <8 x float> %acc17)
  ret void
}
!725 = distinct !{!725,!726}
!726 = !{!"llvm.loop.unroll.disable"}

; Reorder BF16 weights without conversion. Round FP32 activations to
; nearest BF16, ties to even. Both use pack_half's 16-row panel order.
define amdgpu_kernel void @pack_bf16(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %cols, i32 %pitch, i32 %n, i32 %raw) #0 {
entry:
  %k = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %base = shl i32 %b, 4
  %t = add i32 %base, %lane
  %valid = icmp ult i32 %t, %n
  %row = mul i32 %t, %pitch
  %col = shl i32 %k, 5
  %half = and i32 %l, 16
  %start = add i32 %row, %col
  %idx = add i32 %start, %half
  br i1 %valid, label %load, label %write
load:
  %wide = icmp eq i32 %raw, 0
  br i1 %wide, label %convert, label %copy
copy:
  %src16 = getelementptr i16, ptr addrspace(1) %src, i32 %idx
  %h = load <16 x half>, ptr addrspace(1) %src16, align 16
  br label %write
convert:
  %p = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %f = load <16 x float>, ptr addrspace(1) %p, align 16
  %bits = bitcast <16 x float> %f to <16 x i32>
  %upper = lshr <16 x i32> %bits, splat (i32 16)
  %low = and <16 x i32> %upper, splat (i32 1)
  %bias = add <16 x i32> %low, splat (i32 32767)
  %rounded = add <16 x i32> %bits, %bias
  %high = lshr <16 x i32> %rounded, splat (i32 16)
  %short = trunc <16 x i32> %high to <16 x i16>
  %v = bitcast <16 x i16> %short to <16 x half>
  br label %write
write:
  %a = phi <16 x half> [%v,%convert],[%h,%copy],[zeroinitializer,%entry]
  %panel = mul i32 %b, %cols
  %j = add i32 %panel, %col
  %index = add i32 %j, %l
  %dst = getelementptr <16 x half>, ptr addrspace(1) %out, i32 %index
  store <16 x half> %a, ptr addrspace(1) %dst, align 16
  ret void
}

declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16>, <16 x i16>, <8 x float>)

; F16 router: accumulate the low and high K16 halves independently as
; Gufo's unquantized projection does. Join the two FP32 chains once.
define amdgpu_kernel void @project_router(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 6
  %token = add i32 %tb, %lane
  %panel = shl i32 %m, 11
  %xi = shl i32 %b, 13
  %wi = add i32 %panel, %lane
  %ti = add i32 %xi, %lane
  %wp = getelementptr <16 x half>, ptr addrspace(1) %w, i32 %wi
  %xp = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %ti
  br label %loop
loop:
  %k = phi i32 [0,%entry],[%next,%loop]
  %s0 = phi <8 x float> [zeroinitializer,%entry],[%a0,%loop]
  %h0 = phi <8 x float> [zeroinitializer,%entry],[%z0,%loop]
  %s1 = phi <8 x float> [zeroinitializer,%entry],[%a1,%loop]
  %h1 = phi <8 x float> [zeroinitializer,%entry],[%z1,%loop]
  %s2 = phi <8 x float> [zeroinitializer,%entry],[%a2,%loop]
  %h2 = phi <8 x float> [zeroinitializer,%entry],[%z2,%loop]
  %s3 = phi <8 x float> [zeroinitializer,%entry],[%a3,%loop]
  %h3 = phi <8 x float> [zeroinitializer,%entry],[%z3,%loop]
  %p = getelementptr <16 x half>, ptr addrspace(1) %wp, i32 %k
  %q = getelementptr <16 x half>, ptr addrspace(1) %p, i32 16
  %w0 = load <16 x half>, ptr addrspace(1) %p, align 16
  %w1 = load <16 x half>, ptr addrspace(1) %q, align 16
  %xk = getelementptr <16 x half>, ptr addrspace(1) %xp, i32 %k
  %p0 = getelementptr <16 x half>, ptr addrspace(1) %xk, i32 0
  %q0 = getelementptr <16 x half>, ptr addrspace(1) %p0, i32 16
  %lo0 = load <16 x half>, ptr addrspace(1) %p0, align 16
  %hi0 = load <16 x half>, ptr addrspace(1) %q0, align 16
  %a0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo0, <8 x float> %s0)
  %z0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi0, <8 x float> %h0)
  %p1 = getelementptr <16 x half>, ptr addrspace(1) %xk, i32 2048
  %q1 = getelementptr <16 x half>, ptr addrspace(1) %p1, i32 16
  %lo1 = load <16 x half>, ptr addrspace(1) %p1, align 16
  %hi1 = load <16 x half>, ptr addrspace(1) %q1, align 16
  %a1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo1, <8 x float> %s1)
  %z1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi1, <8 x float> %h1)
  %p2 = getelementptr <16 x half>, ptr addrspace(1) %xk, i32 4096
  %q2 = getelementptr <16 x half>, ptr addrspace(1) %p2, i32 16
  %lo2 = load <16 x half>, ptr addrspace(1) %p2, align 16
  %hi2 = load <16 x half>, ptr addrspace(1) %q2, align 16
  %a2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo2, <8 x float> %s2)
  %z2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi2, <8 x float> %h2)
  %p3 = getelementptr <16 x half>, ptr addrspace(1) %xk, i32 6144
  %q3 = getelementptr <16 x half>, ptr addrspace(1) %p3, i32 16
  %lo3 = load <16 x half>, ptr addrspace(1) %p3, align 16
  %hi3 = load <16 x half>, ptr addrspace(1) %q3, align 16
  %a3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo3, <8 x float> %s3)
  %z3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi3, <8 x float> %h3)
  %next = add i32 %k, 32
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %loop, label %save, !llvm.loop !4
save:
  %out0 = fadd <8 x float> %a0, %z0
  %t0 = add i32 %token, 0
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t0, <8 x float> %out0)
  %out1 = fadd <8 x float> %a1, %z1
  %t1 = add i32 %token, 16
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t1, <8 x float> %out1)
  %out2 = fadd <8 x float> %a2, %z2
  %t2 = add i32 %token, 32
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t2, <8 x float> %out2)
  %out3 = fadd <8 x float> %a3, %z3
  %t3 = add i32 %token, 48
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t3, <8 x float> %out3)
  ret void
}

; BF16 index and PLE projections use one FP32 chain in K order.
define amdgpu_kernel void @project_index(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 6
  %token = add i32 %tb, %lane
  %panel = shl i32 %m, 11
  %xi = shl i32 %b, 13
  %wi = add i32 %panel, %lane
  %ti = add i32 %xi, %lane
  %wp = getelementptr <16 x i16>, ptr addrspace(1) %w, i32 %wi
  %xp = getelementptr <16 x i16>, ptr addrspace(1) %x, i32 %ti
  br label %loop
loop:
  %k = phi i32 [0,%entry],[%next,%loop]
  %s0 = phi <8 x float> [zeroinitializer,%entry],[%a0,%loop]
  %s1 = phi <8 x float> [zeroinitializer,%entry],[%a1,%loop]
  %s2 = phi <8 x float> [zeroinitializer,%entry],[%a2,%loop]
  %s3 = phi <8 x float> [zeroinitializer,%entry],[%a3,%loop]
  %p = getelementptr <16 x i16>, ptr addrspace(1) %wp, i32 %k
  %q = getelementptr <16 x i16>, ptr addrspace(1) %p, i32 16
  %w0 = load <16 x i16>, ptr addrspace(1) %p, align 16
  %w1 = load <16 x i16>, ptr addrspace(1) %q, align 16
  %xk = getelementptr <16 x i16>, ptr addrspace(1) %xp, i32 %k
  %p0 = getelementptr <16 x i16>, ptr addrspace(1) %xk, i32 0
  %q0 = getelementptr <16 x i16>, ptr addrspace(1) %p0, i32 16
  %lo0 = load <16 x i16>, ptr addrspace(1) %p0, align 16
  %hi0 = load <16 x i16>, ptr addrspace(1) %q0, align 16
  %v0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w0, <16 x i16> %lo0, <8 x float> %s0)
  %a0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w1, <16 x i16> %hi0, <8 x float> %v0)
  %p1 = getelementptr <16 x i16>, ptr addrspace(1) %xk, i32 2048
  %q1 = getelementptr <16 x i16>, ptr addrspace(1) %p1, i32 16
  %lo1 = load <16 x i16>, ptr addrspace(1) %p1, align 16
  %hi1 = load <16 x i16>, ptr addrspace(1) %q1, align 16
  %v1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w0, <16 x i16> %lo1, <8 x float> %s1)
  %a1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w1, <16 x i16> %hi1, <8 x float> %v1)
  %p2 = getelementptr <16 x i16>, ptr addrspace(1) %xk, i32 4096
  %q2 = getelementptr <16 x i16>, ptr addrspace(1) %p2, i32 16
  %lo2 = load <16 x i16>, ptr addrspace(1) %p2, align 16
  %hi2 = load <16 x i16>, ptr addrspace(1) %q2, align 16
  %v2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w0, <16 x i16> %lo2, <8 x float> %s2)
  %a2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w1, <16 x i16> %hi2, <8 x float> %v2)
  %p3 = getelementptr <16 x i16>, ptr addrspace(1) %xk, i32 6144
  %q3 = getelementptr <16 x i16>, ptr addrspace(1) %p3, i32 16
  %lo3 = load <16 x i16>, ptr addrspace(1) %p3, align 16
  %hi3 = load <16 x i16>, ptr addrspace(1) %q3, align 16
  %v3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w0, <16 x i16> %lo3, <8 x float> %s3)
  %a3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %w1, <16 x i16> %hi3, <8 x float> %v3)
  %next = add i32 %k, 32
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %loop, label %save, !llvm.loop !4
save:
  %t0 = add i32 %token, 0
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t0, <8 x float> %a0)
  %t1 = add i32 %token, 16
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t1, <8 x float> %a1)
  %t2 = add i32 %token, 32
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t2, <8 x float> %a2)
  %t3 = add i32 %token, 48
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t3, <8 x float> %a3)
  ret void
}

; gfx1151 WMMA. A wave produces a 16-row x 16-position tile. Both half
; waves present identical operands and receive alternating rows of C.
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)

define amdgpu_kernel void @wmma_q8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 8)
  ret void
}

define amdgpu_kernel void @wmma_draft(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1)
  ret void
}

define amdgpu_kernel void @wmma_dense_12(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 12)
  ret void
}

define amdgpu_kernel void @wmma_dense_13(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 13)
  ret void
}

define amdgpu_kernel void @wmma_dense_14(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 14)
  ret void
}

define internal void @wmma_dense(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind) alwaysinline {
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
  switch i32 %kind, label %packed [ i32 1, label %half
                                   i32 8, label %q8 ]
packed:
  %own = call <16 x half> @dense_k16(ptr addrspace(1) %wp, i32 %i, i32 %parity, i32 %kind)
  %peer = call <16 x half> @swap_half16(<16 x half> %own)
  %lower = icmp eq i32 %parity, 0
  %lo16 = select i1 %lower, <16 x half> %own, <16 x half> %peer
  %hi16 = select i1 %lower, <16 x half> %peer, <16 x half> %own
  br label %compute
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
  %a0 = phi <16 x half> [%f0,%half],[%qv0,%q8],[%lo16,%packed]
  %a1 = phi <16 x half> [%f1,%half],[%qv1,%q8],[%hi16,%packed]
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
; A single dense tile has only one FP32 accumulator. Unroll all eight
; K32 groups together to reuse quantization metadata and overlap loads.
; Keep the smaller unroll for multi-tile accumulators and Q8 panels.
define internal <8 x float> @dense_single_tile(ptr addrspace(1) %wp, ptr addrspace(1) %xp_0, i32 %groups, i32 %lane, i32 %parity, i32 %stride, i32 %kind) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %sum_0 = phi <8 x float> [zeroinitializer,%entry],[%acc_0,%loop]
  %pairW = call {<16 x half>, <16 x half>} @panel_weights(ptr addrspace(1) %wp, i32 %i, i32 %lane, i32 %parity, i32 %stride, i32 %kind)
  %a0 = extractvalue {<16 x half>, <16 x half>} %pairW, 0
  %a1 = extractvalue {<16 x half>, <16 x half>} %pairW, 1
  %k = shl i32 %i, 5
  %x0_0 = getelementptr <16 x half>, ptr addrspace(1) %xp_0, i32 %k
  %x1_0 = getelementptr <16 x half>, ptr addrspace(1) %x0_0, i32 16
  %b0_0 = load <16 x half>, ptr addrspace(1) %x0_0, align 16
  %b1_0 = load <16 x half>, ptr addrspace(1) %x1_0, align 16
  %partial_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0_0, <8 x float> %sum_0)
  %acc_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1_0, <8 x float> %partial_0)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %done, !llvm.loop !8752
done:
  ret <8 x float> %acc_0
}

!8752 = distinct !{!8752, !8753}
!8753 = !{!"llvm.loop.unroll.count", i32 8}

; Each K32 block contains sixteen FP16 scales followed by sixteen
; rows of 32 biased bytes. Each wave reads one, two or four activation tiles.
define internal void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %tiles, i32 %waves, i32 %kind) alwaysinline {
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
  %single = icmp eq i32 %tiles, 1
  %dense = icmp ne i32 %kind, 8
  %short = and i1 %single, %dense
  br i1 %short, label %singleTile, label %loop
singleTile:
  %result = call <8 x float> @dense_single_tile(ptr addrspace(1) %wp, ptr addrspace(1) %xp_0, i32 %groups, i32 %lane, i32 %parity, i32 %stride, i32 %kind)
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t_0, <8 x float> %result)
  ret void
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %sum_0 = phi <8 x float> [zeroinitializer,%entry],[%acc_0,%loop]
  %sum_1 = phi <8 x float> [zeroinitializer,%entry],[%acc_1,%loop]
  %sum_2 = phi <8 x float> [zeroinitializer,%entry],[%acc_2,%loop]
  %sum_3 = phi <8 x float> [zeroinitializer,%entry],[%acc_3,%loop]
  %pairW = call {<16 x half>, <16 x half>} @panel_weights(ptr addrspace(1) %wp, i32 %i, i32 %lane, i32 %parity, i32 %stride, i32 %kind)
  %a0 = extractvalue {<16 x half>, <16 x half>} %pairW, 0
  %a1 = extractvalue {<16 x half>, <16 x half>} %pairW, 1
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
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 8)
  ret void
}

define amdgpu_kernel void @wmma_tile4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 8)
  ret void
}

define amdgpu_kernel void @wmma_tile2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 8)
  ret void
}

define internal <8 x float> @hc_mix_accum(i32 %width, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t, i32 %n, i32 %s, <8 x float> %gate, <8 x float> %acc) alwaysinline {
entry:
  %valid = icmp ult i32 %t, %n
  br i1 %valid, label %body, label %done
body:
  %span = shl i32 %width, 2
  %tbaseFull = mul i32 %t, %span
  %tbasePad = mul i32 %t, 8256
  %tbase = select i1 %halfNorm, i32 %tbasePad, i32 %tbaseFull
  %sbase = mul i32 %s, %width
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
  call void @hc_body(i32 2048, i32 256, i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @flash_hc_compact(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n, ptr addrspace(1) nonnull %rms, ptr addrspace(1) %wt) #0 {
  call void @hc_body(i32 2560, i32 320, i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @flash_hc_mix(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i32 2560, i32 320, i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @wmma_hc_factors(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i32 2048, i32 256, i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

define amdgpu_kernel void @wmma_hc_half(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n) #0 {
  call void @hc_body(i32 2048, i32 256, i1 true, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %mixed, i32 %n)
  ret void
}

declare <16 x float> @llvm.exp2.v16f32(<16 x float>)

; Activate HC bottleneck (0.25 * z * sigmoid(0.25 * z)), pack directly into
; 16-token FP16 WMMA panels, and extract the 4 raw injection coefficients.
define amdgpu_kernel void @hc_activate_pack(ptr addrspace(1) %src, ptr addrspace(1) %inject, ptr addrspace(1) %out, i32 %rows, i32 %n) #0 {
  call void @hc_activate_pack_impl(ptr addrspace(1) %src, ptr addrspace(1) %inject, ptr addrspace(1) %out, i32 %rows, i32 %n, i32 256)
  ret void
}

; Flash-Next has a separate injection projection and a 320-wide bottleneck.
define amdgpu_kernel void @flash_activate_pack(ptr addrspace(1) %src, ptr addrspace(1) %out, i32 %n) #0 {
  call void @hc_activate_pack_impl(ptr addrspace(1) %src, ptr addrspace(1) null, ptr addrspace(1) %out, i32 320, i32 %n, i32 320)
  ret void
}

define internal void @hc_activate_pack_impl(ptr addrspace(1) %src, ptr addrspace(1) %inject, ptr addrspace(1) %out, i32 %rows, i32 %n, i32 %rank) alwaysinline {
entry:
  %k = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %half = and i32 %l, 16
  %base = shl i32 %b, 4
  %t = add i32 %base, %lane
  %valid = icmp ult i32 %t, %n
  %col = shl i32 %k, 5
  br i1 %valid, label %load, label %write
load:
  %row = mul i32 %t, %rows
  %start = add i32 %row, %col
  %idx = add i32 %start, %half
  %p = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %f = load <16 x float>, ptr addrspace(1) %p, align 16
  %q = fmul <16 x float> %f, splat (float 0.25)
  %neg = fmul <16 x float> %q, splat (float 0xBFF7154760000000)
  %e = call <16 x float> @llvm.exp2.v16f32(<16 x float> %neg)
  %den = fadd <16 x float> %e, splat (float 1.0)
  %sig = fdiv <16 x float> splat (float 1.0), %den
  %act = fmul <16 x float> %q, %sig
  ; Match the FP32 rounding of flash_next_activate before FP16 packing.
  %flash = icmp eq i32 %rank, 320
  br i1 %flash, label %round, label %convert
round:
  %rounded = call <16 x float> asm sideeffect "", "=v,0"(<16 x float> %act)
  br label %convert
convert:
  %value = phi <16 x float> [%act,%load],[%rounded,%round]
  %v = fptrunc <16 x float> %value to <16 x half>
  %k0 = icmp eq i32 %k, 0
  %h0 = icmp eq i32 %half, 0
  %hasInj = icmp eq i32 %rows, 260
  %doInj0 = and i1 %k0, %h0
  %doInj = and i1 %doInj0, %hasInj
  br i1 %doInj, label %copy_inj, label %write
copy_inj:
  %injSrcIdx = add i32 %row, 256
  %injSrc = getelementptr float, ptr addrspace(1) %src, i32 %injSrcIdx
  %iv = load <4 x float>, ptr addrspace(1) %injSrc, align 16
  %injDstIdx = shl i32 %t, 2
  %injDst = getelementptr float, ptr addrspace(1) %inject, i32 %injDstIdx
  store <4 x float> %iv, ptr addrspace(1) %injDst, align 16
  br label %write
write:
  %a = phi <16 x half> [%v,%convert],[%v,%copy_inj],[zeroinitializer,%entry]
  %panel = mul i32 %b, %rank
  %j = add i32 %panel, %col
  %index = add i32 %j, %l
  %dst = getelementptr <16 x half>, ptr addrspace(1) %out, i32 %index
  store <16 x half> %a, ptr addrspace(1) %dst, align 16
  ret void
}

define internal <8 x i16> @hc_round_bf16(<8 x float> %f) alwaysinline {
  %bits = bitcast <8 x float> %f to <8 x i32>
  %upper = lshr <8 x i32> %bits, splat (i32 16)
  %low = and <8 x i32> %upper, splat (i32 1)
  %bias = add <8 x i32> %low, splat (i32 32767)
  %rounded = add <8 x i32> %bits, %bias
  %high = lshr <8 x i32> %rounded, splat (i32 16)
  %short = trunc <8 x i32> %high to <8 x i16>
  ret <8 x i16> %short
}

define internal void @hc_store_packed_pair(ptr addrspace(1) %dst, i32 %b16Base, i32 %m, i32 %lane, i32 %parity, i1 %v0, i1 %v1, <8 x i16> %q0, <8 x i16> %q1) alwaysinline {
  %isEven = icmp eq i32 %parity, 0
  %send16 = select i1 %isEven, <8 x i16> %q1, <8 x i16> %q0
  %send32 = bitcast <8 x i16> %send16 to <4 x i32>
  %w0 = extractelement <4 x i32> %send32, i32 0
  %r0 = call i32 @llvm.amdgcn.permlanex16(i32 %w0, i32 %w0, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p0 = insertelement <4 x i32> poison, i32 %r0, i32 0
  %w1 = extractelement <4 x i32> %send32, i32 1
  %r1 = call i32 @llvm.amdgcn.permlanex16(i32 %w1, i32 %w1, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p1 = insertelement <4 x i32> %p0, i32 %r1, i32 1
  %w2 = extractelement <4 x i32> %send32, i32 2
  %r2 = call i32 @llvm.amdgcn.permlanex16(i32 %w2, i32 %w2, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p2 = insertelement <4 x i32> %p1, i32 %r2, i32 2
  %w3 = extractelement <4 x i32> %send32, i32 3
  %r3 = call i32 @llvm.amdgcn.permlanex16(i32 %w3, i32 %w3, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p3 = insertelement <4 x i32> %p2, i32 %r3, i32 3
  %recv16 = bitcast <4 x i32> %p3 to <8 x i16>
  %even = select i1 %isEven, <8 x i16> %q0, <8 x i16> %recv16
  %odd = select i1 %isEven, <8 x i16> %recv16, <8 x i16> %q1
  %interleaved = shufflevector <8 x i16> %even, <8 x i16> %odd, <16 x i32> <i32 0,i32 8,i32 1,i32 9,i32 2,i32 10,i32 3,i32 11,i32 4,i32 12,i32 5,i32 13,i32 6,i32 14,i32 7,i32 15>
  %valid = select i1 %isEven, i1 %v0, i1 %v1
  %out16 = select i1 %valid, <16 x i16> %interleaved, <16 x i16> zeroinitializer
  %outHalf = bitcast <16 x i16> %out16 to <16 x half>
  %b16 = add i32 %b16Base, %parity
  %panelOff = shl i32 %b16, 11
  %colOff = shl i32 %m, 4
  %baseIdx = add i32 %panelOff, %colOff
  %idx = add i32 %baseIdx, %lane
  %outPtr = getelementptr <16 x half>, ptr addrspace(1) %dst, i32 %idx
  store <16 x half> %outHalf, ptr addrspace(1) %outPtr, align 16
  ret void
}

@hc_w8a8_lds = internal addrspace(3) global [144 x <4 x float>] undef, align 16

define internal void @hc_emit_w8a8_tile(ptr addrspace(1) %w8a8Out, i32 %tBase, i32 %colBase, i32 %tid, i32 %lane, i32 %parity, i32 %wave, <8 x float> %acc) alwaysinline {
  %merged = call <8 x float> @merge_tile(<8 x float> %acc, i32 %parity)
  %lo = shufflevector <8 x float> %merged, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %hi = shufflevector <8 x float> %merged, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %w4 = shl i32 %wave, 2
  %p2 = shl i32 %parity, 1
  %qHalf = or i32 %w4, %p2
  %qHalf1 = add i32 %qHalf, 1
  %tRow = mul i32 %lane, 9
  %sIdx0 = add i32 %tRow, %qHalf
  %sIdx1 = add i32 %tRow, %qHalf1
  %sp0 = getelementptr <4 x float>, ptr addrspace(3) @hc_w8a8_lds, i32 %sIdx0
  %sp1 = getelementptr <4 x float>, ptr addrspace(3) @hc_w8a8_lds, i32 %sIdx1
  store <4 x float> %lo, ptr addrspace(3) %sp0, align 16
  store <4 x float> %hi, ptr addrspace(3) %sp1, align 16
  call void @index_sync()
  %subCol = and i32 %tid, 7
  %tok0 = lshr i32 %tid, 3
  %tok1 = add i32 %tok0, 8
  %rRow0 = mul i32 %tok0, 9
  %rIdx0 = add i32 %rRow0, %subCol
  %rp0 = getelementptr <4 x float>, ptr addrspace(3) @hc_w8a8_lds, i32 %rIdx0
  %rv0 = load <4 x float>, ptr addrspace(3) %rp0, align 16
  %rRow1 = mul i32 %tok1, 9
  %rIdx1 = add i32 %rRow1, %subCol
  %rp1 = getelementptr <4 x float>, ptr addrspace(3) @hc_w8a8_lds, i32 %rIdx1
  %rv1 = load <4 x float>, ptr addrspace(3) %rp1, align 16
  %kOff = shl i32 %subCol, 2
  %kCol = add i32 %colBase, %kOff
  %l32 = and i32 %tid, 31
  %t0 = add i32 %tBase, %tok0
  %t1 = add i32 %tBase, %tok1
  call void @w8a8_quant(ptr addrspace(1) %w8a8Out, <4 x float> %rv0, i32 %l32, i32 %t0, i32 2048, i32 %kCol)
  call void @w8a8_quant(ptr addrspace(1) %w8a8Out, <4 x float> %rv1, i32 %l32, i32 %t1, i32 2048, i32 %kCol)
  call void @index_sync()
  ret void
}

; 2-wave (32 channels x 64 tokens/WG) HC up projection + 4-stream mix,
; sharing activation panels across adjacent channel tiles and optionally
; emitting W8A8 quantized tiles directly from registers + 2.25 KiB LDS.
define amdgpu_kernel void @wmma_hc_wide(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n, ptr addrspace(1) %fp16Out, ptr addrspace(1) %bf16Out, ptr addrspace(1) %w8a8Out) #96 {
entry:
  %mGroup = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %l = and i32 %tid, 31
  %mBase = shl i32 %mGroup, 1
  %m = add i32 %mBase, %wave
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %sd = shl i32 %lane, 1
  %oddRow = and i32 %lane, 1
  %chunk = xor i32 %oddRow, %parity
  %chunkOff = shl i32 %chunk, 4
  %data = shl i32 %lane, 5
  %codeBase = add i32 %data, 32
  %codeOff = add i32 %codeBase, %chunkOff

  %bid = shl i32 %b, 2
  %tb = shl i32 %b, 6
  %t0 = add i32 %tb, %lane
  %t1 = add i32 %t0, 16
  %t2 = add i32 %t0, 32
  %t3 = add i32 %t0, 48
  %tb32 = add i32 %tb, 32
  %hasUpper = icmp ult i32 %tb32, %n
  %panel = shl i32 %bid, 8
  %xi = add i32 %panel, %lane
  %xp0 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %xp1 = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 256
  %xp2_cand = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 512
  %xp3_cand = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 768
  %xp2 = select i1 %hasUpper, ptr addrspace(1) %xp2_cand, ptr addrspace(1) %xp0
  %xp3 = select i1 %hasUpper, ptr addrspace(1) %xp3_cand, ptr addrspace(1) %xp1
  br label %stream

stream:
  %s = phi i32 [0,%entry],[%snext,%stream_end]
  %out0 = phi <8 x float> [zeroinitializer,%entry],[%mix0,%stream_end]
  %out1 = phi <8 x float> [zeroinitializer,%entry],[%mix1,%stream_end]
  %out2 = phi <8 x float> [zeroinitializer,%entry],[%mix2,%stream_end]
  %out3 = phi <8 x float> [zeroinitializer,%entry],[%mix3,%stream_end]
  %soff = shl i32 %s, 7
  %tile = add i32 %m, %soff
  %wi = mul i32 %tile, 4352
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  br label %kloop

kloop:
  %i = phi i32 [0,%stream],[%inext,%kloop]
  %g0 = phi <8 x float> [zeroinitializer,%stream],[%r0,%kloop]
  %g1 = phi <8 x float> [zeroinitializer,%stream],[%r1,%kloop]
  %g2 = phi <8 x float> [zeroinitializer,%stream],[%r2,%kloop]
  %g3 = phi <8 x float> [zeroinitializer,%stream],[%r3,%kloop]
  %offset = mul i32 %i, 544
  %block = getelementptr i8, ptr addrspace(1) %wp, i32 %offset
  %sp = getelementptr i8, ptr addrspace(1) %block, i32 %sd
  %d = load half, ptr addrspace(1) %sp, align 2
  %f = insertelement <16 x half> poison, half %d, i32 0
  %scale = shufflevector <16 x half> %f, <16 x half> poison, <16 x i32> zeroinitializer
  %p0 = getelementptr i8, ptr addrspace(1) %block, i32 %codeOff
  %q0 = load <16 x i8>, ptr addrspace(1) %p0, align 16
  %h0 = call <16 x half> @unpack_q8(<16 x i8> %q0)
  %a0 = fmul <16 x half> %scale, %h0

  %k = shl i32 %i, 5
  %x00 = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 %k
  %x01 = getelementptr <16 x half>, ptr addrspace(1) %xp1, i32 %k
  %x02 = getelementptr <16 x half>, ptr addrspace(1) %xp2, i32 %k
  %x03 = getelementptr <16 x half>, ptr addrspace(1) %xp3, i32 %k
  %b00 = load <16 x half>, ptr addrspace(1) %x00, align 16
  %b01 = load <16 x half>, ptr addrspace(1) %x01, align 16
  %b02 = load <16 x half>, ptr addrspace(1) %x02, align 16
  %b03 = load <16 x half>, ptr addrspace(1) %x03, align 16
  %p_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b00, <8 x float> %g0)
  %p_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b01, <8 x float> %g1)
  %p_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b02, <8 x float> %g2)
  %p_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b03, <8 x float> %g3)

  %a1 = call <16 x half> @swap_half16(<16 x half> %a0)
  %x10 = getelementptr <16 x half>, ptr addrspace(1) %x00, i32 16
  %x11 = getelementptr <16 x half>, ptr addrspace(1) %x01, i32 16
  %x12 = getelementptr <16 x half>, ptr addrspace(1) %x02, i32 16
  %x13 = getelementptr <16 x half>, ptr addrspace(1) %x03, i32 16
  %b10 = load <16 x half>, ptr addrspace(1) %x10, align 16
  %b11 = load <16 x half>, ptr addrspace(1) %x11, align 16
  %b12 = load <16 x half>, ptr addrspace(1) %x12, align 16
  %b13 = load <16 x half>, ptr addrspace(1) %x13, align 16
  %r0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b10, <8 x float> %p_0)
  %r1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b11, <8 x float> %p_1)
  %r2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b12, <8 x float> %p_2)
  %r3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b13, <8 x float> %p_3)
  %inext = add i32 %i, 1
  %kmore = icmp ult i32 %inext, 8
  br i1 %kmore, label %kloop, label %stream_end, !llvm.loop !725

stream_end:
  %mix0 = call <8 x float> @hc_mix_accum(i32 2048, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, i1 true, i32 %mb, i32 %parity, i32 %t0, i32 %n, i32 %s, <8 x float> %r0, <8 x float> %out0)
  %mix1 = call <8 x float> @hc_mix_accum(i32 2048, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, i1 true, i32 %mb, i32 %parity, i32 %t1, i32 %n, i32 %s, <8 x float> %r1, <8 x float> %out1)
  %mix2 = call <8 x float> @hc_mix_accum(i32 2048, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, i1 true, i32 %mb, i32 %parity, i32 %t2, i32 %n, i32 %s, <8 x float> %r2, <8 x float> %out2)
  %mix3 = call <8 x float> @hc_mix_accum(i32 2048, ptr addrspace(1) %norm, ptr addrspace(1) null, ptr addrspace(1) null, i1 true, i32 %mb, i32 %parity, i32 %t3, i32 %n, i32 %s, <8 x float> %r3, <8 x float> %out3)
  %snext = add i32 %s, 1
  %smore = icmp ult i32 %snext, 4
  br i1 %smore, label %stream, label %finish

finish:
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t0, <8 x float> %mix0)
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t1, <8 x float> %mix1)
  br i1 %hasUpper, label %save_upper, label %check_fp16
save_upper:
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t2, <8 x float> %mix2)
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 2048, i32 %n, i32 %t3, <8 x float> %mix3)
  br label %check_fp16
check_fp16:
  %v0 = icmp ult i32 %t0, %n
  %v1 = icmp ult i32 %t1, %n
  %v2 = icmp ult i32 %t2, %n
  %v3 = icmp ult i32 %t3, %n
  %bid2 = add i32 %bid, 2
  %hasFP16 = icmp ne ptr addrspace(1) %fp16Out, null
  br i1 %hasFP16, label %emit_fp16, label %check_bf16
emit_fp16:
  %fh0 = fptrunc <8 x float> %mix0 to <8 x half>
  %fh1 = fptrunc <8 x float> %mix1 to <8 x half>
  %fh2 = fptrunc <8 x float> %mix2 to <8 x half>
  %fh3 = fptrunc <8 x float> %mix3 to <8 x half>
  %fp0 = bitcast <8 x half> %fh0 to <8 x i16>
  %fp1 = bitcast <8 x half> %fh1 to <8 x i16>
  %fp2 = bitcast <8 x half> %fh2 to <8 x i16>
  %fp3 = bitcast <8 x half> %fh3 to <8 x i16>
  call void @hc_store_packed_pair(ptr addrspace(1) %fp16Out, i32 %bid, i32 %m, i32 %lane, i32 %parity, i1 %v0, i1 %v1, <8 x i16> %fp0, <8 x i16> %fp1)
  call void @hc_store_packed_pair(ptr addrspace(1) %fp16Out, i32 %bid2, i32 %m, i32 %lane, i32 %parity, i1 %v2, i1 %v3, <8 x i16> %fp2, <8 x i16> %fp3)
  br label %check_bf16
check_bf16:
  %hasBF16 = icmp ne ptr addrspace(1) %bf16Out, null
  br i1 %hasBF16, label %emit_bf16, label %check_w8a8
emit_bf16:
  %bf0 = call <8 x i16> @hc_round_bf16(<8 x float> %mix0)
  %bf1 = call <8 x i16> @hc_round_bf16(<8 x float> %mix1)
  %bf2 = call <8 x i16> @hc_round_bf16(<8 x float> %mix2)
  %bf3 = call <8 x i16> @hc_round_bf16(<8 x float> %mix3)
  call void @hc_store_packed_pair(ptr addrspace(1) %bf16Out, i32 %bid, i32 %m, i32 %lane, i32 %parity, i1 %v0, i1 %v1, <8 x i16> %bf0, <8 x i16> %bf1)
  call void @hc_store_packed_pair(ptr addrspace(1) %bf16Out, i32 %bid2, i32 %m, i32 %lane, i32 %parity, i1 %v2, i1 %v3, <8 x i16> %bf2, <8 x i16> %bf3)
  br label %check_w8a8
check_w8a8:
  %hasW8A8 = icmp ne ptr addrspace(1) %w8a8Out, null
  br i1 %hasW8A8, label %emit_w8a8, label %done
emit_w8a8:
  %colBase = shl i32 %mGroup, 5
  %tb16 = add i32 %tb, 16
  call void @hc_emit_w8a8_tile(ptr addrspace(1) %w8a8Out, i32 %tb, i32 %colBase, i32 %tid, i32 %lane, i32 %parity, i32 %wave, <8 x float> %mix0)
  call void @hc_emit_w8a8_tile(ptr addrspace(1) %w8a8Out, i32 %tb16, i32 %colBase, i32 %tid, i32 %lane, i32 %parity, i32 %wave, <8 x float> %mix1)
  br i1 %hasUpper, label %emit_w8a8_upper, label %done
emit_w8a8_upper:
  %tb48 = add i32 %tb, 48
  call void @hc_emit_w8a8_tile(ptr addrspace(1) %w8a8Out, i32 %tb32, i32 %colBase, i32 %tid, i32 %lane, i32 %parity, i32 %wave, <8 x float> %mix2)
  call void @hc_emit_w8a8_tile(ptr addrspace(1) %w8a8Out, i32 %tb48, i32 %colBase, i32 %tid, i32 %lane, i32 %parity, i32 %wave, <8 x float> %mix3)
  br label %done
done:
  ret void
}

define internal void @hc_body(i32 %width, i32 %rank, i1 %halfNorm, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n) alwaysinline {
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
  %panel = mul i32 %bid, %rank
  %xi = add i32 %panel, %lane
  %xp0 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %xp1 = getelementptr <16 x half>, ptr addrspace(1) %xp0, i32 %rank
  br label %stream
stream:
  %s = phi i32 [0,%entry],[%snext,%stream_end]
  %out0 = phi <8 x float> [zeroinitializer,%entry],[%mix0,%stream_end]
  %out1 = phi <8 x float> [zeroinitializer,%entry],[%mix1,%stream_end]
  %tiles = lshr i32 %width, 4
  %soff = mul i32 %s, %tiles
  %tile = add i32 %m, %soff
  %groups = lshr i32 %rank, 5
  %bytes = mul i32 %groups, 544
  %wi = mul i32 %tile, %bytes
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
  %kmore = icmp ult i32 %inext, %groups
  br i1 %kmore, label %kloop, label %stream_end, !llvm.loop !725
stream_end:
  %mix0 = call <8 x float> @hc_mix_accum(i32 %width, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t0, i32 %n, i32 %s, <8 x float> %a0_next, <8 x float> %out0)
  %mix1 = call <8 x float> @hc_mix_accum(i32 %width, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, i1 %halfNorm, i32 %mb, i32 %parity, i32 %t1, i32 %n, i32 %s, <8 x float> %a1_next, <8 x float> %out1)
  %snext = add i32 %s, 1
  %smore = icmp ult i32 %snext, 4
  br i1 %smore, label %stream, label %finish
finish:
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 %width, i32 %n, i32 %t0, <8 x float> %mix0)
  call void @save_tile(ptr addrspace(1) %mixed, i32 %mb, i32 %parity, i32 %width, i32 %n, i32 %t1, <8 x float> %mix1)
  ret void
}

; Four adjacent 16-row panels share one workgroup and the activation cache.
define amdgpu_kernel void @wmma_group4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #60 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 4, i32 8)
  ret void
}

!702 = distinct !{!702, !703}
!703 = !{!"llvm.loop.unroll.count", i32 4}

; Wide input projections: 256 weight rows x 128 tokens per workgroup.
; Eight waves share the input and each accumulates 32 x 128 outputs.
; Keep the two K16 products of every Q8_0 block in wmma_group4 order.
declare void @llvm.amdgcn.sched.barrier(i32 immarg) convergent
@wmma_qkv_x = internal addrspace(3) global [1240 x <8 x half>] undef, align 16

define internal <16 x half> @swap_half16(<16 x half> %a) alwaysinline {
  %own = bitcast <16 x half> %a to <8 x i32>
  %w0 = extractelement <8 x i32> %own, i32 0
  %v0 = call i32 @llvm.amdgcn.permlanex16(i32 %w0, i32 %w0, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p0 = insertelement <8 x i32> poison, i32 %v0, i32 0
  %w1 = extractelement <8 x i32> %own, i32 1
  %v1 = call i32 @llvm.amdgcn.permlanex16(i32 %w1, i32 %w1, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p1 = insertelement <8 x i32> %p0, i32 %v1, i32 1
  %w2 = extractelement <8 x i32> %own, i32 2
  %v2 = call i32 @llvm.amdgcn.permlanex16(i32 %w2, i32 %w2, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p2 = insertelement <8 x i32> %p1, i32 %v2, i32 2
  %w3 = extractelement <8 x i32> %own, i32 3
  %v3 = call i32 @llvm.amdgcn.permlanex16(i32 %w3, i32 %w3, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p3 = insertelement <8 x i32> %p2, i32 %v3, i32 3
  %w4 = extractelement <8 x i32> %own, i32 4
  %v4 = call i32 @llvm.amdgcn.permlanex16(i32 %w4, i32 %w4, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p4 = insertelement <8 x i32> %p3, i32 %v4, i32 4
  %w5 = extractelement <8 x i32> %own, i32 5
  %v5 = call i32 @llvm.amdgcn.permlanex16(i32 %w5, i32 %w5, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p5 = insertelement <8 x i32> %p4, i32 %v5, i32 5
  %w6 = extractelement <8 x i32> %own, i32 6
  %v6 = call i32 @llvm.amdgcn.permlanex16(i32 %w6, i32 %w6, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p6 = insertelement <8 x i32> %p5, i32 %v6, i32 6
  %w7 = extractelement <8 x i32> %own, i32 7
  %v7 = call i32 @llvm.amdgcn.permlanex16(i32 %w7, i32 %w7, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p7 = insertelement <8 x i32> %p6, i32 %v7, i32 7
  %res = bitcast <8 x i32> %p7 to <16 x half>
  ret <16 x half> %res
}

define internal void @qkv_store_lds(ptr addrspace(3) %base, i32 %idx, <16 x half> %v) alwaysinline {
  %lo = shufflevector <16 x half> %v, <16 x half> poison, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %hi = shufflevector <16 x half> %v, <16 x half> poison, <8 x i32> <i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %p0 = getelementptr <8 x half>, ptr addrspace(3) %base, i32 %idx
  %p1 = getelementptr <8 x half>, ptr addrspace(3) %p0, i32 16
  store <8 x half> %lo, ptr addrspace(3) %p0, align 16
  store <8 x half> %hi, ptr addrspace(3) %p1, align 16
  ret void
}

define internal <16 x half> @qkv_load_lds(ptr addrspace(3) %base, i32 %off) alwaysinline {
  %p0 = getelementptr <8 x half>, ptr addrspace(3) %base, i32 %off
  %p1 = getelementptr <8 x half>, ptr addrspace(3) %p0, i32 16
  %lo = load <8 x half>, ptr addrspace(3) %p0, align 16
  %hi = load <8 x half>, ptr addrspace(3) %p1, align 16
  %v = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %v
}

define internal {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @qkv_k32(ptr addrspace(3) %local, <16 x half> %a00, <16 x half> %a10, <8 x float> %s00, <8 x float> %s01, <8 x float> %s02, <8 x float> %s03, <8 x float> %s04, <8 x float> %s05, <8 x float> %s06, <8 x float> %s07, <8 x float> %s10, <8 x float> %s11, <8 x float> %s12, <8 x float> %s13, <8 x float> %s14, <8 x float> %s15, <8 x float> %s16, <8 x float> %s17) alwaysinline {
  %act00 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 0)
  %act10 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 64)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act00, <8 x float> %s00)
  %p10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act00, <8 x float> %s10)
  %act20 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 128)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act10, <8 x float> %s01)
  %p11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act10, <8 x float> %s11)
  %act30 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 192)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act20, <8 x float> %s02)
  %p12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act20, <8 x float> %s12)
  %act40 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 256)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act30, <8 x float> %s03)
  %p13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act30, <8 x float> %s13)
  %act50 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 320)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p04 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act40, <8 x float> %s04)
  %p14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act40, <8 x float> %s14)
  %act60 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 384)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p05 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act50, <8 x float> %s05)
  %p15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act50, <8 x float> %s15)
  %act70 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 448)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %p06 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act60, <8 x float> %s06)
  %p16 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act60, <8 x float> %s16)
  %p07 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a00, <16 x half> %act70, <8 x float> %s07)
  %p17 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a10, <16 x half> %act70, <8 x float> %s17)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a01 = call <16 x half> @swap_half16(<16 x half> %a00)
  %a11 = call <16 x half> @swap_half16(<16 x half> %a10)
  %act01 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 32)
  %act11 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 96)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act01, <8 x float> %p00)
  %r10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act01, <8 x float> %p10)
  %act21 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 160)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act11, <8 x float> %p01)
  %r11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act11, <8 x float> %p11)
  %act31 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 224)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act21, <8 x float> %p02)
  %r12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act21, <8 x float> %p12)
  %act41 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 288)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act31, <8 x float> %p03)
  %r13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act31, <8 x float> %p13)
  %act51 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 352)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r04 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act41, <8 x float> %p04)
  %r14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act41, <8 x float> %p14)
  %act61 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 416)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r05 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act51, <8 x float> %p05)
  %r15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act51, <8 x float> %p15)
  %act71 = call <16 x half> @qkv_load_lds(ptr addrspace(3) %local, i32 480)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r06 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act61, <8 x float> %p06)
  %r16 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act61, <8 x float> %p16)
  %r07 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a01, <16 x half> %act71, <8 x float> %p07)
  %r17 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a11, <16 x half> %act71, <8 x float> %p17)
  %t0 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} poison, <8 x float> %r00, 0
  %t1 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t0, <8 x float> %r01, 1
  %t2 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t1, <8 x float> %r02, 2
  %t3 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t2, <8 x float> %r03, 3
  %t4 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t3, <8 x float> %r04, 4
  %t5 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t4, <8 x float> %r05, 5
  %t6 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t5, <8 x float> %r06, 6
  %t7 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t6, <8 x float> %r07, 7
  %t8 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t7, <8 x float> %r10, 8
  %t9 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t8, <8 x float> %r11, 9
  %t10 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t9, <8 x float> %r12, 10
  %t11 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t10, <8 x float> %r13, 11
  %t12 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t11, <8 x float> %r14, 12
  %t13 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t12, <8 x float> %r15, 13
  %t14 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t13, <8 x float> %r16, 14
  %t15 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t14, <8 x float> %r17, 15
  ret {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %t15
}

; Transpose 16 tokens x 32 rows through LDS (stride 36) so adjacent lane
; pairs store each token's 32 consecutive floats as one full 128-byte line.
define internal <16 x half> @activate_half(<16 x float> %gf, <16 x float> %uf) alwaysinline {
  %neg = fmul <16 x float> %gf, splat (float 0xBFF7154760000000)
  %e = call <16 x float> @llvm.exp2.v16f32(<16 x float> %neg)
  %den = fadd <16 x float> %e, splat (float 1.0)
  %sig = fdiv <16 x float> splat (float 1.0), %den
  %act = fmul <16 x float> %gf, %sig
  %prod = fmul <16 x float> %act, %uf
  %hv = fptrunc <16 x float> %prod to <16 x half>
  ret <16 x half> %hv
}

define internal void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tBase, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc0, <8 x float> %acc1, ptr addrspace(1) %gate) alwaysinline {
entry:
  %tRow = mul i32 %lane, 36
  %base0 = add i32 %tRow, %parity
  %base1 = add i32 %base0, 16
  br label %scatter
scatter:
  %k = phi i32 [0,%entry],[%knext,%scatter]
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
  %valid = icmp ult i32 %tok, %n
  %col = add i32 %row0, %rowL
  %fused = icmp ne ptr addrspace(1) %gate, null
  br i1 %valid, label %emit, label %padding
padding:
  br i1 %fused, label %pack, label %finish
emit:
  %sRow = mul i32 %tokL, 36
  %sIdx = add i32 %sRow, %rowL
  %sp = getelementptr float, ptr addrspace(3) %scratch, i32 %sIdx
  %sv0 = load <4 x float>, ptr addrspace(3) %sp, align 16
  %sp1 = getelementptr float, ptr addrspace(3) %sp, i32 4
  %sv1 = load <4 x float>, ptr addrspace(3) %sp1, align 16
  %sp2 = getelementptr float, ptr addrspace(3) %sp, i32 8
  %sv2 = load <4 x float>, ptr addrspace(3) %sp2, align 16
  %sp3 = getelementptr float, ptr addrspace(3) %sp, i32 12
  %sv3 = load <4 x float>, ptr addrspace(3) %sp3, align 16
  %tok64 = zext i32 %tok to i64
  %rows64 = zext i32 %rows to i64
  %yRow = mul i64 %tok64, %rows64
  %col64 = zext i32 %col to i64
  %yIdx = add i64 %yRow, %col64
  br i1 %fused, label %activate, label %plain
activate:
  ; Avoid reading the gate beyond the last live row.
  %gp = getelementptr float, ptr addrspace(1) %gate, i64 %yIdx
  %gf = load <16 x float>, ptr addrspace(1) %gp, align 16
  %l0 = shufflevector <4 x float> %sv0, <4 x float> %sv1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %l1 = shufflevector <4 x float> %sv2, <4 x float> %sv3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %uf = shufflevector <8 x float> %l0, <8 x float> %l1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %hv = call <16 x half> @activate_half(<16 x float> %gf, <16 x float> %uf)
  br label %pack
pack:
  ; Match the zero-padded FP16 layout of swiglu_half.
  %product = phi <16 x half> [%hv,%activate],[zeroinitializer,%padding]
  %b = lshr i32 %tBase, 4
  %panel = mul i32 %b, %rows
  %j = add i32 %panel, %col
  %index = add i32 %j, %tokL
  %dst = getelementptr <16 x half>, ptr addrspace(1) %y, i32 %index
  store <16 x half> %product, ptr addrspace(1) %dst, align 16
  br label %finish
plain:
  %dp = getelementptr float, ptr addrspace(1) %y, i64 %yIdx
  store <4 x float> %sv0, ptr addrspace(1) %dp, align 16
  %dp1 = getelementptr float, ptr addrspace(1) %dp, i64 4
  store <4 x float> %sv1, ptr addrspace(1) %dp1, align 16
  %dp2 = getelementptr float, ptr addrspace(1) %dp, i64 8
  store <4 x float> %sv2, ptr addrspace(1) %dp2, align 16
  %dp3 = getelementptr float, ptr addrspace(1) %dp, i64 12
  store <4 x float> %sv3, ptr addrspace(1) %dp3, align 16
  br label %finish
finish:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  ret void
}

define amdgpu_kernel void @wmma_qkv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 0, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @up_fused(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, ptr addrspace(1) nonnull %gate) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 true, ptr addrspace(1) null, ptr addrspace(1) null, i32 0, ptr addrspace(1) %gate)
  ret void
}

define amdgpu_kernel void @wmma_draft_wide(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 true, ptr addrspace(1) null, ptr addrspace(1) null, i32 0, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wmma_qkv_conv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, ptr addrspace(1) %conv, ptr addrspace(1) %filtered) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 12288, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) %conv, ptr addrspace(1) %filtered, i32 0, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wmma_qkv_conv27(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, ptr addrspace(1) %conv, ptr addrspace(1) %filtered) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 10240, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) %conv, ptr addrspace(1) %filtered, i32 0, ptr addrspace(1) null)
  ret void
}

; Each wave computes 32 output rows for 128 tokens. Eight waves share
; the activation tile in LDS. GGUF weights stay in their original layout.
define amdgpu_kernel void @wide27_11(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 11, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wide27_12(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 12, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wide27_13(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 13, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wide27_14(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 14, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wide27_20(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 20, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @wide27_23(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #94 {
  call void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 false, ptr addrspace(1) null, ptr addrspace(1) null, i32 23, ptr addrspace(1) null)
  ret void
}

; The wide Q8 loop consumes pack_q8's [a,c,b,d] bytes. Two v_perm
; selectors (0x01060004, 0x03070105) interleave a,b and c,d with
; bytes from 0x64646464, forming the same FP16 bits as unpack_q8.
define internal <16 x half> @wide_unpack_q8(<16 x i8> %codes) alwaysinline {
  %raw = bitcast <16 x i8> %codes to <4 x i32>
  %a0 = extractelement <4 x i32> %raw, i32 0
  %p0 = call i32 @llvm.amdgcn.perm(i32 %a0, i32 1684300900, i32 17170436)
  %r0 = insertelement <8 x i32> poison, i32 %p0, i32 0
  %p1 = call i32 @llvm.amdgcn.perm(i32 %a0, i32 1684300900, i32 50790661)
  %r1 = insertelement <8 x i32> %r0, i32 %p1, i32 1
  %a1 = extractelement <4 x i32> %raw, i32 1
  %p2 = call i32 @llvm.amdgcn.perm(i32 %a1, i32 1684300900, i32 17170436)
  %r2 = insertelement <8 x i32> %r1, i32 %p2, i32 2
  %p3 = call i32 @llvm.amdgcn.perm(i32 %a1, i32 1684300900, i32 50790661)
  %r3 = insertelement <8 x i32> %r2, i32 %p3, i32 3
  %a2 = extractelement <4 x i32> %raw, i32 2
  %p4 = call i32 @llvm.amdgcn.perm(i32 %a2, i32 1684300900, i32 17170436)
  %r4 = insertelement <8 x i32> %r3, i32 %p4, i32 4
  %p5 = call i32 @llvm.amdgcn.perm(i32 %a2, i32 1684300900, i32 50790661)
  %r5 = insertelement <8 x i32> %r4, i32 %p5, i32 5
  %a3 = extractelement <4 x i32> %raw, i32 3
  %p6 = call i32 @llvm.amdgcn.perm(i32 %a3, i32 1684300900, i32 17170436)
  %r6 = insertelement <8 x i32> %r5, i32 %p6, i32 6
  %p7 = call i32 @llvm.amdgcn.perm(i32 %a3, i32 1684300900, i32 50790661)
  %r7 = insertelement <8 x i32> %r6, i32 %p7, i32 7
  %h = bitcast <8 x i32> %r7 to <16 x half>
  %v = fsub <16 x half> %h, <half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0, half 1152.0>
  ret <16 x half> %v
}

; Let the compiler overlap the next Q8 loads with byte permutations.
; Keep the scheduling boundary for FP16 and K-quant projections.
define internal void @wide_prefetch_end(i1 %keep) alwaysinline {
  br i1 %keep, label %schedule, label %done
schedule:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %done
done:
  ret void
}

define internal void @wide_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i1 %halfWeights, ptr addrspace(1) %conv, ptr addrspace(1) %filtered, i32 %kind, ptr addrspace(1) %gate) alwaysinline {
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
  ; Each half-wave decodes the K16 half its WMMA reads first, then swaps via permlanex16.
  %oddRow = and i32 %lane, 1
  %chunk = xor i32 %oddRow, %parity
  %chunkOff = shl i32 %chunk, 4
  %data = shl i32 %lane, 5
  %codeBase = add i32 %data, 32
  %codeOff = add i32 %codeBase, %chunkOff
  %bid = mul i32 %b, 8
  %tb = shl i32 %bid, 4
  %groups = lshr i32 %cols, 5
  %row0 = add i32 %mb, 0
  %wo0 = mul i32 %row0, %stride
  %wp0 = getelementptr i8, ptr addrspace(1) %w, i32 %wo0
  %s16 = shl i32 %stride, 4
  %wp1_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %s16
  %bx = add i32 %bid, %wave
  %panel = mul i32 %bx, %cols
  %l = and i32 %tid, 31
  %xi = add i32 %panel, %l
  %xp = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %xi
  %hwId = lshr i32 %tid, 4
  %hwBase = shl i32 %hwId, 5
  %wWrite0 = add i32 %hwBase, %lane

  ; Pipeline the two FP16 weight fragments alongside the activation tile.
  %wc = add i32 %lane, %chunkOff
  %wc0 = select i1 %halfWeights, i32 %wc, i32 0
  %init0 = getelementptr <16 x half>, ptr addrspace(1) %wp0, i32 %wc0
  %init1 = getelementptr <16 x half>, ptr addrspace(1) %wp1_init, i32 %wc0
  %ah0init = load <16 x half>, ptr addrspace(1) %init0, align 16
  %ah1init = load <16 x half>, ptr addrspace(1) %init1, align 16
  %in_init = load <16 x half>, ptr addrspace(1) %xp, align 16
  %s0_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %sd
  %d0_init = load half, ptr addrspace(1) %s0_init, align 2
  %q0_init = getelementptr i8, ptr addrspace(1) %wp0, i32 %codeOff
  %c0_init = load <16 x i8>, ptr addrspace(1) %q0_init, align 16
  %s1_init = getelementptr i8, ptr addrspace(1) %wp1_init, i32 %sd
  %d1_init = load half, ptr addrspace(1) %s1_init, align 2
  %q1_init = getelementptr i8, ptr addrspace(1) %wp1_init, i32 %codeOff
  %c1_init = load <16 x i8>, ptr addrspace(1) %q1_init, align 16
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
  %aH0 = phi <16 x half> [%ah0init,%entry],[%aH0next,%loop]
  %aH1 = phi <16 x half> [%ah1init,%entry],[%aH1next,%loop]
  %in = phi <16 x half> [%in_init,%entry],[%in_next,%loop]
  %d0 = phi half [%d0_init,%entry],[%d0_next,%loop]
  %c0 = phi <16 x i8> [%c0_init,%entry],[%c0_next,%loop]
  %d1 = phi half [%d1_init,%entry],[%d1_next,%loop]
  %c1 = phi <16 x i8> [%c1_init,%entry],[%c1_next,%loop]

  ; Two 8 KiB ping-pong planes (512 x <8 x half> each) for BK = 1 K32 block.
  %side = and i32 %i, 1
  %sideOff = shl i32 %side, 9
  %sidePtr = getelementptr <8 x half>, ptr addrspace(3) @wmma_qkv_x, i32 %sideOff
  call void @qkv_store_lds(ptr addrspace(3) %sidePtr, i32 %wWrite0, <16 x half> %in)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()

  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  %future = select i1 %more, i32 %next, i32 0
  %k_next = shl i32 %future, 5
  %halfIndex = add i32 %k_next, %wc
  ; The Q8 panel is smaller. Keep even dead FP16 reads inside the panel.
  %wi = select i1 %halfWeights, i32 %halfIndex, i32 0
  %hw0 = getelementptr <16 x half>, ptr addrspace(1) %wp0, i32 %wi
  %hw1 = getelementptr <16 x half>, ptr addrspace(1) %wp1_init, i32 %wi
  %aH0next = load <16 x half>, ptr addrspace(1) %hw0, align 16
  %aH1next = load <16 x half>, ptr addrspace(1) %hw1, align 16
  %dense27 = icmp ne i32 %kind, 0
  %q8Index = select i1 %dense27, i32 0, i32 %future
  %off_next = mul i32 %q8Index, 544
  %src_next = getelementptr <16 x half>, ptr addrspace(1) %xp, i32 %k_next
  %in_next = load <16 x half>, ptr addrspace(1) %src_next, align 16
  %blk0_next = getelementptr i8, ptr addrspace(1) %wp0, i32 %off_next
  %blk1_next = getelementptr i8, ptr addrspace(1) %blk0_next, i32 %s16
  %s0_next = getelementptr i8, ptr addrspace(1) %blk0_next, i32 %sd
  %d0_next = load half, ptr addrspace(1) %s0_next, align 2
  %q0_next = getelementptr i8, ptr addrspace(1) %blk0_next, i32 %codeOff
  %c0_next = load <16 x i8>, ptr addrspace(1) %q0_next, align 16
  %s1_next = getelementptr i8, ptr addrspace(1) %blk1_next, i32 %sd
  %d1_next = load half, ptr addrspace(1) %s1_next, align 2
  %q1_next = getelementptr i8, ptr addrspace(1) %blk1_next, i32 %codeOff
  %c1_next = load <16 x i8>, ptr addrspace(1) %q1_next, align 16
  %keepSchedule = or i1 %halfWeights, %dense27
  call void @wide_prefetch_end(i1 %keepSchedule)

  %u0 = insertelement <16 x half> poison, half %d0, i32 0
  %b0 = shufflevector <16 x half> %u0, <16 x half> poison, <16 x i32> zeroinitializer
  %h0 = call <16 x half> @wide_unpack_q8(<16 x i8> %c0)
  %aQ0 = fmul <16 x half> %h0, %b0
  %u1 = insertelement <16 x half> poison, half %d1, i32 0
  %b1 = shufflevector <16 x half> %u1, <16 x half> poison, <16 x i32> zeroinitializer
  %h1 = call <16 x half> @wide_unpack_q8(<16 x i8> %c1)
  %aQ1 = fmul <16 x half> %h1, %b1
  %std0 = select i1 %halfWeights, <16 x half> %aH0, <16 x half> %aQ0
  %std1 = select i1 %halfWeights, <16 x half> %aH1, <16 x half> %aQ1
  %a00 = call <16 x half> @wide_weight(ptr addrspace(1) %wp0, i32 %stride, i32 %lane, i32 %i, i32 %chunk, i32 %kind, <16 x half> %std0)
  %a10 = call <16 x half> @wide_weight(ptr addrspace(1) %wp1_init, i32 %stride, i32 %lane, i32 %i, i32 %chunk, i32 %kind, <16 x half> %std1)
  %local = getelementptr <8 x half>, ptr addrspace(3) %sidePtr, i32 %lane
  %m = call {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @qkv_k32(ptr addrspace(3) %local, <16 x half> %a00, <16 x half> %a10, <8 x float> %sum00, <8 x float> %sum01, <8 x float> %sum02, <8 x float> %sum03, <8 x float> %sum04, <8 x float> %sum05, <8 x float> %sum06, <8 x float> %sum07, <8 x float> %sum10, <8 x float> %sum11, <8 x float> %sum12, <8 x float> %sum13, <8 x float> %sum14, <8 x float> %sum15, <8 x float> %sum16, <8 x float> %sum17)
  %acc00 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 0
  %acc01 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 1
  %acc02 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 2
  %acc03 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 3
  %acc04 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 4
  %acc05 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 5
  %acc06 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 6
  %acc07 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 7
  %acc10 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 8
  %acc11 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 9
  %acc12 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 10
  %acc13 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 11
  %acc14 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 12
  %acc15 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 13
  %acc16 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 14
  %acc17 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %m, 15
  br i1 %more, label %loop, label %output, !llvm.loop !725
output:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  %wScratchIdx = mul i32 %wave, 576
  %scratch = getelementptr float, ptr addrspace(3) @wmma_qkv_x, i32 %wScratchIdx
  %tokL = lshr i32 %l, 1
  %rowHalf = and i32 %l, 1
  %rowL = shl i32 %rowHalf, 4
  %enabled = icmp ne ptr addrspace(1) %conv, null
  ; Only the 12288-wide projection has a separate gate suffix.
  %separate = icmp eq i32 %rows, 10240
  %qkvRows = select i1 %separate, i32 10240, i32 8192
  %convStride = select i1 %separate, i32 2560, i32 3072
  %qkv = icmp ult i32 %mb, %qkvRows
  %fuse = and i1 %enabled, %qkv
  br i1 %fuse, label %conv_entry, label %plain_entry
conv_entry:
  %cw = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>} @conv_load_weights(ptr addrspace(1) %conv, i32 %row0, i32 %tid)
  %cw0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %cw, 0
  %cw1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %cw, 1
  %cw2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %cw, 2
  %cw3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %cw, 3
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 0, i32 %tid, <8 x float> %acc00, <8 x float> %acc10, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 16, i32 %tid, <8 x float> %acc01, <8 x float> %acc11, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 32, i32 %tid, <8 x float> %acc02, <8 x float> %acc12, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 48, i32 %tid, <8 x float> %acc03, <8 x float> %acc13, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 64, i32 %tid, <8 x float> %acc04, <8 x float> %acc14, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 80, i32 %tid, <8 x float> %acc05, <8 x float> %acc15, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 96, i32 %tid, <8 x float> %acc06, <8 x float> %acc16, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  call void @conv_tile(i32 %convStride, ptr addrspace(1) %y, ptr addrspace(1) %filtered, i32 %row0, i32 %tb, i32 112, i32 %tid, <8 x float> %acc07, <8 x float> %acc17, <4 x float> %cw0, <4 x float> %cw1, <4 x float> %cw2, <4 x float> %cw3)
  ret void
plain_entry:
  %tb1 = add i32 %tb, 16
  %tb2 = add i32 %tb, 32
  %tb3 = add i32 %tb, 48
  %tb4 = add i32 %tb, 64
  %tb5 = add i32 %tb, 80
  %tb6 = add i32 %tb, 96
  %tb7 = add i32 %tb, 112
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc00, <8 x float> %acc10, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb1, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc01, <8 x float> %acc11, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb2, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc02, <8 x float> %acc12, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb3, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc03, <8 x float> %acc13, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb4, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc04, <8 x float> %acc14, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb5, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc05, <8 x float> %acc15, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb6, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc06, <8 x float> %acc16, ptr addrspace(1) %gate)
  call void @save_qkv_pair(ptr addrspace(3) %scratch, ptr addrspace(1) %y, i32 %row0, i32 %rows, i32 %n, i32 %tb7, i32 %lane, i32 %parity, i32 %tokL, i32 %rowL, <8 x float> %acc07, <8 x float> %acc17, ptr addrspace(1) %gate)
  ret void
}

; Fused vectorized SwiGLU + 16-row FP16 WMMA panel packing for shared experts.
define amdgpu_kernel void @swiglu_half(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %out, i32 %cols, i32 %n) #0 {
entry:
  %k = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %base = shl i32 %b, 4
  %t = add i32 %base, %lane
  %valid = icmp ult i32 %t, %n
  %row = mul i32 %t, %cols
  %col = shl i32 %k, 5
  %half = and i32 %l, 16
  %start = add i32 %row, %col
  %idx = add i32 %start, %half
  br i1 %valid, label %load, label %write
load:
  %gp = getelementptr float, ptr addrspace(1) %gate, i32 %idx
  %up_ptr = getelementptr float, ptr addrspace(1) %up, i32 %idx
  %gf = load <16 x float>, ptr addrspace(1) %gp, align 16
  %uf = load <16 x float>, ptr addrspace(1) %up_ptr, align 16
  %hv = call <16 x half> @activate_half(<16 x float> %gf, <16 x float> %uf)
  br label %write
write:
  %a = phi <16 x half> [%hv,%load],[zeroinitializer,%entry]
  %panel = mul i32 %b, %cols
  %j = add i32 %panel, %col
  %index = add i32 %j, %l
  %dst = getelementptr <16 x half>, ptr addrspace(1) %out, i32 %index
  store <16 x half> %a, ptr addrspace(1) %dst, align 16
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
  call void @router_panel(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 %rows, i32 %n)
  ret void
}

define amdgpu_kernel void @flash_router_panel(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %n) #0 {
  call void @router_panel(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 512, i32 %n)
  ret void
}

define internal void @router_panel(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %n) alwaysinline {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 6
  %token = add i32 %tb, %lane
  %panel = mul i32 %m, %cols
  %step = shl i32 %cols, 2
  %xi = mul i32 %b, %step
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
  %p1 = getelementptr <16 x half>, ptr addrspace(1) %xk, i32 %cols
  %q1 = getelementptr <16 x half>, ptr addrspace(1) %p1, i32 16
  %lo1 = load <16 x half>, ptr addrspace(1) %p1, align 16
  %hi1 = load <16 x half>, ptr addrspace(1) %q1, align 16
  %a1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo1, <8 x float> %s1)
  %z1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi1, <8 x float> %h1)
  %p2 = getelementptr <16 x half>, ptr addrspace(1) %p1, i32 %cols
  %q2 = getelementptr <16 x half>, ptr addrspace(1) %p2, i32 16
  %lo2 = load <16 x half>, ptr addrspace(1) %p2, align 16
  %hi2 = load <16 x half>, ptr addrspace(1) %q2, align 16
  %a2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo2, <8 x float> %s2)
  %z2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi2, <8 x float> %h2)
  %p3 = getelementptr <16 x half>, ptr addrspace(1) %p2, i32 %cols
  %q3 = getelementptr <16 x half>, ptr addrspace(1) %p3, i32 16
  %lo3 = load <16 x half>, ptr addrspace(1) %p3, align 16
  %hi3 = load <16 x half>, ptr addrspace(1) %q3, align 16
  %a3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w0, <16 x half> %lo3, <8 x float> %s3)
  %z3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %w1, <16 x half> %hi3, <8 x float> %h3)
  %next = add i32 %k, 32
  %more = icmp ult i32 %next, %cols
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

; Reuse the GEMM input planes for 16 new positions + three prior rows.
; Four waves cover one 128-channel head, each wave normalizes four tokens.

define internal {<8 x float>, <8 x float>} @pick_qkv_tile(
    i32 %ti,
    <8 x float> %a0, <8 x float> %a1, <8 x float> %a2, <8 x float> %a3,
    <8 x float> %a4, <8 x float> %a5, <8 x float> %a6, <8 x float> %a7,
    <8 x float> %b0, <8 x float> %b1, <8 x float> %b2, <8 x float> %b3,
    <8 x float> %b4, <8 x float> %b5, <8 x float> %b6, <8 x float> %b7) alwaysinline {
  %odd = and i32 %ti, 1
  %c0 = icmp ne i32 %odd, 0
  %bit1 = and i32 %ti, 2
  %c1 = icmp ne i32 %bit1, 0
  %c2 = icmp uge i32 %ti, 4
  %a01 = select i1 %c0, <8 x float> %a1, <8 x float> %a0
  %a23 = select i1 %c0, <8 x float> %a3, <8 x float> %a2
  %a45 = select i1 %c0, <8 x float> %a5, <8 x float> %a4
  %a67 = select i1 %c0, <8 x float> %a7, <8 x float> %a6
  %a03 = select i1 %c1, <8 x float> %a23, <8 x float> %a01
  %a47 = select i1 %c1, <8 x float> %a67, <8 x float> %a45
  %aSel = select i1 %c2, <8 x float> %a47, <8 x float> %a03
  %b01 = select i1 %c0, <8 x float> %b1, <8 x float> %b0
  %b23 = select i1 %c0, <8 x float> %b3, <8 x float> %b2
  %b45 = select i1 %c0, <8 x float> %b5, <8 x float> %b4
  %b67 = select i1 %c0, <8 x float> %b7, <8 x float> %b6
  %b03 = select i1 %c1, <8 x float> %b23, <8 x float> %b01
  %b47 = select i1 %c1, <8 x float> %b67, <8 x float> %b45
  %bSel = select i1 %c2, <8 x float> %b47, <8 x float> %b03
  %r0 = insertvalue {<8 x float>, <8 x float>} poison, <8 x float> %aSel, 0
  %r1 = insertvalue {<8 x float>, <8 x float>} %r0, <8 x float> %bSel, 1
  ret {<8 x float>, <8 x float>} %r1
}

define internal {<4 x float>, <4 x float>, <4 x float>, <4 x float>} @conv_load_weights(ptr addrspace(1) %w, i32 %row, i32 %tid) alwaysinline {
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %half = and i32 %wave, 4
  %head = shl i32 %half, 3
  %ch = add i32 %head, %lane
  %group = and i32 %row, -256
  %col = lshr i32 %group, 2
  %i = add i32 %col, %ch
  %wp = getelementptr <16 x float>, ptr addrspace(1) %w, i32 %i
  %weights = load <16 x float>, ptr addrspace(1) %wp, align 16
  %w0 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 0, i32 4, i32 8, i32 12>
  %w1 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 1, i32 5, i32 9, i32 13>
  %w2 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 2, i32 6, i32 10, i32 14>
  %w3 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 3, i32 7, i32 11, i32 15>
  %r0 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} poison, <4 x float> %w0, 0
  %r1 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %r0, <4 x float> %w1, 1
  %r2 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %r1, <4 x float> %w2, 2
  %r3 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %r2, <4 x float> %w3, 3
  ret {<4 x float>, <4 x float>, <4 x float>, <4 x float>} %r3
}

define internal void @conv_tile(i32 %convStride, ptr addrspace(1) %raw, ptr addrspace(1) %dst, i32 %row, i32 %tb, i32 %j, i32 %tid, <8 x float> %a, <8 x float> %b, <4 x float> %w0, <4 x float> %w1, <4 x float> %w2, <4 x float> %w3) alwaysinline {
entry:
  %wave = lshr i32 %tid, 5
  %l = and i32 %tid, 15
  %par = and i32 %tid, 16
  %odd = lshr i32 %par, 4
  %off = shl i32 %wave, 5
  %local = add i32 %off, %odd
  %t = add i32 %j, %l
  %ring = urem i32 %t, 19
  %start = mul i32 %ring, 260
  %base = add i32 %start, %local
  br label %scatter
scatter:
  %k = phi i32 [0,%entry],[%kn,%scatter]
  %k2 = shl i32 %k, 1
  %ix = add i32 %base, %k2
  %pa = getelementptr float, ptr addrspace(3) @wmma_qkv_x, i32 %ix
  %pb = getelementptr float, ptr addrspace(3) %pa, i32 16
  %va = extractelement <8 x float> %a, i32 %k
  %vb = extractelement <8 x float> %b, i32 %k
  store float %va, ptr addrspace(3) %pa
  store float %vb, ptr addrspace(3) %pb
  %kn = add i32 %k, 1
  %again = icmp ult i32 %kn, 8
  br i1 %again, label %scatter, label %ready, !llvm.loop !0
ready:
  call void @index_sync()
  %lane = and i32 %tid, 31
  %sub = and i32 %wave, 3
  %delta = shl i32 %sub, 2
  %first = add i32 %delta, %j
  %half = and i32 %wave, 4
  %head = shl i32 %half, 3
  %ch = add i32 %head, %lane
  %group = and i32 %row, -256
  %qk = icmp ult i32 %row, 4096
  %col = lshr i32 %group, 2
  %i = add i32 %col, %ch
  br label %loop
loop:
  %r = phi i32 [0,%ready],[%next,%advance]
  %pos = add i32 %first, %r
  %token = add i32 %tb, %pos
  %pitch = mul i32 %token, %convStride
  %index = add i32 %pitch, %i
  %before = icmp ult i32 %pos, 3
  %after = icmp uge i32 %pos, 125
  %edge = or i1 %before, %after
  %prev0 = add i32 %pos, 16
  %slot0 = urem i32 %prev0, 19
  %base0 = mul i32 %slot0, 65
  %idx0 = add i32 %base0, %ch
  %src0 = getelementptr <4 x float>, ptr addrspace(3) @wmma_qkv_x, i32 %idx0
  %u0 = load <4 x float>, ptr addrspace(3) %src0, align 16
  %prev1 = add i32 %pos, 17
  %slot1 = urem i32 %prev1, 19
  %base1 = mul i32 %slot1, 65
  %idx1 = add i32 %base1, %ch
  %src1 = getelementptr <4 x float>, ptr addrspace(3) @wmma_qkv_x, i32 %idx1
  %u1 = load <4 x float>, ptr addrspace(3) %src1, align 16
  %prev2 = add i32 %pos, 18
  %slot2 = urem i32 %prev2, 19
  %base2 = mul i32 %slot2, 65
  %idx2 = add i32 %base2, %ch
  %src2 = getelementptr <4 x float>, ptr addrspace(3) @wmma_qkv_x, i32 %idx2
  %u2 = load <4 x float>, ptr addrspace(3) %src2, align 16
  %prev3 = add i32 %pos, 19
  %slot3 = urem i32 %prev3, 19
  %base3 = mul i32 %slot3, 65
  %idx3 = add i32 %base3, %ch
  %src3 = getelementptr <4 x float>, ptr addrspace(3) @wmma_qkv_x, i32 %idx3
  %v = load <4 x float>, ptr addrspace(3) %src3, align 16
  br i1 %edge, label %save, label %apply
save:
  %rp = getelementptr <4 x float>, ptr addrspace(1) %raw, i32 %index
  store <4 x float> %v, ptr addrspace(1) %rp, align 16
  br i1 %before, label %advance, label %apply
apply:
  %p0 = fmul <4 x float> %u0, %w0
  %p1 = fmul <4 x float> %u1, %w1
  %p2 = fmul <4 x float> %u2, %w2
  %p3 = fmul <4 x float> %v, %w3
  %s0 = fadd <4 x float> %p3, %p0
  %s1 = fadd <4 x float> %s0, %p1
  %s2 = fadd <4 x float> %s1, %p2
  %neg = fmul <4 x float> %s2, splat (float 0xBFF7154760000000)
  %e = call <4 x float> @llvm.exp2.v4f32(<4 x float> %neg)
  %den = fadd <4 x float> %e, splat (float 1.0)
  %sig = fdiv <4 x float> splat (float 1.0), %den
  %out = fmul <4 x float> %s2, %sig
  br i1 %qk, label %normalize, label %write
normalize:
  %norm = call <4 x float> @head_norm(<4 x float> %out, i32 %lane, i1 false)
  br label %write
write:
  %val = phi <4 x float> [%norm,%normalize],[%out,%apply]
  %dp = getelementptr <4 x float>, ptr addrspace(1) %dst, i32 %index
  store <4 x float> %val, ptr addrspace(1) %dp, align 16
  br label %advance
advance:
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  call void @index_sync()
  ret void
}

; One half-wave decodes one half of a 32-column weight group.
define internal <16 x half> @dense_k16(ptr addrspace(1) %wp, i32 %i, i32 %parity, i32 %kind) alwaysinline {
entry:
  %is6 = icmp eq i32 %kind, 14
  br i1 %is6, label %q6, label %q45
q6:
  %six = call <16 x half> @down_q6(ptr addrspace(1) %wp, i32 %i, i32 %parity)
  br label %packed
q45:
  %five = icmp eq i32 %kind, 13
  %bs = select i1 %five, i32 176, i32 144
  %group = call {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %wp, i32 %i, i32 %bs, i1 %five, i32 %parity)
  %raw = extractvalue {<8 x i32>, float, float} %group, 0
  %ds = extractvalue {<8 x i32>, float, float} %group, 1
  %bias = extractvalue {<8 x i32>, float, float} %group, 2
  %s = fptrunc float %ds to half
  %o = fptrunc float %bias to half
  %lo = shufflevector <8 x i32> %raw, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %affine = call <16 x half> @pair_codes(<4 x i32> %lo, half %s, half %o)
  br label %packed
packed:
  ; Each half-wave expands 16 columns. Both need the same ordered K32 pair.
  ; pair_codes and down_q6 exchange bytes 1 and 2 in each word.
  %codes = phi <16 x half> [%six,%q6],[%affine,%q45]
  %own = shufflevector <16 x half> %codes, <16 x half> poison, <16 x i32> <i32 0,i32 2,i32 1,i32 3,i32 4,i32 6,i32 5,i32 7,i32 8,i32 10,i32 9,i32 11,i32 12,i32 14,i32 13,i32 15>
  ret <16 x half> %own
}

define internal <16 x half> @dense_iq16(ptr addrspace(1) %wp, i32 %i, i32 %parity, i32 %kind) alwaysinline {
entry:
  %isxs = icmp eq i32 %kind, 23
  br i1 %isxs, label %xs, label %nl
nl:
  %no = mul i32 %i, 18
  %np = getelementptr i8, ptr addrspace(1) %wp, i32 %no
  %nd = call float @scale(ptr addrspace(1) %np, i32 0)
  %nq = getelementptr i8, ptr addrspace(1) %np, i32 2
  br label %iq
xs:
  %block = lshr i32 %i, 3
  %group = and i32 %i, 7
  %xo = mul i32 %block, 136
  %xp = getelementptr i8, ptr addrspace(1) %wp, i32 %xo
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
  %words = load <4 x i32>, ptr addrspace(1) %qs, align 2
  %sh = shl i32 %parity, 2
  %w0 = extractelement <4 x i32> %words, i32 0
  %b0 = lshr i32 %w0, %sh
  %c0 = call i32 @iq4_lookup4(i32 %b0)
  %v0 = insertelement <4 x i32> poison, i32 %c0, i32 0
  %w1 = extractelement <4 x i32> %words, i32 1
  %b1 = lshr i32 %w1, %sh
  %c1 = call i32 @iq4_lookup4(i32 %b1)
  %v1 = insertelement <4 x i32> %v0, i32 %c1, i32 1
  %w2 = extractelement <4 x i32> %words, i32 2
  %b2 = lshr i32 %w2, %sh
  %c2 = call i32 @iq4_lookup4(i32 %b2)
  %v2 = insertelement <4 x i32> %v1, i32 %c2, i32 2
  %w3 = extractelement <4 x i32> %words, i32 3
  %b3 = lshr i32 %w3, %sh
  %c3 = call i32 @iq4_lookup4(i32 %b3)
  %v3 = insertelement <4 x i32> %v2, i32 %c3, i32 3
  %codes = bitcast <4 x i32> %v3 to <16 x i8>
  %values = sitofp <16 x i8> %codes to <16 x float>
  %sc = insertelement <16 x float> poison, float %scale, i32 0
  %sv = shufflevector <16 x float> %sc, <16 x float> poison, <16 x i32> zeroinitializer
  %scaled = fmul <16 x float> %values, %sv
  %out = fptrunc <16 x float> %scaled to <16 x half>
  ret <16 x half> %out
}

define internal {<16 x half>, <16 x half>} @panel_weights(ptr addrspace(1) %wp, i32 %i, i32 %lane, i32 %parity, i32 %stride, i32 %kind) alwaysinline {
entry:
  %is8 = icmp eq i32 %kind, 8
  br i1 %is8, label %q8, label %dense
q8:
  %sd = shl i32 %lane, 1
  %data = shl i32 %lane, 5
  %code = add i32 %data, 32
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
  br label %finish
dense:
  %off = mul i32 %lane, %stride
  %row = getelementptr i8, ptr addrspace(1) %wp, i32 %off
  %isIQ = icmp uge i32 %kind, 20
  br i1 %isIQ, label %iq, label %k
iq:
  %iv = call <16 x half> @dense_iq16(ptr addrspace(1) %row, i32 %i, i32 %parity, i32 %kind)
  br label %swap
k:
  %kv = call <16 x half> @dense_k16(ptr addrspace(1) %row, i32 %i, i32 %parity, i32 %kind)
  br label %swap
swap:
  %own = phi <16 x half> [%iv,%iq],[%kv,%k]
  %peer = call <16 x half> @swap_half16(<16 x half> %own)
  %lower = icmp eq i32 %parity, 0
  %lo16 = select i1 %lower, <16 x half> %own, <16 x half> %peer
  %hi16 = select i1 %lower, <16 x half> %peer, <16 x half> %own
  br label %finish
finish:
  %low = phi <16 x half> [%lo16,%swap],[%a0,%q8]
  %high = phi <16 x half> [%hi16,%swap],[%a1,%q8]
  %first = insertvalue {<16 x half>, <16 x half>} poison, <16 x half> %low, 0
  %both = insertvalue {<16 x half>, <16 x half>} %first, <16 x half> %high, 1
  ret {<16 x half>, <16 x half>} %both
}

define amdgpu_kernel void @dense_panel_12_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 12)
  ret void
}

define amdgpu_kernel void @dense_panel_12_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 12)
  ret void
}

define amdgpu_kernel void @dense_panel_12_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 12)
  ret void
}

define amdgpu_kernel void @dense_panel_13_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 13)
  ret void
}

define amdgpu_kernel void @dense_panel_13_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 13)
  ret void
}

define amdgpu_kernel void @dense_panel_13_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 13)
  ret void
}

define amdgpu_kernel void @dense_panel_14_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 14)
  ret void
}

define amdgpu_kernel void @dense_panel_14_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 14)
  ret void
}

define amdgpu_kernel void @dense_panel_14_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 14)
  ret void
}

define amdgpu_kernel void @dense_panel_20_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 20)
  ret void
}

define amdgpu_kernel void @dense_panel_20_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 20)
  ret void
}

define amdgpu_kernel void @dense_panel_20_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 20)
  ret void
}

define amdgpu_kernel void @dense_panel_23_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 1, i32 1, i32 23)
  ret void
}

define amdgpu_kernel void @dense_panel_23_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 2, i32 1, i32 23)
  ret void
}

define amdgpu_kernel void @dense_panel_23_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @wmma_packed(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 4, i32 1, i32 23)
  ret void
}

; Constant kind after inlining. The existing Q8 and FP16 callers pass zero.
define internal <16 x half> @wide_weight(ptr addrspace(1) %base, i32 %stride, i32 %lane, i32 %i, i32 %chunk, i32 %kind, <16 x half> %standard) alwaysinline {
entry:
  %offset = mul i32 %lane, %stride
  %row = getelementptr i8, ptr addrspace(1) %base, i32 %offset
  switch i32 %kind, label %k [i32 0, label %plain i32 11, label %q3 i32 20, label %iq i32 23, label %iq]
plain:
  ret <16 x half> %standard
iq:
  %iv = call <16 x half> @dense_iq16(ptr addrspace(1) %row, i32 %i, i32 %chunk, i32 %kind)
  ret <16 x half> %iv
k:
  %kv = call <16 x half> @dense_k16(ptr addrspace(1) %row, i32 %i, i32 %chunk, i32 %kind)
  ret <16 x half> %kv
q3:
  %start = shl i32 %chunk, 4
  br label %decode
decode:
  %j = phi i32 [0,%q3],[%next,%decode]
  %v = phi <16 x half> [poison,%q3],[%out,%decode]
  %col = add i32 %start, %j
  %f = call float @dense_unpack(ptr addrspace(1) %row, i32 %col, i32 11, i32 %i)
  %h = fptrunc float %f to half
  %out = insertelement <16 x half> %v, half %h, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %decode, label %done, !llvm.loop !0
done:
  ret <16 x half> %out
}

define amdgpu_kernel void @pre27_11(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 11)
  ret void
}

define amdgpu_kernel void @pre27_12(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 12)
  ret void
}

define amdgpu_kernel void @pre27_13(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 13)
  ret void
}

define amdgpu_kernel void @pre27_14(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 14)
  ret void
}

define amdgpu_kernel void @pre27_20(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 20)
  ret void
}

define amdgpu_kernel void @pre27_23(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride) #0 {
  call void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 23)
  ret void
}

; Transpose one 16-row by 32-column tile while expanding quantized weights.
; The two half-waves write consecutive K16 chunks in WMMA order.
define internal void @pre27(ptr addrspace(1) %w, ptr addrspace(1) %out, i32 %cols, i32 %stride, i32 %kind) alwaysinline {
  %i = call i32 @llvm.amdgcn.workgroup.id.x()
  %panel = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %chunk = lshr i32 %l, 4
  %row = shl i32 %panel, 4
  %off = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %off
  %a = call <16 x half> @wide_weight(ptr addrspace(1) %base, i32 %stride, i32 %lane, i32 %i, i32 %chunk, i32 %kind, <16 x half> zeroinitializer)
  %start = mul i32 %panel, %cols
  %col = shl i32 %i, 5
  %offset = add i32 %start, %col
  %idx = add i32 %offset, %l
  %dst = getelementptr <16 x half>, ptr addrspace(1) %out, i32 %idx
  store <16 x half> %a, ptr addrspace(1) %dst, align 16
  ret void
}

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

define internal void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %t, <8 x float> %acc) alwaysinline {
output:
  %valid = icmp ult i32 %t, %n
  %yi = mul i32 %t, %rows
  %end = add i32 %mb, 16
  %full = icmp ule i32 %end, %rows
  %write = and i1 %valid, %full
  br i1 %write, label %pack, label %partial
pack:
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
  %p = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %f = load <16 x float>, ptr addrspace(1) %p, align 16
  %v = fptrunc <16 x float> %f to <16 x half>
  br label %write
write:
  %a = phi <16 x half> [%v,%load],[zeroinitializer,%entry]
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

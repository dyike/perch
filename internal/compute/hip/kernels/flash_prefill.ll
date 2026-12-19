; One wave consumes 16 keys at a time for two adjacent tokens and eight
; queries sharing one KV head. V is transposed only within each key tile.
define amdgpu_kernel void @pack_value_tiles(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 false)
  ret void
}

define amdgpu_kernel void @pack_value_tiles_f16(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true)
  ret void
}

define internal void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 %small) alwaysinline {
entry:
  %i = call i32 @feature()
  %ch = and i32 %i, 511
  %base = and i32 %i, -512
  %start = shl i32 %base, 4
  %idx = add i32 %start, %ch
  %pitch = select i1 %small, i32 2, i32 4
  %op = getelementptr <16 x half>, ptr addrspace(1) %dst, i32 %i
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %vec = phi <16 x half> [poison,%entry],[%v,%loop]
  %off = shl i32 %j, 9
  %at = add i32 %idx, %off
  %bytes = mul i32 %at, %pitch
  %p = getelementptr i8, ptr addrspace(1) %src, i32 %bytes
  %a = call half @value_half(ptr addrspace(1) %p, i1 %small)
  %v = insertelement <16 x half> %vec, half %a, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  store <16 x half> %v, ptr addrspace(1) %op, align 16
  ret void
}

define amdgpu_kernel void @pack_value_four(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_four_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 false)
  ret void
}

define amdgpu_kernel void @pack_value_four_f16(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_four_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true)
  ret void
}

define internal void @pack_value_four_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 %small) alwaysinline {
entry:
  %i = call i32 @feature()
  %ch = and i32 %i, 511
  %base = and i32 %i, -512
  %start = shl i32 %base, 2
  %idx = add i32 %start, %ch
  %pitch = select i1 %small, i32 2, i32 4
  %op = getelementptr <4 x half>, ptr addrspace(1) %dst, i32 %i
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %vec = phi <4 x half> [poison,%entry],[%v,%loop]
  %off = shl i32 %j, 9
  %at = add i32 %idx, %off
  %bytes = mul i32 %at, %pitch
  %p = getelementptr i8, ptr addrspace(1) %src, i32 %bytes
  %a = call half @value_half(ptr addrspace(1) %p, i1 %small)
  %v = insertelement <4 x half> %vec, half %a, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  store <4 x half> %v, ptr addrspace(1) %op, align 8
  ret void
}

; One byte per group of four keys. Clear and scatter in separate launches.
define amdgpu_kernel void @mask_clear(ptr addrspace(1) %mask) #0 {
  %i = call i32 @feature()
  %p = getelementptr <4 x i32>, ptr addrspace(1) %mask, i32 %i
  store <4 x i32> zeroinitializer, ptr addrspace(1) %p, align 16
  ret void
}
define amdgpu_kernel void @mask_set(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past) #0 {
  call void @mask_set_impl(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past, i32 10)
  ret void
}

define amdgpu_kernel void @mask_set_long(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past) #0 {
  call void @mask_set_impl(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past, i32 12)
  ret void
}

define amdgpu_kernel void @mask_set_extended(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past) #0 {
  call void @mask_set_impl(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past, i32 15)
  ret void
}

define internal void @mask_set_impl(ptr addrspace(1) %mask, ptr addrspace(1) %list, i32 %past, i32 %maskShift) alwaysinline {
  %i = call i32 @feature()
  %row = lshr i32 %i, 9
  %pos = add i32 %row, %past
  %sparse = icmp uge i32 %pos, 2051
  br i1 %sparse, label %write, label %done
write:
  %idx = add i32 %i, %row
  %p = getelementptr i32, ptr addrspace(1) %list, i32 %idx
  %block = load i32, ptr addrspace(1) %p
  %base = shl i32 %row, %maskShift
  %at = add i32 %base, %block
  %ptr = getelementptr i8, ptr addrspace(1) %mask, i32 %at
  store i8 -1, ptr addrspace(1) %ptr
  br label %done
done:
  ret void
}

define amdgpu_kernel void @flash_prefill(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 10, i1 false, ptr addrspace(1) null, i1 false)
  ret void
}

define amdgpu_kernel void @flash_prefill_4096(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, ptr addrspace(1) %raw) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 10, i1 true, ptr addrspace(1) %raw, i1 false)
  ret void
}

define amdgpu_kernel void @flash_prefill_long(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 12, i1 false, ptr addrspace(1) null, i1 false)
  ret void
}

define amdgpu_kernel void @flash_prefill_compact(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 12, i1 false, ptr addrspace(1) null, i1 true)
  ret void
}

define internal void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 %maskShift, i1 %full4k, ptr addrspace(1) %raw, i1 %packedKeys) alwaysinline {
entry:
  ; Start long causal rows first. Only a full 4096-group grid reverses IDs.
  %physical = call i32 @llvm.amdgcn.workgroup.id.x()
  %reverse = select i1 %full4k, i32 4095, i32 0
  %g = xor i32 %physical, %reverse
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  ; Lanes 0..15 map to two groups of eight heads. Lanes 16..31 hold the odd keys.
  %lane = and i32 %tid, 15
  %parity = lshr i32 %tid, 4
  %kv = and i32 %g, 1
  %pair = and i32 %g, -2
  %token = lshr i32 %lane, 3
  %row = add i32 %pair, %token
  %pos = add i32 %row, %past
  %visible = add i32 %pos, 1
  %head = and i32 %lane, 7
  %offset = shl i32 %kv, 3
  %headid = add i32 %head, %offset
  %rb = shl i32 %row, 4
  %r = add i32 %rb, %headid
  ; pack_half stores 16 consecutive rows for each group of 16 channels.
  %ql = and i32 %r, 15
  %qr = and i32 %r, -16
  %qt = shl i32 %qr, 4
  %qi = add i32 %qt, %ql
  %q = getelementptr <16 x half>, ptr addrspace(1) %queries, i32 %qi
  %ks = shl i32 %kv, 8
  %ko = add i32 %ks, %lane
  %vo = add i32 %ks, %lane
  %complete = lshr i32 %visible, 2
  %large = icmp ugt i32 %complete, 512
  %indexed = icmp ne ptr addrspace(1) %mask, null
  %sparse = and i1 %large, %indexed
  %mb = shl i32 %row, %maskShift
  %start = add i32 %pair, %past
  %last = add i32 %start, 1
  %rowIndex = mul i32 %pair, 516
  %table = getelementptr i32, ptr addrspace(1) %mask, i32 %rowIndex
  br i1 %packedKeys, label %header, label %begin
header:
  %count = load i32, ptr addrspace(1) %table
  %length = shl i32 %count, 2
  %endPos = sub i32 %length, 1
  br label %begin
begin:
  %limit = phi i32 [%last,%entry],[%endPos,%header]
  br label %tile
tile:
  %j = phi i32 [0,%begin],[%next,%value],[%after,%check]
  ; A finite initial maximum avoids -inf minus -inf for fully masked leading tiles.
  %peak = phi float [0xC7EFFFFFE0000000,%begin],[%high,%value],[%peak,%check]
  %den = phi float [0.0,%begin],[%z,%value],[%den,%check]
  %acc0 = phi <8 x float> [zeroinitializer,%begin],[%sum0,%value],[%acc0,%check]
  %acc1 = phi <8 x float> [zeroinitializer,%begin],[%sum1,%value],[%acc1,%check]
  %acc2 = phi <8 x float> [zeroinitializer,%begin],[%sum2,%value],[%acc2,%check]
  %acc3 = phi <8 x float> [zeroinitializer,%begin],[%sum3,%value],[%acc3,%check]
  %acc4 = phi <8 x float> [zeroinitializer,%begin],[%sum4,%value],[%acc4,%check]
  %acc5 = phi <8 x float> [zeroinitializer,%begin],[%sum5,%value],[%acc5,%check]
  %acc6 = phi <8 x float> [zeroinitializer,%begin],[%sum6,%value],[%acc6,%check]
  %acc7 = phi <8 x float> [zeroinitializer,%begin],[%sum7,%value],[%acc7,%check]
  %acc8 = phi <8 x float> [zeroinitializer,%begin],[%sum8,%value],[%acc8,%check]
  %acc9 = phi <8 x float> [zeroinitializer,%begin],[%sum9,%value],[%acc9,%check]
  %acc10 = phi <8 x float> [zeroinitializer,%begin],[%sum10,%value],[%acc10,%check]
  %acc11 = phi <8 x float> [zeroinitializer,%begin],[%sum11,%value],[%acc11,%check]
  %acc12 = phi <8 x float> [zeroinitializer,%begin],[%sum12,%value],[%acc12,%check]
  %acc13 = phi <8 x float> [zeroinitializer,%begin],[%sum13,%value],[%acc13,%check]
  %acc14 = phi <8 x float> [zeroinitializer,%begin],[%sum14,%value],[%acc14,%check]
  %acc15 = phi <8 x float> [zeroinitializer,%begin],[%sum15,%value],[%acc15,%check]

  ; On long histories skip an empty tile only when both tokens agree.
  ; Always evaluate the last tile, which may contain a partial block.
  %longRow = icmp eq i32 %maskShift, 12
  %linearKeys = xor i1 %packedKeys, true
  %long = and i1 %longRow, %linearKeys
  %bothSparse = icmp uge i32 %start, 2051
  %longMask = and i1 %long, %indexed
  %indexedLong = and i1 %longMask, %bothSparse
  %after = add i32 %j, 16
  %early = icmp ult i32 %after, %last
  %scan = and i1 %indexedLong, %early
  br i1 %scan, label %check, label %compute
check:
  %blk = lshr i32 %j, 2
  %addr = add i32 %mb, %blk
  %mark = getelementptr i8, ptr addrspace(1) %mask, i32 %addr
  %flags = load i32, ptr addrspace(1) %mark, align 4
  %present = icmp ne i32 %flags, 0
  %votes = call i32 @llvm.amdgcn.ballot.i32(i1 %present)
  %empty = icmp eq i32 %votes, 0
  br i1 %empty, label %tile, label %compute
compute:
  br i1 %packedKeys, label %gather, label %linear
gather:
  %tileIndex = lshr i32 %j, 2
  %descriptor = add i32 %tileIndex, 4
  %dp = getelementptr i32, ptr addrspace(1) %table, i32 %descriptor
  %desc = load <4 x i32>, ptr addrspace(1) %dp, align 16
  %blocks = and <4 x i32> %desc, splat (i32 32767)
  %slot = lshr i32 %lane, 2
  %which = extractelement <4 x i32> %blocks, i32 %slot
  %highPart = lshr i32 %which, 2
  %highOffset = shl i32 %highPart, 9
  %localPart = and i32 %which, 3
  %localOffset = shl i32 %localPart, 2
  %lowLane = and i32 %lane, 3
  %small = add i32 %localOffset, %lowLane
  %smallHead = add i32 %small, %ks
  %gathered = add i32 %highOffset, %smallHead
  br label %project
linear:
  %kbase = shl i32 %j, 5
  %ki = add i32 %kbase, %ko
  br label %project
project:
  %keyOffset = phi i32 [%ki,%linear],[%gathered,%gather]
  %tags = phi <4 x i32> [zeroinitializer,%linear],[%desc,%gather]
  %ids = phi <4 x i32> [zeroinitializer,%linear],[%blocks,%gather]
  %k = getelementptr <16 x half>, ptr addrspace(1) %keys, i32 %keyOffset
  br label %dot
dot:
  %col = phi i32 [0,%project],[%inc,%dot]
  %part = phi <8 x float> [zeroinitializer,%project],[%scores,%dot]
  %qp = getelementptr <16 x half>, ptr addrspace(1) %q, i32 %col
  %kp = getelementptr <16 x half>, ptr addrspace(1) %k, i32 %col
  %qa = load <16 x half>, ptr addrspace(1) %qp, align 16
  %ka = load <16 x half>, ptr addrspace(1) %kp, align 16
  %scores = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %ka, <16 x half> %qa, <8 x float> %part)
  %inc = add i32 %col, 16
  %more = icmp ult i32 %inc, 256
  br i1 %more, label %dot, label %filter, !llvm.loop !4
filter:
  %block = lshr i32 %j, 2
  br i1 %packedKeys, label %decode, label %test
decode:
  %tokenOffset = shl i32 %token, 2
  %bitStart = add i32 %tokenOffset, 15
  %bit = add i32 %bitStart, %parity
  %bit0 = shl i32 1, %bit
  %bit2 = shl i32 4, %bit
  %m0 = insertelement <2 x i32> poison, i32 %bit0, i32 0
  %m1 = insertelement <2 x i32> %m0, i32 %bit2, i32 1
  %mask8 = shufflevector <2 x i32> %m1, <2 x i32> poison, <8 x i32> <i32 0,i32 1,i32 0,i32 1,i32 0,i32 1,i32 0,i32 1>
  %tag8 = shufflevector <4 x i32> %tags, <4 x i32> poison, <8 x i32> <i32 0,i32 0,i32 1,i32 1,i32 2,i32 2,i32 3,i32 3>
  %active = and <8 x i32> %tag8, %mask8
  %kept = icmp ne <8 x i32> %active, zeroinitializer
  br label %normalize
test:
  br i1 %sparse, label %lookup, label %softmax
lookup:
  %at = add i32 %mb, %block
  %ptr = getelementptr i8, ptr addrspace(1) %mask, i32 %at
  %bits = load <4 x i8>, ptr addrspace(1) %ptr, align 4
  br label %softmax
softmax:
  %selected = phi <4 x i8> [%bits,%lookup],[splat (i8 -1),%test]
  %p0 = add i32 %j, %parity
  %startv = insertelement <8 x i32> poison, i32 %p0, i32 0
  %start8 = shufflevector <8 x i32> %startv, <8 x i32> poison, <8 x i32> zeroinitializer
  %positions = add <8 x i32> %start8, <i32 0,i32 2,i32 4,i32 6,i32 8,i32 10,i32 12,i32 14>
  %lim = insertelement <8 x i32> poison, i32 %visible, i32 0
  %lim8 = shufflevector <8 x i32> %lim, <8 x i32> poison, <8 x i32> zeroinitializer
  %causal = icmp ult <8 x i32> %positions, %lim8
  %tail = and <8 x i32> %lim8, splat (i32 -4)
  %partial = icmp uge <8 x i32> %positions, %tail
  %set = icmp ne <4 x i8> %selected, zeroinitializer
  %set8 = shufflevector <4 x i1> %set, <4 x i1> poison, <8 x i32> <i32 0,i32 0,i32 1,i32 1,i32 2,i32 2,i32 3,i32 3>
  %allowed = or <8 x i1> %partial, %set8
  %normal = and <8 x i1> %allowed, %causal
  br label %normalize
normalize:
  %valid = phi <8 x i1> [%normal,%softmax],[%kept,%decode]
  %scaled = fmul <8 x float> %scores, splat (float 0x3FB7154760000000)
  %logits = select <8 x i1> %valid, <8 x float> %scaled, <8 x float> splat (float 0xFFF0000000000000)
  %localmax = call float @llvm.vector.reduce.fmax.v8f32(<8 x float> %logits)
  %tilemax = call float @max_peer(float %localmax, i32 %tid, i32 16)
  %high = call float @llvm.maxnum.f32(float %peak, float %tilemax)
  %delta = fsub float %peak, %high
  ; Rescale the previous denominator and output to the new maximum in FP32.
  %alpha = call float @llvm.exp2.f32(float %delta)
  %scale = call <8 x float> @broadcast8(float %alpha)
  %highest = call <8 x float> @broadcast8(float %high)
  %diff = fsub <8 x float> %logits, %highest
  %probs = call <8 x float> @llvm.exp2.v8f32(<8 x float> %diff)
  %local = call reassoc float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %probs)
  %tilesum = call float @add_peer(float %local, i32 %tid, i32 16)
  %prev = fmul contract float %alpha, %den
  %z = fadd contract float %prev, %tilesum
  ; Interleave even and odd keys for the second WMMA product (probabilities times V).
  %ph = fptrunc <8 x float> %probs to <8 x half>
  %packed = bitcast <8 x half> %ph to <4 x float>
  %peer = call <4 x float> @exchange4(<4 x float> %packed)
  %other = bitcast <4 x float> %peer to <8 x half>
  %upper = icmp ne i32 %parity, 0
  %even = select i1 %upper, <8 x half> %other, <8 x half> %ph
  %odd = select i1 %upper, <8 x half> %ph, <8 x half> %other
  %prob = shufflevector <8 x half> %even, <8 x half> %odd, <16 x i32> <i32 0,i32 8,i32 1,i32 9,i32 2,i32 10,i32 3,i32 11,i32 4,i32 12,i32 5,i32 13,i32 6,i32 14,i32 7,i32 15>
  %vb = shl i32 %j, 5
  %vi = add i32 %vb, %vo
  %vp = getelementptr <16 x half>, ptr addrspace(1) %v, i32 %vi
  %bases = shl <4 x i32> %ids, splat (i32 9)
  br label %value
value:
  %vp0 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 0
  %v0 = call <16 x half> @load_four(ptr addrspace(1) %vp0, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 0, i1 %packedKeys)
  %prev0 = fmul <8 x float> %scale, %acc0
  %sum0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0, <16 x half> %prob, <8 x float> %prev0)
  %vp1 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 16
  %v1 = call <16 x half> @load_four(ptr addrspace(1) %vp1, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 16, i1 %packedKeys)
  %prev1 = fmul <8 x float> %scale, %acc1
  %sum1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1, <16 x half> %prob, <8 x float> %prev1)
  %vp2 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 32
  %v2 = call <16 x half> @load_four(ptr addrspace(1) %vp2, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 32, i1 %packedKeys)
  %prev2 = fmul <8 x float> %scale, %acc2
  %sum2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v2, <16 x half> %prob, <8 x float> %prev2)
  %vp3 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 48
  %v3 = call <16 x half> @load_four(ptr addrspace(1) %vp3, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 48, i1 %packedKeys)
  %prev3 = fmul <8 x float> %scale, %acc3
  %sum3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v3, <16 x half> %prob, <8 x float> %prev3)
  %vp4 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 64
  %v4 = call <16 x half> @load_four(ptr addrspace(1) %vp4, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 64, i1 %packedKeys)
  %prev4 = fmul <8 x float> %scale, %acc4
  %sum4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v4, <16 x half> %prob, <8 x float> %prev4)
  %vp5 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 80
  %v5 = call <16 x half> @load_four(ptr addrspace(1) %vp5, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 80, i1 %packedKeys)
  %prev5 = fmul <8 x float> %scale, %acc5
  %sum5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v5, <16 x half> %prob, <8 x float> %prev5)
  %vp6 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 96
  %v6 = call <16 x half> @load_four(ptr addrspace(1) %vp6, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 96, i1 %packedKeys)
  %prev6 = fmul <8 x float> %scale, %acc6
  %sum6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v6, <16 x half> %prob, <8 x float> %prev6)
  %vp7 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 112
  %v7 = call <16 x half> @load_four(ptr addrspace(1) %vp7, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 112, i1 %packedKeys)
  %prev7 = fmul <8 x float> %scale, %acc7
  %sum7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v7, <16 x half> %prob, <8 x float> %prev7)
  %vp8 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 128
  %v8 = call <16 x half> @load_four(ptr addrspace(1) %vp8, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 128, i1 %packedKeys)
  %prev8 = fmul <8 x float> %scale, %acc8
  %sum8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v8, <16 x half> %prob, <8 x float> %prev8)
  %vp9 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 144
  %v9 = call <16 x half> @load_four(ptr addrspace(1) %vp9, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 144, i1 %packedKeys)
  %prev9 = fmul <8 x float> %scale, %acc9
  %sum9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v9, <16 x half> %prob, <8 x float> %prev9)
  %vp10 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 160
  %v10 = call <16 x half> @load_four(ptr addrspace(1) %vp10, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 160, i1 %packedKeys)
  %prev10 = fmul <8 x float> %scale, %acc10
  %sum10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v10, <16 x half> %prob, <8 x float> %prev10)
  %vp11 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 176
  %v11 = call <16 x half> @load_four(ptr addrspace(1) %vp11, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 176, i1 %packedKeys)
  %prev11 = fmul <8 x float> %scale, %acc11
  %sum11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v11, <16 x half> %prob, <8 x float> %prev11)
  %vp12 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 192
  %v12 = call <16 x half> @load_four(ptr addrspace(1) %vp12, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 192, i1 %packedKeys)
  %prev12 = fmul <8 x float> %scale, %acc12
  %sum12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v12, <16 x half> %prob, <8 x float> %prev12)
  %vp13 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 208
  %v13 = call <16 x half> @load_four(ptr addrspace(1) %vp13, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 208, i1 %packedKeys)
  %prev13 = fmul <8 x float> %scale, %acc13
  %sum13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v13, <16 x half> %prob, <8 x float> %prev13)
  %vp14 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 224
  %v14 = call <16 x half> @load_four(ptr addrspace(1) %vp14, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 224, i1 %packedKeys)
  %prev14 = fmul <8 x float> %scale, %acc14
  %sum14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v14, <16 x half> %prob, <8 x float> %prev14)
  %vp15 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 240
  %v15 = call <16 x half> @load_four(ptr addrspace(1) %vp15, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 240, i1 %packedKeys)
  %prev15 = fmul <8 x float> %scale, %acc15
  %sum15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v15, <16 x half> %prob, <8 x float> %prev15)

  %next = add i32 %j, 16
  %again = icmp ule i32 %next, %limit
  br i1 %again, label %tile, label %store
store:
  %base = shl i32 %r, 8
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %base
  %inv = fdiv float 1.0, %z
  %norm = call <8 x float> @broadcast8(float %inv)
  br i1 %full4k, label %gated, label %plain
gated:
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 0, float %z, <8 x float> %sum0)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 2, float %z, <8 x float> %sum1)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 4, float %z, <8 x float> %sum2)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 6, float %z, <8 x float> %sum3)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 8, float %z, <8 x float> %sum4)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 10, float %z, <8 x float> %sum5)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 12, float %z, <8 x float> %sum6)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 14, float %z, <8 x float> %sum7)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 16, float %z, <8 x float> %sum8)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 18, float %z, <8 x float> %sum9)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 20, float %z, <8 x float> %sum10)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 22, float %z, <8 x float> %sum11)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 24, float %z, <8 x float> %sum12)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 26, float %z, <8 x float> %sum13)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 28, float %z, <8 x float> %sum14)
  call void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 30, float %z, <8 x float> %sum15)
  ret void
plain:
  %y0 = fmul <8 x float> %norm, %sum0
  call void @save_tile(ptr addrspace(1) %dst, i32 0, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y0)
  %y1 = fmul <8 x float> %norm, %sum1
  call void @save_tile(ptr addrspace(1) %dst, i32 16, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y1)
  %y2 = fmul <8 x float> %norm, %sum2
  call void @save_tile(ptr addrspace(1) %dst, i32 32, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y2)
  %y3 = fmul <8 x float> %norm, %sum3
  call void @save_tile(ptr addrspace(1) %dst, i32 48, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y3)
  %y4 = fmul <8 x float> %norm, %sum4
  call void @save_tile(ptr addrspace(1) %dst, i32 64, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y4)
  %y5 = fmul <8 x float> %norm, %sum5
  call void @save_tile(ptr addrspace(1) %dst, i32 80, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y5)
  %y6 = fmul <8 x float> %norm, %sum6
  call void @save_tile(ptr addrspace(1) %dst, i32 96, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y6)
  %y7 = fmul <8 x float> %norm, %sum7
  call void @save_tile(ptr addrspace(1) %dst, i32 112, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y7)
  %y8 = fmul <8 x float> %norm, %sum8
  call void @save_tile(ptr addrspace(1) %dst, i32 128, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y8)
  %y9 = fmul <8 x float> %norm, %sum9
  call void @save_tile(ptr addrspace(1) %dst, i32 144, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y9)
  %y10 = fmul <8 x float> %norm, %sum10
  call void @save_tile(ptr addrspace(1) %dst, i32 160, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y10)
  %y11 = fmul <8 x float> %norm, %sum11
  call void @save_tile(ptr addrspace(1) %dst, i32 176, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y11)
  %y12 = fmul <8 x float> %norm, %sum12
  call void @save_tile(ptr addrspace(1) %dst, i32 192, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y12)
  %y13 = fmul <8 x float> %norm, %sum13
  call void @save_tile(ptr addrspace(1) %dst, i32 208, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y13)
  %y14 = fmul <8 x float> %norm, %sum14
  call void @save_tile(ptr addrspace(1) %dst, i32 224, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y14)
  %y15 = fmul <8 x float> %norm, %sum15
  call void @save_tile(ptr addrspace(1) %dst, i32 240, i32 %parity, i32 256, i32 1, i32 0, <8 x float> %y15)

  ret void
}

define amdgpu_kernel void @flash_gate(ptr addrspace(1) %queries, ptr addrspace(1) %out) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  ; Lanes 0..15 map to two groups of eight heads. Lanes 16..31 hold the odd keys.
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %r, 5
  %idx = add i32 %base, %lane
  %b = add i32 %base, 32
  %go = add i32 %idx, %b
  %gp = getelementptr <8 x float>, ptr addrspace(1) %queries, i32 %go
  %yp = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %idx
  %gate = load <8 x float>, ptr addrspace(1) %gp, align 16
  %y = load <8 x float>, ptr addrspace(1) %yp, align 16
  call void @attention_store(ptr addrspace(1) %out, i32 %r, i32 %lane, <8 x float> %gate, float 1.0, <8 x float> %y)
  ret void
}

define internal <16 x half> @load_four(ptr addrspace(1) %vp, ptr addrspace(1) %v, <4 x i32> %bases, i32 %vo, i32 %offset, i1 %packed) alwaysinline {
  br i1 %packed, label %groups, label %plain
plain:
  %full = load <16 x half>, ptr addrspace(1) %vp, align 16
  ret <16 x half> %full
groups:
  %index = add i32 %vo, %offset
  %base = getelementptr <4 x half>, ptr addrspace(1) %v, i32 %index
  %b0 = extractelement <4 x i32> %bases, i32 0
  %p0 = getelementptr <4 x half>, ptr addrspace(1) %base, i32 %b0
  %v0 = load <4 x half>, ptr addrspace(1) %p0, align 8
  %b1 = extractelement <4 x i32> %bases, i32 1
  %p1 = getelementptr <4 x half>, ptr addrspace(1) %base, i32 %b1
  %v1 = load <4 x half>, ptr addrspace(1) %p1, align 8
  %b2 = extractelement <4 x i32> %bases, i32 2
  %p2 = getelementptr <4 x half>, ptr addrspace(1) %base, i32 %b2
  %v2 = load <4 x half>, ptr addrspace(1) %p2, align 8
  %b3 = extractelement <4 x i32> %bases, i32 3
  %p3 = getelementptr <4 x half>, ptr addrspace(1) %base, i32 %b3
  %v3 = load <4 x half>, ptr addrspace(1) %p3, align 8
  %lo = shufflevector <4 x half> %v0, <4 x half> %v1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %hi = shufflevector <4 x half> %v2, <4 x half> %v3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %res = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %res
}

; Union the two query masks in chronological order. Each descriptor holds
; a 15-bit four-key block ID and four visibility bits per query. Pad to four.
define amdgpu_kernel void @compact_masks(ptr addrspace(1) %mask, ptr addrspace(1) %dst, i32 %past) #0 {
  call void @compact_masks_impl(ptr addrspace(1) %mask, ptr addrspace(1) %dst, i32 %past, i32 4096)
  ret void
}

define amdgpu_kernel void @compact_masks_extended(ptr addrspace(1) %mask, ptr addrspace(1) %dst, i32 %past) #0 {
  call void @compact_masks_impl(ptr addrspace(1) %mask, ptr addrspace(1) %dst, i32 %past, i32 32768)
  ret void
}

define internal void @compact_masks_impl(ptr addrspace(1) %mask, ptr addrspace(1) %dst, i32 %past, i32 %stride) alwaysinline {
entry:
  %pair = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %row = shl i32 %pair, 1
  %start = add i32 %row, %past
  %last = lshr i32 %start, 2
  %off = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %mask, i32 %off
  %offset = mul i32 %pair, 1032
  %out = getelementptr i32, ptr addrspace(1) %dst, i32 %offset
  %first = shl i32 1, %lane
  %prior = sub i32 %first, 1
  %which = and i32 %start, 2
  %second = icmp ne i32 %which, 0
  br label %loop
loop:
  %tile = phi i32 [0,%entry],[%next,%advance]
  %count = phi i32 [0,%entry],[%new,%advance]
  %b = add i32 %tile, %lane
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %b
  %p2 = getelementptr i8, ptr addrspace(1) %p, i32 %stride
  %x = load i8, ptr addrspace(1) %p
  %y = load i8, ptr addrspace(1) %p2
  %a = icmp ne i8 %x, 0
  %c = icmp ne i8 %y, 0
  %ta = select i1 %a, i32 15, i32 0
  %tc = select i1 %c, i32 240, i32 0
  %full = or i32 %ta, %tc
  ; The pair starts at offset 0 or 2 of the final four-key block.
  ; Offset 0 sees masks 0001 and 0011. At offset 2 the first sees 0111,
  ; while the second may use all four only if its selector kept the block.
  %tail2 = or i32 %tc, 7
  %tail = select i1 %second, i32 %tail2, i32 49
  %islast = icmp eq i32 %b, %last
  %bits = select i1 %islast, i32 %tail, i32 %full
  %ok = icmp ne i32 %bits, 0
  %votes = call i32 @llvm.amdgcn.ballot.i32(i1 %ok)
  %low = and i32 %votes, %prior
  %rank = call i32 @llvm.ctpop.i32(i32 %low)
  %idx = add i32 %count, %rank
  %slot = add i32 %idx, 4
  %dp = getelementptr i32, ptr addrspace(1) %out, i32 %slot
  br i1 %ok, label %store, label %advance
store:
  %tag = shl i32 %bits, 15
  %val = or i32 %b, %tag
  store i32 %val, ptr addrspace(1) %dp
  br label %advance
advance:
  %pop = call i32 @llvm.ctpop.i32(i32 %votes)
  %new = add i32 %count, %pop
  %next = add i32 %tile, 32
  %more = icmp ule i32 %next, %last
  br i1 %more, label %loop, label %finish
finish:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  store i32 %new, ptr addrspace(1) %out
  %pad = add i32 %new, 4
  %end = getelementptr i32, ptr addrspace(1) %out, i32 %pad
  store <3 x i32> zeroinitializer, ptr addrspace(1) %end, align 4
  br label %done
done:
  ret void
}

; Each raw head has 32 vectors of Q followed by 32 vectors of gate values.
define internal void @gated_tile(ptr addrspace(1) %raw, ptr addrspace(1) %out, i32 %r, i32 %parity, i32 %column, float %z, <8 x float> %sum) alwaysinline {
  %lane = add i32 %column, %parity
  %row = shl i32 %r, 6
  %start = add i32 %row, 32
  %idx = add i32 %start, %lane
  %gp = getelementptr <8 x float>, ptr addrspace(1) %raw, i32 %idx
  %gate = load <8 x float>, ptr addrspace(1) %gp, align 16
  %merged = call <8 x float> @merge_tile(<8 x float> %sum, i32 %parity)
  call void @attention_store(ptr addrspace(1) %out, i32 %r, i32 %lane, <8 x float> %gate, float %z, <8 x float> %merged)
  ret void
}

define internal half @value_half(ptr addrspace(1) %p, i1 %small) alwaysinline {
  br i1 %small, label %narrow, label %wide
narrow:
  %h = load half, ptr addrspace(1) %p
  ret half %h
wide:
  %x = load float, ptr addrspace(1) %p
  %a = fptrunc float %x to half
  ret half %a
}

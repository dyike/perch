; One wave consumes 16 keys at a time for two adjacent tokens and eight
; queries sharing one KV head. V is transposed only within each key tile.
define amdgpu_kernel void @pack_value_tiles(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 false, i32 9, i32 9)
  ret void
}

define amdgpu_kernel void @pack_value_tiles_f16(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true, i32 9, i32 9)
  ret void
}

define amdgpu_kernel void @pack_v27(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true, i32 10, i32 10)
  ret void
}

define amdgpu_kernel void @pack_v27_pair(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true, i32 9, i32 10)
  ret void
}

define amdgpu_kernel void @pack_v27_single(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  call void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 true, i32 8, i32 10)
  ret void
}

define internal void @pack_value_tiles_impl(ptr addrspace(1) %src, ptr addrspace(1) %dst, i1 %small, i32 %shift, i32 %sourceShift) alwaysinline {
entry:
  %i = call i32 @feature()
  %width = shl i32 1, %shift
  %mask = sub i32 %width, 1
  %ch = and i32 %i, %mask
  %base = sub i32 %i, %ch
  %tile = lshr i32 %base, %shift
  %srcBase = shl i32 %tile, %sourceShift
  %start = shl i32 %srcBase, 4
  %idx = add i32 %start, %ch
  %pitch = select i1 %small, i32 2, i32 4
  %op = getelementptr <16 x half>, ptr addrspace(1) %dst, i32 %i
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %vec = phi <16 x half> [poison,%entry],[%v,%loop]
  %off = shl i32 %j, %sourceShift
  %at = add i32 %idx, %off
  %bytes = mul i32 %at, %pitch
  %p = getelementptr i8, ptr addrspace(1) %src, i32 %bytes
  %a = call half @value_half(ptr addrspace(1) %p, i1 %small)
  %v = insertelement <16 x half> %vec, half %a, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %loop, label %done, !llvm.loop !9501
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
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 10, i1 false, ptr addrspace(1) null, i1 false, i1 false, i32 5)
  ret void
}

define amdgpu_kernel void @flash_prefill_4096(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, ptr addrspace(1) %raw) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 10, i1 true, ptr addrspace(1) %raw, i1 false, i1 false, i32 5)
  ret void
}

define amdgpu_kernel void @flash_prefill_long(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 12, i1 false, ptr addrspace(1) null, i1 false, i1 false, i32 5)
  ret void
}

define amdgpu_kernel void @flash_prefill_compact(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 12, i1 false, ptr addrspace(1) null, i1 true, i1 false, i32 5)
  ret void
}

define amdgpu_kernel void @flash27_kv(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %raw) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i32 10, i1 false, ptr addrspace(1) %raw, i1 false, i1 true, i32 6)
  ret void
}

define amdgpu_kernel void @flash27_pair(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %raw) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i32 10, i1 false, ptr addrspace(1) %raw, i1 false, i1 true, i32 5)
  ret void
}

define amdgpu_kernel void @flash27_single(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %raw) #96 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i32 10, i1 false, ptr addrspace(1) %raw, i1 false, i1 true, i32 4)
  ret void
}

define internal void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 %maskShift, i1 %full4k, ptr addrspace(1) %raw, i1 %packedKeys, i1 %dense27, i32 %kvShift) alwaysinline {
entry:
  ; Start long causal rows first. Only a full 4096-group grid reverses IDs.
  ; A single packed KV head (16 half16 vectors per row) uses two
  ; waves per group. Each wave still computes one query head.
  %groupID = call i32 @llvm.amdgcn.workgroup.id.x()
  %thread = call i32 @llvm.amdgcn.workitem.id.x()
  %waveID = lshr i32 %thread, 5
  %waveBase = shl i32 %groupID, 1
  %waveIndex = add i32 %waveBase, %waveID
  %singleKV = icmp eq i32 %kvShift, 4
  %physical = select i1 %singleKV, i32 %waveIndex, i32 %groupID
  %reverse = select i1 %full4k, i32 4095, i32 0
  %g = xor i32 %physical, %reverse
  %tid = and i32 %thread, 31
  ; Lanes 0..15 map to two groups of eight heads. Lanes 16..31 hold the odd keys.
  %lane = and i32 %tid, 15
  %parity = lshr i32 %tid, 4
  %kv16 = and i32 %g, 1
  %pair16 = and i32 %g, -2
  %token16 = lshr i32 %lane, 3
  ; 27B maps one wave to 16 positions of one query head. Six adjacent
  ; query heads share a KV head. Raw Q includes an interleaved gate.
  %panel27 = udiv i32 %g, 6
  %sub27 = urem i32 %g, 6
  %kv27 = call i32 @llvm.amdgcn.workgroup.id.y()
  %first27 = mul i32 %kv27, 6
  %head27 = add i32 %first27, %sub27
  %base27 = shl i32 %panel27, 4
  %kv = select i1 %dense27, i32 %kv27, i32 %kv16
  %pair = select i1 %dense27, i32 %base27, i32 %pair16
  %token = select i1 %dense27, i32 %lane, i32 %token16
  %row = add i32 %pair, %token
  %pos = add i32 %row, %past
  %visible = add i32 %pos, 1
  %head = and i32 %lane, 7
  %offset = shl i32 %kv, 3
  %headid16 = add i32 %head, %offset
  %rb16 = shl i32 %row, 4
  %headid = select i1 %dense27, i32 %head27, i32 %headid16
  %rb27 = mul i32 %row, 24
  %rb = select i1 %dense27, i32 %rb27, i32 %rb16
  %r = add i32 %rb, %headid
  ; pack_half stores 16 consecutive rows for each group of 16 channels.
  %ql = and i32 %r, 15
  %qr = and i32 %r, -16
  %qt = shl i32 %qr, 4
  %qi16 = add i32 %qt, %ql
  %panelOffset = mul i32 %panel27, 12288
  %headOffset = shl i32 %head27, 9
  %qBase27 = add i32 %panelOffset, %headOffset
  %qi27 = add i32 %qBase27, %lane
  %qi = select i1 %dense27, i32 %qi27, i32 %qi16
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
  %span = select i1 %dense27, i32 15, i32 1
  %last = add i32 %start, %span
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
  %kbase = shl i32 %j, %kvShift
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
  %vb = shl i32 %j, %kvShift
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
  %gateOutput = or i1 %full4k, %dense27
  br i1 %gateOutput, label %gated, label %plain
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

; Merge two 512-block selections in 8 KiB of workgroup memory. Each
; thread owns 128 chronological blocks. Reuse the bitmap for the scan
; once both four-word vectors have been read into registers.
define amdgpu_kernel void @compact_local(ptr addrspace(1) %list, ptr addrspace(1) %dst, i32 %past) #93 {
entry:
  %pair = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %row = shl i32 %pair, 1
  %start = add i32 %row, %past
  %last = lshr i32 %start, 2
  %mod = and i32 %start, 2
  %second = icmp ne i32 %mod, 0
  %offset = mul i32 %pair, 1032
  %out = getelementptr i32, ptr addrspace(1) %dst, i32 %offset
  %b = shl i32 %tid, 2
  %lo = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %b
  %hi = getelementptr i32, ptr addrspace(3) %lo, i32 1024
  store <4 x i32> zeroinitializer, ptr addrspace(3) %lo, align 16
  store <4 x i32> zeroinitializer, ptr addrspace(3) %hi, align 16
  call void @index_sync()
  %base = mul i32 %row, 513
  %idx = add i32 %base, %tid
  br label %mark
mark:
  %i = phi i32 [0,%entry],[%next,%mark]
  %which = lshr i32 %i, 1
  %skip = add i32 %idx, %which
  %off = shl i32 %i, 8
  %at = add i32 %skip, %off
  %p = getelementptr i32, ptr addrspace(1) %list, i32 %at
  %block = load i32, ptr addrspace(1) %p
  %word = lshr i32 %block, 5
  %bank = shl i32 %which, 10
  %w = add i32 %word, %bank
  %bp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %w
  %bit = and i32 %block, 31
  %flag = shl i32 1, %bit
  %unused = atomicrmw or ptr addrspace(3) %bp, i32 %flag monotonic
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %mark, label %tail
tail:
  %leader = icmp eq i32 %tid, 0
  br i1 %leader, label %append, label %read
append:
  %tw = lshr i32 %last, 5
  %tp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %tw
  %tb = and i32 %last, 31
  %tf = shl i32 1, %tb
  %ignored = atomicrmw or ptr addrspace(3) %tp, i32 %tf monotonic
  br label %read
read:
  call void @index_sync()
  %a = load <4 x i32>, ptr addrspace(3) %lo, align 16
  %c = load <4 x i32>, ptr addrspace(3) %hi, align 16
  %union = or <4 x i32> %a, %c
  %counts = call <4 x i32> @llvm.ctpop.v4i32(<4 x i32> %union)
  %own = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %counts)
  call void @index_sync()
  %rev = sub i32 255, %tid
  %slot = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %rev
  %total = call i32 @index_suffix(i32 %own, i32 %rev, i32 %rev, ptr addrspace(3) %slot)
  %before = sub i32 %total, %own
  %first = add i32 %before, 4
  br label %part
part:
  %j = phi i32 [0,%read],[%inc,%advance]
  %pos = phi i32 [%first,%read],[%rank,%advance]
  %x = extractelement <4 x i32> %a, i32 %j
  %y = extractelement <4 x i32> %c, i32 %j
  %all = or i32 %x, %y
  %chunk = add i32 %b, %j
  %origin = shl i32 %chunk, 5
  br label %test
test:
  %mask = phi i32 [%all,%part],[%rest,%emit]
  %rank = phi i32 [%pos,%part],[%plus,%emit]
  %any = icmp ne i32 %mask, 0
  br i1 %any, label %emit, label %advance
emit:
  %k = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %id = add i32 %origin, %k
  %one = shl i32 1, %k
  %ax = and i32 %x, %one
  %cy = and i32 %y, %one
  %hasA = icmp ne i32 %ax, 0
  %hasC = icmp ne i32 %cy, 0
  %ta = select i1 %hasA, i32 15, i32 0
  %tc = select i1 %hasC, i32 240, i32 0
  %full = or i32 %ta, %tc
  %tail2 = or i32 %tc, 7
  %partial = select i1 %second, i32 %tail2, i32 49
  %final = icmp eq i32 %id, %last
  %bits = select i1 %final, i32 %partial, i32 %full
  %tag = shl i32 %bits, 15
  %val = or i32 %id, %tag
  %dp = getelementptr i32, ptr addrspace(1) %out, i32 %rank
  store i32 %val, ptr addrspace(1) %dp
  %dec = sub i32 %mask, 1
  %rest = and i32 %mask, %dec
  %plus = add i32 %rank, 1
  br label %test
advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 4
  br i1 %again, label %part, label %finish
finish:
  %writer = icmp eq i32 %tid, 255
  br i1 %writer, label %publish, label %done
publish:
  store i32 %total, ptr addrspace(1) %out
  %end = getelementptr i32, ptr addrspace(1) %out, i32 %rank
  store <3 x i32> zeroinitializer, ptr addrspace(1) %end, align 4
  br label %done
done:
  ret void
}
declare <4 x i32> @llvm.ctpop.v4i32(<4 x i32>)
declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)
declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg)
declare i32 @llvm.amdgcn.perm(i32, i32, i32)

; Eight-wave software-pipelined sparse Flash Attention over 4 queries x 8 heads.
; Merges 4 sorted 512-block lists in LDS, stages raw K/V directly from KV cache,
; overlaps S(T+1) with PV(T), and fuses the output sigmoid gate.
@flash_sparse_lds = internal addrspace(3) global [7728 x i32] undef, align 16

define internal void @sparse_sync() alwaysinline convergent {
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  ret void
}

define internal i32 @wave_scan_u32(i32 %v, i32 %lane) alwaysinline convergent {
  %d1 = call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %v, i32 273, i32 15, i32 15, i1 true)
  %s1 = add i32 %v, %d1
  %d2 = call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %s1, i32 274, i32 15, i32 15, i1 true)
  %s2 = add i32 %s1, %d2
  %d4 = call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %s2, i32 276, i32 15, i32 15, i1 true)
  %s4 = add i32 %s2, %d4
  %d8 = call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %s4, i32 280, i32 15, i32 15, i1 true)
  %s8 = add i32 %s4, %d8
  %low15 = call i32 @llvm.amdgcn.readlane(i32 %s8, i32 15)
  %hi = icmp uge i32 %lane, 16
  %add15 = select i1 %hi, i32 %low15, i32 0
  %res = add i32 %s8, %add15
  ret i32 %res
}

define internal i32 @sparse_bsearch(ptr addrspace(3) %other, i32 %len, i32 %r2, i32 %key) alwaysinline {
entry:
  br label %step
step:
  %it = phi i32 [0,%entry],[%next,%step]
  %lo = phi i32 [0,%entry],[%nlo,%step]
  %hi = phi i32 [%len,%entry],[%nhi,%step]
  %sum = add i32 %lo, %hi
  %mid = lshr i32 %sum, 1
  %p = getelementptr i32, ptr addrspace(3) %other, i32 %mid
  %val = load i32, ptr addrspace(3) %p, align 4
  %sh = shl i32 %val, 2
  %cand = or i32 %sh, %r2
  %lt = icmp ult i32 %cand, %key
  %mid1 = add i32 %mid, 1
  %nlo = select i1 %lt, i32 %mid1, i32 %lo
  %nhi = select i1 %lt, i32 %hi, i32 %mid
  %next = add i32 %it, 1
  %more = icmp ult i32 %next, 10
  br i1 %more, label %step, label %done, !llvm.loop !9501
done:
  ret i32 %nlo
}

define internal i32 @sparse_merge_lists(ptr addrspace(1) %selection, i32 %queryStart, i32 %past, i32 %n, i32 %tid, i32 %lane, i32 %wave) alwaysinline {
entry:
  %union = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 0
  %lists = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 2056
  %sorted = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 4120
  %meta = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 7696
  %r = lshr i32 %tid, 6
  %t64 = and i32 %tid, 63
  %qidx = add i32 %queryStart, %r
  %live = icmp ult i32 %qidx, %n
  %pos = add i32 %past, %qidx
  %vis = add i32 %pos, 1
  %comp0 = lshr i32 %vis, 2
  %rem = and i32 %vis, 3
  %ht0 = icmp ne i32 %rem, 0
  %ht = select i1 %live, i1 %ht0, i1 false
  %comp = select i1 %live, i32 %comp0, i32 0
  %gt512 = icmp ugt i32 %comp, 512
  %baseLen = select i1 %gt512, i32 512, i32 %comp
  %tailAdd = zext i1 %ht to i32
  %lenR = add i32 %baseLen, %tailAdd
  %is0 = icmp eq i32 %t64, 0
  br i1 %is0, label %wmeta, label %stage_head
wmeta:
  %mp = getelementptr i32, ptr addrspace(3) %meta, i32 %r
  store i32 %lenR, ptr addrspace(3) %mp, align 4
  br label %stage_head
stage_head:
  %rOff = mul i32 %r, 516
  %myList = getelementptr i32, ptr addrspace(3) %lists, i32 %rOff
  %q64 = zext i32 %qidx to i64
  %sOff = mul i64 %q64, 513
  %selRow = getelementptr i32, ptr addrspace(1) %selection, i64 %sOff
  br label %stage_loop
stage_loop:
  %s = phi i32 [0,%stage_head],[%sNext,%stage_next]
  %sShift = shl i32 %s, 6
  %idx = add i32 %t64, %sShift
  %needLoad = and i1 %live, %gt512
  br i1 %needLoad, label %from_sel, label %from_dense
from_sel:
  %sp = getelementptr i32, ptr addrspace(1) %selRow, i32 %idx
  %sv = load i32, ptr addrspace(1) %sp, align 4
  br label %stage_next
from_dense:
  %inDense = icmp ult i32 %idx, %lenR
  %dv = select i1 %inDense, i32 %idx, i32 1073741823
  br label %stage_next
stage_next:
  %val = phi i32 [%sv,%from_sel],[%dv,%from_dense]
  %lp = getelementptr i32, ptr addrspace(3) %myList, i32 %idx
  store i32 %val, ptr addrspace(3) %lp, align 4
  %sNext = add i32 %s, 1
  %sMore = icmp ult i32 %sNext, 8
  br i1 %sMore, label %stage_loop, label %stage_tail, !llvm.loop !9501
stage_tail:
  %lt4 = icmp ult i32 %t64, 4
  br i1 %lt4, label %write_tail, label %sync1
write_tail:
  %ge512 = icmp uge i32 %comp, 512
  %putTail0 = and i1 %is0, %ht
  %putTail = and i1 %putTail0, %ge512
  %tv = select i1 %putTail, i32 %comp, i32 1073741823
  %ti = add i32 %t64, 512
  %tp = getelementptr i32, ptr addrspace(3) %myList, i32 %ti
  store i32 %tv, ptr addrspace(3) %tp, align 4
  br label %sync1
sync1:
  call void @sparse_sync()
  %m0p = getelementptr i32, ptr addrspace(3) %meta, i32 0
  %m1p = getelementptr i32, ptr addrspace(3) %meta, i32 1
  %m2p = getelementptr i32, ptr addrspace(3) %meta, i32 2
  %m3p = getelementptr i32, ptr addrspace(3) %meta, i32 3
  %len0 = load i32, ptr addrspace(3) %m0p, align 16
  %len1 = load i32, ptr addrspace(3) %m1p, align 4
  %len2 = load i32, ptr addrspace(3) %m2p, align 8
  %len3 = load i32, ptr addrspace(3) %m3p, align 4
  %sum01 = add i32 %len0, %len1
  %sum23 = add i32 %len2, %len3
  %totalRaw = add i32 %sum01, %sum23
  %list0 = getelementptr i32, ptr addrspace(3) %lists, i32 0
  %list1 = getelementptr i32, ptr addrspace(3) %lists, i32 516
  %list2 = getelementptr i32, ptr addrspace(3) %lists, i32 1032
  %list3 = getelementptr i32, ptr addrspace(3) %lists, i32 1548
  %ne0 = icmp ne i32 %r, 0
  %ne1 = icmp ne i32 %r, 1
  %ne2 = icmp ne i32 %r, 2
  %ne3 = icmp ne i32 %r, 3
  br label %rank_loop
rank_loop:
  %rs = phi i32 [0,%sync1],[%rsNext,%rank_next]
  %rShift = shl i32 %rs, 6
  %ri = add i32 %t64, %rShift
  %rValid = icmp ult i32 %ri, %lenR
  br i1 %rValid, label %do_rank, label %rank_next
do_rank:
  %bp = getelementptr i32, ptr addrspace(3) %myList, i32 %ri
  %b = load i32, ptr addrspace(3) %bp, align 4
  %bsh = shl i32 %b, 2
  %key = or i32 %bsh, %r
  %c0 = call i32 @sparse_bsearch(ptr addrspace(3) %list0, i32 %len0, i32 0, i32 %key)
  %a0 = select i1 %ne0, i32 %c0, i32 0
  %c1 = call i32 @sparse_bsearch(ptr addrspace(3) %list1, i32 %len1, i32 1, i32 %key)
  %a1 = select i1 %ne1, i32 %c1, i32 0
  %c2 = call i32 @sparse_bsearch(ptr addrspace(3) %list2, i32 %len2, i32 2, i32 %key)
  %a2 = select i1 %ne2, i32 %c2, i32 0
  %c3 = call i32 @sparse_bsearch(ptr addrspace(3) %list3, i32 %len3, i32 3, i32 %key)
  %a3 = select i1 %ne3, i32 %c3, i32 0
  %rk0 = add i32 %ri, %a0
  %rk1 = add i32 %rk0, %a1
  %rk2 = add i32 %rk1, %a2
  %rk = add i32 %rk2, %a3
  %sdp = getelementptr i32, ptr addrspace(3) %sorted, i32 %rk
  store i32 %key, ptr addrspace(3) %sdp, align 4
  br label %rank_next
rank_next:
  %rsNext = add i32 %rs, 1
  %rsMore = icmp ult i32 %rsNext, 9
  br i1 %rsMore, label %rank_loop, label %pad_sorted, !llvm.loop !9502
pad_sorted:
  %tidLt4 = icmp ult i32 %tid, 4
  br i1 %tidLt4, label %do_pad_sorted, label %sync2
do_pad_sorted:
  %psIdx = add i32 %totalRaw, %tid
  %psp = getelementptr i32, ptr addrspace(3) %sorted, i32 %psIdx
  store i32 -1, ptr addrspace(3) %psp, align 4
  br label %sync2
sync2:
  call void @sparse_sync()
  %base = mul i32 %tid, 9
  br label %count_loop
count_loop:
  %cm = phi i32 [0,%sync2],[%cmNext,%count_next]
  %fmask = phi i32 [0,%sync2],[%fmaskNext,%count_next]
  %cIdx = add i32 %base, %cm
  %inRaw = icmp ult i32 %cIdx, %totalRaw
  br i1 %inRaw, label %check_first, label %count_next
check_first:
  %cp = getelementptr i32, ptr addrspace(3) %sorted, i32 %cIdx
  %ck = load i32, ptr addrspace(3) %cp, align 4
  %cb = lshr i32 %ck, 2
  %gt0 = icmp ugt i32 %cIdx, 0
  br i1 %gt0, label %load_prev, label %mark_first
load_prev:
  %pm1 = sub i32 %cIdx, 1
  %pp = getelementptr i32, ptr addrspace(3) %sorted, i32 %pm1
  %pk = load i32, ptr addrspace(3) %pp, align 4
  %pb = lshr i32 %pk, 2
  %diff = icmp ne i32 %cb, %pb
  br i1 %diff, label %mark_first, label %count_next
mark_first:
  %bit = shl i32 1, %cm
  %fSet = or i32 %fmask, %bit
  br label %count_next
count_next:
  %fmaskNext = phi i32 [%fmask,%count_loop],[%fmask,%load_prev],[%fSet,%mark_first]
  %cmNext = add i32 %cm, 1
  %cmMore = icmp ult i32 %cmNext, 9
  br i1 %cmMore, label %count_loop, label %scan_waves, !llvm.loop !9501
scan_waves:
  %myCnt = call i32 @llvm.ctpop.i32(i32 %fmaskNext)
  %waveInc = call i32 @wave_scan_u32(i32 %myCnt, i32 %lane)
  %is31 = icmp eq i32 %lane, 31
  br i1 %is31, label %store_wave, label %sync3
store_wave:
  %wSlot = add i32 %wave, 4
  %wp = getelementptr i32, ptr addrspace(3) %meta, i32 %wSlot
  store i32 %waveInc, ptr addrspace(3) %wp, align 4
  br label %sync3
sync3:
  call void @sparse_sync()
  %ownPref = sub i32 %waveInc, %myCnt
  br label %wsum_loop
wsum_loop:
  %wi = phi i32 [0,%sync3],[%wiNext,%wsum_loop]
  %pref = phi i32 [%ownPref,%sync3],[%prefNext,%wsum_loop]
  %sel = phi i32 [0,%sync3],[%selNext,%wsum_loop]
  %wsIdx = add i32 %wi, 4
  %wsp = getelementptr i32, ptr addrspace(3) %meta, i32 %wsIdx
  %wc = load i32, ptr addrspace(3) %wsp, align 4
  %wBefore = icmp ult i32 %wi, %wave
  %wAdd = select i1 %wBefore, i32 %wc, i32 0
  %prefNext = add i32 %pref, %wAdd
  %selNext = add i32 %sel, %wc
  %wiNext = add i32 %wi, 1
  %wiMore = icmp ult i32 %wiNext, 8
  br i1 %wiMore, label %wsum_loop, label %emit_head, !llvm.loop !9501
emit_head:
  br label %emit_loop
emit_loop:
  %em = phi i32 [0,%emit_head],[%emNext,%emit_next]
  %outPos = phi i32 [%prefNext,%emit_head],[%outPosNext,%emit_next]
  %ebit = lshr i32 %fmaskNext, %em
  %eOn = and i32 %ebit, 1
  %eDo = icmp ne i32 %eOn, 0
  br i1 %eDo, label %do_emit, label %emit_next
do_emit:
  %eIdx = add i32 %base, %em
  %ep0 = getelementptr i32, ptr addrspace(3) %sorted, i32 %eIdx
  %ek0 = load i32, ptr addrspace(3) %ep0, align 4
  %eb = lshr i32 %ek0, 2
  %er0 = and i32 %ek0, 3
  %em0 = shl i32 1, %er0
  %ep1 = getelementptr i32, ptr addrspace(3) %ep0, i32 1
  %ek1 = load i32, ptr addrspace(3) %ep1, align 4
  %eb1 = lshr i32 %ek1, 2
  %eq1 = icmp eq i32 %eb1, %eb
  %er1 = and i32 %ek1, 3
  %ebit1 = shl i32 1, %er1
  %eadd1 = select i1 %eq1, i32 %ebit1, i32 0
  %em1 = or i32 %em0, %eadd1
  %ep2 = getelementptr i32, ptr addrspace(3) %ep0, i32 2
  %ek2 = load i32, ptr addrspace(3) %ep2, align 4
  %eb2 = lshr i32 %ek2, 2
  %eq20 = icmp eq i32 %eb2, %eb
  %eq2 = and i1 %eq1, %eq20
  %er2 = and i32 %ek2, 3
  %ebit2 = shl i32 1, %er2
  %eadd2 = select i1 %eq2, i32 %ebit2, i32 0
  %em2 = or i32 %em1, %eadd2
  %ep3 = getelementptr i32, ptr addrspace(3) %ep0, i32 3
  %ek3 = load i32, ptr addrspace(3) %ep3, align 4
  %eb3 = lshr i32 %ek3, 2
  %eq30 = icmp eq i32 %eb3, %eb
  %eq3 = and i1 %eq2, %eq30
  %er3 = and i32 %ek3, 3
  %ebit3 = shl i32 1, %er3
  %eadd3 = select i1 %eq3, i32 %ebit3, i32 0
  %em3 = or i32 %em2, %eadd3
  %mShift = shl i32 %em3, 28
  %uWord = or i32 %eb, %mShift
  %up = getelementptr i32, ptr addrspace(3) %union, i32 %outPos
  store i32 %uWord, ptr addrspace(3) %up, align 4
  %outInc = add i32 %outPos, 1
  br label %emit_next
emit_next:
  %outPosNext = phi i32 [%outPos,%emit_loop],[%outInc,%do_emit]
  %emNext = add i32 %em, 1
  %emMore = icmp ult i32 %emNext, 9
  br i1 %emMore, label %emit_loop, label %pad_union, !llvm.loop !9502
pad_union:
  br i1 %tidLt4, label %do_pad_union, label %sync4
do_pad_union:
  %puIdx = add i32 %selNext, %tid
  %pup = getelementptr i32, ptr addrspace(3) %union, i32 %puIdx
  store i32 268435455, ptr addrspace(3) %pup, align 4
  br label %sync4
sync4:
  call void @sparse_sync()
  ret i32 %selNext
}

define internal <8 x half> @sparse_load_vec8(ptr addrspace(1) %base, i64 %off, i1 %live, i1 %halfKV) alwaysinline {
  br i1 %live, label %valid, label %zero
zero:
  ret <8 x half> zeroinitializer
valid:
  br i1 %halfKV, label %h16, label %f32
h16:
  %hp = getelementptr half, ptr addrspace(1) %base, i64 %off
  %hv = load <8 x half>, ptr addrspace(1) %hp, align 16
  ret <8 x half> %hv
f32:
  %fp = getelementptr float, ptr addrspace(1) %base, i64 %off
  %fv = load <8 x float>, ptr addrspace(1) %fp, align 16
  %cv = fptrunc <8 x float> %fv to <8 x half>
  ret <8 x half> %cv
}

define internal {<8 x half>, <8 x half>} @sparse_load_k(ptr addrspace(1) %keys, i32 %kvOff, i32 %history, <4 x i32> %entries, i32 %tid, i1 %halfKV, i1 %tiled) alwaysinline {
  %r0 = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %d0 = shl i32 %lane, 3
  %col = add i32 %kvOff, %d0
  %col64 = zext i32 %col to i64
  %bi0 = lshr i32 %r0, 2
  %e0 = extractelement <4 x i32> %entries, i32 %bi0
  %b0 = and i32 %e0, 268435455
  %b0sh = shl i32 %b0, 2
  %rem0 = and i32 %r0, 3
  %kp0 = add i32 %b0sh, %rem0
  %ok0 = icmp ult i32 %kp0, %history
  %kp0_64 = zext i32 %kp0 to i64
  %row0 = shl i64 %kp0_64, 9
  %blockOff0 = shl i32 %b0, 11
  %within0 = shl i32 %rem0, 8
  %planeOff0 = or i32 %blockOff0, %within0
  %od0 = or i32 %planeOff0, %d0
  %new0 = zext i32 %od0 to i64
  %old0 = add i64 %row0, %col64
  %off0 = select i1 %tiled, i64 %new0, i64 %old0
  %k0 = call <8 x half> @sparse_load_vec8(ptr addrspace(1) %keys, i64 %off0, i1 %ok0, i1 %halfKV)
  %r1 = add i32 %r0, 8
  %bi1 = lshr i32 %r1, 2
  %e1 = extractelement <4 x i32> %entries, i32 %bi1
  %b1 = and i32 %e1, 268435455
  %b1sh = shl i32 %b1, 2
  %rem1 = and i32 %r1, 3
  %kp1 = add i32 %b1sh, %rem1
  %ok1 = icmp ult i32 %kp1, %history
  %kp1_64 = zext i32 %kp1 to i64
  %row1 = shl i64 %kp1_64, 9
  %blockOff1 = shl i32 %b1, 11
  %within1 = shl i32 %rem1, 8
  %planeOff1 = or i32 %blockOff1, %within1
  %od1 = or i32 %planeOff1, %d0
  %new1 = zext i32 %od1 to i64
  %old1 = add i64 %row1, %col64
  %off1 = select i1 %tiled, i64 %new1, i64 %old1
  %k1 = call <8 x half> @sparse_load_vec8(ptr addrspace(1) %keys, i64 %off1, i1 %ok1, i1 %halfKV)
  %res0 = insertvalue {<8 x half>, <8 x half>} poison, <8 x half> %k0, 0
  %res1 = insertvalue {<8 x half>, <8 x half>} %res0, <8 x half> %k1, 1
  ret {<8 x half>, <8 x half>} %res1
}

; Each group owns exactly four complete FP16 rows in each plane. The
; original K and V planes become head 0 and head 1, each 4 KiB block
; containing K[4][256] followed by V[256][4]. Read both planes before
; overwriting either one. Reverse the permutation before tokenwise decode.
define amdgpu_kernel void @transpose_sparse_kv(ptr addrspace(1) %keys, ptr addrspace(1) %values, i32 %reverse) #93 {
  %b = call i32 @llvm.amdgcn.workgroup.id.x()
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %b, 10
  %first = icmp ult i32 %t, 128
  %plane = select i1 %first, ptr addrspace(1) %keys, ptr addrspace(1) %values
  %pair = and i32 %t, 127
  %flat = add i32 %base, %t
  %packed = add i32 %base, %pair
  %vp = shl i32 %pair, 2
  %offset = add i32 %base, %vp
  %start = add i32 %offset, 512
  %pv = getelementptr i32, ptr addrspace(1) %plane, i32 %start
  %undo = icmp ne i32 %reverse, 0
  %i0 = add i32 %flat, 0
  %j0 = add i32 %packed, 0
  %rk0 = getelementptr i32, ptr addrspace(1) %keys, i32 %i0
  %rv0 = getelementptr i32, ptr addrspace(1) %values, i32 %i0
  %pk0 = getelementptr i32, ptr addrspace(1) %plane, i32 %j0
  %src0 = select i1 %undo, ptr addrspace(1) %pk0, ptr addrspace(1) %rk0
  %dst0 = select i1 %undo, ptr addrspace(1) %rk0, ptr addrspace(1) %pk0
  %k0 = load i32, ptr addrspace(1) %src0, align 4
  %i1 = add i32 %flat, 256
  %j1 = add i32 %packed, 128
  %rk1 = getelementptr i32, ptr addrspace(1) %keys, i32 %i1
  %rv1 = getelementptr i32, ptr addrspace(1) %values, i32 %i1
  %pk1 = getelementptr i32, ptr addrspace(1) %plane, i32 %j1
  %src1 = select i1 %undo, ptr addrspace(1) %pk1, ptr addrspace(1) %rk1
  %dst1 = select i1 %undo, ptr addrspace(1) %rk1, ptr addrspace(1) %pk1
  %k1 = load i32, ptr addrspace(1) %src1, align 4
  %i2 = add i32 %flat, 512
  %j2 = add i32 %packed, 256
  %rk2 = getelementptr i32, ptr addrspace(1) %keys, i32 %i2
  %rv2 = getelementptr i32, ptr addrspace(1) %values, i32 %i2
  %pk2 = getelementptr i32, ptr addrspace(1) %plane, i32 %j2
  %src2 = select i1 %undo, ptr addrspace(1) %pk2, ptr addrspace(1) %rk2
  %dst2 = select i1 %undo, ptr addrspace(1) %rk2, ptr addrspace(1) %pk2
  %k2 = load i32, ptr addrspace(1) %src2, align 4
  %i3 = add i32 %flat, 768
  %j3 = add i32 %packed, 384
  %rk3 = getelementptr i32, ptr addrspace(1) %keys, i32 %i3
  %rv3 = getelementptr i32, ptr addrspace(1) %values, i32 %i3
  %pk3 = getelementptr i32, ptr addrspace(1) %plane, i32 %j3
  %src3 = select i1 %undo, ptr addrspace(1) %pk3, ptr addrspace(1) %rk3
  %dst3 = select i1 %undo, ptr addrspace(1) %rk3, ptr addrspace(1) %pk3
  %k3 = load i32, ptr addrspace(1) %src3, align 4
  br i1 %undo, label %fromPanel, label %fromRows
fromPanel:
  %panel = load <8 x half>, ptr addrspace(1) %pv, align 16
  %unpacked = shufflevector <8 x half> %panel, <8 x half> poison, <8 x i32> <i32 0,i32 4,i32 1,i32 5,i32 2,i32 6,i32 3,i32 7>
  br label %sync
fromRows:
  %v0 = load i32, ptr addrspace(1) %rv0, align 4
  %c0 = insertelement <4 x i32> poison, i32 %v0, i32 0
  %v1 = load i32, ptr addrspace(1) %rv1, align 4
  %c1 = insertelement <4 x i32> %c0, i32 %v1, i32 1
  %v2 = load i32, ptr addrspace(1) %rv2, align 4
  %c2 = insertelement <4 x i32> %c1, i32 %v2, i32 2
  %v3 = load i32, ptr addrspace(1) %rv3, align 4
  %c3 = insertelement <4 x i32> %c2, i32 %v3, i32 3
  %rows = bitcast <4 x i32> %c3 to <8 x half>
  %transposed = shufflevector <8 x half> %rows, <8 x half> poison, <8 x i32> <i32 0,i32 2,i32 4,i32 6,i32 1,i32 3,i32 5,i32 7>
  br label %sync
sync:
  %v = phi <8 x half> [%transposed,%fromRows],[%unpacked,%fromPanel]
  call void asm sideeffect "s_waitcnt vmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  store i32 %k0, ptr addrspace(1) %dst0, align 4
  store i32 %k1, ptr addrspace(1) %dst1, align 4
  store i32 %k2, ptr addrspace(1) %dst2, align 4
  store i32 %k3, ptr addrspace(1) %dst3, align 4
  br i1 %undo, label %toRows, label %toPanel
toRows:
  %raw = bitcast <8 x half> %v to <4 x i32>
  %r0 = extractelement <4 x i32> %raw, i32 0
  store i32 %r0, ptr addrspace(1) %rv0, align 4
  %r1 = extractelement <4 x i32> %raw, i32 1
  store i32 %r1, ptr addrspace(1) %rv1, align 4
  %r2 = extractelement <4 x i32> %raw, i32 2
  store i32 %r2, ptr addrspace(1) %rv2, align 4
  %r3 = extractelement <4 x i32> %raw, i32 3
  store i32 %r3, ptr addrspace(1) %rv3, align 4
  ret void
toPanel:
  store <8 x half> %v, ptr addrspace(1) %pv, align 16
  ret void
}

define internal {<8 x half>, <8 x half>} @sparse_load_v(ptr addrspace(1) %values, i32 %kvOff, i32 %history, <4 x i32> %entries, i32 %tid, i1 %halfKV, i1 %tiled) alwaysinline {
  br i1 %tiled, label %panel, label %raw
panel:
  %block = lshr i32 %tid, 6
  %entry = extractelement <4 x i32> %entries, i32 %block
  %id = and i32 %entry, 268435455
  %limit = add i32 %history, 3
  %blocks = lshr i32 %limit, 2
  %live = icmp ult i32 %id, %blocks
  %safe = select i1 %live, i32 %id, i32 0
  %base0 = shl i32 %safe, 8
  %start = add i32 %base0, 128
  %pair = and i32 %tid, 63
  %idx = or i32 %start, %pair
  %a = getelementptr <8 x half>, ptr addrspace(1) %values, i32 %idx
  %c = getelementptr <8 x half>, ptr addrspace(1) %a, i32 64
  %va = load <8 x half>, ptr addrspace(1) %a, align 16
  %vc = load <8 x half>, ptr addrspace(1) %c, align 16
  %ra = insertvalue {<8 x half>, <8 x half>} poison, <8 x half> %va, 0
  %rc = insertvalue {<8 x half>, <8 x half>} %ra, <8 x half> %vc, 1
  ret {<8 x half>, <8 x half>} %rc
raw:
  ; Four groups of eight lanes load four key pairs per wave. The four
  ; pairs write different words in the same 16-byte LDS fragment.
  %pairIdx = lshr i32 %tid, 3
  %wave = and i32 %pairIdx, 7
  %stripe = and i32 %tid, 7
  %chunk = lshr i32 %tid, 6
  %stripeBase = shl i32 %chunk, 3
  %lane = or i32 %stripeBase, %stripe
  %vslice = shl i32 %lane, 3
  %vkey = shl i32 %wave, 1
  %col0 = add i32 %kvOff, %vslice
  %col0_64 = zext i32 %col0 to i64
  %bi = lshr i32 %vkey, 2
  %e = extractelement <4 x i32> %entries, i32 %bi
  %b = and i32 %e, 268435455
  %bsh = shl i32 %b, 2
  %rem = and i32 %vkey, 3
  %kp = add i32 %bsh, %rem
  %ok = icmp ult i32 %kp, %history
  %kp64 = zext i32 %kp to i64
  %row = shl i64 %kp64, 9
  %off0 = add i64 %row, %col0_64
  %off1 = add i64 %off0, 512
  %kp1 = add i32 %kp, 1
  %ok1 = icmp ult i32 %kp1, %history
  %v0 = call <8 x half> @sparse_load_vec8(ptr addrspace(1) %values, i64 %off0, i1 %ok, i1 %halfKV)
  %v1 = call <8 x half> @sparse_load_vec8(ptr addrspace(1) %values, i64 %off1, i1 %ok1, i1 %halfKV)
  %res0 = insertvalue {<8 x half>, <8 x half>} poison, <8 x half> %v0, 0
  %res1 = insertvalue {<8 x half>, <8 x half>} %res0, <8 x half> %v1, 1
  ret {<8 x half>, <8 x half>} %res1
}

define internal void @sparse_stage_k(ptr addrspace(3) %klds, i32 %tid, <8 x half> %k0, <8 x half> %k1) alwaysinline {
  %r0 = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %d0 = shl i32 %lane, 3
  %row0 = mul i32 %r0, 264
  %idx0 = add i32 %row0, %d0
  %p0 = getelementptr half, ptr addrspace(3) %klds, i32 %idx0
  store <8 x half> %k0, ptr addrspace(3) %p0, align 16
  %r1 = add i32 %r0, 8
  %row1 = mul i32 %r1, 264
  %idx1 = add i32 %row1, %d0
  %p1 = getelementptr half, ptr addrspace(3) %klds, i32 %idx1
  store <8 x half> %k1, ptr addrspace(3) %p1, align 16
  ret void
}

define internal void @sparse_stage_v(i1 %tiled, ptr addrspace(3) %vlds, i32 %tid, <8 x half> %v0, <8 x half> %v1) alwaysinline {
entry:
  br i1 %tiled, label %panel, label %raw
panel:
  %block = lshr i32 %tid, 6
  %off = shl i32 %block, 2
  %p = and i32 %tid, 63
  %ch = shl i32 %p, 1
  %sw = lshr i32 %ch, 3
  %dc = xor i32 %ch, %sw
  %base = shl i32 %dc, 4
  %flip = shl i32 %dc, 1
  %bit = and i32 %flip, 8
  %rawidx = or i32 %base, %off
  %idx0 = xor i32 %rawidx, %bit
  %idx1 = xor i32 %idx0, 0
  %p0 = getelementptr half, ptr addrspace(3) %vlds, i32 %idx1
  %c0 = shufflevector <8 x half> %v0, <8 x half> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  store <4 x half> %c0, ptr addrspace(3) %p0, align 8
  %idx2 = xor i32 %idx0, 16
  %p1 = getelementptr half, ptr addrspace(3) %vlds, i32 %idx2
  %c1 = shufflevector <8 x half> %v0, <8 x half> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  store <4 x half> %c1, ptr addrspace(3) %p1, align 8
  %idx3 = xor i32 %idx0, 2304
  %p2 = getelementptr half, ptr addrspace(3) %vlds, i32 %idx3
  %c2 = shufflevector <8 x half> %v1, <8 x half> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  store <4 x half> %c2, ptr addrspace(3) %p2, align 8
  %idx4 = xor i32 %idx0, 2320
  %p3 = getelementptr half, ptr addrspace(3) %vlds, i32 %idx4
  %c3 = shufflevector <8 x half> %v1, <8 x half> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  store <4 x half> %c3, ptr addrspace(3) %p3, align 8
  ret void
raw:
  ; Four groups of eight lanes load four key pairs per wave. The four
  ; pairs write different words in the same 16-byte LDS fragment.
  %pairIdx = lshr i32 %tid, 3
  %wave = and i32 %pairIdx, 7
  %stripe = and i32 %tid, 7
  %chunk = lshr i32 %tid, 6
  %stripeBase = shl i32 %chunk, 3
  %lane = or i32 %stripeBase, %stripe
  %vslice = shl i32 %lane, 3
  %kh = lshr i32 %wave, 2
  %k = and i32 %wave, 3
  %keyInHalf = shl i32 %k, 1
  br label %loop
loop:
  %w = phi i32 [0,%raw],[%wnext,%loop]
  %a = extractelement <8 x half> %v0, i32 %w
  %b = extractelement <8 x half> %v1, i32 %w
  %lo = insertelement <2 x half> poison, half %a, i32 0
  %both = insertelement <2 x half> %lo, half %b, i32 1
  %pair = bitcast <2 x half> %both to i32
  %d = add i32 %vslice, %w
  %shift = lshr i32 %d, 3
  %dim = xor i32 %d, %shift
  %dimShr2 = lshr i32 %dim, 2
  %swzBit = and i32 %dimShr2, 1
  %khSwz = xor i32 %kh, %swzBit
  %dim2 = shl i32 %dim, 1
  %slot = or i32 %dim2, %khSwz
  %slotHalf = shl i32 %slot, 3
  %hidx = add i32 %slotHalf, %keyInHalf
  %hp = getelementptr half, ptr addrspace(3) %vlds, i32 %hidx
  store i32 %pair, ptr addrspace(3) %hp, align 4
  %wnext = add i32 %w, 1
  %wmore = icmp ult i32 %wnext, 8
  br i1 %wmore, label %loop, label %done, !llvm.loop !9501
done:
  ret void
}

define internal void @sparse_scores(ptr addrspace(3) %klds, ptr addrspace(3) %slds, i32 %wave, i32 %sub, i32 %halfId, <16 x half> %q0, <16 x half> %q1, <16 x half> %q2, <16 x half> %q3, <16 x half> %q4, <16 x half> %q5, <16 x half> %q6, <16 x half> %q7) alwaysinline {
  %active = icmp ult i32 %wave, 4
  br i1 %active, label %compute, label %done
compute:
  %srb = and i32 %wave, 1
  %skh = lshr i32 %wave, 1
  %dBase = shl i32 %skh, 7
  %kRow = mul i32 %sub, 264
  %kBase = add i32 %kRow, %dBase
  %kp0 = getelementptr half, ptr addrspace(3) %klds, i32 %kBase
  %kf0 = load <16 x half>, ptr addrspace(3) %kp0, align 16
  %a0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %kf0, <8 x float> zeroinitializer)
  %kp1 = getelementptr half, ptr addrspace(3) %kp0, i32 16
  %kf1 = load <16 x half>, ptr addrspace(3) %kp1, align 16
  %a1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %kf1, <8 x float> %a0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %kp2 = getelementptr half, ptr addrspace(3) %kp0, i32 32
  %kf2 = load <16 x half>, ptr addrspace(3) %kp2, align 16
  %a2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %kf2, <8 x float> %a1)
  %kp3 = getelementptr half, ptr addrspace(3) %kp0, i32 48
  %kf3 = load <16 x half>, ptr addrspace(3) %kp3, align 16
  %a3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %kf3, <8 x float> %a2)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %kp4 = getelementptr half, ptr addrspace(3) %kp0, i32 64
  %kf4 = load <16 x half>, ptr addrspace(3) %kp4, align 16
  %a4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q4, <16 x half> %kf4, <8 x float> %a3)
  %kp5 = getelementptr half, ptr addrspace(3) %kp0, i32 80
  %kf5 = load <16 x half>, ptr addrspace(3) %kp5, align 16
  %a5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q5, <16 x half> %kf5, <8 x float> %a4)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %kp6 = getelementptr half, ptr addrspace(3) %kp0, i32 96
  %kf6 = load <16 x half>, ptr addrspace(3) %kp6, align 16
  %a6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q6, <16 x half> %kf6, <8 x float> %a5)
  %kp7 = getelementptr half, ptr addrspace(3) %kp0, i32 112
  %kf7 = load <16 x half>, ptr addrspace(3) %kp7, align 16
  %a7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q7, <16 x half> %kf7, <8 x float> %a6)
  %plane = mul i32 %wave, 272
  %base = add i32 %plane, %sub
  br label %store_loop
store_loop:
  %i = phi i32 [0,%compute],[%inext,%store_loop]
  %i2 = shl i32 %i, 1
  %r = add i32 %i2, %halfId
  %roff = mul i32 %r, 17
  %sidx = add i32 %base, %roff
  %sp = getelementptr float, ptr addrspace(3) %slds, i32 %sidx
  %sv = extractelement <8 x float> %a7, i32 %i
  store float %sv, ptr addrspace(3) %sp, align 4
  %inext = add i32 %i, 1
  %imore = icmp ult i32 %inext, 8
  br i1 %imore, label %store_loop, label %done, !llvm.loop !9501
done:
  ret void
}

define internal {float, float} @sparse_softmax(ptr addrspace(3) %slds, ptr addrspace(3) %plds, ptr addrspace(3) %rowScale, <4 x i32> %entries, i32 %tid, i32 %queryStart, i32 %past, i32 %n, i32 %history, float %runMax, float %runSum, i32 %startHead, i32 %ratio) alwaysinline {
entry:
  %rg = lshr i32 %tid, 2
  %active = icmp ult i32 %rg, 32
  br i1 %active, label %work, label %exit
exit:
  %e0 = insertvalue {float, float} poison, float %runMax, 0
  %e1 = insertvalue {float, float} %e0, float %runSum, 1
  ret {float, float} %e1
work:
  %seg = and i32 %tid, 3
  %rb = lshr i32 %rg, 4
  %r16 = and i32 %rg, 15
  %flatRow = add i32 %rg, %startHead
  %qLocal = udiv i32 %flatRow, %ratio
  %qIdx = add i32 %queryStart, %qLocal
  %liveRow = icmp ult i32 %qIdx, %n
  %pos = add i32 %past, %qIdx
  %visible = add i32 %pos, 1
  %entryVal = extractelement <4 x i32> %entries, i32 %seg
  %blk = and i32 %entryVal, 268435455
  %mShift = add i32 %qLocal, 28
  %mBit = lshr i32 %entryVal, %mShift
  %mAnd = and i32 %mBit, 1
  %blkSel = icmp ne i32 %mAnd, 0
  %rowOk = and i1 %liveRow, %blkSel
  br i1 %rowOk, label %read_scores, label %masked_scores
masked_scores:
  br label %reduce_max
read_scores:
  %rbOff = mul i32 %rb, 272
  %rOff = mul i32 %r16, 17
  %seg4 = shl i32 %seg, 2
  %sOff0 = add i32 %rbOff, %rOff
  %sIdx0 = add i32 %sOff0, %seg4
  %sIdx1 = add i32 %sIdx0, 544
  %bBase = shl i32 %blk, 2
  %lim = call i32 @llvm.umin.i32(i32 %visible, i32 %history)
  %sp00 = getelementptr float, ptr addrspace(3) %slds, i32 %sIdx0
  %sp10 = getelementptr float, ptr addrspace(3) %slds, i32 %sIdx1
  %a00 = load float, ptr addrspace(3) %sp00, align 4
  %b00 = load float, ptr addrspace(3) %sp10, align 4
  %sum0 = fadd float %a00, %b00
  %sc0 = fmul float %sum0, 0x3FB7154760000000
  %kp0 = add i32 %bBase, 0
  %ok0 = icmp ult i32 %kp0, %lim
  %v0 = select i1 %ok0, float %sc0, float 0xFFF0000000000000
  %sp01 = getelementptr float, ptr addrspace(3) %sp00, i32 1
  %sp11 = getelementptr float, ptr addrspace(3) %sp10, i32 1
  %a01 = load float, ptr addrspace(3) %sp01, align 4
  %b01 = load float, ptr addrspace(3) %sp11, align 4
  %sum1 = fadd float %a01, %b01
  %sc1 = fmul float %sum1, 0x3FB7154760000000
  %kp1 = add i32 %bBase, 1
  %ok1 = icmp ult i32 %kp1, %lim
  %v1 = select i1 %ok1, float %sc1, float 0xFFF0000000000000
  %sp02 = getelementptr float, ptr addrspace(3) %sp00, i32 2
  %sp12 = getelementptr float, ptr addrspace(3) %sp10, i32 2
  %a02 = load float, ptr addrspace(3) %sp02, align 4
  %b02 = load float, ptr addrspace(3) %sp12, align 4
  %sum2 = fadd float %a02, %b02
  %sc2 = fmul float %sum2, 0x3FB7154760000000
  %kp2 = add i32 %bBase, 2
  %ok2 = icmp ult i32 %kp2, %lim
  %v2 = select i1 %ok2, float %sc2, float 0xFFF0000000000000
  %sp03 = getelementptr float, ptr addrspace(3) %sp00, i32 3
  %sp13 = getelementptr float, ptr addrspace(3) %sp10, i32 3
  %a03 = load float, ptr addrspace(3) %sp03, align 4
  %b03 = load float, ptr addrspace(3) %sp13, align 4
  %sum3 = fadd float %a03, %b03
  %sc3 = fmul float %sum3, 0x3FB7154760000000
  %kp3 = add i32 %bBase, 3
  %ok3 = icmp ult i32 %kp3, %lim
  %v3 = select i1 %ok3, float %sc3, float 0xFFF0000000000000
  %m01 = call float @llvm.maxnum.f32(float %v0, float %v1)
  %m23 = call float @llvm.maxnum.f32(float %v2, float %v3)
  %mLocal = call float @llvm.maxnum.f32(float %m01, float %m23)
  br label %reduce_max
reduce_max:
  %val0 = phi float [0xFFF0000000000000,%masked_scores],[%v0,%read_scores]
  %val1 = phi float [0xFFF0000000000000,%masked_scores],[%v1,%read_scores]
  %val2 = phi float [0xFFF0000000000000,%masked_scores],[%v2,%read_scores]
  %val3 = phi float [0xFFF0000000000000,%masked_scores],[%v3,%read_scores]
  %pmax0 = phi float [0xFFF0000000000000,%masked_scores],[%mLocal,%read_scores]
  %px1 = call float @xor_peer(float %pmax0, i32 1)
  %pmax1 = call float @llvm.maxnum.f32(float %pmax0, float %px1)
  %px2 = call float @xor_peer(float %pmax1, i32 2)
  %pmax2 = call float @llvm.maxnum.f32(float %pmax1, float %px2)
  %nextMax = call float @llvm.maxnum.f32(float %runMax, float %pmax2)
  %dMax = fsub float %runMax, %nextMax
  %priorScale = call float @llvm.exp2.f32(float %dMax)
  %df0 = fsub float %val0, %nextMax
  %df1 = fsub float %val1, %nextMax
  %df2 = fsub float %val2, %nextMax
  %df3 = fsub float %val3, %nextMax
  %w0 = call float @llvm.exp2.f32(float %df0)
  %w1 = call float @llvm.exp2.f32(float %df1)
  %w2 = call float @llvm.exp2.f32(float %df2)
  %w3 = call float @llvm.exp2.f32(float %df3)
  %ws01 = fadd float %w0, %w1
  %ws23 = fadd float %w2, %w3
  %psum0 = fadd float %ws01, %ws23
  %h0 = fptrunc float %w0 to half
  %h1 = fptrunc float %w1 to half
  %h2 = fptrunc float %w2 to half
  %h3 = fptrunc float %w3 to half
  %pv0 = insertelement <4 x half> poison, half %h0, i32 0
  %pv1 = insertelement <4 x half> %pv0, half %h1, i32 1
  %pv2 = insertelement <4 x half> %pv1, half %h2, i32 2
  %pv3 = insertelement <4 x half> %pv2, half %h3, i32 3
  %pRow = mul i32 %rg, 24
  %pCol = shl i32 %seg, 2
  %pIdx = add i32 %pRow, %pCol
  %pp = getelementptr half, ptr addrspace(3) %plds, i32 %pIdx
  store <4 x half> %pv3, ptr addrspace(3) %pp, align 8
  %psum1 = call float @add_peer(float %psum0, i32 %tid, i32 1)
  %psum2 = call float @add_peer(float %psum1, i32 %tid, i32 2)
  %newSum = call float @llvm.fma.f32(float %priorScale, float %runSum, float %psum2)
  %isSeg0 = icmp eq i32 %seg, 0
  br i1 %isSeg0, label %write_scale, label %done
write_scale:
  ; Group row scales by WMMA half-wave so PV reads two contiguous vectors.
  %scaleHalf = and i32 %rg, 1
  %scaleOffset = shl i32 %scaleHalf, 4
  %scaleLane = lshr i32 %rg, 1
  %scaleIndex = or i32 %scaleOffset, %scaleLane
  %rsp = getelementptr float, ptr addrspace(3) %rowScale, i32 %scaleIndex
  store float %priorScale, ptr addrspace(3) %rsp, align 4
  br label %done
done:
  %r0 = insertvalue {float, float} poison, float %nextMax, 0
  %r1 = insertvalue {float, float} %r0, float %newSum, 1
  ret {float, float} %r1
}

define internal <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %d0, i1 %live) alwaysinline {
  br i1 %live, label %load, label %zero
zero:
  ret <16 x half> zeroinitializer
load:
  %p = getelementptr float, ptr addrspace(1) %qRow, i32 %d0
  %f = load <16 x float>, ptr addrspace(1) %p, align 16
  %h = fptrunc <16 x float> %f to <16 x half>
  ret <16 x half> %h
}

define internal void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 %halfKV, i1 %tiled, i1 %flashNext) alwaysinline {
entry:
  ; Pack 32 consecutive (token, head) rows per KV head. At ratio 12
  ; groups start at head 0, 8, 4 in turn and span at most four tokens.
  %wg = call i32 @llvm.amdgcn.workgroup.id.x()
  %ratio = select i1 %flashNext, i32 12, i32 8
  %queryPitch = select i1 %flashNext, i64 12288, i64 8192
  %outPitch = select i1 %flashNext, i64 6144, i64 4096
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %tid, 31
  %wave = lshr i32 %tid, 5
  %sub = and i32 %lane, 15
  %halfId = lshr i32 %lane, 4
  %kvRaw = and i32 %wg, 1
  %qgrpRaw = lshr i32 %wg, 1
  %totalRows = mul i32 %n, %ratio
  %ceilRows = add i32 %totalRows, 31
  %qgroups = lshr i32 %ceilRows, 5
  %isKv1 = icmp uge i32 %wg, %qgroups
  %kvTiled = zext i1 %isKv1 to i32
  %qgrpTiled1 = sub i32 %wg, %qgroups
  %qgrpTiled = select i1 %isKv1, i32 %qgrpTiled1, i32 %wg
  %kv = select i1 %tiled, i32 %kvTiled, i32 %kvRaw
  %qgrp = select i1 %tiled, i32 %qgrpTiled, i32 %qgrpRaw
  %firstRow = shl i32 %qgrp, 5
  %queryStart = udiv i32 %firstRow, %ratio
  %startHead = urem i32 %firstRow, %ratio
  %firstHead = mul i32 %kv, %ratio
  %kvOff = shl i32 %kv, 8
  %history = add i32 %past, %n
  %union = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 0
  %kldsI = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 2056
  %klds = bitcast ptr addrspace(3) %kldsI to ptr addrspace(3)
  %vldsI = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 4168
  %vlds = bitcast ptr addrspace(3) %vldsI to ptr addrspace(3)
  %sldsI = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 6216
  %slds = bitcast ptr addrspace(3) %sldsI to ptr addrspace(3)
  %pldsI = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 7304
  %plds = bitcast ptr addrspace(3) %pldsI to ptr addrspace(3)
  %rscaleI = getelementptr i32, ptr addrspace(3) @flash_sparse_lds, i32 7688
  %rowScale = bitcast ptr addrspace(3) %rscaleI to ptr addrspace(3)

  ; Only groups starting at head 8 span four queries at ratio 12.
  ; Keep unrelated lists out of the union and its K/V tile loop.
  %four = icmp eq i32 %startHead, 8
  %end3 = add i32 %queryStart, 3
  %limit3 = call i32 @llvm.umin.i32(i32 %end3, i32 %n)
  %limit12 = select i1 %four, i32 %n, i32 %limit3
  %limit = select i1 %flashNext, i32 %limit12, i32 %n
  %selected = call i32 @sparse_merge_lists(ptr addrspace(1) %selection, i32 %queryStart, i32 %past, i32 %limit, i32 %tid, i32 %lane, i32 %wave)
  %selPad = add i32 %selected, 3
  %numTiles = lshr i32 %selPad, 2
  %hasAny = icmp ugt i32 %numTiles, 0
  br i1 %hasAny, label %load_q, label %ret_empty
ret_empty:
  ret void

load_q:
  %isScoreWave = icmp ult i32 %wave, 4
  %srb = and i32 %wave, 1
  %skh = lshr i32 %wave, 1
  %srb16 = shl i32 %srb, 4
  %qrg = add i32 %srb16, %sub
  %qqRow = add i32 %qrg, %startHead
  %qqLoc = udiv i32 %qqRow, %ratio
  %qqIdx = add i32 %queryStart, %qqLoc
  %qHeadLoc = urem i32 %qqRow, %ratio
  %qHead = add i32 %firstHead, %qHeadLoc
  %qLive0 = icmp ult i32 %qqIdx, %n
  %qLive = and i1 %isScoreWave, %qLive0
  %qq64 = zext i32 %qqIdx to i64
  %qh64 = zext i32 %qHead to i64
  %qTokOff = mul i64 %qq64, %queryPitch
  %qHeadOff = shl i64 %qh64, 9
  %qRowOff = add i64 %qTokOff, %qHeadOff
  %qSafeOff = select i1 %qLive, i64 %qRowOff, i64 0
  %qRow = getelementptr float, ptr addrspace(1) %q, i64 %qSafeOff
  %qdBase = shl i32 %skh, 7
  %qd0 = add i32 %qdBase, 0
  %qd1 = add i32 %qdBase, 16
  %qd2 = add i32 %qdBase, 32
  %qd3 = add i32 %qdBase, 48
  %qd4 = add i32 %qdBase, 64
  %qd5 = add i32 %qdBase, 80
  %qd6 = add i32 %qdBase, 96
  %qd7 = add i32 %qdBase, 112
  %qf0 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd0, i1 %qLive)
  %qf1 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd1, i1 %qLive)
  %qf2 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd2, i1 %qLive)
  %qf3 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd3, i1 %qLive)
  %qf4 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd4, i1 %qLive)
  %qf5 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd5, i1 %qLive)
  %qf6 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd6, i1 %qLive)
  %qf7 = call <16 x half> @sparse_load_qfrag(ptr addrspace(1) %qRow, i32 %qd7, i1 %qLive)

  %secondHead = icmp ne i32 %kv, 0
  %plane = select i1 %secondHead, ptr addrspace(1) %values, ptr addrspace(1) %keys
  %kcache = select i1 %tiled, ptr addrspace(1) %plane, ptr addrspace(1) %keys
  %vcache = select i1 %tiled, ptr addrspace(1) %plane, ptr addrspace(1) %values
  %curEntries = load <4 x i32>, ptr addrspace(3) %union, align 16
  %kInit = call {<8 x half>, <8 x half>} @sparse_load_k(ptr addrspace(1) %kcache, i32 %kvOff, i32 %history, <4 x i32> %curEntries, i32 %tid, i1 %halfKV, i1 %tiled)
  %vInit = call {<8 x half>, <8 x half>} @sparse_load_v(ptr addrspace(1) %vcache, i32 %kvOff, i32 %history, <4 x i32> %curEntries, i32 %tid, i1 %halfKV, i1 %tiled)
  %kr0_0 = extractvalue {<8 x half>, <8 x half>} %kInit, 0
  %kr1_0 = extractvalue {<8 x half>, <8 x half>} %kInit, 1
  %vr0_0 = extractvalue {<8 x half>, <8 x half>} %vInit, 0
  %vr1_0 = extractvalue {<8 x half>, <8 x half>} %vInit, 1
  call void @sparse_stage_k(ptr addrspace(3) %klds, i32 %tid, <8 x half> %kr0_0, <8 x half> %kr1_0)
  call void @sparse_stage_v(i1 %tiled, ptr addrspace(3) %vlds, i32 %tid, <8 x half> %vr0_0, <8 x half> %vr1_0)

  %gt1 = icmp ugt i32 %numTiles, 1
  br i1 %gt1, label %pre_load1, label %pre_sync1
pre_load1:
  %up4 = getelementptr i32, ptr addrspace(3) %union, i32 4
  %e1 = load <4 x i32>, ptr addrspace(3) %up4, align 16
  %kPre1 = call {<8 x half>, <8 x half>} @sparse_load_k(ptr addrspace(1) %kcache, i32 %kvOff, i32 %history, <4 x i32> %e1, i32 %tid, i1 %halfKV, i1 %tiled)
  %vPre1 = call {<8 x half>, <8 x half>} @sparse_load_v(ptr addrspace(1) %vcache, i32 %kvOff, i32 %history, <4 x i32> %e1, i32 %tid, i1 %halfKV, i1 %tiled)
  %kr0_1 = extractvalue {<8 x half>, <8 x half>} %kPre1, 0
  %kr1_1 = extractvalue {<8 x half>, <8 x half>} %kPre1, 1
  %vr0_1 = extractvalue {<8 x half>, <8 x half>} %vPre1, 0
  %vr1_1 = extractvalue {<8 x half>, <8 x half>} %vPre1, 1
  br label %pre_sync1
pre_sync1:
  %nextE_init = phi <4 x i32> [splat (i32 268435455),%load_q],[%e1,%pre_load1]
  %kr0_a = phi <8 x half> [zeroinitializer,%load_q],[%kr0_1,%pre_load1]
  %kr1_a = phi <8 x half> [zeroinitializer,%load_q],[%kr1_1,%pre_load1]
  %vr0_a = phi <8 x half> [zeroinitializer,%load_q],[%vr0_1,%pre_load1]
  %vr1_a = phi <8 x half> [zeroinitializer,%load_q],[%vr1_1,%pre_load1]
  call void @sparse_sync()
  call void @sparse_scores(ptr addrspace(3) %klds, ptr addrspace(3) %slds, i32 %wave, i32 %sub, i32 %halfId, <16 x half> %qf0, <16 x half> %qf1, <16 x half> %qf2, <16 x half> %qf3, <16 x half> %qf4, <16 x half> %qf5, <16 x half> %qf6, <16 x half> %qf7)
  call void @sparse_sync()
  %sm0 = call {float, float} @sparse_softmax(ptr addrspace(3) %slds, ptr addrspace(3) %plds, ptr addrspace(3) %rowScale, <4 x i32> %curEntries, i32 %tid, i32 %queryStart, i32 %past, i32 %n, i32 %history, float 0xC7EFFFFFE0000000, float 0.0, i32 %startHead, i32 %ratio)
  %rmax0 = extractvalue {float, float} %sm0, 0
  %rsum0 = extractvalue {float, float} %sm0, 1
  br i1 %gt1, label %pre_stage_k1, label %pre_sync2
pre_stage_k1:
  call void @sparse_stage_k(ptr addrspace(3) %klds, i32 %tid, <8 x half> %kr0_a, <8 x half> %kr1_a)
  %gt2 = icmp ugt i32 %numTiles, 2
  br i1 %gt2, label %pre_load_k2, label %pre_sync2
pre_load_k2:
  %up8 = getelementptr i32, ptr addrspace(3) %union, i32 8
  %e2 = load <4 x i32>, ptr addrspace(3) %up8, align 16
  %kPre2 = call {<8 x half>, <8 x half>} @sparse_load_k(ptr addrspace(1) %kcache, i32 %kvOff, i32 %history, <4 x i32> %e2, i32 %tid, i1 %halfKV, i1 %tiled)
  %kr0_2 = extractvalue {<8 x half>, <8 x half>} %kPre2, 0
  %kr1_2 = extractvalue {<8 x half>, <8 x half>} %kPre2, 1
  br label %pre_sync2
pre_sync2:
  %kr0_b = phi <8 x half> [%kr0_a,%pre_sync1],[%kr0_a,%pre_stage_k1],[%kr0_2,%pre_load_k2]
  %kr1_b = phi <8 x half> [%kr1_a,%pre_sync1],[%kr1_a,%pre_stage_k1],[%kr1_2,%pre_load_k2]
  call void @sparse_sync()

  %pOff0 = mul i32 %sub, 24
  %sub16 = add i32 %sub, 16
  %pOff1 = mul i32 %sub16, 24
  %w16 = shl i32 %wave, 4
  %vRowRaw = add i32 %w16, %sub
  %vShift = lshr i32 %vRowRaw, 3
  %vRow0 = xor i32 %vRowRaw, %vShift
  %vSwzR = lshr i32 %vRow0, 2
  %vSwzB = and i32 %vSwzR, 1
  %vSwzB1 = xor i32 %vSwzB, 1
  %vRow0_2 = shl i32 %vRow0, 1
  %vSlot00 = or i32 %vRow0_2, %vSwzB
  %vSlot01 = or i32 %vRow0_2, %vSwzB1
  %vOff00 = shl i32 %vSlot00, 3
  %vOff01 = shl i32 %vSlot01, 3
  %vRow1 = xor i32 %vRow0, 144
  %vRow1_2 = shl i32 %vRow1, 1
  %vSlot10 = or i32 %vRow1_2, %vSwzB
  %vSlot11 = or i32 %vRow1_2, %vSwzB1
  %vOff10 = shl i32 %vSlot10, 3
  %vOff11 = shl i32 %vSlot11, 3
  br label %tile_loop

tile_loop:
  %T = phi i32 [0,%pre_sync2],[%T1,%phase_b_done]
  %o00 = phi <8 x float> [zeroinitializer,%pre_sync2],[%no00,%phase_b_done]
  %o01 = phi <8 x float> [zeroinitializer,%pre_sync2],[%no01,%phase_b_done]
  %o10 = phi <8 x float> [zeroinitializer,%pre_sync2],[%no10,%phase_b_done]
  %o11 = phi <8 x float> [zeroinitializer,%pre_sync2],[%no11,%phase_b_done]
  %rmax = phi float [%rmax0,%pre_sync2],[%nrmax,%phase_b_done]
  %rsum = phi float [%rsum0,%pre_sync2],[%nrsum,%phase_b_done]
  %nextE = phi <4 x i32> [%nextE_init,%pre_sync2],[%nNextE,%phase_b_done]
  %kr0 = phi <8 x half> [%kr0_b,%pre_sync2],[%nkr0,%phase_b_done]
  %kr1 = phi <8 x half> [%kr1_b,%pre_sync2],[%nkr1,%phase_b_done]
  %vr0 = phi <8 x half> [%vr0_a,%pre_sync2],[%nvr0,%phase_b_done]
  %vr1 = phi <8 x half> [%vr1_a,%pre_sync2],[%nvr1,%phase_b_done]

  %T1 = add i32 %T, 1
  %hasNext = icmp ult i32 %T1, %numTiles
  br i1 %hasNext, label %phase_a_scores, label %phase_a_pv
phase_a_scores:
  call void @sparse_scores(ptr addrspace(3) %klds, ptr addrspace(3) %slds, i32 %wave, i32 %sub, i32 %halfId, <16 x half> %qf0, <16 x half> %qf1, <16 x half> %qf2, <16 x half> %qf3, <16 x half> %qf4, <16 x half> %qf5, <16 x half> %qf6, <16 x half> %qf7)
  br label %phase_a_pv
phase_a_pv:
  %sr0 = shl i32 %halfId, 4
  %sr1 = add i32 %sr0, 8
  %sp0 = getelementptr float, ptr addrspace(3) %rowScale, i32 %sr0
  %sp1 = getelementptr float, ptr addrspace(3) %rowScale, i32 %sr1
  %sc0Upd = load <8 x float>, ptr addrspace(3) %sp0, align 16
  %sc1Upd = load <8 x float>, ptr addrspace(3) %sp1, align 16
  %so00 = fmul <8 x float> %o00, %sc0Upd
  %so01 = fmul <8 x float> %o01, %sc0Upd
  %so10 = fmul <8 x float> %o10, %sc1Upd
  %so11 = fmul <8 x float> %o11, %sc1Upd
  %pp0 = getelementptr half, ptr addrspace(3) %plds, i32 %pOff0
  %pp1 = getelementptr half, ptr addrspace(3) %plds, i32 %pOff1
  %pf0 = load <16 x half>, ptr addrspace(3) %pp0, align 16
  %pf1 = load <16 x half>, ptr addrspace(3) %pp1, align 16
  %vp00 = getelementptr half, ptr addrspace(3) %vlds, i32 %vOff00
  %vp01 = getelementptr half, ptr addrspace(3) %vlds, i32 %vOff01
  %vf0_lo = load <8 x half>, ptr addrspace(3) %vp00, align 16
  %vf0_hi = load <8 x half>, ptr addrspace(3) %vp01, align 16
  %vf0 = shufflevector <8 x half> %vf0_lo, <8 x half> %vf0_hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %no00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %pf0, <16 x half> %vf0, <8 x float> %so00)
  %no10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %pf1, <16 x half> %vf0, <8 x float> %so10)
  %vp10 = getelementptr half, ptr addrspace(3) %vlds, i32 %vOff10
  %vp11 = getelementptr half, ptr addrspace(3) %vlds, i32 %vOff11
  %vf1_lo = load <8 x half>, ptr addrspace(3) %vp10, align 16
  %vf1_hi = load <8 x half>, ptr addrspace(3) %vp11, align 16
  %vf1 = shufflevector <8 x half> %vf1_lo, <8 x half> %vf1_hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %no01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %pf0, <16 x half> %vf1, <8 x float> %so01)
  %no11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %pf1, <16 x half> %vf1, <8 x float> %so11)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void @sparse_sync()
  br i1 %hasNext, label %phase_b, label %epilogue

phase_b:
  %smNext = call {float, float} @sparse_softmax(ptr addrspace(3) %slds, ptr addrspace(3) %plds, ptr addrspace(3) %rowScale, <4 x i32> %nextE, i32 %tid, i32 %queryStart, i32 %past, i32 %n, i32 %history, float %rmax, float %rsum, i32 %startHead, i32 %ratio)
  %nrmax = extractvalue {float, float} %smNext, 0
  %nrsum = extractvalue {float, float} %smNext, 1
  call void @sparse_stage_v(i1 %tiled, ptr addrspace(3) %vlds, i32 %tid, <8 x half> %vr0, <8 x half> %vr1)
  %T2 = add i32 %T, 2
  %hasT2 = icmp ult i32 %T2, %numTiles
  br i1 %hasT2, label %phase_b_t2, label %phase_b_done
phase_b_t2:
  call void @sparse_stage_k(ptr addrspace(3) %klds, i32 %tid, <8 x half> %kr0, <8 x half> %kr1)
  %uIdx2 = shl i32 %T2, 2
  %upT2 = getelementptr i32, ptr addrspace(3) %union, i32 %uIdx2
  %eT2 = load <4 x i32>, ptr addrspace(3) %upT2, align 16
  %vNext2 = call {<8 x half>, <8 x half>} @sparse_load_v(ptr addrspace(1) %vcache, i32 %kvOff, i32 %history, <4 x i32> %eT2, i32 %tid, i1 %halfKV, i1 %tiled)
  %vr0_2 = extractvalue {<8 x half>, <8 x half>} %vNext2, 0
  %vr1_2 = extractvalue {<8 x half>, <8 x half>} %vNext2, 1
  %T3 = add i32 %T, 3
  %hasT3 = icmp ult i32 %T3, %numTiles
  br i1 %hasT3, label %phase_b_t3, label %phase_b_done
phase_b_t3:
  %uIdx3 = shl i32 %T3, 2
  %upT3 = getelementptr i32, ptr addrspace(3) %union, i32 %uIdx3
  %eT3 = load <4 x i32>, ptr addrspace(3) %upT3, align 16
  %kNext3 = call {<8 x half>, <8 x half>} @sparse_load_k(ptr addrspace(1) %kcache, i32 %kvOff, i32 %history, <4 x i32> %eT3, i32 %tid, i1 %halfKV, i1 %tiled)
  %kr0_3 = extractvalue {<8 x half>, <8 x half>} %kNext3, 0
  %kr1_3 = extractvalue {<8 x half>, <8 x half>} %kNext3, 1
  br label %phase_b_done
phase_b_done:
  %nNextE = phi <4 x i32> [%nextE,%phase_b],[%eT2,%phase_b_t2],[%eT2,%phase_b_t3]
  %nvr0 = phi <8 x half> [%vr0,%phase_b],[%vr0_2,%phase_b_t2],[%vr0_2,%phase_b_t3]
  %nvr1 = phi <8 x half> [%vr1,%phase_b],[%vr1_2,%phase_b_t2],[%vr1_2,%phase_b_t3]
  %nkr0 = phi <8 x half> [%kr0,%phase_b],[%kr0,%phase_b_t2],[%kr0_3,%phase_b_t3]
  %nkr1 = phi <8 x half> [%kr1,%phase_b],[%kr1,%phase_b_t2],[%kr1_3,%phase_b_t3]
  call void @sparse_sync()
  br label %tile_loop, !llvm.loop !9502

epilogue:
  %tidLt128 = icmp ult i32 %tid, 128
  %segBits = and i32 %tid, 3
  %segZero = icmp eq i32 %segBits, 0
  %writeDen = and i1 %tidLt128, %segZero
  br i1 %writeDen, label %store_den, label %epi_sync
store_den:
  %denRg = lshr i32 %tid, 2
  %denPtr = getelementptr float, ptr addrspace(3) %rowScale, i32 %denRg
  store float %rsum, ptr addrspace(3) %denPtr, align 4
  br label %epi_sync
epi_sync:
  call void @sparse_sync()
  %col0 = add i32 %w16, %sub
  %col1 = add i32 %col0, 128
  %col0_64 = zext i32 %col0 to i64
  %col1_64 = zext i32 %col1 to i64
  br label %epi_rb
epi_rb:
  %erb = phi i32 [0,%epi_sync],[%erbNext,%epi_rb_next]
  %ev0 = phi <8 x float> [%no00,%epi_sync],[%no10,%epi_rb_next]
  %ev1 = phi <8 x float> [%no01,%epi_sync],[%no11,%epi_rb_next]
  %erb16 = shl i32 %erb, 4
  br label %epi_i
epi_i:
  %ei = phi i32 [0,%epi_rb],[%eiNext,%epi_i_next]
  %ei2 = shl i32 %ei, 1
  %er16 = add i32 %ei2, %halfId
  %erg = add i32 %erb16, %er16
  %eqRow = add i32 %erg, %startHead
  %eqLoc = udiv i32 %eqRow, %ratio
  %eqIdx = add i32 %queryStart, %eqLoc
  %eqLive = icmp ult i32 %eqIdx, %n
  %ehLoc = urem i32 %eqRow, %ratio
  br i1 %eqLive, label %epi_store, label %epi_i_next
epi_store:
  %eHead = add i32 %firstHead, %ehLoc
  %edp = getelementptr float, ptr addrspace(3) %rowScale, i32 %erg
  %eden = load float, ptr addrspace(3) %edp, align 4
  %posDen = fcmp ogt float %eden, 0.0
  %einv0 = fdiv float 1.0, %eden
  %einv = select i1 %posDen, float %einv0, float 0.0
  %eq64 = zext i32 %eqIdx to i64
  %eh64 = zext i32 %eHead to i64
  %gTok = mul i64 %eq64, %queryPitch
  %gHd = shl i64 %eh64, 9
  %gRow0 = add i64 %gTok, %gHd
  %gBase = add i64 %gRow0, 256
  %oTok = mul i64 %eq64, %outPitch
  %oHd = shl i64 %eh64, 8
  %oBase = add i64 %oTok, %oHd
  %gp0 = getelementptr float, ptr addrspace(1) %q, i64 %gBase
  %gp0c = getelementptr float, ptr addrspace(1) %gp0, i64 %col0_64
  %gp1c = getelementptr float, ptr addrspace(1) %gp0, i64 %col1_64
  %g0 = load float, ptr addrspace(1) %gp0c, align 4
  %g1 = load float, ptr addrspace(1) %gp1c, align 4
  %ng0 = fmul float %g0, 0xBFF7154760000000
  %ng1 = fmul float %g1, 0xBFF7154760000000
  %eg0 = call float @llvm.exp2.f32(float %ng0)
  %eg1 = call float @llvm.exp2.f32(float %ng1)
  %dg0 = fadd float %eg0, 1.0
  %dg1 = fadd float %eg1, 1.0
  %acc0 = extractelement <8 x float> %ev0, i32 %ei
  %acc1 = extractelement <8 x float> %ev1, i32 %ei
  %yn0 = fmul float %acc0, %einv
  %yn1 = fmul float %acc1, %einv
  %res0 = fdiv float %yn0, %dg0
  %res1 = fdiv float %yn1, %dg1
  %op0 = getelementptr float, ptr addrspace(1) %out, i64 %oBase
  %op0c = getelementptr float, ptr addrspace(1) %op0, i64 %col0_64
  %op1c = getelementptr float, ptr addrspace(1) %op0, i64 %col1_64
  store float %res0, ptr addrspace(1) %op0c, align 4
  store float %res1, ptr addrspace(1) %op1c, align 4
  br label %epi_i_next
epi_i_next:
  %eiNext = add i32 %ei, 1
  %eiMore = icmp ult i32 %eiNext, 8
  br i1 %eiMore, label %epi_i, label %epi_rb_next, !llvm.loop !9501
epi_rb_next:
  %erbNext = add i32 %erb, 1
  %erbMore = icmp ult i32 %erbNext, 2
  br i1 %erbMore, label %epi_rb, label %done, !llvm.loop !9501
done:
  ret void
}

define amdgpu_kernel void @flash_next_sparse12(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #93 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 false, i1 false, i1 true)
  ret void
}

define amdgpu_kernel void @flash_next_sparse12_f16(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #94 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 true, i1 false, i1 true)
  ret void
}

define amdgpu_kernel void @flash_next_sparse12_tiled(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #94 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 true, i1 true, i1 true)
  ret void
}

define amdgpu_kernel void @flash_sparse(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #93 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 false, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @flash_sparse_f16(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #94 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 true, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @flash_sparse_tiled(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection) #94 {
  call void @flash_sparse_impl(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, i32 %n, ptr addrspace(1) %selection, i1 true, i1 true, i1 false)
  ret void
}


!9501 = distinct !{!9501, !9503}
!9502 = distinct !{!9502, !9504}
!9503 = !{!"llvm.loop.unroll.full"}
!9504 = !{!"llvm.loop.unroll.disable"}

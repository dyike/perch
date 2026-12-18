; One wave consumes 16 keys at a time for two adjacent tokens and eight
; queries sharing one KV head. V is transposed only within each key tile.
define amdgpu_kernel void @pack_value_tiles(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
entry:
  %i = call i32 @feature()
  %ch = and i32 %i, 511
  %base = and i32 %i, -512
  %start = shl i32 %base, 4
  %idx = add i32 %start, %ch
  %vp = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %op = getelementptr <16 x half>, ptr addrspace(1) %dst, i32 %i
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %vec = phi <16 x half> [poison,%entry],[%v,%loop]
  %off = shl i32 %j, 9
  %p = getelementptr float, ptr addrspace(1) %vp, i32 %off
  %x = load float, ptr addrspace(1) %p
  %a = fptrunc float %x to half
  %v = insertelement <16 x half> %vec, half %a, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  store <16 x half> %v, ptr addrspace(1) %op, align 16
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
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 10)
  ret void
}

define amdgpu_kernel void @flash_prefill_long(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask) #0 {
  call void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 12)
  ret void
}

define internal void @flash_prefill_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %mask, i32 %maskShift) alwaysinline {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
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
  br label %tile
tile:
  %j = phi i32 [0,%entry],[%next,%value],[%after,%check]
  ; A finite initial maximum avoids -inf minus -inf for fully masked leading tiles.
  %peak = phi float [0xC7EFFFFFE0000000,%entry],[%high,%value],[%peak,%check]
  %den = phi float [0.0,%entry],[%z,%value],[%den,%check]
  %acc0 = phi <8 x float> [zeroinitializer,%entry],[%sum0,%value],[%acc0,%check]
  %acc1 = phi <8 x float> [zeroinitializer,%entry],[%sum1,%value],[%acc1,%check]
  %acc2 = phi <8 x float> [zeroinitializer,%entry],[%sum2,%value],[%acc2,%check]
  %acc3 = phi <8 x float> [zeroinitializer,%entry],[%sum3,%value],[%acc3,%check]
  %acc4 = phi <8 x float> [zeroinitializer,%entry],[%sum4,%value],[%acc4,%check]
  %acc5 = phi <8 x float> [zeroinitializer,%entry],[%sum5,%value],[%acc5,%check]
  %acc6 = phi <8 x float> [zeroinitializer,%entry],[%sum6,%value],[%acc6,%check]
  %acc7 = phi <8 x float> [zeroinitializer,%entry],[%sum7,%value],[%acc7,%check]
  %acc8 = phi <8 x float> [zeroinitializer,%entry],[%sum8,%value],[%acc8,%check]
  %acc9 = phi <8 x float> [zeroinitializer,%entry],[%sum9,%value],[%acc9,%check]
  %acc10 = phi <8 x float> [zeroinitializer,%entry],[%sum10,%value],[%acc10,%check]
  %acc11 = phi <8 x float> [zeroinitializer,%entry],[%sum11,%value],[%acc11,%check]
  %acc12 = phi <8 x float> [zeroinitializer,%entry],[%sum12,%value],[%acc12,%check]
  %acc13 = phi <8 x float> [zeroinitializer,%entry],[%sum13,%value],[%acc13,%check]
  %acc14 = phi <8 x float> [zeroinitializer,%entry],[%sum14,%value],[%acc14,%check]
  %acc15 = phi <8 x float> [zeroinitializer,%entry],[%sum15,%value],[%acc15,%check]

  ; On long histories skip an empty tile only when both tokens agree.
  ; Always evaluate the last tile, which may contain a partial block.
  %long = icmp eq i32 %maskShift, 12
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
  %kbase = shl i32 %j, 5
  %ki = add i32 %kbase, %ko
  %k = getelementptr <16 x half>, ptr addrspace(1) %keys, i32 %ki
  br label %dot
dot:
  %col = phi i32 [0,%compute],[%inc,%dot]
  %part = phi <8 x float> [zeroinitializer,%compute],[%scores,%dot]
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
  br i1 %sparse, label %lookup, label %softmax
lookup:
  %at = add i32 %mb, %block
  %ptr = getelementptr i8, ptr addrspace(1) %mask, i32 %at
  %bits = load <4 x i8>, ptr addrspace(1) %ptr, align 4
  br label %softmax
softmax:
  %selected = phi <4 x i8> [%bits,%lookup],[splat (i8 -1),%filter]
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
  %valid = and <8 x i1> %allowed, %causal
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
  br label %value
value:
  %vp0 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 0
  %v0 = load <16 x half>, ptr addrspace(1) %vp0, align 16
  %prev0 = fmul <8 x float> %scale, %acc0
  %sum0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0, <16 x half> %prob, <8 x float> %prev0)
  %vp1 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 16
  %v1 = load <16 x half>, ptr addrspace(1) %vp1, align 16
  %prev1 = fmul <8 x float> %scale, %acc1
  %sum1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1, <16 x half> %prob, <8 x float> %prev1)
  %vp2 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 32
  %v2 = load <16 x half>, ptr addrspace(1) %vp2, align 16
  %prev2 = fmul <8 x float> %scale, %acc2
  %sum2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v2, <16 x half> %prob, <8 x float> %prev2)
  %vp3 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 48
  %v3 = load <16 x half>, ptr addrspace(1) %vp3, align 16
  %prev3 = fmul <8 x float> %scale, %acc3
  %sum3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v3, <16 x half> %prob, <8 x float> %prev3)
  %vp4 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 64
  %v4 = load <16 x half>, ptr addrspace(1) %vp4, align 16
  %prev4 = fmul <8 x float> %scale, %acc4
  %sum4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v4, <16 x half> %prob, <8 x float> %prev4)
  %vp5 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 80
  %v5 = load <16 x half>, ptr addrspace(1) %vp5, align 16
  %prev5 = fmul <8 x float> %scale, %acc5
  %sum5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v5, <16 x half> %prob, <8 x float> %prev5)
  %vp6 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 96
  %v6 = load <16 x half>, ptr addrspace(1) %vp6, align 16
  %prev6 = fmul <8 x float> %scale, %acc6
  %sum6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v6, <16 x half> %prob, <8 x float> %prev6)
  %vp7 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 112
  %v7 = load <16 x half>, ptr addrspace(1) %vp7, align 16
  %prev7 = fmul <8 x float> %scale, %acc7
  %sum7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v7, <16 x half> %prob, <8 x float> %prev7)
  %vp8 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 128
  %v8 = load <16 x half>, ptr addrspace(1) %vp8, align 16
  %prev8 = fmul <8 x float> %scale, %acc8
  %sum8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v8, <16 x half> %prob, <8 x float> %prev8)
  %vp9 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 144
  %v9 = load <16 x half>, ptr addrspace(1) %vp9, align 16
  %prev9 = fmul <8 x float> %scale, %acc9
  %sum9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v9, <16 x half> %prob, <8 x float> %prev9)
  %vp10 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 160
  %v10 = load <16 x half>, ptr addrspace(1) %vp10, align 16
  %prev10 = fmul <8 x float> %scale, %acc10
  %sum10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v10, <16 x half> %prob, <8 x float> %prev10)
  %vp11 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 176
  %v11 = load <16 x half>, ptr addrspace(1) %vp11, align 16
  %prev11 = fmul <8 x float> %scale, %acc11
  %sum11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v11, <16 x half> %prob, <8 x float> %prev11)
  %vp12 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 192
  %v12 = load <16 x half>, ptr addrspace(1) %vp12, align 16
  %prev12 = fmul <8 x float> %scale, %acc12
  %sum12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v12, <16 x half> %prob, <8 x float> %prev12)
  %vp13 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 208
  %v13 = load <16 x half>, ptr addrspace(1) %vp13, align 16
  %prev13 = fmul <8 x float> %scale, %acc13
  %sum13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v13, <16 x half> %prob, <8 x float> %prev13)
  %vp14 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 224
  %v14 = load <16 x half>, ptr addrspace(1) %vp14, align 16
  %prev14 = fmul <8 x float> %scale, %acc14
  %sum14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v14, <16 x half> %prob, <8 x float> %prev14)
  %vp15 = getelementptr <16 x half>, ptr addrspace(1) %vp, i32 240
  %v15 = load <16 x half>, ptr addrspace(1) %vp15, align 16
  %prev15 = fmul <8 x float> %scale, %acc15
  %sum15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v15, <16 x half> %prob, <8 x float> %prev15)

  %next = add i32 %j, 16
  %again = icmp ule i32 %next, %last
  br i1 %again, label %tile, label %store
store:
  %base = shl i32 %r, 8
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %base
  %inv = fdiv float 1.0, %z
  %norm = call <8 x float> @broadcast8(float %inv)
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

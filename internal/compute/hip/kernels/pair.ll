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

; A wave converts one FP32 token to pair_input's 0,2,1,3 layout.
; In the same pass, accumulate the scalar shared gate in mm_f32 order.
define amdgpu_kernel void @pair_input_gate(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %t, 11
  %even = and i32 %lane, 1
  %odd = and i32 %lane, 2
  %shifted = shl i32 %even, 1
  %back = lshr i32 %odd, 1
  %upper = and i32 %lane, 28
  %low = or i32 %shifted, %back
  %permuted = or i32 %upper, %low
  br label %loop
loop:
  %k = phi i32 [0,%entry],[%next,%loop]
  %sum = phi float [0.0,%entry],[%acc,%loop]
  %col = add i32 %k, %lane
  %wp = getelementptr float, ptr addrspace(1) %w, i32 %col
  %weight = load float, ptr addrspace(1) %wp
  %pos = add i32 %offset, %k
  %xi = add i32 %pos, %lane
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %v = load float, ptr addrspace(1) %xp
  %mul = fmul contract float %v, %weight
  %acc = fadd contract float %sum, %mul
  %h = fptrunc float %v to half
  %dest = add i32 %pos, %permuted
  %hp = getelementptr half, ptr addrspace(1) %half, i32 %dest
  store half %h, ptr addrspace(1) %hp
  %next = add i32 %k, 32
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %loop, label %save, !llvm.loop !82
save:
  call void @save_row(ptr addrspace(1) %scalar, i32 0, i32 1, i32 %t, i32 4096, i32 %lane, float %acc)
  ret void
}

; Q6_K has one signed scale per 16 columns and a zero point of 32.
define internal <16 x half> @down_q6(ptr addrspace(1) %base, i32 %i, i32 %chunk) alwaysinline {
  %block = lshr i32 %i, 3
  %bo = mul i32 %block, 210
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %bo
  %g = and i32 %i, 7
  %lh = shl i32 %chunk, 4
  %twog = shl i32 %g, 1
  %lane = add i32 %twog, %chunk
  %d6 = call float @scale(ptr addrspace(1) %p, i32 208)
  %subgroup = and i32 %lane, 15
  %si = add i32 %subgroup, 192
  %sp = getelementptr i8, ptr addrspace(1) %p, i32 %si
  %sv = load i8, ptr addrspace(1) %sp
  %sf = sitofp i8 %sv to float
  %ds6 = fmul float %sf, %d6
  %bias6 = fmul float %ds6, 32.0
  %h = lshr i32 %g, 2
  %a = shl i32 %h, 6
  %odd = and i32 %g, 1
  %c = shl i32 %odd, 5
  %ac = add i32 %a, %c
  %li = add i32 %ac, %lh
  %lp = getelementptr i8, ptr addrspace(1) %p, i32 %li
  %low = load <4 x i32>, ptr addrspace(1) %lp, align 2
  %h0 = shl i32 %h, 5
  %h1 = add i32 %h0, 128
  %hi = add i32 %h1, %lh
  %hp = getelementptr i8, ptr addrspace(1) %p, i32 %hi
  %high = load <4 x i32>, ptr addrspace(1) %hp, align 2
  %twice = shl i32 %g, 1
  %ls6 = and i32 %twice, 4
  %hs6 = and i32 %twice, 6
  %sl60 = insertelement <4 x i32> poison, i32 %ls6, i32 0
  %sl6 = shufflevector <4 x i32> %sl60, <4 x i32> poison, <4 x i32> zeroinitializer
  %sh60 = insertelement <4 x i32> poison, i32 %hs6, i32 0
  %sh6 = shufflevector <4 x i32> %sh60, <4 x i32> poison, <4 x i32> zeroinitializer
  %l6 = lshr <4 x i32> %low, %sl6
  %lbits = and <4 x i32> %l6, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %h6 = lshr <4 x i32> %high, %sh6
  %hbits = and <4 x i32> %h6, <i32 50529027, i32 50529027, i32 50529027, i32 50529027>
  %top = shl <4 x i32> %hbits, <i32 4, i32 4, i32 4, i32 4>
  %q6v = or <4 x i32> %lbits, %top
  %s = fptrunc float %ds6 to half
  %o = fptrunc float %bias6 to half
  %v = call <16 x half> @pair_codes(<4 x i32> %q6v, half %s, half %o)
  ret <16 x half> %v
}

; Q4_K/Q5_K header, packed low nibbles and optional high bits.
; One lane owns 16 codes from each of two consecutive K32 groups.
%raw64 = type { <4 x i32>, <4 x i32>, <4 x i32> }
define internal %raw64 @load64(ptr addrspace(1) %base, i32 %i, i32 %bs, i1 %five, i32 %chunk) alwaysinline {
  %block = lshr i32 %i, 3
  %bo = mul i32 %block, %bs
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %bo
  %g = and i32 %i, 7
  %pair = lshr i32 %g, 1
  %pg = shl i32 %pair, 5

  %qs = select i1 %five, i32 48, i32 16
  %idx2 = add i32 %pg, %qs
  %qp = getelementptr i8, ptr addrspace(1) %p, i32 %idx2
  %qpc = getelementptr <4 x i32>, ptr addrspace(1) %qp, i32 %chunk
  %bits0 = load <4 x i32>, ptr addrspace(1) %qpc, align 16
  %fp = getelementptr i8, ptr addrspace(1) %p, i32 16
  %fpc = getelementptr <4 x i32>, ptr addrspace(1) %fp, i32 %chunk
  %flags0 = load <4 x i32>, ptr addrspace(1) %fpc, align 16
  %head = load <4 x i32>, ptr addrspace(1) %p, align 16
  %flags = select i1 %five, <4 x i32> %flags0, <4 x i32> zeroinitializer
  %r0 = insertvalue %raw64 poison, <4 x i32> %head, 0
  %r1 = insertvalue %raw64 %r0, <4 x i32> %bits0, 1
  %r2 = insertvalue %raw64 %r1, <4 x i32> %flags, 2
  ret %raw64 %r2
}

define internal {<8 x i32>, float, float} @decode64(%raw64 %raw, i32 %i, i1 %five) alwaysinline {
  %head = extractvalue %raw64 %raw, 0
  %codes = extractvalue %raw64 %raw, 1
  %high = extractvalue %raw64 %raw, 2
  %halves = bitcast <4 x i32> %head to <8 x half>
  %dh = extractelement <8 x half> %halves, i32 0
  %dmh = extractelement <8 x half> %halves, i32 1
  %d = fpext half %dh to float
  %dm = fpext half %dmh to float
  %g = and i32 %i, 7
  %bytes = bitcast <4 x i32> %head to <16 x i8>
  %j = and i32 %g, 3
  %ja = add i32 %j, 4
  %jb = add i32 %j, 8
  %jc = add i32 %j, 12
  %ba = extractelement <16 x i8> %bytes, i32 %ja
  %sa = zext i8 %ba to i32
  %bb = extractelement <16 x i8> %bytes, i32 %jb
  %sb = zext i8 %bb to i32
  %bc = extractelement <16 x i8> %bytes, i32 %jc
  %sc = zext i8 %bc to i32
  %bits = shufflevector <4 x i32> %codes, <4 x i32> poison, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 0,i32 1,i32 2,i32 3>
  %flags = shufflevector <4 x i32> %high, <4 x i32> poison, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 0,i32 1,i32 2,i32 3>
  %result = call {<8 x i32>, float, float} @unpack_group(i32 %g, float %d, float %dm, i32 %sa, i32 %sb, i32 %sc, <8 x i32> %bits, <8 x i32> %flags, i1 %five)
  ret {<8 x i32>, float, float} %result
}

; Each work item fetches eight consecutive FP16 values from four rows.
; Short routes never read beyond their 64-slot descriptors. Padding reads
; row zero and never reaches pair_store.
define internal ptr addrspace(1) @stage_source(i1 %long, ptr addrspace(1) %desc, ptr addrspace(1) %x, i1 %down, i32 %localRow, i32 %localK, i32 %slotBase) alwaysinline {
  br i1 %long, label %lookup, label %skip
skip:
  ret ptr addrspace(1) %x
lookup:
  %logWidth = select i1 %down, i32 6, i32 8
  %idK = add i32 %localRow, %slotBase
  %slotK = getelementptr i16, ptr addrspace(1) %desc, i32 %idK
  %rawK = load i16, ptr addrspace(1) %slotK
  %padK = icmp eq i16 %rawK, -1
  %liveK = select i1 %padK, i16 0, i16 %rawK
  %indexK = zext i16 %liveK to i32
  %tokenK = lshr i32 %indexK, 3
  %rowK = select i1 %down, i32 %indexK, i32 %tokenK
  %startK = shl i32 %rowK, %logWidth
  %srcK = add i32 %startK, %localK
  %ptrK = getelementptr <8 x half>, ptr addrspace(1) %x, i32 %srcK
  ret ptr addrspace(1) %ptrK
}

; K64 = two K32 iterations. LDS holds eight stripes of 128 vectors
; plus one padding vector per stripe to stagger bank addresses.
@expert_act = internal addrspace(3) global [1032 x <8 x half>] undef, align 16
declare void @llvm.amdgcn.s.barrier() convergent
define internal <16 x half> @expert_read(i32 %lane, i32 %off) alwaysinline {
  %a = add i32 %lane, %off
  %b = add i32 %a, 129
  %p = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %a
  %q = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %b
  %lo = load <8 x half>, ptr addrspace(3) %p, align 16
  %hi = load <8 x half>, ptr addrspace(3) %q, align 16
  %v = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %v
}


define internal <16 x half> @pair_read(i1 %stage, ptr addrspace(1) %x, i32 %row, i32 %i, i32 %lane, i32 %tile, i32 %side) alwaysinline {
  br i1 %stage, label %local, label %direct
local:
  %k = and i32 %i, 1
  %half = mul i32 %k, 516
  %start = add i32 %half, %lane
  %col = mul i32 %side, 258
  %offset = add i32 %tile, %col
  %data = call <16 x half> @expert_read(i32 %start, i32 %offset)
  ret <16 x half> %data
direct:
  %xi = add i32 %row, %i
  %p = getelementptr <32 x half>, ptr addrspace(1) %x, i32 %xi
  %q = getelementptr <16 x half>, ptr addrspace(1) %p, i32 %side
  %v = load <16 x half>, ptr addrspace(1) %q, align 16
  ret <16 x half> %v
}

; Each descriptor holds Gate and Up pointers, 64 or 128 slot IDs and a Down pointer.
; Down reads per-slot SwiGLU values instead of the shared token input.
define internal void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 %ntiles, i1 %down, i1 %halfout, i32 %waves) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %l = and i32 %tid, 31
  %wid = lshr i32 %tid, 5
  %woff = mul i32 %bid, %waves
  %wave = add i32 %woff, %wid
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  ; Eight-wave workgroups use 128 slots. Host and narrow routes keep 64.
  %wide = icmp eq i32 %waves, 8
  %words = select i1 %wide, i32 35, i32 19
  %descidx = mul i32 %tile, %words
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  %uptr = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %gate = load ptr addrspace(1), ptr addrspace(1) %desc
  %up = load ptr addrspace(1), ptr addrspace(1) %uptr
  %has2 = icmp uge i32 %ntiles, 2
  %has3 = icmp uge i32 %ntiles, 3
  %has4 = icmp uge i32 %ntiles, 4
  %si0 = add i32 %lane, 8
  %sp0 = getelementptr i16, ptr addrspace(1) %desc, i32 %si0
  %id0 = load i16, ptr addrspace(1) %sp0
  %slot0 = zext i16 %id0 to i32
  %ok0 = icmp ne i32 %slot0, 65535
  %safe0 = select i1 %ok0, i32 %slot0, i32 0
  %token0 = lshr i32 %safe0, 3
  %shared0 = shl i32 %token0, 6
  %routed0 = shl i32 %safe0, 4
  %xb0 = select i1 %down, i32 %routed0, i32 %shared0
  %si1 = add i32 %lane, 24
  %sp1 = getelementptr i16, ptr addrspace(1) %desc, i32 %si1
  %id1 = load i16, ptr addrspace(1) %sp1
  %slot1 = zext i16 %id1 to i32
  %ok1 = icmp ne i32 %slot1, 65535
  %safe1 = select i1 %ok1, i32 %slot1, i32 0
  %token1 = lshr i32 %safe1, 3
  %shared1 = shl i32 %token1, 6
  %routed1 = shl i32 %safe1, 4
  %xb1 = select i1 %down, i32 %routed1, i32 %shared1
  %si2 = add i32 %lane, 40
  %sp2 = getelementptr i16, ptr addrspace(1) %desc, i32 %si2
  %id2 = load i16, ptr addrspace(1) %sp2
  %slot2 = zext i16 %id2 to i32
  %ok2 = icmp ne i32 %slot2, 65535
  %safe2 = select i1 %ok2, i32 %slot2, i32 0
  %token2 = lshr i32 %safe2, 3
  %shared2 = shl i32 %token2, 6
  %routed2 = shl i32 %safe2, 4
  %xb2 = select i1 %down, i32 %routed2, i32 %shared2
  %si3 = add i32 %lane, 56
  %sp3 = getelementptr i16, ptr addrspace(1) %desc, i32 %si3
  %id3 = load i16, ptr addrspace(1) %sp3
  %slot3 = zext i16 %id3 to i32
  %ok3 = icmp ne i32 %slot3, 65535
  %safe3 = select i1 %ok3, i32 %slot3, i32 0
  %token3 = lshr i32 %safe3, 3
  %shared3 = shl i32 %token3, 6
  %routed3 = shl i32 %safe3, 4
  %xb3 = select i1 %down, i32 %routed3, i32 %shared3
  %long = icmp eq i32 %ntiles, 8
  %start4 = select i1 %long, i32 72, i32 8
  %si4 = add i32 %lane, %start4
  %sp4 = getelementptr i16, ptr addrspace(1) %desc, i32 %si4
  %id4 = load i16, ptr addrspace(1) %sp4
  %slot4 = zext i16 %id4 to i32
  %ok4 = icmp ne i32 %slot4, 65535
  %safe4 = select i1 %ok4, i32 %slot4, i32 0
  %token4 = lshr i32 %safe4, 3
  %shared4 = shl i32 %token4, 6
  %routed4 = shl i32 %safe4, 4
  %xb4 = select i1 %down, i32 %routed4, i32 %shared4
  %start5 = select i1 %long, i32 88, i32 8
  %si5 = add i32 %lane, %start5
  %sp5 = getelementptr i16, ptr addrspace(1) %desc, i32 %si5
  %id5 = load i16, ptr addrspace(1) %sp5
  %slot5 = zext i16 %id5 to i32
  %ok5 = icmp ne i32 %slot5, 65535
  %safe5 = select i1 %ok5, i32 %slot5, i32 0
  %token5 = lshr i32 %safe5, 3
  %shared5 = shl i32 %token5, 6
  %routed5 = shl i32 %safe5, 4
  %xb5 = select i1 %down, i32 %routed5, i32 %shared5
  %start6 = select i1 %long, i32 104, i32 8
  %si6 = add i32 %lane, %start6
  %sp6 = getelementptr i16, ptr addrspace(1) %desc, i32 %si6
  %id6 = load i16, ptr addrspace(1) %sp6
  %slot6 = zext i16 %id6 to i32
  %ok6 = icmp ne i32 %slot6, 65535
  %safe6 = select i1 %ok6, i32 %slot6, i32 0
  %token6 = lshr i32 %safe6, 3
  %shared6 = shl i32 %token6, 6
  %routed6 = shl i32 %safe6, 4
  %xb6 = select i1 %down, i32 %routed6, i32 %shared6
  %start7 = select i1 %long, i32 120, i32 8
  %si7 = add i32 %lane, %start7
  %sp7 = getelementptr i16, ptr addrspace(1) %desc, i32 %si7
  %id7 = load i16, ptr addrspace(1) %sp7
  %slot7 = zext i16 %id7 to i32
  %ok7 = icmp ne i32 %slot7, 65535
  %safe7 = select i1 %ok7, i32 %slot7, i32 0
  %token7 = lshr i32 %safe7, 3
  %shared7 = shl i32 %token7, 6
  %routed7 = shl i32 %safe7, 4
  %xb7 = select i1 %down, i32 %routed7, i32 %shared7
  %shift = select i1 %down, i32 4, i32 3
  %mb = shl i32 %wave, %shift
  %r8 = and i32 %lane, 7
  %local = select i1 %down, i32 %lane, i32 %r8
  %row = add i32 %mb, %local
  ; Rows 0..7 compute Gate, rows 8..15 compute Up for the same features.
  ; Each lane receives four matching pairs in one FP32 accumulator.
  %isgate = icmp ult i32 %lane, 8
  %gu = select i1 %isgate, ptr addrspace(1) %gate, ptr addrspace(1) %up
  %lastword = sub i32 %words, 1
  %dp = getelementptr i64, ptr addrspace(1) %desc, i32 %lastword
  %dw = load ptr addrspace(1), ptr addrspace(1) %dp
  %weight = select i1 %down, ptr addrspace(1) %dw, ptr addrspace(1) %gu
  %bs = select i1 %five, i32 176, i32 144
  %gstride = shl i32 %bs, 3
  %dstride = select i1 %five, i32 352, i32 420
  %stride = select i1 %down, i32 %dstride, i32 %gstride
  %notfive = xor i1 %five, true
  %six = and i1 %down, %notfive
  %groups = select i1 %down, i32 16, i32 64
  %offset = mul i32 %row, %stride
  ; Lane parity picks the half-wave that consumes this weight row.
  %odd = and i32 %row, 1
  %chunk = xor i32 %odd, %parity
  %base = getelementptr i8, ptr addrspace(1) %weight, i32 %offset
  %notSix = xor i1 %six, true
  %prefetch = and i1 %long, %notSix
  br i1 %prefetch, label %prime, label %init
prime:
  %w0raw = call %raw64 @load64(ptr addrspace(1) %base, i32 0, i32 %bs, i1 %five, i32 %chunk)
  br label %init
init:
  %startW = phi %raw64 [zeroinitializer,%entry],[%w0raw,%prime]
  %localK = and i32 %tid, 7
  %localRow = lshr i32 %tid, 3
  %column = mul i32 %localK, 129
  %dst0K = add i32 %column, %localRow
  %mask = sub i32 %groups, 1
  %ptrK0 = call ptr addrspace(1) @stage_source(i1 %long, ptr addrspace(1) %desc, ptr addrspace(1) %x, i1 %down, i32 %localRow, i32 %localK, i32 8)
  %initial0 = load <8 x half>, ptr addrspace(1) %ptrK0, align 4
  %posK0 = add i32 %dst0K, 0
  %outK0 = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %posK0
  %ptrK1 = call ptr addrspace(1) @stage_source(i1 %long, ptr addrspace(1) %desc, ptr addrspace(1) %x, i1 %down, i32 %localRow, i32 %localK, i32 40)
  %initial1 = load <8 x half>, ptr addrspace(1) %ptrK1, align 4
  %posK1 = add i32 %dst0K, 32
  %outK1 = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %posK1
  %ptrK2 = call ptr addrspace(1) @stage_source(i1 %long, ptr addrspace(1) %desc, ptr addrspace(1) %x, i1 %down, i32 %localRow, i32 %localK, i32 72)
  %initial2 = load <8 x half>, ptr addrspace(1) %ptrK2, align 4
  %posK2 = add i32 %dst0K, 64
  %outK2 = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %posK2
  %ptrK3 = call ptr addrspace(1) @stage_source(i1 %long, ptr addrspace(1) %desc, ptr addrspace(1) %x, i1 %down, i32 %localRow, i32 %localK, i32 104)
  %initial3 = load <8 x half>, ptr addrspace(1) %ptrK3, align 4
  %posK3 = add i32 %dst0K, 96
  %outK3 = getelementptr <8 x half>, ptr addrspace(3) @expert_act, i32 %posK3
  br label %loop
loop:
  %i = phi i32 [0,%init],[%next,%advance]
  %acc0 = phi <8 x float> [zeroinitializer,%init],[%y0,%advance]
  %acc1 = phi <8 x float> [zeroinitializer,%init],[%acc1next,%advance]
  %acc2 = phi <8 x float> [zeroinitializer,%init],[%acc2next,%advance]
  %acc3 = phi <8 x float> [zeroinitializer,%init],[%acc3next,%advance]
  %acc4 = phi <8 x float> [zeroinitializer,%init],[%acc4next,%advance]
  %acc5 = phi <8 x float> [zeroinitializer,%init],[%acc5next,%advance]
  %acc6 = phi <8 x float> [zeroinitializer,%init],[%acc6next,%advance]
  %acc7 = phi <8 x float> [zeroinitializer,%init],[%acc7next,%advance]
  %chunk0 = phi <8 x half> [%initial0,%init],[%pending0,%advance]
  %chunk1 = phi <8 x half> [%initial1,%init],[%pending1,%advance]
  %chunk2 = phi <8 x half> [%initial2,%init],[%pending2,%advance]
  %chunk3 = phi <8 x half> [%initial3,%init],[%pending3,%advance]
  %weightNext = phi %raw64 [%startW,%init],[%nextW,%advance]
  %weightNow = phi %raw64 [zeroinitializer,%init],[%currentW,%advance]
  %kside = and i32 %i, 1
  %firstK = icmp eq i32 %kside, 0
  %commit = and i1 %firstK, %long
  br i1 %commit, label %stage, label %unpack
stage:
  ; All eight waves must finish reading before reuse, and all writes
  ; must be visible before WMMA. A barrier alone can leave LDS writes pending.
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  store <8 x half> %chunk0, ptr addrspace(3) %outK0, align 16
  store <8 x half> %chunk1, ptr addrspace(3) %outK1, align 16
  store <8 x half> %chunk2, ptr addrspace(3) %outK2, align 16
  store <8 x half> %chunk3, ptr addrspace(3) %outK3, align 16
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  ; Prefetch the next K64. Both group counts are powers of two,
  ; so the unused final fetch wraps to the first legal block.
  %ahead = add i32 %i, 2
  %bounded = and i32 %ahead, %mask
  %future = shl i32 %bounded, 2
  %addr0 = getelementptr <8 x half>, ptr addrspace(1) %ptrK0, i32 %future
  %data0 = load <8 x half>, ptr addrspace(1) %addr0, align 4
  %addr1 = getelementptr <8 x half>, ptr addrspace(1) %ptrK1, i32 %future
  %data1 = load <8 x half>, ptr addrspace(1) %addr1, align 4
  %addr2 = getelementptr <8 x half>, ptr addrspace(1) %ptrK2, i32 %future
  %data2 = load <8 x half>, ptr addrspace(1) %addr2, align 4
  %addr3 = getelementptr <8 x half>, ptr addrspace(1) %ptrK3, i32 %future
  %data3 = load <8 x half>, ptr addrspace(1) %addr3, align 4
  br i1 %prefetch, label %fetch, label %join
fetch:
  %futureW = call %raw64 @load64(ptr addrspace(1) %base, i32 %bounded, i32 %bs, i1 %five, i32 %chunk)
  br label %join
join:
  %aheadW = phi %raw64 [%futureW,%fetch],[zeroinitializer,%stage]
  br label %unpack
unpack:
  %currentW = phi %raw64 [%weightNow,%loop],[%weightNext,%join]
  %nextW = phi %raw64 [%weightNext,%loop],[%aheadW,%join]
  %pending0 = phi <8 x half> [%chunk0,%loop],[%data0,%join]
  %pending1 = phi <8 x half> [%chunk1,%loop],[%data1,%join]
  %pending2 = phi <8 x half> [%chunk2,%loop],[%data2,%join]
  %pending3 = phi <8 x half> [%chunk3,%loop],[%data3,%join]
  br i1 %six, label %q6, label %q45
q6:
  %a6 = call <16 x half> @down_q6(ptr addrspace(1) %base, i32 %i, i32 %chunk)
  br label %decoded
q45:
  br i1 %prefetch, label %early, label %late
early:
  %prepared = call {<8 x i32>, float, float} @decode64(%raw64 %currentW, i32 %i, i1 %five)
  br label %expand
late:
  %direct = call {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %base, i32 %i, i32 %bs, i1 %five, i32 %chunk)
  br label %expand
expand:
  %group = phi {<8 x i32>, float, float} [%prepared,%early],[%direct,%late]
  %raw = extractvalue {<8 x i32>, float, float} %group, 0
  %ds = extractvalue {<8 x i32>, float, float} %group, 1
  %bias = extractvalue {<8 x i32>, float, float} %group, 2
  %s = fptrunc float %ds to half
  %o = fptrunc float %bias to half
  %lo = shufflevector <8 x i32> %raw, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %a45 = call <16 x half> @pair_codes(<4 x i32> %lo, half %s, half %o)
  br label %decoded
decoded:
  %a = phi <16 x half> [%a6,%q6],[%a45,%expand]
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
  %x00 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb0, i32 %i, i32 %lane, i32 0, i32 0)
  %x10 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb0, i32 %i, i32 %lane, i32 0, i32 1)
  %tmp0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x00, <8 x float> %acc0)
  %y0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x10, <8 x float> %tmp0)
  br i1 %has2, label %second, label %advance
second:
  %x01 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb1, i32 %i, i32 %lane, i32 16, i32 0)
  %x11 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb1, i32 %i, i32 %lane, i32 16, i32 1)
  %tmp1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x01, <8 x float> %acc1)
  %y1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x11, <8 x float> %tmp1)
  br i1 %has3, label %third, label %advance
third:
  %x02 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb2, i32 %i, i32 %lane, i32 32, i32 0)
  %x12 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb2, i32 %i, i32 %lane, i32 32, i32 1)
  %tmp2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x02, <8 x float> %acc2)
  %y2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x12, <8 x float> %tmp2)
  br i1 %has4, label %fourth, label %advance
fourth:
  %x03 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb3, i32 %i, i32 %lane, i32 48, i32 0)
  %x13 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb3, i32 %i, i32 %lane, i32 48, i32 1)
  %tmp3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x03, <8 x float> %acc3)
  %y3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x13, <8 x float> %tmp3)
  br i1 %long, label %upper, label %advance
upper:
  %x04 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb4, i32 %i, i32 %lane, i32 64, i32 0)
  %x14 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb4, i32 %i, i32 %lane, i32 64, i32 1)
  %tmp4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x04, <8 x float> %acc4)
  %y4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x14, <8 x float> %tmp4)
  %x05 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb5, i32 %i, i32 %lane, i32 80, i32 0)
  %x15 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb5, i32 %i, i32 %lane, i32 80, i32 1)
  %tmp5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x05, <8 x float> %acc5)
  %y5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x15, <8 x float> %tmp5)
  %x06 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb6, i32 %i, i32 %lane, i32 96, i32 0)
  %x16 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb6, i32 %i, i32 %lane, i32 96, i32 1)
  %tmp6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x06, <8 x float> %acc6)
  %y6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x16, <8 x float> %tmp6)
  %x07 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb7, i32 %i, i32 %lane, i32 112, i32 0)
  %x17 = call <16 x half> @pair_read(i1 %long, ptr addrspace(1) %x, i32 %xb7, i32 %i, i32 %lane, i32 112, i32 1)
  %tmp7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x07, <8 x float> %acc7)
  %y7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x17, <8 x float> %tmp7)
  br label %advance
advance:
  %acc1next = phi <8 x float> [zeroinitializer,%decoded],[%y1,%second],[%y1,%third],[%y1,%fourth],[%y1,%upper]
  %acc2next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[%y2,%third],[%y2,%fourth],[%y2,%upper]
  %acc3next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[zeroinitializer,%third],[%y3,%fourth],[%y3,%upper]
  %acc4next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[zeroinitializer,%third],[zeroinitializer,%fourth],[%y4,%upper]
  %acc5next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[zeroinitializer,%third],[zeroinitializer,%fourth],[%y5,%upper]
  %acc6next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[zeroinitializer,%third],[zeroinitializer,%fourth],[%y6,%upper]
  %acc7next = phi <8 x float> [zeroinitializer,%decoded],[zeroinitializer,%second],[zeroinitializer,%third],[zeroinitializer,%fourth],[%y7,%upper]
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %out0, !llvm.loop !82
out0:
  br i1 %ok0, label %store0, label %out1
store0:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot0, i32 %mb, i32 %parity, <8 x float> %y0, i1 %down, i1 %halfout)
  br label %out1
out1:
  %valid1 = and i1 %has2, %ok1
  br i1 %valid1, label %store1, label %out2
store1:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot1, i32 %mb, i32 %parity, <8 x float> %acc1next, i1 %down, i1 %halfout)
  br label %out2
out2:
  %valid2 = and i1 %has3, %ok2
  br i1 %valid2, label %store2, label %out3
store2:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot2, i32 %mb, i32 %parity, <8 x float> %acc2next, i1 %down, i1 %halfout)
  br label %out3
out3:
  %valid3 = and i1 %has4, %ok3
  br i1 %valid3, label %store3, label %nextset
store3:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot3, i32 %mb, i32 %parity, <8 x float> %acc3next, i1 %down, i1 %halfout)
  br label %nextset
nextset:
  br i1 %long, label %out4, label %done
out4:
  %valid4 = and i1 %has4, %ok4
  br i1 %valid4, label %store4, label %out5
store4:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot4, i32 %mb, i32 %parity, <8 x float> %acc4next, i1 %down, i1 %halfout)
  br label %out5
out5:
  %valid5 = and i1 %has4, %ok5
  br i1 %valid5, label %store5, label %out6
store5:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot5, i32 %mb, i32 %parity, <8 x float> %acc5next, i1 %down, i1 %halfout)
  br label %out6
out6:
  %valid6 = and i1 %has4, %ok6
  br i1 %valid6, label %store6, label %out7
store6:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot6, i32 %mb, i32 %parity, <8 x float> %acc6next, i1 %down, i1 %halfout)
  br label %out7
out7:
  %valid7 = and i1 %has4, %ok7
  br i1 %valid7, label %store7, label %done
store7:
  call void @pair_store(ptr addrspace(1) %y, i32 %slot7, i32 %mb, i32 %parity, <8 x float> %acc7next, i1 %down, i1 %halfout)
  br label %done
done:
  ret void
}

define internal void @pair_store(ptr addrspace(1) %y, i32 %slot, i32 %mb, i32 %parity, <8 x float> %acc, i1 %down, i1 %halfout) alwaysinline {
entry:
  br i1 %down, label %project, label %gate
project:
  br i1 %halfout, label %short, label %wide
short:
  ; Keep even and odd channels separate until after the weighted sum.
  %valid = icmp ne i32 %slot, 65535
  br i1 %valid, label %emit, label %skip
emit:
  %row = shl i32 %slot, 11
  %at = add i32 %row, %mb
  %side = shl i32 %parity, 3
  %halfidx = add i32 %at, %side
  %to = getelementptr half, ptr addrspace(1) %y, i32 %halfidx
  %values = fptrunc <8 x float> %acc to <8 x half>
  store <8 x half> %values, ptr addrspace(1) %to, align 16
  br label %skip
skip:
  ret void
wide:
  ; The row index is an expert slot (8 per token), not a channel. Only 0xffff is padding.
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 2048, i32 65535, i32 %slot, <8 x float> %acc)
  ret void
gate:
  %base = shl i32 %slot, 9
  %first = add i32 %base, %mb
  br i1 %halfout, label %narrow_vec, label %full_init
narrow_vec:
  ; Match pair_codes' 0,2,1,3 layout with coalesced 32-bit <2 x half> stores:
  ; parity=0 writes pairs (0,1) and (4,5); parity=1 writes (2,3) and (6,7).
  %p2 = shl i32 %parity, 1
  %r0 = add i32 %first, %p2
  %g0 = extractelement <8 x float> %acc, i32 0
  %u0 = extractelement <8 x float> %acc, i32 4
  %s0 = call float @sigmoid(float %g0)
  %a0 = fmul float %g0, %s0
  %v0 = fmul float %a0, %u0
  %g1 = extractelement <8 x float> %acc, i32 1
  %u1 = extractelement <8 x float> %acc, i32 5
  %s1 = call float @sigmoid(float %g1)
  %a1 = fmul float %g1, %s1
  %v1 = fmul float %a1, %u1
  %h0 = fptrunc float %v0 to half
  %h1 = fptrunc float %v1 to half
  %lo0 = insertelement <2 x half> poison, half %h0, i32 0
  %lo1 = insertelement <2 x half> %lo0, half %h1, i32 1
  %p0 = getelementptr half, ptr addrspace(1) %y, i32 %r0
  store <2 x half> %lo1, ptr addrspace(1) %p0, align 4
  %g2 = extractelement <8 x float> %acc, i32 2
  %u2 = extractelement <8 x float> %acc, i32 6
  %s2 = call float @sigmoid(float %g2)
  %a2 = fmul float %g2, %s2
  %v2 = fmul float %a2, %u2
  %g3 = extractelement <8 x float> %acc, i32 3
  %u3 = extractelement <8 x float> %acc, i32 7
  %s3 = call float @sigmoid(float %g3)
  %a3 = fmul float %g3, %s3
  %v3 = fmul float %a3, %u3
  %h2 = fptrunc float %v2 to half
  %h3 = fptrunc float %v3 to half
  %hi0 = insertelement <2 x half> poison, half %h2, i32 0
  %hi1 = insertelement <2 x half> %hi0, half %h3, i32 1
  %r4 = add i32 %r0, 4
  %p4 = getelementptr half, ptr addrspace(1) %y, i32 %r4
  store <2 x half> %hi1, ptr addrspace(1) %p4, align 4
  ret void
full_init:
  %r = add i32 %first, %parity
  br label %store
store:
  %j = phi i32 [0,%full_init],[%inc,%store]
  %gv = extractelement <8 x float> %acc, i32 %j
  %ju = add i32 %j, 4
  %uv = extractelement <8 x float> %acc, i32 %ju
  %sig = call float @sigmoid(float %gv)
  %act = fmul float %gv, %sig
  %value = fmul float %act, %uv
  %pair = shl i32 %j, 1
  %idx = add i32 %r, %pair
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %idx
  store float %value, ptr addrspace(1) %dst
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 4
  br i1 %again, label %store, label %done, !llvm.loop !0
done:
  ret void
}

; Slots 16, 32, 48 start at i16 indices 24, 40, 56 of each descriptor.
; Uniform branches let short tiles omit unused accumulators and loads.
define internal void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i1 %halfout, i32 %waves) alwaysinline {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %host = icmp eq i32 %waves, 1
  br i1 %host, label %start, label %bounds
bounds:
  %cp = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %count = load i32, ptr addrspace(1) %cp
  %valid = icmp ult i32 %tile, %count
  br i1 %valid, label %start, label %skip
skip:
  ret void
start:
  ; Eight-wave workgroups use 128 slots. Host and narrow routes keep 64.
  %wide = icmp eq i32 %waves, 8
  %words = select i1 %wide, i32 35, i32 19
  %descidx = mul i32 %tile, %words
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  br i1 %wide, label %check8, label %check2
check8:
  %p4 = getelementptr i16, ptr addrspace(1) %desc, i32 72
  %s4 = load i16, ptr addrspace(1) %p4
  %w8 = icmp ne i16 %s4, -1
  br i1 %w8, label %eight, label %check2
eight:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 8, i1 %down, i1 %halfout, i32 %waves)
  ret void
check2:
  %p1 = getelementptr i16, ptr addrspace(1) %desc, i32 24
  %s1 = load i16, ptr addrspace(1) %p1
  %w2 = icmp ne i16 %s1, -1
  br i1 %w2, label %check3, label %one
check3:
  %p2 = getelementptr i16, ptr addrspace(1) %desc, i32 40
  %s2 = load i16, ptr addrspace(1) %p2
  %w3 = icmp ne i16 %s2, -1
  br i1 %w3, label %check4, label %two
check4:
  %p3 = getelementptr i16, ptr addrspace(1) %desc, i32 56
  %s3 = load i16, ptr addrspace(1) %p3
  %w4 = icmp ne i16 %s3, -1
  br i1 %w4, label %four, label %three
four:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 4, i1 %down, i1 %halfout, i32 %waves)
  ret void
three:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 3, i1 %down, i1 %halfout, i32 %waves)
  ret void
two:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 2, i1 %down, i1 %halfout, i32 %waves)
  ret void
one:
  call void @pair_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 1, i1 %down, i1 %halfout, i32 %waves)
  ret void
}

define amdgpu_kernel void @pair_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 false, i32 1)
  ret void
}

define amdgpu_kernel void @pair_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 false, i32 1)
  ret void
}

define amdgpu_kernel void @pair_half_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 true, i32 1)
  ret void
}

define amdgpu_kernel void @pair_half_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 true, i32 1)
  ret void
}

define amdgpu_kernel void @down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true, i1 false, i32 1)
  ret void
}

define amdgpu_kernel void @down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 true, i1 false, i32 1)
  ret void
}

define amdgpu_kernel void @device_pair_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 true, i32 4)
  ret void
}

define amdgpu_kernel void @device_pair_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 true, i32 4)
  ret void
}

; Sixteen waves process 128 matching Gate/Up rows for one set of slots.
; The input lanes and the K reduction order inside a wave are unchanged.
define amdgpu_kernel void @gate128_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #61 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 true, i32 16)
  ret void
}

define amdgpu_kernel void @gate128_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #61 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 true, i32 16)
  ret void
}

attributes #61 = { "amdgpu-flat-work-group-size"="512,512" }

define amdgpu_kernel void @device_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true, i1 false, i32 4)
  ret void
}

define amdgpu_kernel void @device_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 true, i1 false, i32 4)
  ret void
}

define amdgpu_kernel void @half_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true, i1 true, i32 4)
  ret void
}

define amdgpu_kernel void @half_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #60 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 true, i1 true, i32 4)
  ret void
}

attributes #60 = { "amdgpu-flat-work-group-size"="128,128" }
!82 = distinct !{!82, !83}
!83 = !{!"llvm.loop.unroll.count", i32 4}

; 256 counters followed by 4096 slots per expert. The tile count sits
; immediately before the table, outside the descriptor payload.
define amdgpu_kernel void @clear_bins(ptr addrspace(1) %bins, ptr addrspace(1) %table) #0 {
  %i = call i32 @feature()
  %p = getelementptr i32, ptr addrspace(1) %bins, i32 %i
  store i32 0, ptr addrspace(1) %p
  %first = icmp eq i32 %i, 0
  br i1 %first, label %reset, label %done
reset:
  %counter = getelementptr i32, ptr addrspace(1) %table, i32 -1
  store i32 0, ptr addrspace(1) %counter
  br label %done
done:
  ret void
}

declare i32 @llvm.amdgcn.readlane(i32, i32)
define amdgpu_kernel void @compact_pairs_4096(ptr addrspace(1) %bins, ptr addrspace(1) %table, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %ds) #0 {
entry:
  %e = call i32 @llvm.amdgcn.workgroup.id.x()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %cp = getelementptr i32, ptr addrspace(1) %bins, i32 %e
  %n = load i32, ptr addrspace(1) %cp
  %empty = icmp eq i32 %n, 0
  br i1 %empty, label %done, label %live
live:
  %last = add i32 %n, 63
  %count = lshr i32 %last, 6
  %leader = icmp eq i32 %l, 0
  br i1 %leader, label %reserve, label %broadcast
reserve:
  %counter = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %at = atomicrmw add ptr addrspace(1) %counter, i32 %count monotonic
  br label %broadcast
broadcast:
  %first = phi i32 [%at,%reserve],[0,%live]
  %base = call i32 @llvm.amdgcn.readlane(i32 %first, i32 0)
  %expert = zext i32 %e to i64
  %go = mul i64 %expert, %gs
  %do = mul i64 %expert, %ds
  %ga = add i64 %gate, %go
  %ua = add i64 %up, %go
  %da = add i64 %down, %do
  %bo = shl i32 %e, 12
  %offset = add i32 %bo, 256
  %src = getelementptr i32, ptr addrspace(1) %bins, i32 %offset
  %pair = shl i32 %l, 1
  br label %loop
loop:
  %i = phi i32 [0,%broadcast],[%next,%write]
  %tile = add i32 %base, %i
  %desc = getelementptr [19 x i64], ptr addrspace(1) %table, i32 %tile
  br i1 %leader, label %header, label %write
header:
  %u = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %d = getelementptr i64, ptr addrspace(1) %desc, i32 18
  store i64 %ga, ptr addrspace(1) %desc
  store i64 %ua, ptr addrspace(1) %u
  store i64 %da, ptr addrspace(1) %d
  br label %write
write:
  %start = shl i32 %i, 6
  %j = add i32 %start, %pair
  %k = add i32 %j, 1
  %p = getelementptr i32, ptr addrspace(1) %src, i32 %j
  %q = getelementptr i32, ptr addrspace(1) %src, i32 %k
  %x = load i32, ptr addrspace(1) %p
  %y = load i32, ptr addrspace(1) %q
  %a = icmp ult i32 %j, %n
  %b = icmp ult i32 %k, %n
  %lo = select i1 %a, i32 %x, i32 65535
  %hi = select i1 %b, i32 %y, i32 65535
  %upper = shl i32 %hi, 16
  %word = or i32 %lo, %upper
  %idx = add i32 %l, 4
  %dst = getelementptr i32, ptr addrspace(1) %desc, i32 %idx
  store i32 %word, ptr addrspace(1) %dst
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %done
done:
  ret void
}

; Wide device descriptors hold 128 slot IDs and three addresses.
define amdgpu_kernel void @compact_wide(ptr addrspace(1) %bins, ptr addrspace(1) %table, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %ds) #0 {
entry:
  %e = call i32 @llvm.amdgcn.workgroup.id.x()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %cp = getelementptr i32, ptr addrspace(1) %bins, i32 %e
  %n = load i32, ptr addrspace(1) %cp
  %empty = icmp eq i32 %n, 0
  br i1 %empty, label %done, label %live
live:
  %last = add i32 %n, 127
  %count = lshr i32 %last, 7
  %leader = icmp eq i32 %l, 0
  br i1 %leader, label %reserve, label %broadcast
reserve:
  %counter = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %at = atomicrmw add ptr addrspace(1) %counter, i32 %count monotonic
  br label %broadcast
broadcast:
  %first = phi i32 [%at,%reserve],[0,%live]
  %base = call i32 @llvm.amdgcn.readlane(i32 %first, i32 0)
  %expert = zext i32 %e to i64
  %go = mul i64 %expert, %gs
  %do = mul i64 %expert, %ds
  %ga = add i64 %gate, %go
  %ua = add i64 %up, %go
  %da = add i64 %down, %do
  %bo = shl i32 %e, 12
  %offset = add i32 %bo, 256
  %src = getelementptr i32, ptr addrspace(1) %bins, i32 %offset
  %pair = shl i32 %l, 1
  br label %loop
loop:
  %i = phi i32 [0,%broadcast],[%next,%write]
  %tile = add i32 %base, %i
  %desc = getelementptr [35 x i64], ptr addrspace(1) %table, i32 %tile
  br i1 %leader, label %header, label %write
header:
  %u = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %d = getelementptr i64, ptr addrspace(1) %desc, i32 34
  store i64 %ga, ptr addrspace(1) %desc
  store i64 %ua, ptr addrspace(1) %u
  store i64 %da, ptr addrspace(1) %d
  br label %write
write:
  %start = shl i32 %i, 7
  %j = add i32 %start, %pair
  %k = add i32 %j, 1
  %p = getelementptr i32, ptr addrspace(1) %src, i32 %j
  %q = getelementptr i32, ptr addrspace(1) %src, i32 %k
  %x = load i32, ptr addrspace(1) %p
  %y = load i32, ptr addrspace(1) %q
  %a = icmp ult i32 %j, %n
  %b = icmp ult i32 %k, %n
  %lo = select i1 %a, i32 %x, i32 65535
  %hi = select i1 %b, i32 %y, i32 65535
  %upper = shl i32 %hi, 16
  %word = or i32 %lo, %upper
  %idx = add i32 %l, 4
  %dst = getelementptr i32, ptr addrspace(1) %desc, i32 %idx
  store i32 %word, ptr addrspace(1) %dst
  %start64 = add i32 %start, 64
  %j2 = add i32 %start64, %pair
  %k2 = add i32 %j2, 1
  %p2 = getelementptr i32, ptr addrspace(1) %src, i32 %j2
  %q2 = getelementptr i32, ptr addrspace(1) %src, i32 %k2
  %x2 = load i32, ptr addrspace(1) %p2
  %y2 = load i32, ptr addrspace(1) %q2
  %a2 = icmp ult i32 %j2, %n
  %b2 = icmp ult i32 %k2, %n
  %lo2 = select i1 %a2, i32 %x2, i32 65535
  %hi2 = select i1 %b2, i32 %y2, i32 65535
  %upper2 = shl i32 %hi2, 16
  %word2 = or i32 %lo2, %upper2
  %idx2 = add i32 %l, 36
  %dst2 = getelementptr i32, ptr addrspace(1) %desc, i32 %idx2
  store i32 %word2, ptr addrspace(1) %dst2
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %done
done:
  ret void
}

define amdgpu_kernel void @wide_gate_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #93 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 true, i32 8)
  ret void
}

define amdgpu_kernel void @wide_gate_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #93 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 true, i32 8)
  ret void
}

define amdgpu_kernel void @wide_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #93 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true, i1 true, i32 8)
  ret void
}

define amdgpu_kernel void @wide_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #93 {
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 true, i1 true, i32 8)
  ret void
}
attributes #93 = { "amdgpu-flat-work-group-size"="256,256" }

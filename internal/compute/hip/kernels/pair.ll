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

@pair_gate_lds = internal unnamed_addr addrspace(3) global [128 x half] poison, align 16

; A wave converts one FP32 token to pair_input's 0,2,1,3 layout.
; In the same pass, accumulate the scalar shared gate in mm_f32 order,
; coalescing four 32-lane steps into a single 256-byte <4 x half> store.
define amdgpu_kernel void @pair_input_gate(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar) #0 {
  call void @pair_input_gate_impl(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar, i32 2048)
  ret void
}

define amdgpu_kernel void @fn_input_gate(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar) #0 {
  call void @pair_input_gate_impl(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar, i32 2560)
  ret void
}

define internal void @pair_input_gate_impl(ptr addrspace(1) %x, ptr addrspace(1) %half, ptr addrspace(1) %w, ptr addrspace(1) %scalar, i32 %width) alwaysinline {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %t, %width
  %even = and i32 %lane, 1
  %odd = and i32 %lane, 2
  %shifted = shl i32 %even, 1
  %back = lshr i32 %odd, 1
  %upper = and i32 %lane, 28
  %low = or i32 %shifted, %back
  %permuted = or i32 %upper, %low
  %lp0 = getelementptr half, ptr addrspace(3) @pair_gate_lds, i32 %permuted
  %lp1 = getelementptr half, ptr addrspace(3) %lp0, i32 32
  %lp2 = getelementptr half, ptr addrspace(3) %lp0, i32 64
  %lp3 = getelementptr half, ptr addrspace(3) %lp0, i32 96
  %rp = getelementptr <4 x half>, ptr addrspace(3) @pair_gate_lds, i32 %lane
  br label %loop
loop:
  %k = phi i32 [0,%entry],[%next,%loop]
  %sum = phi float [0.0,%entry],[%acc3,%loop]
  %col = add i32 %k, %lane
  %wp0 = getelementptr float, ptr addrspace(1) %w, i32 %col
  %wp1 = getelementptr float, ptr addrspace(1) %wp0, i32 32
  %wp2 = getelementptr float, ptr addrspace(1) %wp0, i32 64
  %wp3 = getelementptr float, ptr addrspace(1) %wp0, i32 96
  %w0 = load float, ptr addrspace(1) %wp0, align 4
  %w1 = load float, ptr addrspace(1) %wp1, align 4
  %w2 = load float, ptr addrspace(1) %wp2, align 4
  %w3 = load float, ptr addrspace(1) %wp3, align 4
  %pos = add i32 %offset, %k
  %xi = add i32 %pos, %lane
  %xp0 = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %xp1 = getelementptr float, ptr addrspace(1) %xp0, i32 32
  %xp2 = getelementptr float, ptr addrspace(1) %xp0, i32 64
  %xp3 = getelementptr float, ptr addrspace(1) %xp0, i32 96
  %v0 = load float, ptr addrspace(1) %xp0, align 4
  %v1 = load float, ptr addrspace(1) %xp1, align 4
  %v2 = load float, ptr addrspace(1) %xp2, align 4
  %v3 = load float, ptr addrspace(1) %xp3, align 4
  %m0 = fmul contract float %v0, %w0
  %acc0 = fadd contract float %sum, %m0
  %m1 = fmul contract float %v1, %w1
  %acc1 = fadd contract float %acc0, %m1
  %m2 = fmul contract float %v2, %w2
  %acc2 = fadd contract float %acc1, %m2
  %m3 = fmul contract float %v3, %w3
  %acc3 = fadd contract float %acc2, %m3
  %h0 = fptrunc float %v0 to half
  %h1 = fptrunc float %v1 to half
  %h2 = fptrunc float %v2 to half
  %h3 = fptrunc float %v3 to half
  store half %h0, ptr addrspace(3) %lp0, align 2
  store half %h1, ptr addrspace(3) %lp1, align 2
  store half %h2, ptr addrspace(3) %lp2, align 2
  store half %h3, ptr addrspace(3) %lp3, align 2
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  %out4 = load <4 x half>, ptr addrspace(3) %rp, align 8
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  %vecBase = lshr i32 %pos, 2
  %vecIdx = add i32 %vecBase, %lane
  %dp = getelementptr <4 x half>, ptr addrspace(1) %half, i32 %vecIdx
  store <4 x half> %out4, ptr addrspace(1) %dp, align 8
  %next = add i32 %k, 128
  %more = icmp ult i32 %next, %width
  br i1 %more, label %loop, label %save, !llvm.loop !4
save:
  call void @save_row(ptr addrspace(1) %scalar, i32 0, i32 1, i32 %t, i32 4096, i32 %lane, float %acc3)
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
  %startK = shl i32 %tokenK, 8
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

; 8-wave wide MoE kernels (wide_gate_12/13, wide_down_13/14):
; - Two 16 KiB XOR-swizzled ping-pong activation planes (32 KiB total)
;   stage only active 32-slot chunks across all descriptor sizes (1..128 slots)
;   with a single barrier per K64.
; - Uniform scalar subtile guards (has2..has8) skip empty 16-slot subtiles.
; - Superblock headers/high-bits (Q4_K/Q5_K) and Q6_K scales/high-bits are
;   loaded once per 256-column superblock (or 128-column half-block) instead
;   of every K32/K64.
; - Gate writes packed 16-row panels directly from registers. Down restores
;   the original routing order using a 256-byte coalesced write per slot.
@wide_pair_lds = internal addrspace(3) global [2048 x <8 x half>] undef, align 16

define internal void @wide_lds_sync() alwaysinline convergent {
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  ret void
}

define internal i32 @wide_row_off(ptr addrspace(1) %desc, i1 %down, i32 %localRow, i32 %localK, i32 %slotBase) alwaysinline {
  ; Gate/Up read token rows. Down consumes the packed [tile, K64, row16, channel8, lane, 8]
  ; buffer directly; only the final projection scatters back to router slots.
  br i1 %down, label %packed, label %token
packed:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %tileBase = shl i32 %tile, 13
  %first = sub i32 %slotBase, 8
  %row = add i32 %localRow, %first
  %group = and i32 %row, -16
  %rowBase = shl i32 %group, 3
  %col = shl i32 %localK, 4
  %lane = and i32 %row, 15
  %offset = add i32 %tileBase, %rowBase
  %vec = or i32 %col, %lane
  %idx = add i32 %offset, %vec
  ret i32 %idx
token:
  %idK = add i32 %localRow, %slotBase
  %slotK = getelementptr i16, ptr addrspace(1) %desc, i32 %idK
  %rawK = load i16, ptr addrspace(1) %slotK
  %padK = icmp eq i16 %rawK, -1
  %liveK = select i1 %padK, i16 0, i16 %rawK
  %indexK = zext i16 %liveK to i32
  %tokenK = lshr i32 %indexK, 3
  %startK = shl i32 %tokenK, 8
  %srcK = add i32 %startK, %localK
  ret i32 %srcK
}

define internal {<8 x half>,<8 x half>,<8 x half>,<8 x half>} @wide_fetch_act(
    ptr addrspace(1) %x, i32 %colOff,
    i1 %has3, i1 %has5, i1 %has7,
    i32 %r0, i32 %r1, i32 %r2, i32 %r3) alwaysinline {
entry:
  %i0 = add i32 %r0, %colOff
  %p0 = getelementptr <8 x half>, ptr addrspace(1) %x, i32 %i0
  %c0 = load <8 x half>, ptr addrspace(1) %p0, align 16
  br i1 %has3, label %f1, label %done
f1:
  %i1 = add i32 %r1, %colOff
  %p1 = getelementptr <8 x half>, ptr addrspace(1) %x, i32 %i1
  %c1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  br i1 %has5, label %f2, label %done
f2:
  %i2 = add i32 %r2, %colOff
  %p2 = getelementptr <8 x half>, ptr addrspace(1) %x, i32 %i2
  %c2 = load <8 x half>, ptr addrspace(1) %p2, align 16
  br i1 %has7, label %f3, label %done
f3:
  %i3 = add i32 %r3, %colOff
  %p3 = getelementptr <8 x half>, ptr addrspace(1) %x, i32 %i3
  %c3 = load <8 x half>, ptr addrspace(1) %p3, align 16
  br label %done
done:
  %v1 = phi <8 x half> [zeroinitializer,%entry],[%c1,%f1],[%c1,%f2],[%c1,%f3]
  %v2 = phi <8 x half> [zeroinitializer,%entry],[zeroinitializer,%f1],[%c2,%f2],[%c2,%f3]
  %v3 = phi <8 x half> [zeroinitializer,%entry],[zeroinitializer,%f1],[zeroinitializer,%f2],[%c3,%f3]
  %s0 = insertvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} poison, <8 x half> %c0, 0
  %s1 = insertvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %s0, <8 x half> %v1, 1
  %s2 = insertvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %s1, <8 x half> %v2, 2
  %s3 = insertvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %s2, <8 x half> %v3, 3
  ret {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %s3
}

define internal void @wide_commit_act(
    ptr addrspace(3) %dstPtr, i1 %has3, i1 %has5, i1 %has7,
    <8 x half> %c0, <8 x half> %c1, <8 x half> %c2, <8 x half> %c3) alwaysinline {
entry:
  store <8 x half> %c0, ptr addrspace(3) %dstPtr, align 16
  br i1 %has3, label %s1, label %done
s1:
  %p1 = getelementptr <8 x half>, ptr addrspace(3) %dstPtr, i32 32
  store <8 x half> %c1, ptr addrspace(3) %p1, align 16
  br i1 %has5, label %s2, label %done
s2:
  %p2 = getelementptr <8 x half>, ptr addrspace(3) %dstPtr, i32 64
  store <8 x half> %c2, ptr addrspace(3) %p2, align 16
  br i1 %has7, label %s3, label %done
s3:
  %p3 = getelementptr <8 x half>, ptr addrspace(3) %dstPtr, i32 96
  store <8 x half> %c3, ptr addrspace(3) %p3, align 16
  br label %done
done:
  ret void
}

define internal <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 %tile, i32 %kChunk0) alwaysinline {
  %kChunk1 = add i32 %kChunk0, 1
  %lane0 = xor i32 %lane, %kChunk0
  %lane1 = xor i32 %lane, %kChunk1
  %kOff0 = shl i32 %kChunk0, 7
  %kOff1 = shl i32 %kChunk1, 7
  %off0 = add i32 %tile, %kOff0
  %off1 = add i32 %tile, %kOff1
  %p0 = getelementptr <8 x half>, ptr addrspace(3) %planePtr, i32 %lane0
  %q0 = getelementptr <8 x half>, ptr addrspace(3) %p0, i32 %off0
  %lo = load <8 x half>, ptr addrspace(3) %q0, align 16
  %p1 = getelementptr <8 x half>, ptr addrspace(3) %planePtr, i32 %lane1
  %q1 = getelementptr <8 x half>, ptr addrspace(3) %p1, i32 %off1
  %hi = load <8 x half>, ptr addrspace(3) %q1, align 16
  %v = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %v
}

define internal {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @wide_step_tiles(
    ptr addrspace(3) %planePtr, i32 %lane, i32 %kBase,
    <16 x half> %a, <16 x half> %b,
    i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
    <8 x float> %acc0, <8 x float> %acc1, <8 x float> %acc2, <8 x float> %acc3,
    <8 x float> %acc4, <8 x float> %acc5, <8 x float> %acc6, <8 x float> %acc7) alwaysinline {
entry:
  %kSide1 = add i32 %kBase, 2
  %x00 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 0, i32 %kBase)
  %x10 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 0, i32 %kSide1)
  %tmp0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x00, <8 x float> %acc0)
  %y0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x10, <8 x float> %tmp0)
  br i1 %has2, label %t1, label %done
t1:
  %x01 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 16, i32 %kBase)
  %x11 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 16, i32 %kSide1)
  %tmp1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x01, <8 x float> %acc1)
  %y1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x11, <8 x float> %tmp1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %has3, label %t2, label %done
t2:
  %x02 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 32, i32 %kBase)
  %x12 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 32, i32 %kSide1)
  %tmp2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x02, <8 x float> %acc2)
  %y2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x12, <8 x float> %tmp2)
  br i1 %has4, label %t3, label %done
t3:
  %x03 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 48, i32 %kBase)
  %x13 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 48, i32 %kSide1)
  %tmp3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x03, <8 x float> %acc3)
  %y3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x13, <8 x float> %tmp3)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %has5, label %t4, label %done
t4:
  %x04 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 64, i32 %kBase)
  %x14 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 64, i32 %kSide1)
  %tmp4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x04, <8 x float> %acc4)
  %y4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x14, <8 x float> %tmp4)
  br i1 %has6, label %t5, label %done
t5:
  %x05 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 80, i32 %kBase)
  %x15 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 80, i32 %kSide1)
  %tmp5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x05, <8 x float> %acc5)
  %y5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x15, <8 x float> %tmp5)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %has7, label %t6, label %done
t6:
  %x06 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 96, i32 %kBase)
  %x16 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 96, i32 %kSide1)
  %tmp6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x06, <8 x float> %acc6)
  %y6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x16, <8 x float> %tmp6)
  br i1 %has8, label %t7, label %done
t7:
  %x07 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 112, i32 %kBase)
  %x17 = call <16 x half> @wide_act_read(ptr addrspace(3) %planePtr, i32 %lane, i32 112, i32 %kSide1)
  %tmp7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %x07, <8 x float> %acc7)
  %y7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %b, <16 x half> %x17, <8 x float> %tmp7)
  br label %done
done:
  %r1 = phi <8 x float> [%acc1,%entry],[%y1,%t1],[%y1,%t2],[%y1,%t3],[%y1,%t4],[%y1,%t5],[%y1,%t6],[%y1,%t7]
  %r2 = phi <8 x float> [%acc2,%entry],[%acc2,%t1],[%y2,%t2],[%y2,%t3],[%y2,%t4],[%y2,%t5],[%y2,%t6],[%y2,%t7]
  %r3 = phi <8 x float> [%acc3,%entry],[%acc3,%t1],[%acc3,%t2],[%y3,%t3],[%y3,%t4],[%y3,%t5],[%y3,%t6],[%y3,%t7]
  %r4 = phi <8 x float> [%acc4,%entry],[%acc4,%t1],[%acc4,%t2],[%acc4,%t3],[%y4,%t4],[%y4,%t5],[%y4,%t6],[%y4,%t7]
  %r5 = phi <8 x float> [%acc5,%entry],[%acc5,%t1],[%acc5,%t2],[%acc5,%t3],[%acc5,%t4],[%y5,%t5],[%y5,%t6],[%y5,%t7]
  %r6 = phi <8 x float> [%acc6,%entry],[%acc6,%t1],[%acc6,%t2],[%acc6,%t3],[%acc6,%t4],[%acc6,%t5],[%y6,%t6],[%y6,%t7]
  %r7 = phi <8 x float> [%acc7,%entry],[%acc7,%t1],[%acc7,%t2],[%acc7,%t3],[%acc7,%t4],[%acc7,%t5],[%acc7,%t6],[%y7,%t7]
  %s0 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} poison, <8 x float> %y0, 0
  %s1 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s0, <8 x float> %r1, 1
  %s2 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s1, <8 x float> %r2, 2
  %s3 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s2, <8 x float> %r3, 3
  %s4 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s3, <8 x float> %r4, 4
  %s5 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s4, <8 x float> %r5, 5
  %s6 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s5, <8 x float> %r6, 6
  %s7 = insertvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s6, <8 x float> %r7, 7
  ret {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %s7
}

define internal void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 %first, i32 %base, i32 %parity, <8 x float> %acc) alwaysinline {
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
  ; Each half-wave owns four of the eight output channels. Exchange
  ; one pair and write the complete stripe without an LDS round trip.
  %lo = bitcast <2 x half> %lo1 to i32
  %hi = bitcast <2 x half> %hi1 to i32
  %even = icmp eq i32 %parity, 0
  %send = select i1 %even, i32 %hi, i32 %lo
  %peer = call i32 @llvm.amdgcn.permlanex16(i32 %send, i32 %send, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p = select i1 %even, i32 %lo, i32 %peer
  %q = select i1 %even, i32 %peer, i32 %hi
  %v0p = insertelement <2 x i32> poison, i32 %p, i32 0
  %v = insertelement <2 x i32> %v0p, i32 %q, i32 1
  %off = shl i32 %first, 4
  %idx = add i32 %base, %off
  %out = getelementptr <2 x i32>, ptr addrspace(1) %y, i32 %idx
  store <2 x i32> %v, ptr addrspace(1) %out, align 8
  ret void
}

define internal void @wide_store_gate(
    ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %wid, i32 %lane, i32 %parity,
    i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
    <8 x float> %acc0, <8 x float> %acc1, <8 x float> %acc2, <8 x float> %acc3,
    <8 x float> %acc4, <8 x float> %acc5, <8 x float> %acc6, <8 x float> %acc7) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %tile8 = shl i32 %tile, 3
  %plane = add i32 %tile8, %bid
  %planeBase = shl i32 %plane, 11
  %col = shl i32 %wid, 5
  %row = shl i32 %lane, 1
  %rowHalf = or i32 %row, %parity
  %vec = or i32 %col, %rowHalf
  %base = add i32 %planeBase, %vec
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 0, i32 %base, i32 %parity, <8 x float> %acc0)
  br i1 %has2, label %st1, label %done
st1:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 16, i32 %base, i32 %parity, <8 x float> %acc1)
  br i1 %has3, label %st2, label %done
st2:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 32, i32 %base, i32 %parity, <8 x float> %acc2)
  br i1 %has4, label %st3, label %done
st3:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 48, i32 %base, i32 %parity, <8 x float> %acc3)
  br i1 %has5, label %st4, label %done
st4:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 64, i32 %base, i32 %parity, <8 x float> %acc4)
  br i1 %has6, label %st5, label %done
st5:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 80, i32 %base, i32 %parity, <8 x float> %acc5)
  br i1 %has7, label %st6, label %done
st6:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 96, i32 %base, i32 %parity, <8 x float> %acc6)
  br i1 %has8, label %st7, label %done
st7:
  call void @wide_gate_stage_subtile(ptr addrspace(1) %y, i32 112, i32 %base, i32 %parity, <8 x float> %acc7)
  br label %done
done:
  ret void
}

define internal void @wide_down_stage_subtile(i32 %localSlotBase, i32 %lane, i32 %widVec, <8 x float> %acc) alwaysinline {
  %s = add i32 %localSlotBase, %lane
  %rowVec = mul i32 %s, 17
  %dstVec = add i32 %rowVec, %widVec
  %vals = fptrunc <8 x float> %acc to <8 x half>
  %p = getelementptr <8 x half>, ptr addrspace(3) @wide_pair_lds, i32 %dstVec
  store <8 x half> %vals, ptr addrspace(3) %p, align 16
  ret void
}

define internal void @wide_down_flush32(ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %descSlotBase, i32 %ldsSlotBase) alwaysinline {
entry:
  %localS = lshr i32 %tid, 3
  %v = and i32 %tid, 7
  %descIdx = add i32 %descSlotBase, %localS
  %sp = getelementptr i16, ptr addrspace(1) %desc, i32 %descIdx
  %id = load i16, ptr addrspace(1) %sp
  %slot = zext i16 %id to i32
  %valid = icmp ne i32 %slot, 65535
  br i1 %valid, label %emit, label %done
emit:
  %ldsS = add i32 %ldsSlotBase, %localS
  %v2 = shl i32 %v, 1
  %sVec = mul i32 %ldsS, 17
  %ldsVec = add i32 %sVec, %v2
  %lp0 = getelementptr <8 x half>, ptr addrspace(3) @wide_pair_lds, i32 %ldsVec
  %lp1 = getelementptr <8 x half>, ptr addrspace(3) %lp0, i32 1
  %v0 = load <8 x half>, ptr addrspace(3) %lp0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %lp1, align 16
  %col16 = shl i32 %v, 4
  %slotBase = shl i32 %slot, 11
  %bidBase = shl i32 %bid, 7
  %yOff0 = add i32 %slotBase, %bidBase
  %yOff = add i32 %yOff0, %col16
  %yIdx = zext i32 %yOff to i64
  %yp0 = getelementptr half, ptr addrspace(1) %y, i64 %yIdx
  %yp1 = getelementptr half, ptr addrspace(1) %yp0, i64 8
  store <8 x half> %v0, ptr addrspace(1) %yp0, align 16
  store <8 x half> %v1, ptr addrspace(1) %yp1, align 16
  br label %done
done:
  ret void
}

define internal void @wide_store_down(
    ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %wid, i32 %lane, i32 %parity,
    i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
    <8 x float> %acc0, <8 x float> %acc1, <8 x float> %acc2, <8 x float> %acc3,
    <8 x float> %acc4, <8 x float> %acc5, <8 x float> %acc6, <8 x float> %acc7) alwaysinline {
entry:
  call void @wide_lds_sync()
  %w2 = shl i32 %wid, 1
  %widVec = add i32 %w2, %parity
  call void @wide_down_stage_subtile(i32 0, i32 %lane, i32 %widVec, <8 x float> %acc0)
  br i1 %has2, label %st1, label %flushA
st1:
  call void @wide_down_stage_subtile(i32 16, i32 %lane, i32 %widVec, <8 x float> %acc1)
  br i1 %has3, label %st2, label %flushA
st2:
  call void @wide_down_stage_subtile(i32 32, i32 %lane, i32 %widVec, <8 x float> %acc2)
  br i1 %has4, label %st3, label %flushA
st3:
  call void @wide_down_stage_subtile(i32 48, i32 %lane, i32 %widVec, <8 x float> %acc3)
  br label %flushA
flushA:
  call void @wide_lds_sync()
  call void @wide_down_flush32(ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 8, i32 0)
  br i1 %has3, label %flushA2, label %done
flushA2:
  call void @wide_down_flush32(ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 40, i32 32)
  br i1 %has5, label %stageB, label %done
stageB:
  call void @wide_lds_sync()
  call void @wide_down_stage_subtile(i32 0, i32 %lane, i32 %widVec, <8 x float> %acc4)
  br i1 %has6, label %st5, label %flushB
st5:
  call void @wide_down_stage_subtile(i32 16, i32 %lane, i32 %widVec, <8 x float> %acc5)
  br i1 %has7, label %st6, label %flushB
st6:
  call void @wide_down_stage_subtile(i32 32, i32 %lane, i32 %widVec, <8 x float> %acc6)
  br i1 %has8, label %st7, label %flushB
st7:
  call void @wide_down_stage_subtile(i32 48, i32 %lane, i32 %widVec, <8 x float> %acc7)
  br label %flushB
flushB:
  call void @wide_lds_sync()
  call void @wide_down_flush32(ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 72, i32 0)
  br i1 %has7, label %flushB2, label %done
flushB2:
  call void @wide_down_flush32(ptr addrspace(1) %desc, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 104, i32 32)
  br label %done
done:
  ret void
}

define internal <2 x half> @wide_params(<4 x i32> %head, i32 %i) alwaysinline {
  %halves = bitcast <4 x i32> %head to <8 x half>
  %dh = extractelement <8 x half> %halves, i32 0
  %dmh = extractelement <8 x half> %halves, i32 1
  %d = fpext half %dh to float
  %dm = fpext half %dmh to float
  %g = and i32 %i, 7
  %j = and i32 %g, 3
  %shift8 = shl i32 %j, 3
  %h1 = extractelement <4 x i32> %head, i32 1
  %h2 = extractelement <4 x i32> %head, i32 2
  %h3 = extractelement <4 x i32> %head, i32 3
  %saRaw = lshr i32 %h1, %shift8
  %sbRaw = lshr i32 %h2, %shift8
  %scRaw = lshr i32 %h3, %shift8
  %sa = and i32 %saRaw, 255
  %sb = and i32 %sbRaw, 255
  %sc = and i32 %scRaw, 255
  %s0 = and i32 %sa, 63
  %m0 = and i32 %sb, 63
  %s1 = lshr i32 %sa, 6
  %m1 = lshr i32 %sb, 6
  %s2 = shl i32 %s1, 4
  %m2 = shl i32 %m1, 4
  %s3 = and i32 %sc, 15
  %m3 = lshr i32 %sc, 4
  %s4 = or i32 %s2, %s3
  %m4 = or i32 %m2, %m3
  %first = icmp ult i32 %g, 4
  %su = select i1 %first, i32 %s0, i32 %s4
  %mu = select i1 %first, i32 %m0, i32 %m4
  %sf = uitofp i32 %su to float
  %mf = uitofp i32 %mu to float
  %ds = fmul float %d, %sf
  %bias = fmul float %dm, %mf
  %s = fptrunc float %ds to half
  %off = fptrunc float %bias to half
  %a = insertelement <2 x half> poison, half %s, i32 0
  %v = insertelement <2 x half> %a, half %off, i32 1
  ret <2 x half> %v
}

; One panel per 8 output rows x 256 input columns. Each K64 step reads
; 8 pairs of scale/min, then 16 aligned vectors of packed nibbles.
define amdgpu_kernel void @pack_gate_panel(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %kind) #93 {
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %five = icmp eq i32 %kind, 13
  %bs = select i1 %five, i32 176, i32 144
  %stride = select i1 %five, i32 1536, i32 1280
  %obj = shl i32 %g, 2
  %part = lshr i32 %t, 6
  %panel = or i32 %obj, %part
  %tile = lshr i32 %panel, 3
  %sb = and i32 %panel, 7
  %start = shl i32 %tile, 6
  %lane = and i32 %t, 7
  %row = shl i32 %lane, 3
  %index = or i32 %start, %row
  %block = or i32 %index, %sb
  %in = mul i32 %block, %bs
  %p = getelementptr i8, ptr addrspace(1) %src, i32 %in
  %head = load <4 x i32>, ptr addrspace(1) %p, align 16
  %pos = and i32 %t, 63
  %step = lshr i32 %pos, 3
  %half = and i32 %step, 1
  %ch = xor i32 %half, %lane
  %slice = and i32 %ch, 1
  %pair = and i32 %step, 6
  %which = or i32 %pair, %slice
  %meta = call <2 x half> @wide_params(<4 x i32> %head, i32 %which)
  %offset = mul i32 %panel, %stride
  %base = getelementptr i8, ptr addrspace(1) %dst, i32 %offset
  %m = shl i32 %pair, 3
  %r = shl i32 %lane, 1
  %mr = or i32 %m, %r
  %mi = or i32 %mr, %slice
  %mp = getelementptr i32, ptr addrspace(1) %base, i32 %mi
  store <2 x half> %meta, ptr addrspace(1) %mp, align 4
  %q = select i1 %five, i32 3, i32 1
  %idx = add i32 %q, %which
  %qp = getelementptr <4 x i32>, ptr addrspace(1) %p, i32 %idx
  %codes = load <4 x i32>, ptr addrspace(1) %qp, align 16
  %di = add i32 %pos, 16
  %dp = getelementptr <4 x i32>, ptr addrspace(1) %base, i32 %di
  store <4 x i32> %codes, ptr addrspace(1) %dp, align 16
  %first = icmp ult i32 %step, 2
  %flag = and i1 %five, %first
  br i1 %flag, label %high, label %done
high:
  %fi = add i32 %slice, 1
  %fp = getelementptr <4 x i32>, ptr addrspace(1) %p, i32 %fi
  %flags = load <4 x i32>, ptr addrspace(1) %fp, align 16
  %fo = add i32 %pos, 80
  %op = getelementptr <4 x i32>, ptr addrspace(1) %base, i32 %fo
  store <4 x i32> %flags, ptr addrspace(1) %op, align 16
  br label %done
done:
  ret void
}

define internal <16 x half> @wide_decode_k45(%raw64 %raw, i32 %i, i1 %five, i1 %panel) alwaysinline {
entry:
  %head = extractvalue %raw64 %raw, 0
  %codes = extractvalue %raw64 %raw, 1
  %high = extractvalue %raw64 %raw, 2
  %g = and i32 %i, 7
  %o = and i32 %g, 1
  %ls = shl i32 %o, 2
  %sl0 = insertelement <4 x i32> poison, i32 %ls, i32 0
  %sl = shufflevector <4 x i32> %sl0, <4 x i32> poison, <4 x i32> zeroinitializer
  %lb = lshr <4 x i32> %codes, %sl
  %ln = and <4 x i32> %lb, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  br i1 %five, label %add_q5, label %make_half
add_q5:
  %sh0 = insertelement <4 x i32> poison, i32 %g, i32 0
  %sh = shufflevector <4 x i32> %sh0, <4 x i32> poison, <4 x i32> zeroinitializer
  %fl = lshr <4 x i32> %high, %sh
  %flag = and <4 x i32> %fl, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %bit = shl <4 x i32> %flag, <i32 4, i32 4, i32 4, i32 4>
  %q5codes = or <4 x i32> %ln, %bit
  br label %make_half
make_half:
  %lo = phi <4 x i32> [%ln, %entry], [%q5codes, %add_q5]
  ; The prepacked header has two FP16 pairs, one per K32 step.
  %packed = extractelement <4 x i32> %head, i32 %o
  %param = bitcast i32 %packed to <2 x half>
  %orig = call <2 x half> @wide_params(<4 x i32> %head, i32 %i)
  %sm = select i1 %panel, <2 x half> %param, <2 x half> %orig
  %s = extractelement <2 x half> %sm, i32 0
  %off = extractelement <2 x half> %sm, i32 1
  %a = call <16 x half> @pair_codes(<4 x i32> %lo, half %s, half %off)
  ret <16 x half> %a
}

define internal void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 %ntiles, i1 %panel) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %l = and i32 %tid, 31
  %wid = lshr i32 %tid, 5
  %woff = shl i32 %bid, 3
  %wave = add i32 %woff, %wid
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %descidx = mul i32 %tile, 35
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  %has2 = icmp uge i32 %ntiles, 2
  %has3 = icmp uge i32 %ntiles, 3
  %has4 = icmp uge i32 %ntiles, 4
  %has5 = icmp uge i32 %ntiles, 5
  %has6 = icmp uge i32 %ntiles, 6
  %has7 = icmp uge i32 %ntiles, 7
  %has8 = icmp uge i32 %ntiles, 8
  br label %start
start:

  %shift = select i1 %down, i32 4, i32 3
  %mb = shl i32 %wave, %shift
  %r8 = and i32 %lane, 7
  %local = select i1 %down, i32 %lane, i32 %r8
  %row = add i32 %mb, %local
  %uptr = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %gate = load ptr addrspace(1), ptr addrspace(1) %desc
  %up = load ptr addrspace(1), ptr addrspace(1) %uptr
  %isgate = icmp ult i32 %lane, 8
  %gu = select i1 %isgate, ptr addrspace(1) %gate, ptr addrspace(1) %up
  %dp = getelementptr i64, ptr addrspace(1) %desc, i32 34
  %dw = load ptr addrspace(1), ptr addrspace(1) %dp
  %weight = select i1 %down, ptr addrspace(1) %dw, ptr addrspace(1) %gu
  %origBS = select i1 %five, i32 176, i32 144
  %panelBS = select i1 %five, i32 1536, i32 1280
  %bs = select i1 %panel, i32 %panelBS, i32 %origBS
  %gstride = shl i32 %bs, 3
  %dstride = shl i32 %bs, 1
  %stride = select i1 %down, i32 %dstride, i32 %gstride
  %groups = select i1 %down, i32 16, i32 64
  %mask = sub i32 %groups, 1
  %wrow = select i1 %panel, i32 %wave, i32 %row
  %offset = mul i32 %wrow, %stride
  %odd = and i32 %row, 1
  %chunk = xor i32 %odd, %parity
  %chunkBytes = shl i32 %chunk, 4
  %qs = select i1 %five, i32 48, i32 16
  %origQ = add i32 %qs, %chunkBytes
  %origF = add i32 16, %chunkBytes
  %lo = shl i32 %parity, 3
  %li = or i32 %lo, %r8
  %lbytes = shl i32 %li, 4
  %panelQ = add i32 %lbytes, 256
  %panelF = add i32 %lbytes, 1280
  %qsChunk = select i1 %panel, i32 %panelQ, i32 %origQ
  %flChunk = select i1 %panel, i32 %panelF, i32 %origF
  %base = getelementptr i8, ptr addrspace(1) %weight, i32 %offset

  %stripe = lshr i32 %tid, 4
  %packedK = and i32 %stripe, 7
  %gatherK = and i32 %tid, 7
  %gatherRow = lshr i32 %tid, 3
  %blockRow = and i32 %gatherRow, 16
  %packedRow = or i32 %blockRow, %lane
  %localK = select i1 %down, i32 %packedK, i32 %gatherK
  %localRow = select i1 %down, i32 %packedRow, i32 %gatherRow
  %swzRow = xor i32 %localRow, %localK
  %kStripe = shl i32 %localK, 7
  %dstLocal = add i32 %kStripe, %swzRow

  %rOff0 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 %down, i32 %localRow, i32 %localK, i32 8)
  %rOff1 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 %down, i32 %localRow, i32 %localK, i32 40)
  %rOff2 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 %down, i32 %localRow, i32 %localK, i32 72)
  %rOff3 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 %down, i32 %localRow, i32 %localK, i32 104)

  %initAct = call {<8 x half>,<8 x half>,<8 x half>,<8 x half>} @wide_fetch_act(
      ptr addrspace(1) %x, i32 0, i1 %has3, i1 %has5, i1 %has7,
      i32 %rOff0, i32 %rOff1, i32 %rOff2, i32 %rOff3)
  %ic0 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 0
  %ic1 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 1
  %ic2 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 2
  %ic3 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 3

  %head_orig = load <4 x i32>, ptr addrspace(1) %base, align 16
  %meta0 = getelementptr i64, ptr addrspace(1) %base, i32 %r8
  %sm0 = load <2 x i32>, ptr addrspace(1) %meta0, align 8
  %head0 = shufflevector <2 x i32> %sm0, <2 x i32> poison, <4 x i32> <i32 0,i32 1,i32 poison,i32 poison>
  %head_init = select i1 %panel, <4 x i32> %head0, <4 x i32> %head_orig
  %qp0 = getelementptr i8, ptr addrspace(1) %base, i32 %qsChunk
  %bits_init = load <4 x i32>, ptr addrspace(1) %qp0, align 16
  br i1 %five, label %init_q5, label %init_done
init_q5:
  %fp0 = getelementptr i8, ptr addrspace(1) %base, i32 %flChunk
  %fl0 = load <4 x i32>, ptr addrspace(1) %fp0, align 16
  br label %init_done
init_done:
  %flags_init = phi <4 x i32> [zeroinitializer,%start],[%fl0,%init_q5]
  br label %loop

loop:
  %k64 = phi i32 [0,%init_done],[%next_k64,%compute]
  %acc0 = phi <8 x float> [zeroinitializer,%init_done],[%n0,%compute]
  %acc1 = phi <8 x float> [zeroinitializer,%init_done],[%n1,%compute]
  %acc2 = phi <8 x float> [zeroinitializer,%init_done],[%n2,%compute]
  %acc3 = phi <8 x float> [zeroinitializer,%init_done],[%n3,%compute]
  %acc4 = phi <8 x float> [zeroinitializer,%init_done],[%n4,%compute]
  %acc5 = phi <8 x float> [zeroinitializer,%init_done],[%n5,%compute]
  %acc6 = phi <8 x float> [zeroinitializer,%init_done],[%n6,%compute]
  %acc7 = phi <8 x float> [zeroinitializer,%init_done],[%n7,%compute]
  %c0 = phi <8 x half> [%ic0,%init_done],[%nc0,%compute]
  %c1 = phi <8 x half> [%ic1,%init_done],[%nc1,%compute]
  %c2 = phi <8 x half> [%ic2,%init_done],[%nc2,%compute]
  %c3 = phi <8 x half> [%ic3,%init_done],[%nc3,%compute]
  %head_cur = phi <4 x i32> [%head_init,%init_done],[%head_next,%compute]
  %flags_cur = phi <4 x i32> [%flags_init,%init_done],[%flags_next,%compute]
  %bits_cur = phi <4 x i32> [%bits_init,%init_done],[%bits_next,%compute]

  %stage = lshr i32 %k64, 1
  %side = and i32 %stage, 1
  %planeOff = shl i32 %side, 10
  %planePtr = getelementptr <8 x half>, ptr addrspace(3) @wide_pair_lds, i32 %planeOff
  %dstPtr = getelementptr <8 x half>, ptr addrspace(3) %planePtr, i32 %dstLocal
  call void @wide_commit_act(ptr addrspace(3) %dstPtr, i1 %has3, i1 %has5, i1 %has7,
      <8 x half> %c0, <8 x half> %c1, <8 x half> %c2, <8 x half> %c3)
  call void @wide_lds_sync()

  %next_k64 = add i32 %k64, 2
  %more = icmp ult i32 %next_k64, %groups
  ; Do not reload the first activation and weight block on the final iteration.
  br i1 %more, label %prefetch, label %compute
prefetch:
  %bounded = and i32 %next_k64, %mask
  %shiftK = select i1 %down, i32 9, i32 2
  %colOff = shl i32 %bounded, %shiftK
  %nextAct = call {<8 x half>,<8 x half>,<8 x half>,<8 x half>} @wide_fetch_act(
      ptr addrspace(1) %x, i32 %colOff, i1 %has3, i1 %has5, i1 %has7,
      i32 %rOff0, i32 %rOff1, i32 %rOff2, i32 %rOff3)
  %nc0_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 0
  %nc1_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 1
  %nc2_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 2
  %nc3_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 3

  %blk_next = lshr i32 %bounded, 3
  %bo_next = mul i32 %blk_next, %bs
  %p_next = getelementptr i8, ptr addrspace(1) %base, i32 %bo_next
  %g_next = and i32 %bounded, 7
  %pair_next = lshr i32 %g_next, 1
  %stepShift = select i1 %panel, i32 8, i32 5
  %pg_next = shl i32 %pair_next, %stepShift
  %rowoff = shl i32 %pair_next, 3
  %metaIndex = or i32 %rowoff, %r8
  %mi = select i1 %panel, i32 %metaIndex, i32 0
  %meta = getelementptr i64, ptr addrspace(1) %p_next, i32 %mi
  %sm = load <2 x i32>, ptr addrspace(1) %meta, align 8
  %expanded = shufflevector <2 x i32> %sm, <2 x i32> poison, <4 x i32> <i32 0,i32 1,i32 poison,i32 poison>
  %qoff_next = add i32 %pg_next, %qsChunk
  %qp_next = getelementptr i8, ptr addrspace(1) %p_next, i32 %qoff_next
  %bits_next_pf = load <4 x i32>, ptr addrspace(1) %qp_next, align 16
  %is_new_sb = icmp eq i32 %g_next, 0
  br i1 %is_new_sb, label %load_sb, label %keep_sb_done
load_sb:
  %h_loaded = load <4 x i32>, ptr addrspace(1) %p_next, align 16
  br i1 %five, label %load_sb_q5, label %load_sb_join
load_sb_q5:
  %fp_next = getelementptr i8, ptr addrspace(1) %p_next, i32 %flChunk
  %f_loaded_q5 = load <4 x i32>, ptr addrspace(1) %fp_next, align 16
  br label %load_sb_join
load_sb_join:
  %f_loaded = phi <4 x i32> [zeroinitializer,%load_sb],[%f_loaded_q5,%load_sb_q5]
  br label %keep_sb_done
keep_sb_done:
  %head_gguf = phi <4 x i32> [%head_cur,%prefetch],[%h_loaded,%load_sb_join]
  %flags_next_pf = phi <4 x i32> [%flags_cur,%prefetch],[%f_loaded,%load_sb_join]
  %head_next_pf = select i1 %panel, <4 x i32> %expanded, <4 x i32> %head_gguf
  br label %compute
compute:
  %nc0 = phi <8 x half> [poison,%loop],[%nc0_pf,%keep_sb_done]
  %nc1 = phi <8 x half> [poison,%loop],[%nc1_pf,%keep_sb_done]
  %nc2 = phi <8 x half> [poison,%loop],[%nc2_pf,%keep_sb_done]
  %nc3 = phi <8 x half> [poison,%loop],[%nc3_pf,%keep_sb_done]
  %head_next = phi <4 x i32> [poison,%loop],[%head_next_pf,%keep_sb_done]
  %flags_next = phi <4 x i32> [poison,%loop],[%flags_next_pf,%keep_sb_done]
  %bits_next = phi <4 x i32> [poison,%loop],[%bits_next_pf,%keep_sb_done]
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %r0 = insertvalue %raw64 poison, <4 x i32> %head_cur, 0
  %r1 = insertvalue %raw64 %r0, <4 x i32> %bits_cur, 1
  %raw_cur = insertvalue %raw64 %r1, <4 x i32> %flags_cur, 2

  %a0 = call <16 x half> @wide_decode_k45(%raw64 %raw_cur, i32 %k64, i1 %five, i1 %panel)
  %b0 = call <16 x half> @swap_half16(<16 x half> %a0)
  %step0 = call {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @wide_step_tiles(
      ptr addrspace(3) %planePtr, i32 %lane, i32 0, <16 x half> %a0, <16 x half> %b0,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %acc0, <8 x float> %acc1, <8 x float> %acc2, <8 x float> %acc3,
      <8 x float> %acc4, <8 x float> %acc5, <8 x float> %acc6, <8 x float> %acc7)
  %m0 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 0
  %m1 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 1
  %m2 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 2
  %m3 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 3
  %m4 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 4
  %m5 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 5
  %m6 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 6
  %m7 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 7
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %k64_odd = or i32 %k64, 1
  %a1 = call <16 x half> @wide_decode_k45(%raw64 %raw_cur, i32 %k64_odd, i1 %five, i1 %panel)
  %b1 = call <16 x half> @swap_half16(<16 x half> %a1)
  %step1 = call {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @wide_step_tiles(
      ptr addrspace(3) %planePtr, i32 %lane, i32 4, <16 x half> %a1, <16 x half> %b1,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %m0, <8 x float> %m1, <8 x float> %m2, <8 x float> %m3,
      <8 x float> %m4, <8 x float> %m5, <8 x float> %m6, <8 x float> %m7)
  %n0 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 0
  %n1 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 1
  %n2 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 2
  %n3 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 3
  %n4 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 4
  %n5 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 5
  %n6 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 6
  %n7 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 7

  br i1 %more, label %loop, label %epilogue, !llvm.loop !82

epilogue:
  %desc_ep = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  br i1 %down, label %ep_down, label %ep_gate
ep_gate:
  call void @wide_store_gate(
      ptr addrspace(1) %desc_ep, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %wid, i32 %lane, i32 %parity,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %n0, <8 x float> %n1, <8 x float> %n2, <8 x float> %n3,
      <8 x float> %n4, <8 x float> %n5, <8 x float> %n6, <8 x float> %n7)
  ret void
ep_down:
  call void @wide_store_down(
      ptr addrspace(1) %desc_ep, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %wid, i32 %lane, i32 %parity,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %n0, <8 x float> %n1, <8 x float> %n2, <8 x float> %n3,
      <8 x float> %n4, <8 x float> %n5, <8 x float> %n6, <8 x float> %n7)
  ret void
}

define internal <16 x half> @decode_q6_half(float %d6, <4 x i32> %scales, <4 x i32> %low, <4 x i32> %high, i32 %g, i32 %chunk) alwaysinline {
  %twog = shl i32 %g, 1
  %sub = add i32 %twog, %chunk
  %sw0 = extractelement <4 x i32> %scales, i32 0
  %sw1 = extractelement <4 x i32> %scales, i32 1
  %sw2 = extractelement <4 x i32> %scales, i32 2
  %sw3 = extractelement <4 x i32> %scales, i32 3
  %gBit1 = and i32 %g, 2
  %isOddWord = icmp ne i32 %gBit1, 0
  %swLo = select i1 %isOddWord, i32 %sw1, i32 %sw0
  %swHi = select i1 %isOddWord, i32 %sw3, i32 %sw2
  %gBit2 = and i32 %g, 4
  %isHiHalf = icmp ne i32 %gBit2, 0
  %sword = select i1 %isHiHalf, i32 %swHi, i32 %swLo
  %byteIdx = and i32 %sub, 3
  %leftBytes = xor i32 %byteIdx, 3
  %leftBits = shl i32 %leftBytes, 3
  %shiftedUp = shl i32 %sword, %leftBits
  %sv = ashr i32 %shiftedUp, 24
  %sf = sitofp i32 %sv to float
  %ds6 = fmul float %sf, %d6
  %bias6 = fmul float %ds6, 32.0
  %ls6 = and i32 %twog, 4
  %hs6 = and i32 %twog, 6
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

define internal void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %ntiles) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %l = and i32 %tid, 31
  %wid = lshr i32 %tid, 5
  %woff = shl i32 %bid, 3
  %wave = add i32 %woff, %wid
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %descidx = mul i32 %tile, 35
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  %has2 = icmp uge i32 %ntiles, 2
  %has3 = icmp uge i32 %ntiles, 3
  %has4 = icmp uge i32 %ntiles, 4
  %has5 = icmp uge i32 %ntiles, 5
  %has6 = icmp uge i32 %ntiles, 6
  %has7 = icmp uge i32 %ntiles, 7
  %has8 = icmp uge i32 %ntiles, 8
  br label %start
start:

  %mb = shl i32 %wave, 4
  %row = add i32 %mb, %lane
  %dp = getelementptr i64, ptr addrspace(1) %desc, i32 34
  %weight = load ptr addrspace(1), ptr addrspace(1) %dp
  %offset = mul i32 %row, 420
  %odd = and i32 %row, 1
  %chunk = xor i32 %odd, %parity
  %lh = shl i32 %chunk, 4
  %base = getelementptr i8, ptr addrspace(1) %weight, i32 %offset

  %stripe = lshr i32 %tid, 4
  %gatherRow = lshr i32 %tid, 3
  %blockRow = and i32 %gatherRow, 16
  %localRow = or i32 %blockRow, %lane
  %localK = and i32 %stripe, 7
  %swzRow = xor i32 %localRow, %localK
  %kStripe = shl i32 %localK, 7
  %dstLocal = add i32 %kStripe, %swzRow

  %rOff0 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 true, i32 %localRow, i32 %localK, i32 8)
  %rOff1 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 true, i32 %localRow, i32 %localK, i32 40)
  %rOff2 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 true, i32 %localRow, i32 %localK, i32 72)
  %rOff3 = call i32 @wide_row_off(ptr addrspace(1) %desc, i1 true, i32 %localRow, i32 %localK, i32 104)

  %initAct = call {<8 x half>,<8 x half>,<8 x half>,<8 x half>} @wide_fetch_act(
      ptr addrspace(1) %x, i32 0, i1 %has3, i1 %has5, i1 %has7,
      i32 %rOff0, i32 %rOff1, i32 %rOff2, i32 %rOff3)
  %ic0 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 0
  %ic1 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 1
  %ic2 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 2
  %ic3 = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %initAct, 3

  %d6_init = call float @scale(ptr addrspace(1) %base, i32 208)
  %sp0 = getelementptr i8, ptr addrspace(1) %base, i32 192
  %sc_init = load <4 x i32>, ptr addrspace(1) %sp0, align 2
  %lp0_0 = getelementptr i8, ptr addrspace(1) %base, i32 %lh
  %low0_init = load <4 x i32>, ptr addrspace(1) %lp0_0, align 2
  %lp1_0 = getelementptr i8, ptr addrspace(1) %lp0_0, i32 32
  %low1_init = load <4 x i32>, ptr addrspace(1) %lp1_0, align 2
  %hp0 = getelementptr i8, ptr addrspace(1) %lp0_0, i32 128
  %high_init = load <4 x i32>, ptr addrspace(1) %hp0, align 2
  br label %loop

loop:
  %k64 = phi i32 [0,%start],[%next_k64,%compute]
  %acc0 = phi <8 x float> [zeroinitializer,%start],[%n0,%compute]
  %acc1 = phi <8 x float> [zeroinitializer,%start],[%n1,%compute]
  %acc2 = phi <8 x float> [zeroinitializer,%start],[%n2,%compute]
  %acc3 = phi <8 x float> [zeroinitializer,%start],[%n3,%compute]
  %acc4 = phi <8 x float> [zeroinitializer,%start],[%n4,%compute]
  %acc5 = phi <8 x float> [zeroinitializer,%start],[%n5,%compute]
  %acc6 = phi <8 x float> [zeroinitializer,%start],[%n6,%compute]
  %acc7 = phi <8 x float> [zeroinitializer,%start],[%n7,%compute]
  %c0 = phi <8 x half> [%ic0,%start],[%nc0,%compute]
  %c1 = phi <8 x half> [%ic1,%start],[%nc1,%compute]
  %c2 = phi <8 x half> [%ic2,%start],[%nc2,%compute]
  %c3 = phi <8 x half> [%ic3,%start],[%nc3,%compute]
  %d6_cur = phi float [%d6_init,%start],[%d6_next,%compute]
  %sc_cur = phi <4 x i32> [%sc_init,%start],[%sc_next,%compute]
  %low0_cur = phi <4 x i32> [%low0_init,%start],[%low0_next,%compute]
  %low1_cur = phi <4 x i32> [%low1_init,%start],[%low1_next,%compute]
  %high_cur = phi <4 x i32> [%high_init,%start],[%high_next,%compute]

  %stage = lshr i32 %k64, 1
  %side = and i32 %stage, 1
  %planeOff = shl i32 %side, 10
  %planePtr = getelementptr <8 x half>, ptr addrspace(3) @wide_pair_lds, i32 %planeOff
  %dstPtr = getelementptr <8 x half>, ptr addrspace(3) %planePtr, i32 %dstLocal
  call void @wide_commit_act(ptr addrspace(3) %dstPtr, i1 %has3, i1 %has5, i1 %has7,
      <8 x half> %c0, <8 x half> %c1, <8 x half> %c2, <8 x half> %c3)
  call void @wide_lds_sync()

  %next_k64 = add i32 %k64, 2
  %more = icmp ult i32 %next_k64, 16
  ; Do not reload the first activation and weight block on the final iteration.
  br i1 %more, label %prefetch, label %compute
prefetch:
  %bounded = and i32 %next_k64, 15
  %colOff = shl i32 %bounded, 9
  %nextAct = call {<8 x half>,<8 x half>,<8 x half>,<8 x half>} @wide_fetch_act(
      ptr addrspace(1) %x, i32 %colOff, i1 %has3, i1 %has5, i1 %has7,
      i32 %rOff0, i32 %rOff1, i32 %rOff2, i32 %rOff3)
  %nc0_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 0
  %nc1_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 1
  %nc2_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 2
  %nc3_pf = extractvalue {<8 x half>,<8 x half>,<8 x half>,<8 x half>} %nextAct, 3

  %rem4 = and i32 %bounded, 3
  %new_half = icmp eq i32 %rem4, 0
  br i1 %new_half, label %load_half, label %pf_done
load_half:
  %blk_next = lshr i32 %bounded, 3
  %bo_next = mul i32 %blk_next, 210
  %p_next = getelementptr i8, ptr addrspace(1) %base, i32 %bo_next
  %g_next = and i32 %bounded, 7
  %h_next = lshr i32 %g_next, 2
  %a_next = shl i32 %h_next, 6
  %li0_next = add i32 %a_next, %lh
  %lp0_next = getelementptr i8, ptr addrspace(1) %p_next, i32 %li0_next
  %lp1_next = getelementptr i8, ptr addrspace(1) %lp0_next, i32 32
  %l0_loaded = load <4 x i32>, ptr addrspace(1) %lp0_next, align 2
  %l1_loaded = load <4 x i32>, ptr addrspace(1) %lp1_next, align 2
  %h0_next = shl i32 %h_next, 5
  %hi_next = add i32 %h0_next, %lh
  %hp_next0 = getelementptr i8, ptr addrspace(1) %p_next, i32 %hi_next
  %hp_next = getelementptr i8, ptr addrspace(1) %hp_next0, i32 128
  %hi_loaded = load <4 x i32>, ptr addrspace(1) %hp_next, align 2
  %new_sb = icmp eq i32 %g_next, 0
  br i1 %new_sb, label %load_sb, label %pf_done
load_sb:
  %d6_loaded = call float @scale(ptr addrspace(1) %p_next, i32 208)
  %sp_next = getelementptr i8, ptr addrspace(1) %p_next, i32 192
  %sc_loaded = load <4 x i32>, ptr addrspace(1) %sp_next, align 2
  br label %pf_done
pf_done:
  %d6_next_pf = phi float [%d6_cur,%prefetch],[%d6_cur,%load_half],[%d6_loaded,%load_sb]
  %sc_next_pf = phi <4 x i32> [%sc_cur,%prefetch],[%sc_cur,%load_half],[%sc_loaded,%load_sb]
  %low0_next_pf = phi <4 x i32> [%low0_cur,%prefetch],[%l0_loaded,%load_half],[%l0_loaded,%load_sb]
  %low1_next_pf = phi <4 x i32> [%low1_cur,%prefetch],[%l1_loaded,%load_half],[%l1_loaded,%load_sb]
  %high_next_pf = phi <4 x i32> [%high_cur,%prefetch],[%hi_loaded,%load_half],[%hi_loaded,%load_sb]
  br label %compute
compute:
  %nc0 = phi <8 x half> [poison,%loop],[%nc0_pf,%pf_done]
  %nc1 = phi <8 x half> [poison,%loop],[%nc1_pf,%pf_done]
  %nc2 = phi <8 x half> [poison,%loop],[%nc2_pf,%pf_done]
  %nc3 = phi <8 x half> [poison,%loop],[%nc3_pf,%pf_done]
  %d6_next = phi float [poison,%loop],[%d6_next_pf,%pf_done]
  %sc_next = phi <4 x i32> [poison,%loop],[%sc_next_pf,%pf_done]
  %low0_next = phi <4 x i32> [poison,%loop],[%low0_next_pf,%pf_done]
  %low1_next = phi <4 x i32> [poison,%loop],[%low1_next_pf,%pf_done]
  %high_next = phi <4 x i32> [poison,%loop],[%high_next_pf,%pf_done]
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %g0 = and i32 %k64, 7
  %a0 = call <16 x half> @decode_q6_half(float %d6_cur, <4 x i32> %sc_cur, <4 x i32> %low0_cur, <4 x i32> %high_cur, i32 %g0, i32 %chunk)
  %b0 = call <16 x half> @swap_half16(<16 x half> %a0)
  %step0 = call {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @wide_step_tiles(
      ptr addrspace(3) %planePtr, i32 %lane, i32 0, <16 x half> %a0, <16 x half> %b0,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %acc0, <8 x float> %acc1, <8 x float> %acc2, <8 x float> %acc3,
      <8 x float> %acc4, <8 x float> %acc5, <8 x float> %acc6, <8 x float> %acc7)
  %m0 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 0
  %m1 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 1
  %m2 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 2
  %m3 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 3
  %m4 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 4
  %m5 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 5
  %m6 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 6
  %m7 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step0, 7
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %g1 = or i32 %g0, 1
  %a1 = call <16 x half> @decode_q6_half(float %d6_cur, <4 x i32> %sc_cur, <4 x i32> %low1_cur, <4 x i32> %high_cur, i32 %g1, i32 %chunk)
  %b1 = call <16 x half> @swap_half16(<16 x half> %a1)
  %step1 = call {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} @wide_step_tiles(
      ptr addrspace(3) %planePtr, i32 %lane, i32 4, <16 x half> %a1, <16 x half> %b1,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %m0, <8 x float> %m1, <8 x float> %m2, <8 x float> %m3,
      <8 x float> %m4, <8 x float> %m5, <8 x float> %m6, <8 x float> %m7)
  %n0 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 0
  %n1 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 1
  %n2 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 2
  %n3 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 3
  %n4 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 4
  %n5 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 5
  %n6 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 6
  %n7 = extractvalue {<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>,<8 x float>} %step1, 7

  br i1 %more, label %loop, label %epilogue, !llvm.loop !82

epilogue:
  %desc_ep = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  call void @wide_store_down(
      ptr addrspace(1) %desc_ep, ptr addrspace(1) %y, i32 %bid, i32 %tid, i32 %wid, i32 %lane, i32 %parity,
      i1 %has2, i1 %has3, i1 %has4, i1 %has5, i1 %has6, i1 %has7, i1 %has8,
      <8 x float> %n0, <8 x float> %n1, <8 x float> %n2, <8 x float> %n3,
      <8 x float> %n4, <8 x float> %n5, <8 x float> %n6, <8 x float> %n7)
  ret void
}

define internal void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i1 %panel) alwaysinline {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %cp = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %count = load i32, ptr addrspace(1) %cp
  %valid = icmp ult i32 %tile, %count
  br i1 %valid, label %check, label %skip
skip:
  ret void
check:
  %descidx = mul i32 %tile, 35
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  %p5 = getelementptr i16, ptr addrspace(1) %desc, i32 72
  %s5 = load i16, ptr addrspace(1) %p5
  %ge5 = icmp ne i16 %s5, -1
  br i1 %ge5, label %upper, label %lower
upper:
  %p7 = getelementptr i16, ptr addrspace(1) %desc, i32 104
  %s7 = load i16, ptr addrspace(1) %p7
  %ge7 = icmp ne i16 %s7, -1
  br i1 %ge7, label %run8, label %run6
run8:
  call void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 8, i1 %panel)
  ret void
run6:
  call void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 6, i1 %panel)
  ret void
lower:
  %p3 = getelementptr i16, ptr addrspace(1) %desc, i32 40
  %s3 = load i16, ptr addrspace(1) %p3
  %ge3 = icmp ne i16 %s3, -1
  br i1 %ge3, label %run4, label %check2
run4:
  call void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 4, i1 %panel)
  ret void
check2:
  %p2 = getelementptr i16, ptr addrspace(1) %desc, i32 24
  %s2 = load i16, ptr addrspace(1) %p2
  %ge2 = icmp ne i16 %s2, -1
  br i1 %ge2, label %run2, label %run1
run2:
  call void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 2, i1 %panel)
  ret void
run1:
  call void @wide_pair_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 %down, i32 1, i1 %panel)
  ret void
}

define internal void @wide_dispatch_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) alwaysinline {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %cp = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %count = load i32, ptr addrspace(1) %cp
  %valid = icmp ult i32 %tile, %count
  br i1 %valid, label %check, label %skip
skip:
  ret void
check:
  %descidx = mul i32 %tile, 35
  %desc = getelementptr i64, ptr addrspace(1) %table, i32 %descidx
  %p5 = getelementptr i16, ptr addrspace(1) %desc, i32 72
  %s5 = load i16, ptr addrspace(1) %p5
  %ge5 = icmp ne i16 %s5, -1
  br i1 %ge5, label %upper, label %lower
upper:
  %p7 = getelementptr i16, ptr addrspace(1) %desc, i32 104
  %s7 = load i16, ptr addrspace(1) %p7
  %ge7 = icmp ne i16 %s7, -1
  br i1 %ge7, label %run8, label %run6
run8:
  call void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 8)
  ret void
run6:
  call void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6)
  ret void
lower:
  %p3 = getelementptr i16, ptr addrspace(1) %desc, i32 40
  %s3 = load i16, ptr addrspace(1) %p3
  %ge3 = icmp ne i16 %s3, -1
  br i1 %ge3, label %run4, label %check2
run4:
  call void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 4)
  ret void
check2:
  %p2 = getelementptr i16, ptr addrspace(1) %desc, i32 24
  %s2 = load i16, ptr addrspace(1) %p2
  %ge2 = icmp ne i16 %s2, -1
  br i1 %ge2, label %run2, label %run1
run2:
  call void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2)
  ret void
run1:
  call void @wide_down_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 1)
  ret void
}

define amdgpu_kernel void @wide_gate_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @wide_gate_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @panel_gate_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i1 false, i1 true)
  ret void
}

define amdgpu_kernel void @panel_gate_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 false, i1 true)
  ret void
}

define amdgpu_kernel void @wide_down_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_k45(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i1 true, i1 false)
  ret void
}

define amdgpu_kernel void @wide_down_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #94 {
  call void @wide_dispatch_q6(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y)
  ret void
}
attributes #93 = { "amdgpu-flat-work-group-size"="256,256" }
attributes #94 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="8,8" }
attributes #96 = { "amdgpu-flat-work-group-size"="64,64" }

; Flash-Next prefill groups the ten routed slots and one shared slot by
; expert. The slot list can be unordered: outputs scatter to the original
; positions and the final sum always follows router order.
define amdgpu_kernel void @fn_clear(ptr addrspace(1) %counts) #0 {
  %i = call i32 @feature()
  %p = getelementptr i32, ptr addrspace(1) %counts, i32 %i
  store i32 0, ptr addrspace(1) %p
  ret void
}

define amdgpu_kernel void @fn_scatter(ptr addrspace(1) %table, ptr addrspace(1) %banks, ptr addrspace(1) %counts, ptr addrspace(1) %slots, i32 %n) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %active = icmp ult i32 %lane, 11
  br i1 %active, label %put, label %done
put:
  %base = mul i32 %t, 11
  %slot = add i32 %base, %lane
  ; Slot ten always belongs to expert 512. Give it a stable position
  ; without serializing every token on the same atomic counter.
  %shared = icmp eq i32 %lane, 10
  br i1 %shared, label %fixed, label %routed
fixed:
  %start = mul i32 %n, 512
  %pos = add i32 %start, %t
  %out = getelementptr i32, ptr addrspace(1) %slots, i32 %pos
  store i32 %slot, ptr addrspace(1) %out
  %leader = icmp eq i32 %t, 0
  br i1 %leader, label %count, label %done
count:
  ; The slot pitch allows ten routed choices per token.
  %tokens = udiv i32 %n, 10
  %last = getelementptr i32, ptr addrspace(1) %counts, i32 512
  store i32 %tokens, ptr addrspace(1) %last
  br label %done
routed:
  %addr = call i64 @flash_slot_key(ptr addrspace(1) %table, i32 %slot)
  %first = load i64, ptr addrspace(1) %banks
  %sp = getelementptr i64, ptr addrspace(1) %banks, i32 1
  %stride = load i64, ptr addrspace(1) %sp
  %offset = sub i64 %addr, %first
  %index = udiv i64 %offset, %stride
  %e = trunc i64 %index to i32
  %cp = getelementptr i32, ptr addrspace(1) %counts, i32 %e
  %rank = atomicrmw add ptr addrspace(1) %cp, i32 1 monotonic
  %row = mul i32 %e, %n
  %at = add i32 %row, %rank
  %dst = getelementptr i32, ptr addrspace(1) %slots, i32 %at
  store i32 %slot, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; One wave per expert reserves a contiguous range of 64-token jobs.
define amdgpu_kernel void @fn_jobs64(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, i32 %n) #0 {
entry:
  %e = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %cp = getelementptr i32, ptr addrspace(1) %counts, i32 %e
  %count = load i32, ptr addrspace(1) %cp
  %pad = add i32 %count, 63
  %tiles = lshr i32 %pad, 6
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %alloc, label %join
alloc:
  %total = getelementptr i32, ptr addrspace(1) %counts, i32 513
  %base = atomicrmw add ptr addrspace(1) %total, i32 %tiles monotonic
  br label %join
join:
  %v = phi i32 [%base,%alloc],[0,%entry]
  %start = call i32 @llvm.amdgcn.readfirstlane(i32 %v)
  %row = mul i32 %e, %n
  br label %loop
loop:
  %i = phi i32 [%lane,%join],[%next,%store]
  %ok = icmp ult i32 %i, %tiles
  br i1 %ok, label %store, label %done
store:
  %id = add i32 %start, %i
  %p = getelementptr <2 x i32>, ptr addrspace(1) %jobs, i32 %id
  %offset = shl i32 %i, 6
  %at = add i32 %row, %offset
  %left = sub i32 %count, %offset
  %a = insertelement <2 x i32> poison, i32 %at, i32 0
  %b = insertelement <2 x i32> %a, i32 %left, i32 1
  store <2 x i32> %b, ptr addrspace(1) %p, align 8
  %next = add i32 %i, 32
  br label %loop
done:
  ret void
}

define internal <16 x half> @fn_values(ptr addrspace(1) %row, i32 %k, i32 %kind) alwaysinline {
  %group = lshr i32 %k, 1
  %side = and i32 %k, 1
  switch i32 %kind, label %qk [i32 7, label %q51 i32 8, label %q8]
qk:
  %five = icmp eq i32 %kind, 13
  %bs = select i1 %five, i32 176, i32 144
  %g = call {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %row, i32 %group, i32 %bs, i1 %five, i32 %side)
  %codes = extractvalue {<8 x i32>, float, float} %g, 0
  %ds = extractvalue {<8 x i32>, float, float} %g, 1
  %bias = extractvalue {<8 x i32>, float, float} %g, 2
  %s = fptrunc float %ds to half
  %o = fptrunc float %bias to half
  %lo = shufflevector <8 x i32> %codes, <8 x i32> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %a = call <16 x half> @pair_codes(<4 x i32> %lo, half %s, half %o)
  ret <16 x half> %a
q51:
  %bo = mul i32 %group, 24
  %p = getelementptr i8, ptr addrspace(1) %row, i32 %bo
  %d = load half, ptr addrspace(1) %p
  %mp = getelementptr half, ptr addrspace(1) %p, i32 1
  %m = load half, ptr addrspace(1) %mp
  %neg = fneg half %m
  %hp = getelementptr i16, ptr addrspace(1) %p, i32 2
  %hp2 = getelementptr i16, ptr addrspace(1) %hp, i32 %side
  %mask = load i16, ptr addrspace(1) %hp2
  %high = bitcast i16 %mask to <16 x i1>
  %msb = select <16 x i1> %high, <16 x i8> <i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16,i8 16>, <16 x i8> zeroinitializer
  %hi = bitcast <16 x i8> %msb to <4 x i32>
  %qp = getelementptr i8, ptr addrspace(1) %p, i32 8
  %raw = load <4 x i32>, ptr addrspace(1) %qp, align 8
  %shift = shl i32 %side, 2
  %sv = insertelement <4 x i32> poison, i32 %shift, i32 0
  %sh = shufflevector <4 x i32> %sv, <4 x i32> poison, <4 x i32> zeroinitializer
  %bits = lshr <4 x i32> %raw, %sh
  %low = and <4 x i32> %bits, <i32 252645135,i32 252645135,i32 252645135,i32 252645135>
  %full = or <4 x i32> %low, %hi
  %b = call <16 x half> @pair_codes(<4 x i32> %full, half %d, half %neg)
  ret <16 x half> %b
q8:
  %off = mul i32 %group, 34
  %w = getelementptr i8, ptr addrspace(1) %row, i32 %off
  %scale = load half, ptr addrspace(1) %w
  %start = getelementptr i8, ptr addrspace(1) %w, i32 2
  %src = getelementptr <16 x i8>, ptr addrspace(1) %start, i32 %side
  %bytes = load <16 x i8>, ptr addrspace(1) %src, align 2
  ; unpack_q8 expects unsigned codes centered at 128.
  %biased = xor <16 x i8> %bytes, <i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128,i8 -128>
  %dec = call <16 x half> @unpack_q8(<16 x i8> %biased)
  %v = insertelement <16 x half> poison, half %scale, i32 0
  %sc = shufflevector <16 x half> %v, <16 x half> poison, <16 x i32> zeroinitializer
  %c = fmul <16 x half> %dec, %sc
  ret <16 x half> %c
}

declare i32 @llvm.amdgcn.readfirstlane(i32)

; Gather pair_input vectors once in [job, K/32, slot, 32] order.
; Each wave fills half a job. Pad inactive slots with the first valid
; input so the matrix kernels can read full tiles without masking.
define amdgpu_kernel void @fn_pack_jobs(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
entry:
  %job = call i32 @llvm.amdgcn.workgroup.id.y()
  %total = getelementptr i32, ptr addrspace(1) %counts, i32 513
  %num = load i32, ptr addrspace(1) %total
  %ok = icmp ult i32 %job, %num
  br i1 %ok, label %active, label %done
active:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.x()
  %part = and i32 %b, 1
  %base = shl i32 %part, 5
  %l = add i32 %lane, %base
  %dp = getelementptr <2 x i32>, ptr addrspace(1) %jobs, i32 %job
  %desc = load <2 x i32>, ptr addrspace(1) %dp, align 8
  %start = extractelement <2 x i32> %desc, i32 0
  %left = extractelement <2 x i32> %desc, i32 1
  %valid = icmp ult i32 %l, %left
  %off = select i1 %valid, i32 %l, i32 0
  %i = add i32 %start, %off
  %sp = getelementptr i32, ptr addrspace(1) %slots, i32 %i
  %slot = load i32, ptr addrspace(1) %sp
  %tok = udiv i32 %slot, 11
  %ib = mul i32 %tok, 80
  %k = lshr i32 %b, 1
  %input = add i32 %ib, %k
  %ob = mul i32 %job, 80
  %offk = add i32 %ob, %k
  %oi = shl i32 %offk, 6
  %dst = add i32 %oi, %l
  %xp = getelementptr <32 x half>, ptr addrspace(1) %x, i32 %input
  %yp = getelementptr <32 x half>, ptr addrspace(1) %y, i32 %dst
  %v = load <32 x half>, ptr addrspace(1) %xp, align 16
  store <32 x half> %v, ptr addrspace(1) %yp, align 16
  br label %done
done:
  ret void
}

; One wave multiplies 16 weight rows by up to four tiles of 16 inputs.
; Unused lanes load the first valid slot and skip their output stores.
define internal void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %kind, i1 %down, i1 %panel) alwaysinline {
entry:
  %job = call i32 @llvm.amdgcn.workgroup.id.y()
  %total = getelementptr i32, ptr addrspace(1) %counts, i32 513
  %num = load i32, ptr addrspace(1) %total
  %ok = icmp ult i32 %job, %num
  br i1 %ok, label %active, label %done
active:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %side = lshr i32 %lane, 4
  %l = and i32 %lane, 15
  %dp = getelementptr <2 x i32>, ptr addrspace(1) %jobs, i32 %job
  %desc = load <2 x i32>, ptr addrspace(1) %dp, align 8
  %start = extractelement <2 x i32> %desc, i32 0
  %left = extractelement <2 x i32> %desc, i32 1
  %valid = icmp ult i32 %l, %left
  %off = select i1 %valid, i32 %l, i32 0
  %i = add i32 %start, %off
  %sp = getelementptr i32, ptr addrspace(1) %slots, i32 %i
  %slot = load i32, ptr addrspace(1) %sp
  %l2 = add i32 %l, 16
  %valid2 = icmp ult i32 %l2, %left
  %off2 = select i1 %valid2, i32 %l2, i32 0
  %i2 = add i32 %start, %off2
  %sp2 = getelementptr i32, ptr addrspace(1) %slots, i32 %i2
  %slot2 = load i32, ptr addrspace(1) %sp2
  %l3 = add i32 %l, 32
  %valid3 = icmp ult i32 %l3, %left
  %off3 = select i1 %valid3, i32 %l3, i32 0
  %i3 = add i32 %start, %off3
  %sp3 = getelementptr i32, ptr addrspace(1) %slots, i32 %i3
  %slot3 = load i32, ptr addrspace(1) %sp3
  %l4 = add i32 %l, 48
  %valid4 = icmp ult i32 %l4, %left
  %off4 = select i1 %valid4, i32 %l4, i32 0
  %i4 = add i32 %start, %off4
  %sp4 = getelementptr i32, ptr addrspace(1) %slots, i32 %i4
  %slot4 = load i32, ptr addrspace(1) %sp4
  %leader = call i32 @llvm.amdgcn.readfirstlane(i32 %slot)
  %which = urem i32 %leader, 11
  %shared = icmp eq i32 %which, 10
  %addr = call i64 @flash_slot_key(ptr addrspace(1) %table, i32 %leader)
  %base = inttoptr i64 %addr to ptr addrspace(1)
  %block = call i32 @llvm.amdgcn.workgroup.id.x()
  %mb = shl i32 %block, 4
  %row = add i32 %mb, %l
  %bs = select i1 %down, i32 680, i32 2720
  %five = icmp eq i32 %kind, 13
  %gs = select i1 %five, i32 1760, i32 1440
  %ds = select i1 %down, i32 480, i32 %gs
  %q8 = icmp eq i32 %kind, 8
  %plain = or i1 %shared, %q8
  %stride = select i1 %plain, i32 %bs, i32 %ds
  %byte = mul i32 %row, %stride
  %w = getelementptr i8, ptr addrspace(1) %base, i32 %byte
  %token = udiv i32 %slot, 11
  %input = select i1 %down, i32 %slot, i32 %token
  %end = select i1 %down, i32 40, i32 160
  ; A panel contains 64 consecutive 32-column inputs per K step.
  %span = shl i32 %end, 6
  %baseJ = mul i32 %job, %span
  %step = select i1 %panel, i32 6, i32 0
  %direct = mul i32 %input, %end
  %laneOffset = shl i32 %l, 1
  %panelIndex = add i32 %baseJ, %laneOffset
  %index = select i1 %panel, i32 %panelIndex, i32 %direct
  %in = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %index
  %token2 = udiv i32 %slot2, 11
  %input2 = select i1 %down, i32 %slot2, i32 %token2
  %direct2 = mul i32 %input2, %end
  %laneOffset2 = shl i32 %l2, 1
  %panelIndex2 = add i32 %baseJ, %laneOffset2
  %index2 = select i1 %panel, i32 %panelIndex2, i32 %direct2
  %in2 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %index2
  %token3 = udiv i32 %slot3, 11
  %input3 = select i1 %down, i32 %slot3, i32 %token3
  %direct3 = mul i32 %input3, %end
  %laneOffset3 = shl i32 %l3, 1
  %panelIndex3 = add i32 %baseJ, %laneOffset3
  %index3 = select i1 %panel, i32 %panelIndex3, i32 %direct3
  %in3 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %index3
  %token4 = udiv i32 %slot4, 11
  %input4 = select i1 %down, i32 %slot4, i32 %token4
  %direct4 = mul i32 %input4, %end
  %laneOffset4 = shl i32 %l4, 1
  %panelIndex4 = add i32 %baseJ, %laneOffset4
  %index4 = select i1 %panel, i32 %panelIndex4, i32 %direct4
  %in4 = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %index4
  br label %loop
loop:
  %k = phi i32 [0,%active],[%next,%mac]
  %acc = phi <8 x float> [zeroinitializer,%active],[%sum,%mac]
  %acc2 = phi <8 x float> [zeroinitializer,%active],[%sum2,%mac]
  %acc3 = phi <8 x float> [zeroinitializer,%active],[%sum3,%mac]
  %acc4 = phi <8 x float> [zeroinitializer,%active],[%sum4,%mac]
  %offsetK = shl i32 %k, %step
  %xp2 = getelementptr <16 x half>, ptr addrspace(1) %in2, i32 %offsetK
  %xp3 = getelementptr <16 x half>, ptr addrspace(1) %xp2, i32 1
  %v2 = load <16 x half>, ptr addrspace(1) %xp2, align 16
  %v3 = load <16 x half>, ptr addrspace(1) %xp3, align 16
  %xp4 = getelementptr <16 x half>, ptr addrspace(1) %in3, i32 %offsetK
  %xp5 = getelementptr <16 x half>, ptr addrspace(1) %xp4, i32 1
  %v4 = load <16 x half>, ptr addrspace(1) %xp4, align 16
  %v5 = load <16 x half>, ptr addrspace(1) %xp5, align 16
  %xp6 = getelementptr <16 x half>, ptr addrspace(1) %in4, i32 %offsetK
  %xp7 = getelementptr <16 x half>, ptr addrspace(1) %xp6, i32 1
  %v6 = load <16 x half>, ptr addrspace(1) %xp6, align 16
  %v7 = load <16 x half>, ptr addrspace(1) %xp7, align 16
  %xp = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %offsetK
  %xp1 = getelementptr <16 x half>, ptr addrspace(1) %xp, i32 1
  %v = load <16 x half>, ptr addrspace(1) %xp, align 16
  %v1 = load <16 x half>, ptr addrspace(1) %xp1, align 16
  %chunk = add i32 %k, %side
  br i1 %plain, label %regular, label %quant
regular:
  %reg = call <16 x half> @fn_values(ptr addrspace(1) %w, i32 %chunk, i32 8)
  br label %mac
quant:
  %q = call <16 x half> @fn_values(ptr addrspace(1) %w, i32 %chunk, i32 %kind)
  br label %mac
mac:
  %a = phi <16 x half> [%q,%quant],[%reg,%regular]
  ; Half-waves unpack opposite halves of each 32-column group.
  %peer = call <16 x half> @swap_half16(<16 x half> %a)
  %lower = icmp eq i32 %side, 0
  %lo = select i1 %lower, <16 x half> %a, <16 x half> %peer
  %hi = select i1 %lower, <16 x half> %peer, <16 x half> %a
  %partial = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %lo, <16 x half> %v, <8 x float> %acc)
  %sum = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %hi, <16 x half> %v1, <8 x float> %partial)
  %partial2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %lo, <16 x half> %v2, <8 x float> %acc2)
  %sum2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %hi, <16 x half> %v3, <8 x float> %partial2)
  %partial3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %lo, <16 x half> %v4, <8 x float> %acc3)
  %sum3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %hi, <16 x half> %v5, <8 x float> %partial3)
  %partial4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %lo, <16 x half> %v6, <8 x float> %acc4)
  %sum4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %hi, <16 x half> %v7, <8 x float> %partial4)
  %next = add i32 %k, 2
  %more = icmp ult i32 %next, %end
  br i1 %more, label %loop, label %save
save:
  %rows = select i1 %down, i32 2560, i32 640
  %dst = select i1 %valid, i32 %slot, i32 65535
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %side, i32 %rows, i32 65535, i32 %dst, <8 x float> %sum)
  %dst2 = select i1 %valid2, i32 %slot2, i32 65535
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %side, i32 %rows, i32 65535, i32 %dst2, <8 x float> %sum2)
  %dst3 = select i1 %valid3, i32 %slot3, i32 65535
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %side, i32 %rows, i32 65535, i32 %dst3, <8 x float> %sum3)
  %dst4 = select i1 %valid4, i32 %slot4, i32 65535
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %side, i32 %rows, i32 65535, i32 %dst4, <8 x float> %sum4)
  br label %done
done:
  ret void
}

define amdgpu_kernel void @fn_mm_7(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 7, i1 true, i1 false)
  ret void
}

define amdgpu_kernel void @fn_mm_8(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 8, i1 true, i1 false)
  ret void
}

define amdgpu_kernel void @fn_mm_12(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 12, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @fn_mm_13(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 13, i1 false, i1 false)
  ret void
}

define amdgpu_kernel void @fn_panel_12(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 12, i1 false, i1 true)
  ret void
}

define amdgpu_kernel void @fn_panel_13(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 13, i1 false, i1 true)
  ret void
}

; Feed the grouped down projection directly in pair_input order. Keep
; activation and multiplication in FP32 until the final conversion.
define amdgpu_kernel void @fn_swiglu_pack(ptr addrspace(1) %gate, ptr addrspace(1) %up, ptr addrspace(1) %dst) #0 {
  %i = call i32 @feature()
  %v = call float @swiglu_value(ptr addrspace(1) %gate, ptr addrspace(1) %up, i32 %i)
  ; Keep the two roundings of swiglu followed by pair_input. Otherwise
  ; LLVM can contract the last FP32 multiply into v_fma_mixlo_f16.
  %rounded = call float asm "", "=v,0"(float %v)
  %h = fptrunc float %rounded to half
  %lane = and i32 %i, 3
  %swap = icmp eq i32 %lane, 1
  %swap2 = icmp eq i32 %lane, 2
  %flip = or i1 %swap, %swap2
  %mask = select i1 %flip, i32 3, i32 0
  %j = xor i32 %i, %mask
  %out = getelementptr half, ptr addrspace(1) %dst, i32 %j
  store half %h, ptr addrspace(1) %out, align 2
  ret void
}

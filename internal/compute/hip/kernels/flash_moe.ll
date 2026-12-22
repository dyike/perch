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
  %addr = call i64 @flash_slot_key(ptr addrspace(1) %table, i32 %slot)
  %first = load i64, ptr addrspace(1) %banks
  %sp = getelementptr i64, ptr addrspace(1) %banks, i32 1
  %stride = load i64, ptr addrspace(1) %sp
  %offset = sub i64 %addr, %first
  %index = udiv i64 %offset, %stride
  %id = trunc i64 %index to i32
  %shared = icmp eq i32 %lane, 10
  %e = select i1 %shared, i32 512, i32 %id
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

; One wave per expert reserves a contiguous range of 16-token jobs.
define amdgpu_kernel void @fn_jobs(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, i32 %n) #0 {
entry:
  %e = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %cp = getelementptr i32, ptr addrspace(1) %counts, i32 %e
  %count = load i32, ptr addrspace(1) %cp
  %pad = add i32 %count, 15
  %tiles = lshr i32 %pad, 4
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
  %offset = shl i32 %i, 4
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

; One wave multiplies 16 rows of one expert by up to 16 routed inputs.
define internal void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %kind, i1 %down) alwaysinline {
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
  %index = mul i32 %input, %end
  %in = getelementptr <16 x half>, ptr addrspace(1) %x, i32 %index
  br label %loop
loop:
  %k = phi i32 [0,%active],[%next,%mac]
  %acc = phi <8 x float> [zeroinitializer,%active],[%sum,%mac]
  %xp = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %k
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
  %next = add i32 %k, 2
  %more = icmp ult i32 %next, %end
  br i1 %more, label %loop, label %save
save:
  %rows = select i1 %down, i32 2560, i32 640
  %dst = select i1 %valid, i32 %slot, i32 65535
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %side, i32 %rows, i32 65535, i32 %dst, <8 x float> %sum)
  br label %done
done:
  ret void
}

define amdgpu_kernel void @fn_mm_7(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 7, i1 true)
  ret void
}

define amdgpu_kernel void @fn_mm_8(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 8, i1 true)
  ret void
}

define amdgpu_kernel void @fn_mm_12(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 12, i1 false)
  ret void
}

define amdgpu_kernel void @fn_mm_13(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y) #0 {
  call void @fn_mm(ptr addrspace(1) %counts, ptr addrspace(1) %jobs, ptr addrspace(1) %slots, ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 13, i1 false)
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

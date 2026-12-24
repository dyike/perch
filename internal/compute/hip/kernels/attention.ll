; Online causal attention. Each wave handles one to three heads at one position.
; Keep eight value channels per lane. No attention matrix is materialized.
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)
declare <8 x float> @llvm.exp2.v8f32(<8 x float>)

define internal <8 x float> @broadcast8(float %v) alwaysinline {
  %x = insertelement <8 x float> poison, float %v, i32 0
  %y = shufflevector <8 x float> %x, <8 x float> poison, <8 x i32> zeroinitializer
  ret <8 x float> %y
}

define amdgpu_kernel void @causal_heads(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i1 false, i1 false, i1 false, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @decode_causal_heads(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, ptr addrspace(1) %control) #0 {
  %pp = getelementptr i32, ptr addrspace(1) %control, i32 3
  %past = load i32, ptr addrspace(1) %pp
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i1 false, i1 false, i1 false, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @sparse_heads(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 false, i1 false, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @sparse_heads_f16(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 false, i1 true, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @paired_heads(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #60 {
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 true, i1 false, i1 false, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @paired_heads_f16(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #60 {
  call void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 true, i1 false, i1 true, i32 16, i32 8, i32 64)
  ret void
}

; The two heads share K and V, but each keeps its own online softmax.
define internal {float, float, <8 x float>} @attention_step(<8 x float> %q, <8 x float> %k, <8 x float> %v, i32 %lane, float %peak, float %z, <8 x float> %acc) alwaysinline {
  %products = fmul <8 x float> %q, %k
  %part = call reassoc float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %products)
  %s16 = call float @add_peer(float %part, i32 %lane, i32 16)
  %s8 = call float @add_peer(float %s16, i32 %lane, i32 8)
  %s4 = call float @add_peer(float %s8, i32 %lane, i32 4)
  %s2 = call float @add_peer(float %s4, i32 %lane, i32 2)
  %score = call float @add_peer(float %s2, i32 %lane, i32 1)
  ; Scale by log2(e) / sqrt(256), keeping the running maximum in base 2.
  %logit = fmul float %score, 0x3FB7154760000000
  %high = call float @llvm.maxnum.f32(float %peak, float %logit)
  %old = fsub float %peak, %high
  %new = fsub float %logit, %high
  %a = call float @llvm.exp2.f32(float %old)
  %b = call float @llvm.exp2.f32(float %new)
  %za = fmul contract float %z, %a
  %den = fadd contract float %za, %b
  %aa = call <8 x float> @broadcast8(float %a)
  %bb = call <8 x float> @broadcast8(float %b)
  %prev = fmul <8 x float> %acc, %aa
  %term = fmul contract <8 x float> %v, %bb
  %sum = fadd contract <8 x float> %prev, %term
  %r0 = insertvalue {float, float, <8 x float>} poison, float %high, 0
  %r1 = insertvalue {float, float, <8 x float>} %r0, float %den, 1
  %r2 = insertvalue {float, float, <8 x float>} %r1, <8 x float> %sum, 2
  ret {float, float, <8 x float>} %r2
}

define internal void @attention_store(ptr addrspace(1) %out, i32 %r, i32 %lane, <8 x float> %gate, float %den, <8 x float> %sum) alwaysinline {
  %neg = fmul <8 x float> %gate, splat (float 0xBFF7154760000000)
  %e = call <8 x float> @llvm.exp2.v8f32(<8 x float> %neg)
  %div = fadd <8 x float> %e, splat (float 1.0)
  %inv = fdiv float 1.0, %den
  %norm = call <8 x float> @broadcast8(float %inv)
  %y = fmul <8 x float> %sum, %norm
  %result = fdiv <8 x float> %y, %div
  %ob = shl i32 %r, 5
  %oi = add i32 %ob, %lane
  %dst = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %oi
  store <8 x float> %result, ptr addrspace(1) %dst, align 16
  ret void
}

define internal void @causal_heads_impl(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 %pair, i1 %split, i1 %halfKV, i32 %nq, i32 %ratio, i32 %stride) alwaysinline {
entry:
  %raw = call i32 @llvm.amdgcn.workgroup.id.x()
  %segment = and i32 %raw, 15
  %headID = lshr i32 %raw, 4
  %group = select i1 %split, i32 %headID, i32 %raw
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %tid, 31
  %wave = lshr i32 %tid, 5
  %basehead = shl i32 %group, 3
  %offsethead = shl i32 %wave, 1
  %paired = add i32 %basehead, %offsethead
  %r = select i1 %pair, i32 %paired, i32 %group
  %neighbor = add i32 %r, 1
  %other = select i1 %pair, i32 %neighbor, i32 %r
  %t = udiv i32 %r, %nq
  %last = add i32 %past, %t
  %indexed = icmp ne ptr addrspace(1) %list, null
  %visible = add i32 %last, 1
  %complete = lshr i32 %visible, 2
  %tail = and i32 %visible, 3
  %large = icmp ugt i32 %complete, 512
  %compact = and i1 %indexed, %large
  %end = add i32 %tail, 2047
  %limit = select i1 %compact, i32 %end, i32 %last
  %rowbase = mul i32 %t, 513
  %blocks = getelementptr i32, ptr addrspace(1) %list, i32 %rowbase
  %head = urem i32 %r, %nq
  %kv = udiv i32 %head, %ratio
  %base = shl i32 %kv, 5
  %idx = add i32 %base, %lane
  %qb = shl i32 %r, 6
  %qi = add i32 %qb, %lane
  %qp = getelementptr <8 x float>, ptr addrspace(1) %queries, i32 %qi
  %gp = getelementptr <8 x float>, ptr addrspace(1) %qp, i32 32
  %q = load <8 x float>, ptr addrspace(1) %qp, align 16
  %gate = load <8 x float>, ptr addrspace(1) %gp, align 16
  %qbB = shl i32 %other, 6
  %qiB = add i32 %qbB, %lane
  %qpB = getelementptr <8 x float>, ptr addrspace(1) %queries, i32 %qiB
  %gpB = getelementptr <8 x float>, ptr addrspace(1) %qpB, i32 32
  %qB = load <8 x float>, ptr addrspace(1) %qpB, align 16
  %gateB = load <8 x float>, ptr addrspace(1) %gpB, align 16
  ; Split the logical key list, including unpooled trailing keys.
  %length = add i32 %limit, 1
  %product = mul i32 %length, %segment
  %begin = lshr i32 %product, 4
  %bound = add i32 %product, %length
  %stop = lshr i32 %bound, 4
  %from = select i1 %split, i32 %begin, i32 0
  %until = select i1 %split, i32 %stop, i32 %length
  br label %step
step:
  %j = phi i32 [%from,%entry],[%next,%attend]
  %peak = phi float [0xFFF0000000000000,%entry],[%high,%attend]
  %z = phi float [0.0,%entry],[%den,%attend]
  %acc = phi <8 x float> [zeroinitializer,%entry],[%sum,%attend]
  %peakB = phi float [0xFFF0000000000000,%entry],[%highB,%attend]
  %zB = phi float [0.0,%entry],[%denB,%attend]
  %accB = phi <8 x float> [zeroinitializer,%entry],[%sumB,%attend]
  br i1 %compact, label %lookup, label %attend
lookup:
  %block = lshr i32 %j, 2
  %item = getelementptr i32, ptr addrspace(1) %blocks, i32 %block
  %which = load i32, ptr addrspace(1) %item
  %first = shl i32 %which, 2
  %within = and i32 %j, 3
  %selected = add i32 %first, %within
  br label %attend
attend:
  %position = phi i32 [%selected,%lookup],[%j,%step]
  %offset = mul i32 %position, %stride
  %ki = add i32 %offset, %idx
  %k = call <8 x float> @load_kv(ptr addrspace(1) %keys, i32 %ki, i1 %halfKV)
  %v = call <8 x float> @load_kv(ptr addrspace(1) %values, i32 %ki, i1 %halfKV)
  %result = call {float, float, <8 x float>} @attention_step(<8 x float> %q, <8 x float> %k, <8 x float> %v, i32 %lane, float %peak, float %z, <8 x float> %acc)
  %high = extractvalue {float, float, <8 x float>} %result, 0
  %den = extractvalue {float, float, <8 x float>} %result, 1
  %sum = extractvalue {float, float, <8 x float>} %result, 2
  %resultB = call {float, float, <8 x float>} @attention_step(<8 x float> %qB, <8 x float> %k, <8 x float> %v, i32 %lane, float %peakB, float %zB, <8 x float> %accB)
  %highB = extractvalue {float, float, <8 x float>} %resultB, 0
  %denB = extractvalue {float, float, <8 x float>} %resultB, 1
  %sumB = extractvalue {float, float, <8 x float>} %resultB, 2
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, %until
  br i1 %more, label %step, label %write
write:
  br i1 %split, label %partial, label %single
partial:
  ; 256 floats followed by peak and denominator, padded to 32 bytes.
  %start = mul i32 %raw, 33
  %loc = add i32 %start, %lane
  %vec = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %loc
  store <8 x float> %sum, ptr addrspace(1) %vec, align 16
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %stats, label %done
stats:
  %mp = getelementptr float, ptr addrspace(1) %vec, i32 256
  %zp = getelementptr float, ptr addrspace(1) %mp, i32 1
  store float %high, ptr addrspace(1) %mp
  store float %den, ptr addrspace(1) %zp
  br label %done
single:
  call void @attention_store(ptr addrspace(1) %out, i32 %r, i32 %lane, <8 x float> %gate, float %den, <8 x float> %sum)
  br i1 %pair, label %write_other, label %done
write_other:
  call void @attention_store(ptr addrspace(1) %out, i32 %other, i32 %lane, <8 x float> %gateB, float %denB, <8 x float> %sumB)
  br label %done
done:
  ret void
}

; One wave normalizes a 256-channel head. Only channels 0..63 rotate.
; Query rows are interleaved with gate rows, keys are contiguous.

define amdgpu_kernel void @verify_attention(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %scratch, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %scratch, i32 %past, ptr addrspace(1) %list, i1 false, i1 true, i1 false, i32 16, i32 8, i32 64)
  ret void
}

define amdgpu_kernel void @verify_attention_f16(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %scratch, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %scratch, i32 %past, ptr addrspace(1) %list, i1 false, i1 true, i1 true, i32 16, i32 8, i32 64)
  ret void
}

; Merge partial softmaxes at a common maximum, then apply the gate once.
define amdgpu_kernel void @merge_attention(ptr addrspace(1) %q, ptr addrspace(1) %scratch, ptr addrspace(1) %out) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %base = mul i32 %r, 528
  %first = getelementptr <8 x float>, ptr addrspace(1) %scratch, i32 %base
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %peak = phi float [0xFFF0000000000000,%entry],[%high,%loop]
  %z = phi float [0.0,%entry],[%den,%loop]
  %acc = phi <8 x float> [zeroinitializer,%entry],[%sum,%loop]
  %offset = mul i32 %j, 33
  %part = getelementptr <8 x float>, ptr addrspace(1) %first, i32 %offset
  %vp = getelementptr <8 x float>, ptr addrspace(1) %part, i32 %lane
  %mp = getelementptr float, ptr addrspace(1) %part, i32 256
  %zp = getelementptr float, ptr addrspace(1) %part, i32 257
  %v = load <8 x float>, ptr addrspace(1) %vp, align 16
  %m = load float, ptr addrspace(1) %mp
  %d = load float, ptr addrspace(1) %zp
  %high = call float @llvm.maxnum.f32(float %peak, float %m)
  %old = fsub float %peak, %high
  %new = fsub float %m, %high
  %a = call float @llvm.exp2.f32(float %old)
  %b = call float @llvm.exp2.f32(float %new)
  %za = fmul contract float %z, %a
  %zb = fmul contract float %d, %b
  %den = fadd contract float %za, %zb
  %aa = call <8 x float> @broadcast8(float %a)
  %bb = call <8 x float> @broadcast8(float %b)
  %prev = fmul <8 x float> %acc, %aa
  %term = fmul contract <8 x float> %v, %bb
  %sum = fadd contract <8 x float> %prev, %term
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %loop, label %write, !llvm.loop !4
write:
  %qb = shl i32 %r, 6
  %qi = add i32 %qb, %lane
  %gi = add i32 %qi, 32
  %gp = getelementptr <8 x float>, ptr addrspace(1) %q, i32 %gi
  %gate = load <8 x float>, ptr addrspace(1) %gp, align 16
  call void @attention_store(ptr addrspace(1) %out, i32 %r, i32 %lane, <8 x float> %gate, float %den, <8 x float> %sum)
  ret void
}

define amdgpu_kernel void @rotate_heads(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles) #0 {
  ; Draft catch-up appends only keys and values. Skip query waves.
  %head = call i32 @llvm.amdgcn.workgroup.id.x()
  %query = icmp ult i32 %head, 16
  %kvonly = icmp eq ptr addrspace(1) %q, null
  %skip = and i1 %query, %kvonly
  br i1 %skip, label %end, label %rotate
rotate:
  call void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 16, i32 8192, i32 512)
  br label %end
end:
  ret void
}

define amdgpu_kernel void @decode_rotate_heads(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, ptr addrspace(1) %control) #0 {
  %pp = getelementptr i32, ptr addrspace(1) %control, i32 3
  %past = load i32, ptr addrspace(1) %pp
  %offset = shl i32 %past, 6
  %row = getelementptr float, ptr addrspace(1) %angles, i32 %offset
  call void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %row, i32 16, i32 8192, i32 512)
  ret void
}

define internal void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 %nq, i32 %qpitch, i32 %kpitch) alwaysinline {
entry:
  %h = call i32 @llvm.amdgcn.workgroup.id.x()
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %isq = icmp ult i32 %h, %nq
  %base = select i1 %isq, ptr addrspace(1) %q, ptr addrspace(1) %k
  %tq = mul i32 %t, %qpitch
  %tk = mul i32 %t, %kpitch
  %hq = shl i32 %h, 9
  %hk0 = sub i32 %h, %nq
  %hk = shl i32 %hk0, 8
  %qo = add i32 %tq, %hq
  %ko = add i32 %tk, %hk
  %offset = select i1 %isq, i32 %qo, i32 %ko
  %idx = add i32 %offset, %lane
  %v = getelementptr float, ptr addrspace(1) %base, i32 %idx
  %wo = select i1 %isq, i32 0, i32 256
  %wi = add i32 %wo, %lane
  %wp = getelementptr float, ptr addrspace(1) %w, i32 %wi
  %p0 = getelementptr float, ptr addrspace(1) %v, i32 0
  %p1 = getelementptr float, ptr addrspace(1) %v, i32 32
  %p2 = getelementptr float, ptr addrspace(1) %v, i32 64
  %p3 = getelementptr float, ptr addrspace(1) %v, i32 96
  %p4 = getelementptr float, ptr addrspace(1) %v, i32 128
  %p5 = getelementptr float, ptr addrspace(1) %v, i32 160
  %p6 = getelementptr float, ptr addrspace(1) %v, i32 192
  %p7 = getelementptr float, ptr addrspace(1) %v, i32 224
  %x0 = load float, ptr addrspace(1) %p0, align 4
  %x1 = load float, ptr addrspace(1) %p1, align 4
  %x2 = load float, ptr addrspace(1) %p2, align 4
  %x3 = load float, ptr addrspace(1) %p3, align 4
  %x4 = load float, ptr addrspace(1) %p4, align 4
  %x5 = load float, ptr addrspace(1) %p5, align 4
  %x6 = load float, ptr addrspace(1) %p6, align 4
  %x7 = load float, ptr addrspace(1) %p7, align 4
  %d0 = fpext float %x0 to double
  %sq0 = fmul double %d0, %d0
  %d1 = fpext float %x1 to double
  %sq1 = fmul double %d1, %d1
  %sum1 = fadd double %sq0, %sq1
  %d2 = fpext float %x2 to double
  %sq2 = fmul double %d2, %d2
  %sum2 = fadd double %sum1, %sq2
  %d3 = fpext float %x3 to double
  %sq3 = fmul double %d3, %d3
  %sum3 = fadd double %sum2, %sq3
  %d4 = fpext float %x4 to double
  %sq4 = fmul double %d4, %d4
  %sum4 = fadd double %sum3, %sq4
  %d5 = fpext float %x5 to double
  %sq5 = fmul double %d5, %d5
  %sum5 = fadd double %sum4, %sq5
  %d6 = fpext float %x6 to double
  %sq6 = fmul double %d6, %d6
  %sum6 = fadd double %sum5, %sq6
  %d7 = fpext float %x7 to double
  %sq7 = fmul double %d7, %d7
  %sum = fadd double %sum6, %sq7
  %s16 = call double @peer64(double %sum, i32 %lane, i32 16)
  %s8 = call double @peer64(double %s16, i32 %lane, i32 8)
  %s4 = call double @peer64(double %s8, i32 %lane, i32 4)
  %s2 = call double @peer64(double %s4, i32 %lane, i32 2)
  %s1 = call double @peer64(double %s2, i32 %lane, i32 1)
  %s = fptrunc double %s1 to float
  %avg = fmul float %s, 0.00390625
  %eps = fadd float %avg, 0x3EB0C6F7A0000000
  %wide = fpext float %eps to double
  %root = call double @llvm.sqrt.f64(double %wide)
  %inv = fdiv double 1.0, %root
  %scale = fptrunc double %inv to float
  %tb = shl i32 %t, 6
  %ai = add i32 %tb, %lane
  %sp = getelementptr float, ptr addrspace(1) %angles, i32 %ai
  %cp = getelementptr float, ptr addrspace(1) %sp, i32 32
  %sn = load float, ptr addrspace(1) %sp, align 4
  %cs = load float, ptr addrspace(1) %cp, align 4
  %wp0 = getelementptr float, ptr addrspace(1) %wp, i32 0
  %wp1 = getelementptr float, ptr addrspace(1) %wp, i32 32
  %wp2 = getelementptr float, ptr addrspace(1) %wp, i32 64
  %wp3 = getelementptr float, ptr addrspace(1) %wp, i32 96
  %wp4 = getelementptr float, ptr addrspace(1) %wp, i32 128
  %wp5 = getelementptr float, ptr addrspace(1) %wp, i32 160
  %wp6 = getelementptr float, ptr addrspace(1) %wp, i32 192
  %wp7 = getelementptr float, ptr addrspace(1) %wp, i32 224
  %w0 = load float, ptr addrspace(1) %wp0, align 4
  %w1 = load float, ptr addrspace(1) %wp1, align 4
  %w2 = load float, ptr addrspace(1) %wp2, align 4
  %w3 = load float, ptr addrspace(1) %wp3, align 4
  %w4 = load float, ptr addrspace(1) %wp4, align 4
  %w5 = load float, ptr addrspace(1) %wp5, align 4
  %w6 = load float, ptr addrspace(1) %wp6, align 4
  %w7 = load float, ptr addrspace(1) %wp7, align 4
  %ax0 = fmul float %x0, %scale
  %bx0 = fmul float %x1, %scale
  %a0 = fmul float %ax0, %w0
  %b0 = fmul float %bx0, %w1
  %ac = fmul float %a0, %cs
  %bc = fmul float %b0, %cs
  %as = fmul float %a0, %sn
  %bs = fmul float %b0, %sn
  %ra = fsub float %ac, %bs
  %rb = fadd float %as, %bc
  store float %ra, ptr addrspace(1) %p0, align 4
  store float %rb, ptr addrspace(1) %p1, align 4
  %ax2 = fmul float %x2, %scale
  %y2 = fmul float %ax2, %w2
  store float %y2, ptr addrspace(1) %p2, align 4
  %ax3 = fmul float %x3, %scale
  %y3 = fmul float %ax3, %w3
  store float %y3, ptr addrspace(1) %p3, align 4
  %ax4 = fmul float %x4, %scale
  %y4 = fmul float %ax4, %w4
  store float %y4, ptr addrspace(1) %p4, align 4
  %ax5 = fmul float %x5, %scale
  %y5 = fmul float %ax5, %w5
  store float %y5, ptr addrspace(1) %p5, align 4
  %ax6 = fmul float %x6, %scale
  %y6 = fmul float %ax6, %w6
  store float %y6, ptr addrspace(1) %p6, align 4
  %ax7 = fmul float %x7, %scale
  %y7 = fmul float %ax7, %w7
  store float %y7, ptr addrspace(1) %p7, align 4
  ret void
}

define internal <8 x float> @load_kv(ptr addrspace(1) %src, i32 %idx, i1 %compact) alwaysinline {
  br i1 %compact, label %small, label %large
small:
  %h = getelementptr <8 x half>, ptr addrspace(1) %src, i32 %idx
  %a = load <8 x half>, ptr addrspace(1) %h, align 16
  %v = fpext <8 x half> %a to <8 x float>
  ret <8 x float> %v
large:
  %p = getelementptr <8 x float>, ptr addrspace(1) %src, i32 %idx
  %b = load <8 x float>, ptr addrspace(1) %p, align 16
  ret <8 x float> %b
}

define amdgpu_kernel void @store_kv_f16(ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %keys, ptr addrspace(1) %values) #0 {
  %i = call i32 @feature()
  %a = getelementptr <8 x float>, ptr addrspace(1) %k, i32 %i
  %b = getelementptr <8 x float>, ptr addrspace(1) %v, i32 %i
  %x = load <8 x float>, ptr addrspace(1) %a, align 16
  %y = load <8 x float>, ptr addrspace(1) %b, align 16
  %hx = fptrunc <8 x float> %x to <8 x half>
  %hy = fptrunc <8 x float> %y to <8 x half>
  %dstk = getelementptr <8 x half>, ptr addrspace(1) %keys, i32 %i
  %dstv = getelementptr <8 x half>, ptr addrspace(1) %values, i32 %i
  store <8 x half> %hx, ptr addrspace(1) %dstk, align 16
  store <8 x half> %hy, ptr addrspace(1) %dstv, align 16
  ret void
}

; Dense 27B uses 24 gated queries and four FP16 KV heads per row.
define amdgpu_kernel void @heads27(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i1 false, i1 false, i1 true, i32 24, i32 6, i32 128)
  ret void
}

define amdgpu_kernel void @split27(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) null, i1 false, i1 true, i1 true, i32 24, i32 6, i32 128)
  ret void
}

define amdgpu_kernel void @rotate27(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles) #0 {
  call void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 24, i32 12288, i32 1024)
  ret void
}

; MTP needs every key but no query from the preceding prompt positions.
define amdgpu_kernel void @rotate27_keys(ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles) #0 {
  call void @rotate_heads_impl(ptr addrspace(1) null, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 0, i32 0, i32 1024)
  ret void
}

; The grid groups all queries for one (KV head, history segment) together.
; Each wave serves three consecutive query heads. They share their FP16
; K/V loads, while keeping independent FP32 online softmax state.
; The existing merge kernel consumes 16 partials of 33 float8s per head.
define amdgpu_kernel void @split27_trio(ptr addrspace(1) %queries, ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %out, i32 %past) #0 {
entry:
  %x = call i32 @llvm.amdgcn.workgroup.id.x()
  %y = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %tok = udiv i32 %x, 2
  %part = urem i32 %x, 2
  %sub = mul i32 %part, 3
  ; Adjacent groups read the four KV heads of the same history segment.
  %kv = and i32 %y, 3
  %seg = lshr i32 %y, 2
  %key = shl i32 %kv, 5
  %idx = add i32 %key, %lane
  %first = mul i32 %kv, 6
  %row = mul i32 %tok, 24
  %r = add i32 %row, %first
  %head = add i32 %r, %sub
  %last = add i32 %past, %tok
  %length = add i32 %last, 1
  %product = mul i32 %length, %seg
  %begin = lshr i32 %product, 4
  %bound = add i32 %product, %length
  %stop = lshr i32 %bound, 4
  %qb = shl i32 %head, 6
  %qi = add i32 %qb, %lane
  %qp = getelementptr <8 x float>, ptr addrspace(1) %queries, i32 %qi
  %src0 = getelementptr <8 x float>, ptr addrspace(1) %qp, i32 0
  %q0 = load <8 x float>, ptr addrspace(1) %src0, align 16
  %src1 = getelementptr <8 x float>, ptr addrspace(1) %qp, i32 64
  %q1 = load <8 x float>, ptr addrspace(1) %src1, align 16
  %src2 = getelementptr <8 x float>, ptr addrspace(1) %qp, i32 128
  %q2 = load <8 x float>, ptr addrspace(1) %src2, align 16
  br label %step
step:
  %j = phi i32 [%begin,%entry],[%next,%step]
  %max0 = phi float [0xFFF0000000000000,%entry],[%high0,%step]
  %z0 = phi float [0.0,%entry],[%den0,%step]
  %acc0 = phi <8 x float> [zeroinitializer,%entry],[%sum0,%step]
  %max1 = phi float [0xFFF0000000000000,%entry],[%high1,%step]
  %z1 = phi float [0.0,%entry],[%den1,%step]
  %acc1 = phi <8 x float> [zeroinitializer,%entry],[%sum1,%step]
  %max2 = phi float [0xFFF0000000000000,%entry],[%high2,%step]
  %z2 = phi float [0.0,%entry],[%den2,%step]
  %acc2 = phi <8 x float> [zeroinitializer,%entry],[%sum2,%step]
  %offset = shl i32 %j, 7
  %ki = add i32 %offset, %idx
  %k = call <8 x float> @load_kv(ptr addrspace(1) %keys, i32 %ki, i1 true)
  %v = call <8 x float> @load_kv(ptr addrspace(1) %values, i32 %ki, i1 true)
  %res0 = call {float, float, <8 x float>} @attention_step(<8 x float> %q0, <8 x float> %k, <8 x float> %v, i32 %lane, float %max0, float %z0, <8 x float> %acc0)
  %high0 = extractvalue {float, float, <8 x float>} %res0, 0
  %den0 = extractvalue {float, float, <8 x float>} %res0, 1
  %sum0 = extractvalue {float, float, <8 x float>} %res0, 2
  %res1 = call {float, float, <8 x float>} @attention_step(<8 x float> %q1, <8 x float> %k, <8 x float> %v, i32 %lane, float %max1, float %z1, <8 x float> %acc1)
  %high1 = extractvalue {float, float, <8 x float>} %res1, 0
  %den1 = extractvalue {float, float, <8 x float>} %res1, 1
  %sum1 = extractvalue {float, float, <8 x float>} %res1, 2
  %res2 = call {float, float, <8 x float>} @attention_step(<8 x float> %q2, <8 x float> %k, <8 x float> %v, i32 %lane, float %max2, float %z2, <8 x float> %acc2)
  %high2 = extractvalue {float, float, <8 x float>} %res2, 0
  %den2 = extractvalue {float, float, <8 x float>} %res2, 1
  %sum2 = extractvalue {float, float, <8 x float>} %res2, 2
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, %stop
  ; Overlap independent KV loads while retaining the online reduction order.
  br i1 %more, label %step, label %write, !llvm.loop !8750
write:
  %hs = shl i32 %head, 4
  %id = add i32 %hs, %seg
  %base = mul i32 %id, 33
  %loc = add i32 %base, %lane
  %dst = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %loc
  %vec0 = getelementptr <8 x float>, ptr addrspace(1) %dst, i32 0
  store <8 x float> %sum0, ptr addrspace(1) %vec0, align 16
  %vec1 = getelementptr <8 x float>, ptr addrspace(1) %dst, i32 528
  store <8 x float> %sum1, ptr addrspace(1) %vec1, align 16
  %vec2 = getelementptr <8 x float>, ptr addrspace(1) %dst, i32 1056
  store <8 x float> %sum2, ptr addrspace(1) %vec2, align 16
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %stats, label %done
stats:
  %mp0 = getelementptr float, ptr addrspace(1) %vec0, i32 256
  %zp0 = getelementptr float, ptr addrspace(1) %mp0, i32 1
  store float %high0, ptr addrspace(1) %mp0
  store float %den0, ptr addrspace(1) %zp0
  %mp1 = getelementptr float, ptr addrspace(1) %vec1, i32 256
  %zp1 = getelementptr float, ptr addrspace(1) %mp1, i32 1
  store float %high1, ptr addrspace(1) %mp1
  store float %den1, ptr addrspace(1) %zp1
  %mp2 = getelementptr float, ptr addrspace(1) %vec2, i32 256
  %zp2 = getelementptr float, ptr addrspace(1) %mp2, i32 1
  store float %high2, ptr addrspace(1) %mp2
  store float %den2, ptr addrspace(1) %zp2
  br label %done
done:
  ret void
}

!8750 = distinct !{!8750, !8751}
!8751 = !{!"llvm.loop.unroll.count", i32 4}

; Flash-Next uses 24 gated queries, 12 per FP32 KV head.
define amdgpu_kernel void @flash_next_indexed_heads(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 false, i1 false, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_next_indexed_heads_f16(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 false, i1 true, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_next_indexed_split(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 true, i1 false, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_next_indexed_split_f16(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list) #0 {
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %past, ptr addrspace(1) %list, i1 false, i1 true, i1 true, i32 24, i32 12, i32 64)
  ret void
}


define amdgpu_kernel void @flash_next_rotate(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles) #0 {
  call void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 24, i32 12288, i32 512)
  ret void
}

; Flash-Next retains two 256-wide K heads on history-only prompt tiles.
define amdgpu_kernel void @flash_next_keys(ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles) #0 {
  call void @rotate_heads_impl(ptr addrspace(1) null, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 0, i32 0, i32 512)
  ret void
}

; Graph-capturable indirect attention helpers reading pos from ctrl[0].
define amdgpu_kernel void @flash_rotate_ind(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %ropeBase, ptr addrspace(1) %ctrl) #0 {
  %pos = load i32, ptr addrspace(1) %ctrl
  %off = mul i32 %pos, 64
  %angles = getelementptr float, ptr addrspace(1) %ropeBase, i32 %off
  call void @rotate_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %w, ptr addrspace(1) %angles, i32 24, i32 12288, i32 512)
  ret void
}

define amdgpu_kernel void @flash_attn_single_ind(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, ptr addrspace(1) %ctrl, ptr addrspace(1) %list) #0 {
  %pos = load i32, ptr addrspace(1) %ctrl
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %pos, ptr addrspace(1) %list, i1 false, i1 false, i1 false, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_attn_single_f16_ind(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, ptr addrspace(1) %ctrl, ptr addrspace(1) %list) #0 {
  %pos = load i32, ptr addrspace(1) %ctrl
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %pos, ptr addrspace(1) %list, i1 false, i1 false, i1 true, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_attn_split_ind(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, ptr addrspace(1) %ctrl, ptr addrspace(1) %list) #0 {
  %pos = load i32, ptr addrspace(1) %ctrl
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %pos, ptr addrspace(1) %list, i1 false, i1 true, i1 false, i32 24, i32 12, i32 64)
  ret void
}

define amdgpu_kernel void @flash_attn_split_f16_ind(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, ptr addrspace(1) %ctrl, ptr addrspace(1) %list) #0 {
  %pos = load i32, ptr addrspace(1) %ctrl
  call void @causal_heads_impl(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i32 %pos, ptr addrspace(1) %list, i1 false, i1 true, i1 true, i32 24, i32 12, i32 64)
  ret void
}

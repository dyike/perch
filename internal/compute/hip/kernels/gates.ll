; One wave transforms the 32 DeltaNet heads of one position.
declare double @__ocml_exp_f64(double)
declare double @__ocml_log1p_f64(double)
declare double @llvm.fabs.f64(double)
define amdgpu_kernel void @delta_gates(ptr addrspace(1) %ab, ptr addrspace(1) %a, ptr addrspace(1) %dt, ptr addrspace(1) %out, ptr addrspace(1) %inject, ptr addrspace(1) %coeff) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %h = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %t, 6
  %i = add i32 %base, %h
  %lo = getelementptr float, ptr addrspace(1) %ab, i32 %i
  %hi = getelementptr float, ptr addrspace(1) %lo, i32 32
  %ap = getelementptr float, ptr addrspace(1) %a, i32 %h
  %dp = getelementptr float, ptr addrspace(1) %dt, i32 %h
  %beta = load float, ptr addrspace(1) %lo
  %alpha = load float, ptr addrspace(1) %hi
  %av = load float, ptr addrspace(1) %ap
  %bias = load float, ptr addrspace(1) %dp
  %b = fpext float %beta to double
  %nb = fneg double %b
  %e = call double @__ocml_exp_f64(double %nb)
  %den = fadd double %e, 1.0
  %sig = fdiv double 1.0, %den
  %s = fptrunc double %sig to float
  %sum = fadd float %alpha, %bias
  %v = fpext float %sum to double
  %abs = call double @llvm.fabs.f64(double %v)
  %neg = fneg double %abs
  %ex = call double @__ocml_exp_f64(double %neg)
  %log = call double @__ocml_log1p_f64(double %ex)
  %pos = fcmp ogt double %v, 0.0
  %relu = select i1 %pos, double %v, double 0.0
  %softplus = fadd double %relu, %log
  %scale = fpext float %av to double
  %z = fmul double %scale, %softplus
  %decay = call double @__ocml_exp_f64(double %z)
  %d = fptrunc double %decay to float
  %dout = getelementptr float, ptr addrspace(1) %out, i32 %i
  %sout = getelementptr float, ptr addrspace(1) %dout, i32 32
  store float %d, ptr addrspace(1) %dout
  store float %s, ptr addrspace(1) %sout
  %active = icmp ult i32 %h, 4
  br i1 %active, label %scale4, label %done
scale4:
  %start = shl i32 %t, 2
  %idx = add i32 %start, %h
  %src = getelementptr float, ptr addrspace(1) %inject, i32 %idx
  %dst = getelementptr float, ptr addrspace(1) %coeff, i32 %idx
  %g = load float, ptr addrspace(1) %src
  %q = fmul float %g, -0.25
  %x = fpext float %q to double
  %gx = call double @__ocml_exp_f64(double %x)
  %gd = fadd double %gx, 1.0
  %gs = fdiv double 1.0, %gd
  %sf = fptrunc double %gs to float
  %c = fmul float %sf, 2.0
  store float %c, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; Decode only. Each of eight lanes builds one expert pointer per projection.
; Keep the host softmax's accumulation order and its FP32 rounding points.

; Top-8 IDs are unique per position. Match adjacent positions directly from
; the immutable router output, without synchronizing across workgroups.
define amdgpu_kernel void @paired_routes(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %tables, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %us, i64 %ds, i32 %n) #0 {
  call void @route_weights(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %tables, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %us, i64 %ds, i32 %n, i1 false, i32 0)
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %active = icmp ult i32 %lane, 8
  br i1 %active, label %match, label %end
match:
  %skip = shl i32 %n, 2
  %ids = getelementptr float, ptr addrspace(1) %inject, i32 %skip
  %base = shl i32 %t, 4
  %i = add i32 %base, %lane
  %ip = getelementptr float, ptr addrspace(1) %ids, i32 %i
  %id = load float, ptr addrspace(1) %ip
  ; Group up to four occurrences of this expert across all tokens in the batch.
  ; Owner stores peer1 | (peer2 << 10) | (peer3 << 20) (1023 = empty);
  ; followers store -2, and an unmatched singleton stores -1.
  br label %scan
scan:
  %r = phi i32 [0,%match],[%next,%scan]
  %count = phi i32 [0,%match],[%countNext,%scan]
  %myRank = phi i32 [0,%match],[%rankNext,%scan]
  %p1 = phi i32 [1023,%match],[%p1Next,%scan]
  %p2 = phi i32 [1023,%match],[%p2Next,%scan]
  %p3 = phi i32 [1023,%match],[%p3Next,%scan]
  %offset = shl i32 %r, 4
  %op = getelementptr float, ptr addrspace(1) %ids, i32 %offset
  %targets = load <8 x float>, ptr addrspace(1) %op, align 4
  %one = insertelement <8 x float> poison, float %id, i32 0
  %all = shufflevector <8 x float> %one, <8 x float> poison, <8 x i32> zeroinitializer
  %equal = fcmp oeq <8 x float> %all, %targets
  %bits = bitcast <8 x i1> %equal to i8
  %mask = zext i8 %bits to i32
  %j = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %found = icmp ne i32 %mask, 0
  %baseSlot = shl i32 %r, 3
  %peer = add i32 %baseSlot, %j
  %self = icmp eq i32 %r, %t
  %rankNext = select i1 %self, i32 %count, i32 %myRank
  %after = icmp ugt i32 %r, %t
  %hitAfter = and i1 %found, %after
  %delta = sub i32 %count, %rankNext
  %is1 = icmp eq i32 %delta, 1
  %take1 = and i1 %hitAfter, %is1
  %p1Next = select i1 %take1, i32 %peer, i32 %p1
  %is2 = icmp eq i32 %delta, 2
  %take2 = and i1 %hitAfter, %is2
  %p2Next = select i1 %take2, i32 %peer, i32 %p2
  %is3 = icmp eq i32 %delta, 3
  %take3 = and i1 %hitAfter, %is3
  %p3Next = select i1 %take3, i32 %peer, i32 %p3
  %inc = zext i1 %found to i32
  %countNext = add i32 %count, %inc
  %next = add i32 %r, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %save, label %scan
save:
  %rem = and i32 %rankNext, 3
  %isOwner = icmp eq i32 %rem, 0
  %hasPeer = icmp ne i32 %p1Next, 1023
  %s2 = shl i32 %p2Next, 10
  %s3 = shl i32 %p3Next, 20
  %pack12 = or i32 %p1Next, %s2
  %packed = or i32 %pack12, %s3
  %ownerVal = select i1 %hasPeer, i32 %packed, i32 -1
  %result = select i1 %isOwner, i32 %ownerVal, i32 -2
  %start = shl i32 %t, 3
  %slot = add i32 %start, %lane
  ; Reserve 3 x 64 x 8 addresses before the partner indices.
  %pairs = getelementptr i64, ptr addrspace(1) %tables, i32 1536
  %dst = getelementptr i32, ptr addrspace(1) %pairs, i32 %slot
  store i32 %result, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

define amdgpu_kernel void @decode_routes(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %tables, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %us, i64 %ds, i32 %n) #0 {
  call void @route_weights(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %tables, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %us, i64 %ds, i32 %n, i1 false, i32 0)
  ret void
}

define amdgpu_kernel void @prefill_routes(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %bins, i32 %n) #0 {
  call void @route_weights(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %bins, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i32 %n, i1 true, i32 0)
  ret void
}

define amdgpu_kernel void @last_routes(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %bins, i32 %n) #0 {
  %last = sub i32 %n, 1
  call void @route_weights(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %bins, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i32 %n, i1 true, i32 %last)
  ret void
}

define internal void @route_weights(ptr addrspace(1) %inject, ptr addrspace(1) %weights, ptr addrspace(1) %scale, ptr addrspace(1) %tables, i64 %gate, i64 %up, i64 %down, i64 %gs, i64 %us, i64 %ds, i32 %n, i1 %prefill, i32 %first) alwaysinline {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %t = add i32 %group, %first
  %active = icmp ult i32 %lane, 8
  br i1 %active, label %route, label %done
route:
  %offset = mul i32 %n, 4
  %base = shl i32 %t, 4
  %start = add i32 %offset, %base
  %row = getelementptr float, ptr addrspace(1) %inject, i32 %start
  %ip = getelementptr float, ptr addrspace(1) %row, i32 %lane
  %id = load float, ptr addrspace(1) %ip
  %index = fptoui float %id to i64
  %at = shl i32 %t, 3
  %i = add i32 %at, %lane
  br i1 %prefill, label %bucket, label %addresses
bucket:
  ; Top-8 contains no repeated expert. At most 4096 slots per expert.
  %expert = trunc i64 %index to i32
  %counter = getelementptr i32, ptr addrspace(1) %tables, i32 %expert
  %rank = atomicrmw add ptr addrspace(1) %counter, i32 1 monotonic
  %bin = shl i32 %expert, 12
  %pos = add i32 %bin, %rank
  %slots = getelementptr i32, ptr addrspace(1) %tables, i32 256
  %slot = getelementptr i32, ptr addrspace(1) %slots, i32 %pos
  store i32 %i, ptr addrspace(1) %slot, align 4
  br label %normalize
addresses:
  %go = mul i64 %index, %gs
  %uo = mul i64 %index, %us
  %do = mul i64 %index, %ds
  %ga = add i64 %gate, %go
  %ua = add i64 %up, %uo
  %da = add i64 %down, %do
  %size = shl i32 %n, 3
  %gp = getelementptr i64, ptr addrspace(1) %tables, i32 %i
  %uptr = getelementptr i64, ptr addrspace(1) %gp, i32 %size
  %dp = getelementptr i64, ptr addrspace(1) %uptr, i32 %size
  store i64 %ga, ptr addrspace(1) %gp
  store i64 %ua, ptr addrspace(1) %uptr
  store i64 %da, ptr addrspace(1) %dp
  br label %normalize
normalize:
  %scores = getelementptr float, ptr addrspace(1) %row, i32 8
  %peak = load float, ptr addrspace(1) %scores
  br label %loop
loop:
  %j = phi i32 [0,%normalize],[%next,%loop]
  %total = phi double [0.0,%normalize],[%sum,%loop]
  %mine = phi float [0.0,%normalize],[%value,%loop]
  %p = getelementptr float, ptr addrspace(1) %scores, i32 %j
  %score = load float, ptr addrspace(1) %p
  %diff = fsub float %score, %peak
  %d = fpext float %diff to double
  %e = call double @__ocml_exp_f64(double %d)
  %f = fptrunc double %e to float
  %v = fpext float %f to double
  %sum = fadd double %total, %v
  %match = icmp eq i32 %lane, %j
  %value = select i1 %match, float %f, float %mine
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %write
write:
  %num = fpext float %value to double
  %weight = fdiv double %num, %sum
  %result = fptrunc double %weight to float
  %dst = getelementptr float, ptr addrspace(1) %weights, i32 %i
  store float %result, ptr addrspace(1) %dst
  %four = icmp ult i32 %lane, 4
  br i1 %four, label %coeff, label %done
coeff:
  %r = shl i32 %t, 2
  %k = add i32 %r, %lane
  %src = getelementptr float, ptr addrspace(1) %inject, i32 %k
  %raw = load float, ptr addrspace(1) %src
  %q = fmul float %raw, -0.25
  %x = fpext float %q to double
  %ex = call double @__ocml_exp_f64(double %x)
  %den = fadd double %ex, 1.0
  %sig = fdiv double 2.0, %den
  %a = fptrunc double %sig to float
  %out = getelementptr float, ptr addrspace(1) %scale, i32 %k
  store float %a, ptr addrspace(1) %out
  br label %done
done:
  ret void
}

define amdgpu_kernel void @attention_scale(ptr addrspace(1) %inject, ptr addrspace(1) %scale) #0 {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %active = icmp ult i32 %lane, 4
  br i1 %active, label %write, label %done
write:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %row, 2
  %idx = add i32 %base, %lane
  %src = getelementptr float, ptr addrspace(1) %inject, i32 %idx
  %raw = load float, ptr addrspace(1) %src
  %q = fmul float %raw, -0.25
  %x = fpext float %q to double
  %ex = call double @__ocml_exp_f64(double %x)
  %den = fadd double %ex, 1.0
  %sig = fdiv double 2.0, %den
  %a = fptrunc double %sig to float
  %out = getelementptr float, ptr addrspace(1) %scale, i32 %idx
  store float %a, ptr addrspace(1) %out
  br label %done
done:
  ret void
}

; AMDGPU wave32: one workgroup per output row, 32 consecutive columns per
; iteration. Read packed GGUF blocks directly, never materialize an FP32 row.
target triple = "amdgcn-amd-amdhsa"
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)

define internal float @scale(ptr addrspace(1) %p, i32 %i) alwaysinline {
  %a = getelementptr i8, ptr addrspace(1) %p, i32 %i
  %h = load half, ptr addrspace(1) %a, align 2
  %v = fpext half %h to float
  ret float %v
}
define internal i32 @byte(ptr addrspace(1) %p, i32 %i) alwaysinline {
  %a = getelementptr i8, ptr addrspace(1) %p, i32 %i
  %b = load i8, ptr addrspace(1) %a
  %v = zext i8 %b to i32
  ret i32 %v
}
define internal float @add_peer(float %s, i32 %lane, i32 %mask) alwaysinline {
  %peer = xor i32 %lane, %mask
  %addr = shl i32 %peer, 2
  %bits = bitcast float %s to i32
  %other = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %bits)
  %val = bitcast i32 %other to float
  %sum = fadd float %s, %val
  ret float %sum
}

; batch of experts, with either one input vector or a vector per expert.
define amdgpu_kernel void @packed_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %expert = udiv i32 %r, %rows
  %xbase = mul i32 %expert, %xstride
  %table = icmp ne i32 %indirect, 0
  br i1 %table, label %lookup, label %setup
lookup:
  %slot = getelementptr ptr addrspace(1), ptr addrspace(1) %w, i32 %expert
  %weightptr = load ptr addrspace(1), ptr addrspace(1) %slot
  br label %setup
setup:
  %matrix = phi ptr addrspace(1) [%w,%entry],[%weightptr,%lookup]
  %local = urem i32 %r, %rows
  %row = mul i32 %local, %stride
  %base = getelementptr i8, ptr addrspace(1) %matrix, i32 %row
  %n = lshr i32 %cols, 5
  %five = icmp eq i32 %kind, 13
  %blocksize = select i1 %five, i32 176, i32 144
  br label %loop
loop:
  %i = phi i32 [0,%setup],[%next,%join]
  %sum = phi float [0.0,%setup],[%acc,%join]
  %col0 = shl i32 %i, 5
  %col = add i32 %col0, %lane
  %xi = add i32 %xbase, %col
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %input = load float, ptr addrspace(1) %xp
  %b = lshr i32 %i, 3
  %g = and i32 %i, 7
  switch i32 %kind, label %q45 [i32 8, label %q8 i32 14, label %q6 i32 0, label %fp32 i32 30, label %bf16]
fp32:
  %fp = getelementptr float, ptr addrspace(1) %base, i32 %col
  %fw = load float, ptr addrspace(1) %fp
  br label %join
bf16:
  %bp = getelementptr i16, ptr addrspace(1) %base, i32 %col
  %bv = load i16, ptr addrspace(1) %bp
  %bw = zext i16 %bv to i32
  %bt = shl i32 %bw, 16
  %bf = bitcast i32 %bt to float
  br label %join
q8:
  %o8 = mul i32 %i, 34
  %p8 = getelementptr i8, ptr addrspace(1) %base, i32 %o8
  %d8 = call float @scale(ptr addrspace(1) %p8, i32 0)
  %i8 = add i32 %lane, 2
  %a8 = getelementptr i8, ptr addrspace(1) %p8, i32 %i8
  %v8 = load i8, ptr addrspace(1) %a8
  %f8 = sitofp i8 %v8 to float
  %w8 = fmul float %f8, %d8
  br label %join
q6:
  %o6 = mul i32 %b, 210
  %p6 = getelementptr i8, ptr addrspace(1) %base, i32 %o6
  %d6 = call float @scale(ptr addrspace(1) %p6, i32 208)
  %sg0 = shl i32 %g, 1
  %sg1 = lshr i32 %lane, 4
  %sg2 = add i32 %sg0, %sg1
  %sg3 = add i32 %sg2, 192
  %sp = getelementptr i8, ptr addrspace(1) %p6, i32 %sg3
  %s6 = load i8, ptr addrspace(1) %sp
  %sf = sitofp i8 %s6 to float
  %h = lshr i32 %g, 2
  %a = shl i32 %h, 6
  %odd = and i32 %g, 1
  %c = shl i32 %odd, 5
  %ac = add i32 %a, %c
  %li = add i32 %ac, %lane
  %low = call i32 @byte(ptr addrspace(1) %p6, i32 %li)
  %shift = and i32 %sg0, 4
  %l0 = lshr i32 %low, %shift
  %l = and i32 %l0, 15
  %h0 = shl i32 %h, 5
  %h1 = add i32 %h0, 128
  %hi = add i32 %h1, %lane
  %high = call i32 @byte(ptr addrspace(1) %p6, i32 %hi)
  %hs = and i32 %sg0, 6
  %hb = lshr i32 %high, %hs
  %hb1 = and i32 %hb, 3
  %hb2 = shl i32 %hb1, 4
  %unsigned = or i32 %l, %hb2
  %signed = sub i32 %unsigned, 32
  %fv = sitofp i32 %signed to float
  %mul = fmul float %sf, %d6
  %w6 = fmul float %mul, %fv
  br label %join
q45:
  %off = mul i32 %b, %blocksize
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %off
  %d = call float @scale(ptr addrspace(1) %p, i32 0)
  %dm = call float @scale(ptr addrspace(1) %p, i32 2)
  %j = and i32 %g, 3
  %ja = add i32 %j, 4
  %jb = add i32 %j, 8
  %jc = add i32 %j, 12
  %sa = call i32 @byte(ptr addrspace(1) %p, i32 %ja)
  %sb = call i32 @byte(ptr addrspace(1) %p, i32 %jb)
  %sc = call i32 @byte(ptr addrspace(1) %p, i32 %jc)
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
  %s = uitofp i32 %su to float
  %m = uitofp i32 %mu to float
  %pair = lshr i32 %g, 1
  %pg = shl i32 %pair, 5
  %idx = add i32 %pg, %lane
  %qs = select i1 %five, i32 48, i32 16
  %idx2 = add i32 %idx, %qs
  %bits = call i32 @byte(ptr addrspace(1) %p, i32 %idx2)
  %o = and i32 %g, 1
  %ls = shl i32 %o, 2
  %lb = lshr i32 %bits, %ls
  %ln = and i32 %lb, 15
  %hbidx = add i32 %lane, 16
  %flags = call i32 @byte(ptr addrspace(1) %p, i32 %hbidx)
  %fl = lshr i32 %flags, %g
  %flag = and i32 %fl, 1
  %bit = shl i32 %flag, 4
  %bit5 = select i1 %five, i32 %bit, i32 0
  %raw = or i32 %ln, %bit5
  %q = uitofp i32 %raw to float
  %ds = fmul float %d, %s
  %scaled = fmul float %ds, %q
  %bias = fmul float %dm, %m
  %w45 = fsub float %scaled, %bias
  br label %join
join:
  %weight = phi float [%w8,%q8],[%w6,%q6],[%w45,%q45],[%fw,%fp32],[%bf,%bf16]
  %prod = fmul contract float %input, %weight
  %acc = fadd contract float %sum, %prod
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %n
  br i1 %more, label %loop, label %reduce
reduce:
  %v16 = call float @add_peer(float %acc, i32 %lane, i32 16)
  %v8s = call float @add_peer(float %v16, i32 %lane, i32 8)
  %v4 = call float @add_peer(float %v8s, i32 %lane, i32 4)
  %v2 = call float @add_peer(float %v4, i32 %lane, i32 2)
  %v1 = call float @add_peer(float %v2, i32 %lane, i32 1)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %r
  store float %v1, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="32,32" }

; One wave owns one 128-float row. Each lane keeps four adjacent values
; in registers between prediction and update. All lanes need the dot product.
declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)
define internal float @dot128(<4 x float> %a, <4 x float> %b, i32 %lane) alwaysinline {
  %p = fmul <4 x float> %a, %b
  %sum = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %p)
  %s16 = call float @add_peer(float %sum, i32 %lane, i32 16)
  %s8 = call float @add_peer(float %s16, i32 %lane, i32 8)
  %s4 = call float @add_peer(float %s8, i32 %lane, i32 4)
  %s2 = call float @add_peer(float %s4, i32 %lane, i32 2)
  %s1 = call float @add_peer(float %s2, i32 %lane, i32 1)
  ret float %s1
}

; x = q[2048], k[2048], v[4096], decay[32], beta[32].
define amdgpu_kernel void @delta(ptr addrspace(1) %state, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %reset) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %h = lshr i32 %r, 7
  %head = and i32 %h, 15
  %off = shl i32 %head, 5
  %idx = add i32 %off, %lane
  %qp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx
  %kp = getelementptr float, ptr addrspace(1) %qp, i32 2048
  %q = load <4 x float>, ptr addrspace(1) %qp
  %k = load <4 x float>, ptr addrspace(1) %kp
  %start = shl i32 %r, 5
  %col = add i32 %start, %lane
  %sp = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col
  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %update, label %history
history:
  %old = load <4 x float>, ptr addrspace(1) %sp
  %di = add i32 %h, 8192
  %dp = getelementptr float, ptr addrspace(1) %x, i32 %di
  %d = load float, ptr addrspace(1) %dp
  %d0 = insertelement <4 x float> poison, float %d, i32 0
  %decay = shufflevector <4 x float> %d0, <4 x float> poison, <4 x i32> zeroinitializer
  %prev = fmul <4 x float> %old, %decay
  br label %update
update:
  %row = phi <4 x float> [zeroinitializer,%entry],[%prev,%history]
  %pred = call float @dot128(<4 x float> %row, <4 x float> %k, i32 %lane)
  %vi = add i32 %r, 4096
  %vp = getelementptr float, ptr addrspace(1) %x, i32 %vi
  %v = load float, ptr addrspace(1) %vp
  %bi = add i32 %h, 8224
  %bp = getelementptr float, ptr addrspace(1) %x, i32 %bi
  %beta = load float, ptr addrspace(1) %bp
  %err = fsub float %v, %pred
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %change = fmul <4 x float> %k, %f
  %new = fadd <4 x float> %row, %change
  store <4 x float> %new, ptr addrspace(1) %sp
  %score = call float @dot128(<4 x float> %new, <4 x float> %q, i32 %lane)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %r
  store float %score, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; One thread per feature. Keep the gate and up projections on the device.
declare float @llvm.exp2.f32(float)
define internal float @sigmoid(float %x) alwaysinline {
  %neg = fmul float %x, 0xBFF7154760000000
  %e = call float @llvm.exp2.f32(float %neg)
  %den = fadd float %e, 1.0
  %s = fdiv float 1.0, %den
  ret float %s
}

define internal i32 @feature() alwaysinline {
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %group, 5
  %i = add i32 %offset, %lane
  ret i32 %i
}

define amdgpu_kernel void @swiglu(ptr addrspace(1) %gate, ptr addrspace(1) %up) #0 {
  %i = call i32 @feature()
  %gp = getelementptr float, ptr addrspace(1) %gate, i32 %i
  %uptr = getelementptr float, ptr addrspace(1) %up, i32 %i
  %g = load float, ptr addrspace(1) %gp
  %u = load float, ptr addrspace(1) %uptr
  %sig = call float @sigmoid(float %g)
  %act = fmul float %g, %sig
  %value = fmul float %act, %u
  store float %value, ptr addrspace(1) %gp
  ret void
}

; Sum eight routed experts in router order, then add the gated shared expert.
define amdgpu_kernel void @mix_experts(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate) #0 {
entry:
  %i = call i32 @feature()
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %offset = shl i32 %j, 11
  %index = add i32 %offset, %i
  %pp = getelementptr float, ptr addrspace(1) %parts, i32 %index
  %wp = getelementptr float, ptr addrspace(1) %weights, i32 %j
  %p = load float, ptr addrspace(1) %pp
  %w = load float, ptr addrspace(1) %wp
  %prod = fmul float %p, %w
  %sum = fadd float %acc, %prod
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %write
write:
  %sp = getelementptr float, ptr addrspace(1) %shared, i32 %i
  %s = load float, ptr addrspace(1) %sp
  %g = load float, ptr addrspace(1) %gate
  %sig = call float @sigmoid(float %g)
  %scaled = fmul float %sig, %s
  %result = fadd float %sum, %scaled
  store float %result, ptr addrspace(1) %sp
  ret void
}

; Assemble each row's five mixed target features before the next sublayer.
define amdgpu_kernel void @df_capture(ptr addrspace(1) %x, ptr addrspace(1) %dst) #0 {
  %i = call i32 @feature()
  %t = lshr i32 %i, 11
  %extra = shl i32 %t, 13
  %j = add i32 %i, %extra
  %src = getelementptr float, ptr addrspace(1) %x, i32 %i
  %out = getelementptr float, ptr addrspace(1) %dst, i32 %j
  %v = load float, ptr addrspace(1) %src
  store float %v, ptr addrspace(1) %out
  ret void
}

; NeoX rotation on all 128 dimensions after per-head RMS normalization.
define amdgpu_kernel void @df_rope(ptr addrspace(1) %x, ptr addrspace(1) %angles, i64 %heads) #0 {
  %i = call i32 @feature()
  %head = lshr i32 %i, 6
  %c = and i32 %i, 63
  %n = trunc i64 %heads to i32
  %t = udiv i32 %head, %n
  %ab = shl i32 %t, 7
  %ai = add i32 %ab, %c
  %sp = getelementptr float, ptr addrspace(1) %angles, i32 %ai
  %cp = getelementptr float, ptr addrspace(1) %sp, i32 64
  %s = load float, ptr addrspace(1) %sp
  %cos = load float, ptr addrspace(1) %cp
  %b = shl i32 %head, 7
  %j = add i32 %b, %c
  %lo = getelementptr float, ptr addrspace(1) %x, i32 %j
  %hi = getelementptr float, ptr addrspace(1) %lo, i32 64
  %a = load float, ptr addrspace(1) %lo
  %v = load float, ptr addrspace(1) %hi
  %ac = fmul float %a, %cos
  %vs = fmul float %v, %s
  %as = fmul float %a, %s
  %vc = fmul float %v, %cos
  %l = fsub float %ac, %vs
  %h = fadd float %as, %vc
  store float %l, ptr addrspace(1) %lo
  store float %h, ptr addrspace(1) %hi
  ret void
}

; Dynamic two-tap convolution. Groups of 16 channels share the predicted
; offsets, while each channel has a separate base. Side 1 adds the residual.
define amdgpu_kernel void @df_conv(ptr addrspace(1) %x, ptr addrspace(1) %coef, ptr addrspace(1) %base, ptr addrspace(1) %out, i64 %side) #0 {
entry:
  %i = call i32 @feature()
  %t = lshr i32 %i, 11
  %c = and i32 %i, 2047
  %g = lshr i32 %c, 4
  %row = shl i32 %t, 9
  %j = add i32 %row, %g
  %cp = getelementptr float, ptr addrspace(1) %coef, i32 %j
  %bp = getelementptr float, ptr addrspace(1) %base, i32 %c
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %i
  %op = getelementptr float, ptr addrspace(1) %out, i32 %i
  %a = load float, ptr addrspace(1) %cp
  %b = load float, ptr addrspace(1) %bp
  %v = load float, ptr addrspace(1) %xp
  %w = fadd float %a, %b
  %first = fmul float %w, %v
  %prev = icmp ne i32 %t, 0
  br i1 %prev, label %second, label %combine
second:
  %cp2 = getelementptr float, ptr addrspace(1) %cp, i32 128
  %bp2 = getelementptr float, ptr addrspace(1) %bp, i32 2048
  %xp2 = getelementptr float, ptr addrspace(1) %xp, i32 -2048
  %a2 = load float, ptr addrspace(1) %cp2
  %b2 = load float, ptr addrspace(1) %bp2
  %v2 = load float, ptr addrspace(1) %xp2
  %w2 = fadd float %a2, %b2
  %part = fmul float %v2, %w2
  %sum = fadd float %first, %part
  br label %combine
combine:
  %value = phi float [%first,%entry],[%sum,%second]
  %after = icmp ne i64 %side, 0
  br i1 %after, label %residual, label %save
residual:
  %res = load float, ptr addrspace(1) %op
  %total = fadd float %value, %res
  br label %save
save:
  %y = phi float [%value,%combine],[%total,%residual]
  store float %y, ptr addrspace(1) %op
  ret void
}

define internal <4 x float> @df_splat(float %a) alwaysinline {
  %v = insertelement <4 x float> poison, float %a, i32 0
  %r = shufflevector <4 x float> %v, <4 x float> poison, <4 x i32> zeroinitializer
  ret <4 x float> %r
}

; The causal block follows up to 2047 committed context rows.
define amdgpu_kernel void @df_attn(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %v, ptr addrspace(1) %out, i64 %past) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %t = lshr i32 %r, 4
  %n = trunc i64 %past to i32
  %last = add i32 %t, %n
  %kv = and i32 %r, 8
  %kb = shl i32 %kv, 2
  %ki = add i32 %kb, %lane
  %i = call i32 @feature()
  %qp = getelementptr <4 x float>, ptr addrspace(1) %q, i32 %i
  %query = load <4 x float>, ptr addrspace(1) %qp, align 16
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %peak = phi float [0xFFF0000000000000,%entry],[%high,%loop]
  %z = phi float [0.0,%entry],[%den,%loop]
  %acc = phi <4 x float> [zeroinitializer,%entry],[%sum,%loop]
  %start = shl i32 %j, 6
  %at = add i32 %start, %ki
  %kp = getelementptr <4 x float>, ptr addrspace(1) %k, i32 %at
  %vp = getelementptr <4 x float>, ptr addrspace(1) %v, i32 %at
  %key = load <4 x float>, ptr addrspace(1) %kp, align 16
  %val = load <4 x float>, ptr addrspace(1) %vp, align 16
  %dot = call float @dot128(<4 x float> %query, <4 x float> %key, i32 %lane)
  %score = fmul float %dot, 0x3fc0527dc0000000
  %high = call float @llvm.maxnum.f32(float %peak, float %score)
  %old = fsub float %peak, %high
  %new = fsub float %score, %high
  %a = call float @llvm.exp2.f32(float %old)
  %b = call float @llvm.exp2.f32(float %new)
  %za = fmul float %z, %a
  %den = fadd float %za, %b
  %aa = call <4 x float> @df_splat(float %a)
  %bb = call <4 x float> @df_splat(float %b)
  %prev = fmul <4 x float> %acc, %aa
  %term = fmul <4 x float> %val, %bb
  %sum = fadd <4 x float> %prev, %term
  %next = add i32 %j, 1
  %more = icmp ult i32 %j, %last
  br i1 %more, label %loop, label %write
write:
  %inv = fdiv float 1.0, %den
  %norm = call <4 x float> @df_splat(float %inv)
  %result = fmul <4 x float> %sum, %norm
  %dst = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %i
  store <4 x float> %result, ptr addrspace(1) %dst, align 16
  ret void
}

; Reduce 256 scores to 16, then merge the lists while retaining vocabulary IDs.
define amdgpu_kernel void @df_top(ptr addrspace(1) %scores, ptr addrspace(1) %ids, ptr addrspace(1) %out, ptr addrspace(1) %outids, i64 %size, i64 %groups) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %cols = trunc i64 %size to i32
  %width = trunc i64 %groups to i32
  %row = udiv i32 %t, %width
  %tile = urem i32 %t, %width
  %origin = mul i32 %row, %cols
  %begin = shl i32 %tile, 8
  %col = shl i32 %lane, 3
  %pos = add i32 %begin, %col
  %valid = icmp ult i32 %pos, %cols
  %idx = add i32 %origin, %pos
  br i1 %valid, label %load, label %start
load:
  %src = getelementptr float, ptr addrspace(1) %scores, i32 %idx
  %input = load <8 x float>, ptr addrspace(1) %src, align 16
  br label %start
start:
  %values = phi <8 x float> [%input,%load],[splat (float 0xFFF0000000000000),%entry]
  %base = shl i32 %t, 4
  %first = shl i32 %lane, 3
  br label %rank
rank:
  %r = phi i32 [0,%start],[%next,%advance]
  %v = phi <8 x float> [%values,%start],[%remaining,%advance]
  %local = call float @llvm.vector.reduce.fmax.v8f32(<8 x float> %v)
  %a = call float @max_peer(float %local, i32 %lane, i32 16)
  %b = call float @max_peer(float %a, i32 %lane, i32 8)
  %c = call float @max_peer(float %b, i32 %lane, i32 4)
  %d = call float @max_peer(float %c, i32 %lane, i32 2)
  %best = call float @max_peer(float %d, i32 %lane, i32 1)
  %match = fcmp oeq float %best, %local
  %mask = call i32 @llvm.amdgcn.ballot.i32(i1 %match)
  %winner = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %take = icmp eq i32 %winner, %lane
  br i1 %take, label %emit, label %advance
emit:
  %single = insertelement <8 x float> poison, float %best, i32 0
  %broadcast = shufflevector <8 x float> %single, <8 x float> poison, <8 x i32> zeroinitializer
  %matches = fcmp oeq <8 x float> %v, %broadcast
  %bits = bitcast <8 x i1> %matches to i8
  %wide = zext i8 %bits to i32
  %j = call i32 @llvm.cttz.i32(i32 %wide, i1 true)
  %id = add i32 %first, %j
  %token = add i32 %begin, %id
  %hasids = icmp ne ptr addrspace(1) %ids, null
  br i1 %hasids, label %lookup, label %save
lookup:
  %source = add i32 %origin, %token
  %ptr = getelementptr i32, ptr addrspace(1) %ids, i32 %source
  %oldid = load i32, ptr addrspace(1) %ptr
  br label %save
save:
  %winnerid = phi i32 [%oldid,%lookup],[%token,%emit]
  %at = add i32 %base, %r
  %ip = getelementptr i32, ptr addrspace(1) %outids, i32 %at
  %vp = getelementptr float, ptr addrspace(1) %out, i32 %at
  store i32 %winnerid, ptr addrspace(1) %ip
  store float %best, ptr addrspace(1) %vp
  %updated = insertelement <8 x float> %v, float 0xFFF0000000000000, i32 %j
  br label %advance
advance:
  %remaining = phi <8 x float> [%v,%rank],[%updated,%save]
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, 16
  br i1 %more, label %rank, label %done
done:
  ret void
}

; Re-rank each proposal by its predecessor, keeping the previous choice on device.
define amdgpu_kernel void @df_pick(ptr addrspace(1) %scores, ptr addrspace(1) %ids, ptr addrspace(1) %hidden, ptr addrspace(1) %pred, ptr addrspace(1) %succ, ptr addrspace(1) %out, i64 %row, i64 %anchor) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %t = trunc i64 %row to i32
  %seed = trunc i64 %anchor to i32
  %first = icmp eq i32 %t, 0
  %start = shl i32 %t, 1
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %start
  br i1 %first, label %begin, label %load
load:
  %prev = getelementptr i32, ptr addrspace(1) %dst, i32 -2
  %last = load i32, ptr addrspace(1) %prev
  br label %begin
begin:
  %previous = phi i32 [%seed,%entry],[%last,%load]
  %pbase = mul i32 %previous, 144
  %pw = getelementptr i8, ptr addrspace(1) %pred, i32 %pbase
  %ho = shl i32 %t, 8
  %h = getelementptr float, ptr addrspace(1) %hidden, i32 %ho
  %offset = shl i32 %t, 4
  br label %loop
loop:
  %j = phi i32 [0,%begin],[%next,%reduce]
  %peak = phi float [0xFFF0000000000000,%begin],[%high,%reduce]
  %den = phi float [0.0,%begin],[%z,%reduce]
  %winner = phi i32 [%seed,%begin],[%pick,%reduce]
  %index = add i32 %offset, %j
  %ip = getelementptr i32, ptr addrspace(1) %ids, i32 %index
  %token = load i32, ptr addrspace(1) %ip
  %so = mul i32 %token, 144
  %sw = getelementptr i8, ptr addrspace(1) %succ, i32 %so
  br label %dot
dot:
  %i = phi i32 [0,%loop],[%inc,%dot]
  %a = phi float [0.0,%loop],[%sum,%dot]
  %w1 = call float @unpack(ptr addrspace(1) %pw, i32 %lane, i32 12, i32 %i)
  %w2 = call float @unpack(ptr addrspace(1) %sw, i32 %lane, i32 12, i32 %i)
  %c = shl i32 %i, 5
  %k = add i32 %c, %lane
  %hp = getelementptr float, ptr addrspace(1) %h, i32 %k
  %v = load float, ptr addrspace(1) %hp
  %u = fmul float %w1, %v
  %term = fmul float %u, %w2
  %sum = fadd float %term, %a
  %inc = add i32 %i, 1
  %more = icmp ult i32 %inc, 8
  br i1 %more, label %dot, label %reduce
reduce:
  %delta = call float @mv_reduce(float %sum, i32 %lane)
  %sp = getelementptr float, ptr addrspace(1) %scores, i32 %index
  %base = load float, ptr addrspace(1) %sp
  %score = fadd float %base, %delta
  %logit = fmul float %score, 0x3FF7154760000000
  %better = fcmp ogt float %logit, %peak
  %high = select i1 %better, float %logit, float %peak
  %pick = select i1 %better, i32 %token, i32 %winner
  %older = fsub float %peak, %high
  %newer = fsub float %logit, %high
  %old = call float @llvm.exp2.f32(float %older)
  %new = call float @llvm.exp2.f32(float %newer)
  %part = fmul float %old, %den
  %z = fadd float %part, %new
  %next = add i32 %j, 1
  %again = icmp ult i32 %next, 16
  br i1 %again, label %loop, label %finish
finish:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %store, label %end
store:
  %prob = fdiv float 1.0, %z
  %probptr = getelementptr float, ptr addrspace(1) %dst, i32 1
  store i32 %pick, ptr addrspace(1) %dst
  store float %prob, ptr addrspace(1) %probptr
  br label %end
end:
  ret void
}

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
; Wave32 XOR butterfly. Exchange 16-lane halves with identity selectors
; 0x76543210 and 0xfedcba98. Within a half, use row_xmask 8/4 then
; quad permutations [2,3,0,1] and [1,0,3,2]. All masks are constants.
declare i32 @llvm.amdgcn.mov.dpp.i32(i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg)
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1 immarg, i1 immarg)
define internal float @xor_peer(float %s, i32 %mask) alwaysinline {
  %bits = bitcast float %s to i32
  switch i32 %mask, label %cross [
    i32 8, label %m8
    i32 4, label %m4
    i32 2, label %m2
    i32 1, label %m1
  ]
cross:
  %x16 = call i32 @llvm.amdgcn.permlanex16(i32 %bits, i32 %bits, i32 1985229328, i32 -19088744, i1 false, i1 false)
  br label %join
m8:
  %x8 = call i32 @llvm.amdgcn.mov.dpp.i32(i32 %bits, i32 360, i32 15, i32 15, i1 true)
  br label %join
m4:
  %x4 = call i32 @llvm.amdgcn.mov.dpp.i32(i32 %bits, i32 356, i32 15, i32 15, i1 true)
  br label %join
m2:
  %x2 = call i32 @llvm.amdgcn.mov.dpp.i32(i32 %bits, i32 78, i32 15, i32 15, i1 true)
  br label %join
m1:
  %x1 = call i32 @llvm.amdgcn.mov.dpp.i32(i32 %bits, i32 177, i32 15, i32 15, i1 true)
  br label %join
join:
  %other = phi i32 [%x16,%cross],[%x8,%m8],[%x4,%m4],[%x2,%m2],[%x1,%m1]
  %val = bitcast i32 %other to float
  ret float %val
}
define internal float @add_peer(float %s, i32 %lane, i32 %mask) alwaysinline {
  %val = call float @xor_peer(float %s, i32 %mask)
  %sum = fadd float %s, %val
  ret float %sum
}

; batch of experts, with either one input vector or a vector per expert.
declare void @llvm.assume(i1)
declare float @llvm.fma.f32(float, float, float)
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.count", i32 8}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.unroll.count", i32 32}

; Pass a constant format so LLVM removes unused decoding paths before
; unrolling eight groups of 32 columns. Keep the FP32 addition order.
define amdgpu_kernel void @packed_mv(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect, i1 true)
  ret void
}
define amdgpu_kernel void @mv_f32(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 0, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define amdgpu_kernel void @mv_q8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 8, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define amdgpu_kernel void @mv_q4k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 12, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define amdgpu_kernel void @mv_q5k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 13, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define amdgpu_kernel void @mv_q6k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 14, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define amdgpu_kernel void @mv_bf16(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 30, i32 %rows, i32 %xstride, i32 %indirect, i1 false)
  ret void
}
define internal void @project(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect, i1 %generic) alwaysinline {
entry:
  ; Fast entry points accept complete 256-column tiles only.
  %tail = and i32 %cols, 255
  %aligned = icmp eq i32 %tail, 0
  %valid = or i1 %generic, %aligned
  call void @llvm.assume(i1 %valid)
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %expert = udiv i32 %r, %rows
  ; Gate/up share one input across the eight routes for a token.
  %shared = icmp eq i32 %indirect, 2
  %token = lshr i32 %expert, 3
  %source = select i1 %shared, i32 %token, i32 %expert
  %xbase = mul i32 %source, %xstride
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
  br i1 %generic, label %single, label %choose
single:
  %i = phi i32 [0,%setup],[%next,%single]
  %sum = phi float [0.0,%setup],[%a,%single]
  %a = call float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 %xbase, i32 %lane, i32 %kind, i32 %i, float %sum)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %n
  br i1 %more, label %single, label %reduce
choose:
  %q8row = icmp eq i32 %kind, 8
  %long = icmp eq i32 %cols, 8192
  %prefetch = and i1 %q8row, %long
  br i1 %prefetch, label %wide, label %tile
wide:
  %k = phi i32 [0,%choose],[%incr,%wide]
  %part = phi float [0.0,%choose],[%c,%wide]
  %c = call float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 %xbase, i32 %lane, i32 8, i32 %k, float %part)
  %incr = add i32 %k, 1
  %run = icmp ult i32 %incr, 256
  br i1 %run, label %wide, label %reduce, !llvm.loop !2
tile:
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  br i1 %kquant, label %ktile_pre, label %gtile
ktile_pre:
  %kblocks = lshr i32 %cols, 8
  br label %ktile
ktile:
  %kb = phi i32 [0,%ktile_pre],[%kb_next,%ktile]
  %kacc = phi float [0.0,%ktile_pre],[%kacc8,%ktile]
  %kw8 = call <8 x float> @unpack_k_block(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %kb)
  %kcol0 = shl i32 %kb, 8
  %kc0 = add i32 %kcol0, %lane
  %kacc8 = call float @mac8(ptr addrspace(1) %x, i32 %xbase, i32 %kc0, <8 x float> %kw8, float %kacc)
  %kb_next = add i32 %kb, 1
  %kb_again = icmp ult i32 %kb_next, %kblocks
  br i1 %kb_again, label %ktile, label %reduce, !llvm.loop !725
gtile:
  %j = phi i32 [0,%tile],[%inc,%gtile]
  %partial = phi float [0.0,%tile],[%b,%gtile]
  %b = call float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 %xbase, i32 %lane, i32 %kind, i32 %j, float %partial)
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, %n
  br i1 %again, label %gtile, label %reduce, !llvm.loop !0
reduce:
  %acc = phi float [%a,%single],[%b,%gtile],[%kacc8,%ktile],[%c,%wide]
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
define internal float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 %xbase, i32 %lane, i32 %kind, i32 %i, float %sum) alwaysinline {
  %col0 = shl i32 %i, 5
  %col = add i32 %col0, %lane
  %xi = add i32 %xbase, %col
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %input = load float, ptr addrspace(1) %xp
  %weight = call float @unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i)
  %acc = call float @llvm.fma.f32(float %input, float %weight, float %sum)
  ret float %acc
}

define internal float @unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i) alwaysinline {
  %col0 = shl i32 %i, 5
  %col = add i32 %col0, %lane
  %five = icmp eq i32 %kind, 13
  %blocksize = select i1 %five, i32 176, i32 144
  %b = lshr i32 %i, 3
  %g = and i32 %i, 7
  switch i32 %kind, label %q45 [i32 7, label %q51 i32 8, label %q8 i32 14, label %q6 i32 0, label %fp32 i32 30, label %bf16]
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
q51:
  ; GGML Q5_1: two halfs, a 32-bit high-bit mask, then 16 nibble pairs.
  %off51 = mul i32 %i, 24
  %p51 = getelementptr i8, ptr addrspace(1) %base, i32 %off51
  %d51 = call float @scale(ptr addrspace(1) %p51, i32 0)
  %m51 = call float @scale(ptr addrspace(1) %p51, i32 2)
  %hp51 = getelementptr i8, ptr addrspace(1) %p51, i32 4
  %mask51 = load i32, ptr addrspace(1) %hp51, align 1
  %bits51 = lshr i32 %mask51, %lane
  %bit51 = and i32 %bits51, 1
  %high51 = shl i32 %bit51, 4
  %idx51 = and i32 %lane, 15
  %pos51 = add i32 %idx51, 8
  %byte51 = call i32 @byte(ptr addrspace(1) %p51, i32 %pos51)
  %half51 = lshr i32 %lane, 4
  %shift51 = shl i32 %half51, 2
  %pair51 = lshr i32 %byte51, %shift51
  %low51 = and i32 %pair51, 15
  %code51 = or i32 %low51, %high51
  %q51f = uitofp i32 %code51 to float
  %scaled51 = fmul float %d51, %q51f
  %w51 = fadd float %scaled51, %m51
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
  %weight = phi float [%w51,%q51],[%w8,%q8],[%w6,%q6],[%w45,%q45],[%fw,%fp32],[%bf,%bf16]
  ret float %weight
}

define internal float @q6_elem(i32 %ql, i32 %lshift, i32 %qh, i32 %hshift, i16 %spair, i16 %sshift, float %d6) alwaysinline {
  %l0 = lshr i32 %ql, %lshift
  %l = and i32 %l0, 15
  %hb = lshr i32 %qh, %hshift
  %hb1 = and i32 %hb, 3
  %hb2 = shl i32 %hb1, 4
  %unsigned = or i32 %l, %hb2
  %signed = sub i32 %unsigned, 32
  %fv = sitofp i32 %signed to float
  %sb16 = lshr i16 %spair, %sshift
  %s6 = trunc i16 %sb16 to i8
  %sf = sitofp i8 %s6 to float
  %mul = fmul float %sf, %d6
  %w6 = fmul float %mul, %fv
  ret float %w6
}

define internal <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b) alwaysinline {
  %o6 = mul i32 %b, 210
  %p6 = getelementptr i8, ptr addrspace(1) %base, i32 %o6
  %d6 = call float @scale(ptr addrspace(1) %p6, i32 208)
  %sp192 = getelementptr i8, ptr addrspace(1) %p6, i32 192
  %scales = load <8 x i16>, ptr addrspace(1) %sp192, align 2
  %half = lshr i32 %lane, 4
  %sshift32 = shl i32 %half, 3
  %sshift = trunc i32 %sshift32 to i16
  %ql0 = call i32 @byte(ptr addrspace(1) %p6, i32 %lane)
  %li1 = add i32 %lane, 32
  %ql1 = call i32 @byte(ptr addrspace(1) %p6, i32 %li1)
  %li2 = add i32 %lane, 64
  %ql2 = call i32 @byte(ptr addrspace(1) %p6, i32 %li2)
  %li3 = add i32 %lane, 96
  %ql3 = call i32 @byte(ptr addrspace(1) %p6, i32 %li3)
  %hi0 = add i32 %lane, 128
  %qh0 = call i32 @byte(ptr addrspace(1) %p6, i32 %hi0)
  %hi1 = add i32 %lane, 160
  %qh1 = call i32 @byte(ptr addrspace(1) %p6, i32 %hi1)
  %sc0 = extractelement <8 x i16> %scales, i32 0
  %w0 = call float @q6_elem(i32 %ql0, i32 0, i32 %qh0, i32 0, i16 %sc0, i16 %sshift, float %d6)
  %v0 = insertelement <8 x float> poison, float %w0, i32 0
  %sc1 = extractelement <8 x i16> %scales, i32 1
  %w1 = call float @q6_elem(i32 %ql1, i32 0, i32 %qh0, i32 2, i16 %sc1, i16 %sshift, float %d6)
  %v1 = insertelement <8 x float> %v0, float %w1, i32 1
  %sc2 = extractelement <8 x i16> %scales, i32 2
  %w2 = call float @q6_elem(i32 %ql0, i32 4, i32 %qh0, i32 4, i16 %sc2, i16 %sshift, float %d6)
  %v2 = insertelement <8 x float> %v1, float %w2, i32 2
  %sc3 = extractelement <8 x i16> %scales, i32 3
  %w3 = call float @q6_elem(i32 %ql1, i32 4, i32 %qh0, i32 6, i16 %sc3, i16 %sshift, float %d6)
  %v3 = insertelement <8 x float> %v2, float %w3, i32 3
  %sc4 = extractelement <8 x i16> %scales, i32 4
  %w4 = call float @q6_elem(i32 %ql2, i32 0, i32 %qh1, i32 0, i16 %sc4, i16 %sshift, float %d6)
  %v4 = insertelement <8 x float> %v3, float %w4, i32 4
  %sc5 = extractelement <8 x i16> %scales, i32 5
  %w5 = call float @q6_elem(i32 %ql3, i32 0, i32 %qh1, i32 2, i16 %sc5, i16 %sshift, float %d6)
  %v5 = insertelement <8 x float> %v4, float %w5, i32 5
  %sc6 = extractelement <8 x i16> %scales, i32 6
  %w6 = call float @q6_elem(i32 %ql2, i32 4, i32 %qh1, i32 4, i16 %sc6, i16 %sshift, float %d6)
  %v6 = insertelement <8 x float> %v5, float %w6, i32 6
  %sc7 = extractelement <8 x i16> %scales, i32 7
  %w7 = call float @q6_elem(i32 %ql3, i32 4, i32 %qh1, i32 6, i16 %sc7, i16 %sshift, float %d6)
  %v7 = insertelement <8 x float> %v6, float %w7, i32 7
  ret <8 x float> %v7
}

define internal i32 @q45_scale_hi(i32 %sbyte, i32 %c4) alwaysinline {
  %top = lshr i32 %sbyte, 6
  %hi = shl i32 %top, 4
  %res = or i32 %hi, %c4
  ret i32 %res
}

define internal float @q45_elem(i32 %bits, i32 %lshift, i32 %flags, i32 %g, i1 %five, i32 %su, i32 %mu, half %dh0, half %dh1) alwaysinline {
  %d = fpext half %dh0 to float
  %dm = fpext half %dh1 to float
  %lb = lshr i32 %bits, %lshift
  %ln = and i32 %lb, 15
  %fl = lshr i32 %flags, %g
  %flag = and i32 %fl, 1
  %bit = shl i32 %flag, 4
  %bit5 = select i1 %five, i32 %bit, i32 0
  %raw = or i32 %ln, %bit5
  %q = uitofp i32 %raw to float
  %s = uitofp i32 %su to float
  %m = uitofp i32 %mu to float
  %ds = fmul float %d, %s
  %scaled = fmul float %ds, %q
  %bias = fmul float %dm, %m
  %w45 = fsub float %scaled, %bias
  ret float %w45
}

define internal <8 x float> @unpack_q45_block(ptr addrspace(1) %base, i32 %lane, i1 %five, i32 %b) alwaysinline {
entry:
  %blocksize = select i1 %five, i32 176, i32 144
  %off = mul i32 %b, %blocksize
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %off
  %dh = load <2 x half>, ptr addrspace(1) %p, align 2
  %dh0 = extractelement <2 x half> %dh, i32 0
  %dh1 = extractelement <2 x half> %dh, i32 1
  %p4 = getelementptr i8, ptr addrspace(1) %p, i32 4
  %sc3 = load <3 x i32>, ptr addrspace(1) %p4, align 4
  %wsa = extractelement <3 x i32> %sc3, i32 0
  %wsb = extractelement <3 x i32> %sc3, i32 1
  %wsc = extractelement <3 x i32> %sc3, i32 2
  br i1 %five, label %load_qh, label %after_qh
load_qh:
  %hbidx = add i32 %lane, 16
  %fl5 = call i32 @byte(ptr addrspace(1) %p, i32 %hbidx)
  br label %after_qh
after_qh:
  %flags = phi i32 [0,%entry],[%fl5,%load_qh]
  %qs = select i1 %five, i32 48, i32 16
  %qbase = add i32 %qs, %lane
  %bits0 = call i32 @byte(ptr addrspace(1) %p, i32 %qbase)
  %qi1 = add i32 %qbase, 32
  %bits1 = call i32 @byte(ptr addrspace(1) %p, i32 %qi1)
  %qi2 = add i32 %qbase, 64
  %bits2 = call i32 @byte(ptr addrspace(1) %p, i32 %qi2)
  %qi3 = add i32 %qbase, 96
  %bits3 = call i32 @byte(ptr addrspace(1) %p, i32 %qi3)
  %sa0 = and i32 %wsa, 255
  %sb0 = and i32 %wsb, 255
  %sc0 = and i32 %wsc, 255
  %su0 = and i32 %sa0, 63
  %mu0 = and i32 %sb0, 63
  %sa1_s = lshr i32 %wsa, 8
  %sb1_s = lshr i32 %wsb, 8
  %sc1_s = lshr i32 %wsc, 8
  %sa1 = and i32 %sa1_s, 255
  %sb1 = and i32 %sb1_s, 255
  %sc1 = and i32 %sc1_s, 255
  %su1 = and i32 %sa1, 63
  %mu1 = and i32 %sb1, 63
  %sa2_s = lshr i32 %wsa, 16
  %sb2_s = lshr i32 %wsb, 16
  %sc2_s = lshr i32 %wsc, 16
  %sa2 = and i32 %sa2_s, 255
  %sb2 = and i32 %sb2_s, 255
  %sc2 = and i32 %sc2_s, 255
  %su2 = and i32 %sa2, 63
  %mu2 = and i32 %sb2, 63
  %sa3 = lshr i32 %wsa, 24
  %sb3 = lshr i32 %wsb, 24
  %sc3b = lshr i32 %wsc, 24
  %su3 = and i32 %sa3, 63
  %mu3 = and i32 %sb3, 63
  %sc0_lo = and i32 %sc0, 15
  %sc0_hi = lshr i32 %sc0, 4
  %su4 = call i32 @q45_scale_hi(i32 %sa0, i32 %sc0_lo)
  %mu4 = call i32 @q45_scale_hi(i32 %sb0, i32 %sc0_hi)
  %sc1_lo = and i32 %sc1, 15
  %sc1_hi = lshr i32 %sc1, 4
  %su5 = call i32 @q45_scale_hi(i32 %sa1, i32 %sc1_lo)
  %mu5 = call i32 @q45_scale_hi(i32 %sb1, i32 %sc1_hi)
  %sc2_lo = and i32 %sc2, 15
  %sc2_hi = lshr i32 %sc2, 4
  %su6 = call i32 @q45_scale_hi(i32 %sa2, i32 %sc2_lo)
  %mu6 = call i32 @q45_scale_hi(i32 %sb2, i32 %sc2_hi)
  %sc3_lo = and i32 %sc3b, 15
  %sc3_hi = lshr i32 %sc3b, 4
  %su7 = call i32 @q45_scale_hi(i32 %sa3, i32 %sc3_lo)
  %mu7 = call i32 @q45_scale_hi(i32 %sb3, i32 %sc3_hi)
  %w0 = call float @q45_elem(i32 %bits0, i32 0, i32 %flags, i32 0, i1 %five, i32 %su0, i32 %mu0, half %dh0, half %dh1)
  %v0 = insertelement <8 x float> poison, float %w0, i32 0
  %w1 = call float @q45_elem(i32 %bits0, i32 4, i32 %flags, i32 1, i1 %five, i32 %su1, i32 %mu1, half %dh0, half %dh1)
  %v1 = insertelement <8 x float> %v0, float %w1, i32 1
  %w2 = call float @q45_elem(i32 %bits1, i32 0, i32 %flags, i32 2, i1 %five, i32 %su2, i32 %mu2, half %dh0, half %dh1)
  %v2 = insertelement <8 x float> %v1, float %w2, i32 2
  %w3 = call float @q45_elem(i32 %bits1, i32 4, i32 %flags, i32 3, i1 %five, i32 %su3, i32 %mu3, half %dh0, half %dh1)
  %v3 = insertelement <8 x float> %v2, float %w3, i32 3
  %w4 = call float @q45_elem(i32 %bits2, i32 0, i32 %flags, i32 4, i1 %five, i32 %su4, i32 %mu4, half %dh0, half %dh1)
  %v4 = insertelement <8 x float> %v3, float %w4, i32 4
  %w5 = call float @q45_elem(i32 %bits2, i32 4, i32 %flags, i32 5, i1 %five, i32 %su5, i32 %mu5, half %dh0, half %dh1)
  %v5 = insertelement <8 x float> %v4, float %w5, i32 5
  %w6 = call float @q45_elem(i32 %bits3, i32 0, i32 %flags, i32 6, i1 %five, i32 %su6, i32 %mu6, half %dh0, half %dh1)
  %v6 = insertelement <8 x float> %v5, float %w6, i32 6
  %w7 = call float @q45_elem(i32 %bits3, i32 4, i32 %flags, i32 7, i1 %five, i32 %su7, i32 %mu7, half %dh0, half %dh1)
  %v7 = insertelement <8 x float> %v6, float %w7, i32 7
  ret <8 x float> %v7
}

define internal <8 x float> @unpack_k_block(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %b) alwaysinline {
  %is6 = icmp eq i32 %kind, 14
  br i1 %is6, label %q6, label %q45
q6:
  %v6 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  ret <8 x float> %v6
q45:
  %five = icmp eq i32 %kind, 13
  %v45 = call <8 x float> @unpack_q45_block(ptr addrspace(1) %base, i32 %lane, i1 %five, i32 %b)
  ret <8 x float> %v45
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

; x = q[2048], k[2048], v[4096]. params = decay[32], beta[32].
define amdgpu_kernel void @delta_slots7(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, ptr addrspace(1) %backup, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %h = lshr i32 %r, 7
  %head = and i32 %h, 15
  %off = shl i32 %head, 5
  %idx = add i32 %off, %lane
  %start = shl i32 %r, 5
  %col = add i32 %start, %lane
  %sp = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col
  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %steps, label %history
history:
  %old = load <4 x float>, ptr addrspace(1) %sp
  br label %steps
; Keep each state row in registers across positions. Only the last row
; update goes back to memory, but each position needs a separate score.
steps:
  %t = phi i32 [0,%entry],[0,%history],[%next,%resume]
  %stateRow = phi <4 x float> [zeroinitializer,%entry],[%old,%history],[%new,%resume]
  %xo = mul i32 %t, 12288
  %yo = mul i32 %t, 4096
  %po = mul i32 %t, 64
  %x = getelementptr float, ptr addrspace(1) %inputs, i32 %xo
  %y = getelementptr float, ptr addrspace(1) %outputs, i32 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po
  %qp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx
  %kp = getelementptr float, ptr addrspace(1) %qp, i32 2048
  %q = load <4 x float>, ptr addrspace(1) %qp
  %k = load <4 x float>, ptr addrspace(1) %kp
  %di = add i32 %h, 0
  %dp = getelementptr float, ptr addrspace(1) %params, i32 %di
  %d = load float, ptr addrspace(1) %dp
  %d0 = insertelement <4 x float> poison, float %d, i32 0
  %decay = shufflevector <4 x float> %d0, <4 x float> poison, <4 x i32> zeroinitializer
  %row = fmul <4 x float> %stateRow, %decay
  %pred = call float @dot128(<4 x float> %row, <4 x float> %k, i32 %lane)
  %vi = add i32 %r, 4096
  %vp = getelementptr float, ptr addrspace(1) %x, i32 %vi
  %v = load float, ptr addrspace(1) %vp
  %bi = add i32 %h, 32
  %bp = getelementptr float, ptr addrspace(1) %params, i32 %bi
  %beta = load float, ptr addrspace(1) %bp
  %err = fsub float %v, %pred
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %change = fmul <4 x float> %k, %f
  %new = fadd <4 x float> %row, %change
  %score = call float @dot128(<4 x float> %new, <4 x float> %q, i32 %lane)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %r
  store float %score, ptr addrspace(1) %dst
  br label %advance
advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  ; A rejected suffix needs the exact state after the accepted prefix.
  %save = icmp ne ptr addrspace(1) %backup, null
  %checkpoint = and i1 %more, %save
  br i1 %checkpoint, label %snapshot, label %resume
snapshot:
  %firstSlot = icmp eq i32 %t, 0
  %secondSlot = icmp eq i32 %t, 1
  %thirdSlot = icmp eq i32 %t, 2
  %fourthSlot = icmp eq i32 %t, 3
  %fifthSlot = icmp eq i32 %t, 4
  %sixthSlot = icmp eq i32 %t, 5
  %last2 = select i1 %sixthSlot, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh
  %last3 = select i1 %fifthSlot, ptr addrspace(1) %fifth, ptr addrspace(1) %last2
  %last4 = select i1 %fourthSlot, ptr addrspace(1) %fourth, ptr addrspace(1) %last3
  %last5 = select i1 %thirdSlot, ptr addrspace(1) %third, ptr addrspace(1) %last4
  %later = select i1 %secondSlot, ptr addrspace(1) %second, ptr addrspace(1) %last5
  %slot = select i1 %firstSlot, ptr addrspace(1) %backup, ptr addrspace(1) %later
  %saved = getelementptr <4 x float>, ptr addrspace(1) %slot, i32 %col
  store <4 x float> %new, ptr addrspace(1) %saved
  br label %resume
resume:
  br i1 %more, label %steps, label %done
done:
  store <4 x float> %new, ptr addrspace(1) %sp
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
  %value = call float @swiglu_value(ptr addrspace(1) %gate, ptr addrspace(1) %up, i32 %i)
  %gp = getelementptr float, ptr addrspace(1) %gate, i32 %i
  store float %value, ptr addrspace(1) %gp
  ret void
}

define internal float @swiglu_value(ptr addrspace(1) %gate, ptr addrspace(1) %up, i32 %i) alwaysinline {
  %gp = getelementptr float, ptr addrspace(1) %gate, i32 %i
  %uptr = getelementptr float, ptr addrspace(1) %up, i32 %i
  %g = load float, ptr addrspace(1) %gp
  %u = load float, ptr addrspace(1) %uptr
  %sig = call float @sigmoid(float %g)
  %act = fmul float %g, %sig
  %value = fmul float %act, %u
  ret float %value
}

; Sum routed experts in router order, then add the gated shared expert.
define amdgpu_kernel void @mix_experts(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate) #0 {
  call void @mix_routed(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 2048, i32 8, ptr addrspace(1) %shared)
  ret void
}

define amdgpu_kernel void @mix_flash_next(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate) #0 {
  call void @mix_routed(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 2560, i32 10, ptr addrspace(1) %shared)
  ret void
}

define internal void @mix_routed(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 %width, i32 %routes, ptr addrspace(1) %output) alwaysinline {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %i = call i32 @feature()
  %base = mul i32 %t, %width
  %dst = add i32 %base, %i
  %gptr = getelementptr float, ptr addrspace(1) %gate, i32 %t
  %slots = mul i32 %t, %routes
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %route = add i32 %slots, %j
  %offset = mul i32 %route, %width
  %index = add i32 %offset, %i
  %pp = getelementptr float, ptr addrspace(1) %parts, i32 %index
  %wp = getelementptr float, ptr addrspace(1) %weights, i32 %route
  %p = load float, ptr addrspace(1) %pp
  %w = load float, ptr addrspace(1) %wp
  %prod = fmul float %p, %w
  %sum = fadd float %acc, %prod
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, %routes
  br i1 %more, label %loop, label %write
write:
  %sp = getelementptr float, ptr addrspace(1) %shared, i32 %dst
  %s = load float, ptr addrspace(1) %sp
  %g = load float, ptr addrspace(1) %gptr
  %sig = call float @sigmoid(float %g)
  %scaled = fmul float %sig, %s
  %result = fadd float %sum, %scaled
  %op = getelementptr float, ptr addrspace(1) %output, i32 %dst
  store float %result, ptr addrspace(1) %op
  ret void
}

; One lane handles 16 contiguous channels. Down wrote even channels
; followed by odd channels, so one shuffle restores order for all 8 slots.
define amdgpu_kernel void @mix_half(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %i = call i32 @feature()
  %base = shl i32 %t, 7
  %dst = add i32 %base, %i
  %sp = getelementptr <16 x float>, ptr addrspace(1) %shared, i32 %dst
  %result = call <16 x float> @mix_half_value(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 %t, i32 %i)
  store <16 x float> %result, ptr addrspace(1) %sp, align 16
  ret void
}

define internal <16 x float> @mix_half_value(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 %t, i32 %i) alwaysinline {
entry:
  %base = shl i32 %t, 7
  %dst = add i32 %base, %i
  %gptr = getelementptr float, ptr addrspace(1) %gate, i32 %t
  %slots = shl i32 %t, 3
  br label %loop
loop:
  %j = phi i32 [0,%entry],[%next,%loop]
  %acc = phi <16 x float> [zeroinitializer,%entry],[%sum,%loop]
  %route = add i32 %slots, %j
  %offset = shl i32 %route, 7
  %index = add i32 %offset, %i
  %pp = getelementptr <16 x half>, ptr addrspace(1) %parts, i32 %index
  %wp = getelementptr float, ptr addrspace(1) %weights, i32 %route
  %p = load <16 x half>, ptr addrspace(1) %pp, align 16
  %v = fpext <16 x half> %p to <16 x float>
  %w = load float, ptr addrspace(1) %wp
  %w0 = insertelement <16 x float> poison, float %w, i32 0
  %wv = shufflevector <16 x float> %w0, <16 x float> poison, <16 x i32> zeroinitializer
  %prod = fmul <16 x float> %v, %wv
  %sum = fadd <16 x float> %acc, %prod
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %write, !llvm.loop !0
write:
  %sp = getelementptr <16 x float>, ptr addrspace(1) %shared, i32 %dst
  %s = load <16 x float>, ptr addrspace(1) %sp, align 16
  %g = load float, ptr addrspace(1) %gptr
  %sig = call float @sigmoid(float %g)
  %g0 = insertelement <16 x float> poison, float %sig, i32 0
  %gv = shufflevector <16 x float> %g0, <16 x float> poison, <16 x i32> zeroinitializer
  %scaled = fmul <16 x float> %gv, %s
  %ordered = shufflevector <16 x float> %sum, <16 x float> poison, <16 x i32> <i32 0,i32 8,i32 1,i32 9,i32 2,i32 10,i32 3,i32 11,i32 4,i32 12,i32 5,i32 13,i32 6,i32 14,i32 7,i32 15>
  %result = fadd <16 x float> %ordered, %scaled
  ret <16 x float> %result
}

define internal void @hc_silu(ptr addrspace(1) %z, i32 %i) alwaysinline {
  %p = getelementptr float, ptr addrspace(1) %z, i32 %i
  %v = load float, ptr addrspace(1) %p
  %a = fmul float %v, 0.25
  %s = call float @sigmoid(float %a)
  %out = fmul float %a, %s
  store float %out, ptr addrspace(1) %p
  ret void
}

define amdgpu_kernel void @flash_next_activate(ptr addrspace(1) %z) #0 {
  %i = call i32 @feature()
  call void @hc_silu(ptr addrspace(1) %z, i32 %i)
  ret void
}

; Hyper-connection bottleneck. Only the first 256 outputs are activated.
; The optional four injection coefficients immediately following them stay raw.
define amdgpu_kernel void @hc_activate(ptr addrspace(1) %input, ptr addrspace(1) %outbuf, i32 %rows) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %start = mul i32 %t, %rows
  %z = getelementptr float, ptr addrspace(1) %input, i32 %start
  %i = call i32 @feature()
  call void @hc_silu(ptr addrspace(1) %z, i32 %i)
  %h = add i32 %i, 256
  %extra = icmp ult i32 %h, %rows
  br i1 %extra, label %inject, label %done
inject:
  %src = getelementptr float, ptr addrspace(1) %z, i32 %h
  %coeff = load float, ptr addrspace(1) %src
  %off = mul i32 %t, 4
  %pos = add i32 %off, %i
  %dst = getelementptr float, ptr addrspace(1) %outbuf, i32 %pos
  store float %coeff, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; One thread per hidden channel, four residual streams.
define amdgpu_kernel void @hc_mix(ptr addrspace(1) %inputs, ptr addrspace(1) %gates, ptr addrspace(1) %outputs) #0 {
  call void @hc_mix_body(ptr addrspace(1) %inputs, ptr addrspace(1) %gates, ptr addrspace(1) %outputs, i32 2048, i32 8192)
  ret void
}

define amdgpu_kernel void @flash_next_hc(ptr addrspace(1) %inputs, ptr addrspace(1) %gates, ptr addrspace(1) %outputs) #0 {
  call void @hc_mix_body(ptr addrspace(1) %inputs, ptr addrspace(1) %gates, ptr addrspace(1) %outputs, i32 2560, i32 10240)
  ret void
}

define internal void @hc_mix_body(ptr addrspace(1) %inputs, ptr addrspace(1) %gates, ptr addrspace(1) %outputs, i32 %width, i32 %wide) alwaysinline {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %start = mul i32 %t, %wide
  %end = mul i32 %t, %width
  %x = getelementptr float, ptr addrspace(1) %inputs, i32 %start
  %gate = getelementptr float, ptr addrspace(1) %gates, i32 %start
  %out = getelementptr float, ptr addrspace(1) %outputs, i32 %end
  %i = call i32 @feature()
  br label %loop
loop:
  %j = phi i32 [%i,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %j
  %gp = getelementptr float, ptr addrspace(1) %gate, i32 %j
  %v = load float, ptr addrspace(1) %xp
  %g = load float, ptr addrspace(1) %gp
  %s = call float @sigmoid(float %g)
  %weighted = fmul float %v, %s
  %part = fmul float %weighted, 0.25
  %sum = fadd float %acc, %part
  %next = add i32 %j, %width
  %more = icmp ult i32 %next, %wide
  br i1 %more, label %loop, label %write
write:
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %i
  store float %sum, ptr addrspace(1) %dst
  ret void
}

; Four channels per lane. Normalize Q/K in-wave and snapshot raw history before advancing.
define amdgpu_kernel void @conv_norm_slots7(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %backup, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh) #0 {
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %backup, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh, i32 2048, i32 3072)
  ret void
}

define amdgpu_kernel void @conv_norm27(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens) #0 {
  call void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) null, i32 2560, i32 2560)
  ret void
}

; Strides are in float4 units. Only the 35B layout appends gate values.
define internal void @conv_norm_impl(ptr addrspace(1) %inputs, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %tokens, ptr addrspace(1) %backup, ptr addrspace(1) %second, ptr addrspace(1) %third, ptr addrspace(1) %fourth, ptr addrspace(1) %fifth, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh, i32 %channels, i32 %pitch) alwaysinline {
entry:
  %i = call i32 @feature()
  %h0 = getelementptr <4 x float>, ptr addrspace(1) %history, i32 %i
  %h1 = getelementptr <4 x float>, ptr addrspace(1) %h0, i32 %channels
  %h2 = getelementptr <4 x float>, ptr addrspace(1) %h1, i32 %channels
  %a = load <4 x float>, ptr addrspace(1) %h0
  %b = load <4 x float>, ptr addrspace(1) %h1
  %c = load <4 x float>, ptr addrspace(1) %h2
  %clear = icmp ne i32 %reset, 0
  %init0 = select i1 %clear, <4 x float> zeroinitializer, <4 x float> %a
  %init1 = select i1 %clear, <4 x float> zeroinitializer, <4 x float> %b
  %init2 = select i1 %clear, <4 x float> zeroinitializer, <4 x float> %c
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %qk = icmp ult i32 %i, 1024
  %wp = getelementptr <16 x float>, ptr addrspace(1) %w, i32 %i
  %weights = load <16 x float>, ptr addrspace(1) %wp, align 4
  %w0 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 0, i32 4, i32 8, i32 12>
  %w1 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 1, i32 5, i32 9, i32 13>
  %w2 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 2, i32 6, i32 10, i32 14>
  %w3 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 3, i32 7, i32 11, i32 15>
  br label %step
step:
  %t = phi i32 [0,%entry],[%next,%resume]
  %u0 = phi <4 x float> [%init0,%entry],[%u1,%resume]
  %u1 = phi <4 x float> [%init1,%entry],[%u2,%resume]
  %u2 = phi <4 x float> [%init2,%entry],[%v,%resume]
  %base = mul i32 %t, %pitch
  %index = add i32 %base, %i
  %xp = getelementptr <4 x float>, ptr addrspace(1) %inputs, i32 %index
  %v = load <4 x float>, ptr addrspace(1) %xp
  %p0 = fmul <4 x float> %u0, %w0
  %p1 = fmul <4 x float> %u1, %w1
  %p2 = fmul <4 x float> %u2, %w2
  %p3 = fmul <4 x float> %v, %w3
  %s0 = fadd <4 x float> %p3, %p0
  %s1 = fadd <4 x float> %s0, %p1
  %s2 = fadd <4 x float> %s1, %p2
  %neg = fmul <4 x float> %s2, splat (float 0xBFF7154760000000)
  %e = call <4 x float> @llvm.exp2.v4f32(<4 x float> %neg)
  %den = fadd <4 x float> %e, splat (float 1.0)
  %sig = fdiv <4 x float> splat (float 1.0), %den
  %out = fmul <4 x float> %s2, %sig
  br i1 %qk, label %normalize, label %store
normalize:
  %norm = call <4 x float> @head_norm(<4 x float> %out, i32 %lane, i1 false)
  br label %store
store:
  %result = phi <4 x float> [%norm,%normalize],[%out,%step]
  store <4 x float> %result, ptr addrspace(1) %xp
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  %save = icmp ne ptr addrspace(1) %backup, null
  %checkpoint = and i1 %more, %save
  br i1 %checkpoint, label %snapshot, label %resume
snapshot:
  %firstSlot = icmp eq i32 %t, 0
  %secondSlot = icmp eq i32 %t, 1
  %thirdSlot = icmp eq i32 %t, 2
  %fourthSlot = icmp eq i32 %t, 3
  %fifthSlot = icmp eq i32 %t, 4
  %sixthSlot = icmp eq i32 %t, 5
  %last2 = select i1 %sixthSlot, ptr addrspace(1) %sixth, ptr addrspace(1) %seventh
  %last3 = select i1 %fifthSlot, ptr addrspace(1) %fifth, ptr addrspace(1) %last2
  %last4 = select i1 %fourthSlot, ptr addrspace(1) %fourth, ptr addrspace(1) %last3
  %last5 = select i1 %thirdSlot, ptr addrspace(1) %third, ptr addrspace(1) %last4
  %later = select i1 %secondSlot, ptr addrspace(1) %second, ptr addrspace(1) %last5
  %slot = select i1 %firstSlot, ptr addrspace(1) %backup, ptr addrspace(1) %later
  %s0p = getelementptr <4 x float>, ptr addrspace(1) %slot, i32 %i
  %s1p = getelementptr <4 x float>, ptr addrspace(1) %s0p, i32 %channels
  %s2p = getelementptr <4 x float>, ptr addrspace(1) %s1p, i32 %channels
  store <4 x float> %u1, ptr addrspace(1) %s0p
  store <4 x float> %u2, ptr addrspace(1) %s1p
  store <4 x float> %v, ptr addrspace(1) %s2p
  br label %resume
resume:
  br i1 %more, label %step, label %finish, !llvm.loop !0
finish:
  store <4 x float> %u1, ptr addrspace(1) %h0
  store <4 x float> %u2, ptr addrspace(1) %h1
  store <4 x float> %v, ptr addrspace(1) %h2
  ret void
}

; One wave per 128-wide head. Q/K use L2, DeltaNet output uses gated RMSNorm.
declare float @llvm.sqrt.f32(float)
declare <4 x float> @llvm.exp2.v4f32(<4 x float>)
define internal <4 x float> @head_norm(<4 x float> %v, i32 %lane, i1 %gated) alwaysinline {
  %sum = call float @dot128(<4 x float> %v, <4 x float> %v, i32 %lane)
  ; RMSNorm(v / sqrt(128)) = v / sqrt(sum(v*v)/128 + 128*eps)
  %mean = fmul float %sum, 0.0078125
  %rms = fadd float %mean, 0x3F20C6F7A0000000
  %l2 = fadd float %sum, 0x3EB0C6F7A0000000
  %var = select i1 %gated, float %rms, float %l2
  %root = call float @llvm.sqrt.f32(float %var)
  %scale = fdiv float 1.0, %root
  %first = insertelement <4 x float> poison, float %scale, i32 0
  %scales = shufflevector <4 x float> %first, <4 x float> poison, <4 x i32> zeroinitializer
  %normalized = fmul <4 x float> %v, %scales
  ret <4 x float> %normalized
}

define amdgpu_kernel void @normalize_head(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight) #0 {
  call void @head_body(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) null, i32 0, i1 false)
  ret void
}

define amdgpu_kernel void @head_w8a8(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %dst, i32 %n) #0 {
  call void @head_body(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %dst, i32 %n, i1 false)
  ret void
}

define amdgpu_kernel void @head_half(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %dst, i32 %n) #0 {
  call void @head_body(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %dst, i32 %n, i1 true)
  ret void
}

define internal void @head_body(ptr addrspace(1) %x, ptr addrspace(1) %gate, ptr addrspace(1) %weight, ptr addrspace(1) %dst, i32 %n, i1 %halfPack) alwaysinline {
entry:
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  ; Pitch in float4 units: 12288 QKV/gate inputs or 4096 output floats.
  %gated = icmp ne ptr addrspace(1) %gate, null
  %token = call i32 @llvm.amdgcn.workgroup.id.y()
  %pack = icmp ne ptr addrspace(1) %dst, null
  %last = sub i32 %n, 1
  %t = call i32 @llvm.umin.i32(i32 %token, i32 %last)
  %pitch = select i1 %gated, i32 1024, i32 3072
  %base = mul i32 %t, %pitch
  %index = add i32 %base, %i
  %xp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %index
  %v = load <4 x float>, ptr addrspace(1) %xp
  %normalized = call <4 x float> @head_norm(<4 x float> %v, i32 %lane, i1 %gated)
  br i1 %gated, label %apply, label %write
apply:
  %wp = getelementptr <4 x float>, ptr addrspace(1) %weight, i32 %lane
  %gb = mul i32 %t, 3072
  %gi = add i32 %gb, %i
  %gp = getelementptr <4 x float>, ptr addrspace(1) %gate, i32 %gi
  %w = load <4 x float>, ptr addrspace(1) %wp
  %g = load <4 x float>, ptr addrspace(1) %gp
  %neg = fmul <4 x float> %g, splat (float 0xBFF7154760000000)
  %e = call <4 x float> @llvm.exp2.v4f32(<4 x float> %neg)
  %den = fadd <4 x float> %e, splat (float 1.0)
  %sig = fdiv <4 x float> splat (float 1.0), %den
  %weighted = fmul <4 x float> %normalized, %w
  %out = fmul <4 x float> %weighted, %sig
  br label %write
write:
  %value = phi <4 x float> [%normalized,%entry],[%out,%apply]
  br i1 %halfPack, label %pack_fp16, label %check_quant
pack_fp16:
  %validTok = icmp ult i32 %token, %n
  %hraw = fptrunc <4 x float> %value to <4 x half>
  %hout = select i1 %validTok, <4 x half> %hraw, <4 x half> zeroinitializer
  %b16 = lshr i32 %token, 4
  %tok16 = and i32 %token, 15
  %k32 = lshr i32 %i, 3
  %i4 = shl i32 %i, 2
  %half16 = and i32 %i4, 16
  %sub4 = and i32 %i, 3
  %bOff = shl i32 %b16, 12
  %kOff = shl i32 %k32, 5
  %bk = add i32 %bOff, %kOff
  %bkh = add i32 %bk, %half16
  %vec16 = add i32 %bkh, %tok16
  %vec4Base = shl i32 %vec16, 2
  %vec4Idx = add i32 %vec4Base, %sub4
  %hp = getelementptr <4 x half>, ptr addrspace(1) %dst, i32 %vec4Idx
  store <4 x half> %hout, ptr addrspace(1) %hp, align 8
  ret void
check_quant:
  br i1 %pack, label %quantize, label %plain
quantize:
  %k = shl i32 %i, 2
  call void @w8a8_quant(ptr addrspace(1) %dst, <4 x float> %value, i32 %lane, i32 %token, i32 4096, i32 %k)
  ret void
plain:
  store <4 x float> %value, ptr addrspace(1) %xp
  ret void
}

; One wave owns a 128-channel head for 32 tokens. Only tile zero
; consumes and replaces history. Other tiles read immutable raw QKV.
define amdgpu_kernel void @conv_heads(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst) #0 {
  call void @conv_heads_impl(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst, i1 false, i32 3072, i32 2048)
  ret void
}

define amdgpu_kernel void @conv_boundary(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst) #0 {
  call void @conv_heads_impl(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst, i1 true, i32 3072, i32 2048)
  ret void
}

define amdgpu_kernel void @conv_boundary27(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst) #0 {
  call void @conv_heads_impl(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst, i1 true, i32 2560, i32 2560)
  ret void
}

define internal void @conv_heads_impl(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %history, i32 %reset, i32 %n, ptr addrspace(1) %dst, i1 %boundary, i32 %pitch, i32 %channels) alwaysinline {
entry:
  %i = call i32 @feature()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %shift = select i1 %boundary, i32 7, i32 5
  %start = shl i32 %tile, %shift
  ; Strides in float4s. The 35B projection includes gate rows. The
  ; 48-head projection has separate gate storage and a wider V.
  %hstride2 = mul i32 %channels, 2
  %back1 = sub i32 0, %pitch
  %back2 = mul i32 %pitch, -2
  %back3 = mul i32 %pitch, -3
  %base = mul i32 %start, %pitch
  %offset = add i32 %base, %i
  %xp = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %offset
  %dp = getelementptr <4 x float>, ptr addrspace(1) %dst, i32 %offset
  %hp = getelementptr <4 x float>, ptr addrspace(1) %history, i32 %i
  %first = icmp eq i32 %tile, 0
  %clear = icmp ne i32 %reset, 0
  %zero = and i1 %first, %clear
  %qk = icmp ult i32 %i, 1024
  %wp = getelementptr <16 x float>, ptr addrspace(1) %w, i32 %i
  %weights = load <16 x float>, ptr addrspace(1) %wp, align 4
  %w0 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 0, i32 4, i32 8, i32 12>
  %w1 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 1, i32 5, i32 9, i32 13>
  %w2 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 2, i32 6, i32 10, i32 14>
  %w3 = shufflevector <16 x float> %weights, <16 x float> poison, <4 x i32> <i32 3, i32 7, i32 11, i32 15>
  %h0 = getelementptr <4 x float>, ptr addrspace(1) %hp, i32 0
  %prev0 = getelementptr <4 x float>, ptr addrspace(1) %xp, i32 %back3
  %src0 = select i1 %first, ptr addrspace(1) %h0, ptr addrspace(1) %prev0
  %v0 = load <4 x float>, ptr addrspace(1) %src0, align 16
  %init0 = select i1 %zero, <4 x float> zeroinitializer, <4 x float> %v0
  %h1 = getelementptr <4 x float>, ptr addrspace(1) %hp, i32 %channels
  %prev1 = getelementptr <4 x float>, ptr addrspace(1) %xp, i32 %back2
  %src1 = select i1 %first, ptr addrspace(1) %h1, ptr addrspace(1) %prev1
  %v1 = load <4 x float>, ptr addrspace(1) %src1, align 16
  %init1 = select i1 %zero, <4 x float> zeroinitializer, <4 x float> %v1
  %h2 = getelementptr <4 x float>, ptr addrspace(1) %hp, i32 %hstride2
  %prev2 = getelementptr <4 x float>, ptr addrspace(1) %xp, i32 %back1
  %src2 = select i1 %first, ptr addrspace(1) %h2, ptr addrspace(1) %prev2
  %v2 = load <4 x float>, ptr addrspace(1) %src2, align 16
  %init2 = select i1 %zero, <4 x float> zeroinitializer, <4 x float> %v2
  br i1 %first, label %save, label %begin
save:
  %end = mul i32 %n, %pitch
  %tail = getelementptr <4 x float>, ptr addrspace(1) %xp, i32 %end
  %last0 = getelementptr <4 x float>, ptr addrspace(1) %tail, i32 %back3
  %next0 = load <4 x float>, ptr addrspace(1) %last0, align 16
  store <4 x float> %next0, ptr addrspace(1) %h0, align 16
  %last1 = getelementptr <4 x float>, ptr addrspace(1) %tail, i32 %back2
  %next1 = load <4 x float>, ptr addrspace(1) %last1, align 16
  store <4 x float> %next1, ptr addrspace(1) %h1, align 16
  %last2 = getelementptr <4 x float>, ptr addrspace(1) %tail, i32 %back1
  %next2 = load <4 x float>, ptr addrspace(1) %last2, align 16
  store <4 x float> %next2, ptr addrspace(1) %h2, align 16
  br label %begin
begin:
  %left = sub i32 %n, %start
  %limit = select i1 %boundary, i32 3, i32 32
  %steps = call i32 @llvm.umin.i32(i32 %left, i32 %limit)
  br label %loop
loop:
  %t = phi i32 [0,%begin],[%next,%store]
  %u0 = phi <4 x float> [%init0,%begin],[%u1,%store]
  %u1 = phi <4 x float> [%init1,%begin],[%u2,%store]
  %u2 = phi <4 x float> [%init2,%begin],[%v,%store]
  %off = mul i32 %t, %pitch
  %src = getelementptr <4 x float>, ptr addrspace(1) %xp, i32 %off
  %v = load <4 x float>, ptr addrspace(1) %src, align 16
  %p0 = fmul <4 x float> %u0, %w0
  %p1 = fmul <4 x float> %u1, %w1
  %p2 = fmul <4 x float> %u2, %w2
  %p3 = fmul <4 x float> %v, %w3
  %s0 = fadd <4 x float> %p3, %p0
  %s1 = fadd <4 x float> %s0, %p1
  %s2 = fadd <4 x float> %s1, %p2
  %neg = fmul <4 x float> %s2, splat (float 0xBFF7154760000000)
  %e = call <4 x float> @llvm.exp2.v4f32(<4 x float> %neg)
  %den = fadd <4 x float> %e, splat (float 1.0)
  %sig = fdiv <4 x float> splat (float 1.0), %den
  %out = fmul <4 x float> %s2, %sig
  br i1 %qk, label %normalize, label %store
normalize:
  %norm = call <4 x float> @head_norm(<4 x float> %out, i32 %lane, i1 false)
  br label %store
store:
  %result = phi <4 x float> [%norm,%normalize],[%out,%loop]
  %target = getelementptr <4 x float>, ptr addrspace(1) %dp, i32 %off
  store <4 x float> %result, ptr addrspace(1) %target, align 16
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %steps
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  ret void
}

; Two-stage greedy selection, following Gufo's ArgmaxPartial/Finish.
; A wave owns a strided subset. On the final pass it reads 512 winning IDs.
; Non-finite logits outrank everything and are reported as an error.
declare float @llvm.fabs.f32(float)
define amdgpu_kernel void @argmax(ptr addrspace(1) %all_logits, ptr addrspace(1) %all_partials, ptr addrspace(1) %all_results, i32 %finish, i32 %rows) #0 {
entry:
  %batch = call i32 @llvm.amdgcn.workgroup.id.y()
  %rowstart = mul i32 %batch, %rows
  %partstart = shl i32 %batch, 9
  %logits = getelementptr float, ptr addrspace(1) %all_logits, i32 %rowstart
  %partials = getelementptr i32, ptr addrspace(1) %all_partials, i32 %partstart
  %result = getelementptr i32, ptr addrspace(1) %all_results, i32 %batch
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %start = call i32 @feature()
  %last = icmp ne i32 %finish, 0
  %stride = select i1 %last, i32 32, i32 16384
  %count = select i1 %last, i32 512, i32 %rows
  br label %loop
loop:
  %i = phi i32 [%start,%entry],[%next,%compare]
  %best = phi float [0xFFF0000000000000,%entry],[%value,%compare]
  %winner = phi i32 [2147483647,%entry],[%index,%compare]
  br i1 %last, label %lookup, label %compare
lookup:
  %slot = getelementptr i32, ptr addrspace(1) %partials, i32 %i
  %candidate = load i32, ptr addrspace(1) %slot
  br label %compare
compare:
  %id = phi i32 [%i,%loop],[%candidate,%lookup]
  %p = getelementptr float, ptr addrspace(1) %logits, i32 %id
  %v = load float, ptr addrspace(1) %p
  %abs = call float @llvm.fabs.f32(float %v)
  %finite = fcmp olt float %abs, 0x7FF0000000000000
  %score = select i1 %finite, float %v, float 0x7FF0000000000000
  %gt = fcmp ogt float %score, %best
  %eq = fcmp oeq float %score, %best
  %lower = icmp ult i32 %id, %winner
  %tie = and i1 %eq, %lower
  %take = or i1 %gt, %tie
  %value = select i1 %take, float %score, float %best
  %index = select i1 %take, i32 %id, i32 %winner
  %next = add i32 %i, %stride
  %more = icmp ult i32 %next, %count
  br i1 %more, label %loop, label %reduce
reduce:
  %mask = phi i32 [16,%compare],[%half,%reduce]
  %s = phi float [%value,%compare],[%newscore,%reduce]
  %j = phi i32 [%index,%compare],[%newid,%reduce]
  %peer = xor i32 %lane, %mask
  %addr = shl i32 %peer, 2
  %bits = bitcast float %s to i32
  %other = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %bits)
  %os = bitcast i32 %other to float
  %oj = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %j)
  %better = fcmp ogt float %os, %s
  %same = fcmp oeq float %os, %s
  %before = icmp ult i32 %oj, %j
  %earlier = and i1 %same, %before
  %use = or i1 %better, %earlier
  %newscore = select i1 %use, float %os, float %s
  %newid = select i1 %use, i32 %oj, i32 %j
  %half = lshr i32 %mask, 1
  %again = icmp ne i32 %half, 0
  br i1 %again, label %reduce, label %end
end:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  %bad = fcmp oeq float %newscore, 0x7FF0000000000000
  %err = and i1 %bad, %last
  %negative = xor i32 %newid, -1
  %token = select i1 %err, i32 %negative, i32 %newid
  %buffer = select i1 %last, ptr addrspace(1) %result, ptr addrspace(1) %partials
  %dst = getelementptr i32, ptr addrspace(1) %buffer, i32 %group
  store i32 %token, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; Small GEMM: a wave reads one packed row and accumulates four token columns.
; Input and output are token-major. Duplicate the last input for an incomplete
; tile, suppressing stores for its padding. The reduction order matches @project.
declare i32 @llvm.amdgcn.workgroup.id.y()
declare i32 @llvm.umin.i32(i32, i32)

define internal float @mac(ptr addrspace(1) %x, i32 %offset, i32 %col, float %w, float %sum) alwaysinline {
  %k = add i32 %offset, %col
  %p = getelementptr float, ptr addrspace(1) %x, i32 %k
  %v = load float, ptr addrspace(1) %p
  %result = call float @llvm.fma.f32(float %v, float %w, float %sum)
  ret float %result
}

define internal float @mac8(ptr addrspace(1) %x, i32 %offset, i32 %col0, <8 x float> %w, float %sum) alwaysinline {
  %w0 = extractelement <8 x float> %w, i32 0
  %s0 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %col0, float %w0, float %sum)
  %c1 = add i32 %col0, 32
  %w1 = extractelement <8 x float> %w, i32 1
  %s1 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c1, float %w1, float %s0)
  %c2 = add i32 %col0, 64
  %w2 = extractelement <8 x float> %w, i32 2
  %s2 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c2, float %w2, float %s1)
  %c3 = add i32 %col0, 96
  %w3 = extractelement <8 x float> %w, i32 3
  %s3 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c3, float %w3, float %s2)
  %c4 = add i32 %col0, 128
  %w4 = extractelement <8 x float> %w, i32 4
  %s4 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c4, float %w4, float %s3)
  %c5 = add i32 %col0, 160
  %w5 = extractelement <8 x float> %w, i32 5
  %s5 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c5, float %w5, float %s4)
  %c6 = add i32 %col0, 192
  %w6 = extractelement <8 x float> %w, i32 6
  %s6 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c6, float %w6, float %s5)
  %c7 = add i32 %col0, 224
  %w7 = extractelement <8 x float> %w, i32 7
  %s7 = call float @mac(ptr addrspace(1) %x, i32 %offset, i32 %c7, float %w7, float %s6)
  ret float %s7
}

define internal void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t, i32 %n, i32 %lane, float %sum) alwaysinline {
  %a = call float @add_peer(float %sum, i32 %lane, i32 16)
  %b = call float @add_peer(float %a, i32 %lane, i32 8)
  %c = call float @add_peer(float %b, i32 %lane, i32 4)
  %d = call float @add_peer(float %c, i32 %lane, i32 2)
  %e = call float @add_peer(float %d, i32 %lane, i32 1)
  %valid = icmp ult i32 %t, %n
  %first = icmp eq i32 %lane, 0
  %write = and i1 %valid, %first
  br i1 %write, label %store, label %done
store:
  %base = mul i32 %t, %rows
  %i = add i32 %base, %r
  %p = getelementptr float, ptr addrspace(1) %y, i32 %i
  store float %e, ptr addrspace(1) %p
  br label %done
done:
  ret void
}

define internal void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %pitch, i32 %n) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %t0 = shl i32 %tile, 2
  %t1 = add i32 %t0, 1
  %t2 = add i32 %t0, 2
  %t3 = add i32 %t0, 3
  %last = sub i32 %n, 1
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %o0 = mul i32 %t0, %pitch
  %o1 = mul i32 %k1, %pitch
  %o2 = mul i32 %k2, %pitch
  %o3 = mul i32 %k3, %pitch
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 %kind, i32 %lane, i32 %n, i32 %t0, i32 %t1, i32 %t2, i32 %t3, i32 %o0, i32 %o1, i32 %o2, i32 %o3)
  ret void
}

; Dense and routed projections use the same FP32 order for every output.
define internal void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 %kind, i32 %lane, i32 %n, i32 %t0, i32 %t1, i32 %t2, i32 %t3, i32 %o0, i32 %o1, i32 %o2, i32 %o3) alwaysinline {
entry:
  %koff = sub i32 %kind, 12
  %kquant = icmp ult i32 %koff, 3
  %aligned = and i32 %cols, 255
  %kaligned = icmp eq i32 %aligned, 0
  %usek = and i1 %kquant, %kaligned
  br i1 %usek, label %kpre, label %gpre
kpre:
  %blocks = lshr i32 %cols, 8
  br label %kloop
kloop:
  %kb = phi i32 [0,%kpre],[%kb_next,%kloop]
  %ka = phi float [0.0,%kpre],[%ka1,%kloop]
  %kb_acc = phi float [0.0,%kpre],[%kb1,%kloop]
  %kc = phi float [0.0,%kpre],[%kc1,%kloop]
  %kd = phi float [0.0,%kpre],[%kd1,%kloop]
  %kw = call <8 x float> @unpack_k_block(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %kb)
  %kstart = shl i32 %kb, 8
  %kcol = add i32 %kstart, %lane
  %ka1 = call float @mac8(ptr addrspace(1) %x, i32 %o0, i32 %kcol, <8 x float> %kw, float %ka)
  %kb1 = call float @mac8(ptr addrspace(1) %x, i32 %o1, i32 %kcol, <8 x float> %kw, float %kb_acc)
  %kc1 = call float @mac8(ptr addrspace(1) %x, i32 %o2, i32 %kcol, <8 x float> %kw, float %kc)
  %kd1 = call float @mac8(ptr addrspace(1) %x, i32 %o3, i32 %kcol, <8 x float> %kw, float %kd)
  %kb_next = add i32 %kb, 1
  %kb_more = icmp ult i32 %kb_next, %blocks
  br i1 %kb_more, label %kloop, label %save, !llvm.loop !725
gpre:
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%gpre],[%next,%loop]
  %a = phi float [0.0,%gpre],[%a1,%loop]
  %b = phi float [0.0,%gpre],[%b1,%loop]
  %c = phi float [0.0,%gpre],[%c1,%loop]
  %d = phi float [0.0,%gpre],[%d1,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %v = call float @dense_unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i)
  %a1 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v, float %a)
  %b1 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v, float %b)
  %c1 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v, float %c)
  %d1 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v, float %d)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %save, !llvm.loop !0
save:
  %sa = phi float [%ka1,%kloop],[%a1,%loop]
  %sb = phi float [%kb1,%kloop],[%b1,%loop]
  %sc = phi float [%kc1,%kloop],[%c1,%loop]
  %sd = phi float [%kd1,%kloop],[%d1,%loop]
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %sa)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %sb)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %sc)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %sd)
  ret void
}

define amdgpu_kernel void @mm_q4k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 12, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @mm_q5k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 13, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @mm_q6k(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 14, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @mm_q8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 8, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

; Two-row verification: fixed indices eliminate the two unused dot products.
define amdgpu_kernel void @mm_q8_pair(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 8, i32 %lane, i32 2, i32 0, i32 1, i32 2, i32 3, i32 0, i32 %pitch, i32 0, i32 0)
  ret void
}

define amdgpu_kernel void @mm_q6k_pair(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 14, i32 %lane, i32 2, i32 0, i32 1, i32 2, i32 3, i32 0, i32 %pitch, i32 0, i32 0)
  ret void
}

define amdgpu_kernel void @mm_f32(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 0, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @mm_bf16(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 30, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

; Each descriptor holds a weight address and four original route slots.
; Gate/up read slot/8, down reads slot. Stores always use the original slot.
define internal void @routed(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %shift, i32 %n) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %desc = getelementptr <2 x i64>, ptr addrspace(1) %table, i32 %tile
  %w = load ptr addrspace(1), ptr addrspace(1) %desc
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %pp = getelementptr i64, ptr addrspace(1) %desc, i32 1
  %slots = load <4 x i16>, ptr addrspace(1) %pp
  %u0 = extractelement <4 x i16> %slots, i32 0
  %t0 = zext i16 %u0 to i32
  %k0 = call i32 @llvm.umin.i32(i32 %t0, i32 %t0)
  %u1 = extractelement <4 x i16> %slots, i32 1
  %t1 = zext i16 %u1 to i32
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %t0)
  %u2 = extractelement <4 x i16> %slots, i32 2
  %t2 = zext i16 %u2 to i32
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %t0)
  %u3 = extractelement <4 x i16> %slots, i32 3
  %t3 = zext i16 %u3 to i32
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %t0)
  %s0 = lshr i32 %k0, %shift
  %o0 = mul i32 %s0, %cols
  %s1 = lshr i32 %k1, %shift
  %o1 = mul i32 %s1, %cols
  %s2 = lshr i32 %k2, %shift
  %o2 = mul i32 %s2, %cols
  %s3 = lshr i32 %k3, %shift
  %o3 = mul i32 %s3, %cols
  %single = icmp uge i32 %t1, %n
  br i1 %single, label %one, label %many
one:
  %i = phi i32 [0,%entry],[%next,%one]
  %acc = phi float [0.0,%entry],[%sum,%one]
  %sum = call float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 %o0, i32 %lane, i32 %kind, i32 %i, float %acc)
  %next = add i32 %i, 1
  %end = shl i32 %next, 5
  %more = icmp ult i32 %end, %cols
  br i1 %more, label %one, label %save, !llvm.loop !0
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %sum)
  ret void
many:
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 %kind, i32 %lane, i32 %n, i32 %t0, i32 %t1, i32 %t2, i32 %t3, i32 %o0, i32 %o1, i32 %o2, i32 %o3)
  ret void
}

define amdgpu_kernel void @route_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n) #0 {
  call void @routed(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 12, i32 %rows, i32 %shift, i32 %n)
  ret void
}

define amdgpu_kernel void @route_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n) #0 {
  call void @routed(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 13, i32 %rows, i32 %shift, i32 %n)
  ret void
}

define amdgpu_kernel void @route_14(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n) #0 {
  call void @routed(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 14, i32 %rows, i32 %shift, i32 %n)
  ret void
}

; Fix the loop bound and number of accumulators at compile time. The
; Q6_K output matrix has eight 210-byte blocks per vocabulary entry.
define internal void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %kind, i32 %n) alwaysinline {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %o2 = shl i32 %cols, 1
  %o3 = mul i32 %cols, 3
  %has3 = icmp ugt i32 %n, 3
  %s3 = select i1 %has3, i32 %o3, i32 0
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %cols, i32 %kind, i32 %lane, i32 %n, i32 0, i32 1, i32 2, i32 3, i32 0, i32 %cols, i32 %o2, i32 %s3)
  ret void
}

; Specialize the active row count so unused accumulators disappear.
define amdgpu_kernel void @dense_q4_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 12, i32 2)
  ret void
}

define amdgpu_kernel void @dense_q4_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 12, i32 3)
  ret void
}

define amdgpu_kernel void @dense_q5_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 13, i32 2)
  ret void
}

define amdgpu_kernel void @dense_q5_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 13, i32 3)
  ret void
}

define amdgpu_kernel void @dense_q6_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 14, i32 3)
  ret void
}

define amdgpu_kernel void @head1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, 1680
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  br label %loop
loop:
  %b = phi i32 [0,%0],[%next,%loop]
  %a0 = phi float [0.0,%0],[%s0,%loop]
  %w8 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  %c0 = shl i32 %b, 8
  %col = add i32 %c0, %lane
  %s0 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %col, <8 x float> %w8, float %a0)
  %next = add i32 %b, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 0, i32 1, i32 %lane, float %s0)
  ret void
}

define amdgpu_kernel void @head2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, 1680
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  br label %loop
loop:
  %b = phi i32 [0,%0],[%next,%loop]
  %a0 = phi float [0.0,%0],[%s0,%loop]
  %a1 = phi float [0.0,%0],[%s1,%loop]
  %w8 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  %c0 = shl i32 %b, 8
  %col = add i32 %c0, %lane
  %s0 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %col, <8 x float> %w8, float %a0)
  %s1 = call float @mac8(ptr addrspace(1) %x, i32 2048, i32 %col, <8 x float> %w8, float %a1)
  %next = add i32 %b, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 0, i32 2, i32 %lane, float %s0)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 1, i32 2, i32 %lane, float %s1)
  ret void
}

define amdgpu_kernel void @head3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, 1680
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  br label %loop
loop:
  %b = phi i32 [0,%0],[%next,%loop]
  %a0 = phi float [0.0,%0],[%s0,%loop]
  %a1 = phi float [0.0,%0],[%s1,%loop]
  %a2 = phi float [0.0,%0],[%s2,%loop]
  %w8 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  %c0 = shl i32 %b, 8
  %col = add i32 %c0, %lane
  %s0 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %col, <8 x float> %w8, float %a0)
  %s1 = call float @mac8(ptr addrspace(1) %x, i32 2048, i32 %col, <8 x float> %w8, float %a1)
  %s2 = call float @mac8(ptr addrspace(1) %x, i32 4096, i32 %col, <8 x float> %w8, float %a2)
  %next = add i32 %b, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 0, i32 3, i32 %lane, float %s0)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 1, i32 3, i32 %lane, float %s1)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 2, i32 3, i32 %lane, float %s2)
  ret void
}

define amdgpu_kernel void @head4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, 1680
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  br label %loop
loop:
  %b = phi i32 [0,%0],[%next,%loop]
  %a0 = phi float [0.0,%0],[%s0,%loop]
  %a1 = phi float [0.0,%0],[%s1,%loop]
  %a2 = phi float [0.0,%0],[%s2,%loop]
  %a3 = phi float [0.0,%0],[%s3,%loop]
  %w8 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  %c0 = shl i32 %b, 8
  %col = add i32 %c0, %lane
  %s0 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %col, <8 x float> %w8, float %a0)
  %s1 = call float @mac8(ptr addrspace(1) %x, i32 2048, i32 %col, <8 x float> %w8, float %a1)
  %s2 = call float @mac8(ptr addrspace(1) %x, i32 4096, i32 %col, <8 x float> %w8, float %a2)
  %s3 = call float @mac8(ptr addrspace(1) %x, i32 6144, i32 %col, <8 x float> %w8, float %a3)
  %next = add i32 %b, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 0, i32 4, i32 %lane, float %s0)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 1, i32 4, i32 %lane, float %s1)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 2, i32 4, i32 %lane, float %s2)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 3, i32 4, i32 %lane, float %s3)
  ret void
}

define amdgpu_kernel void @head8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, 1680
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %last = sub i32 %n, 1
  %k5 = call i32 @llvm.umin.i32(i32 5, i32 %last)
  %k6 = call i32 @llvm.umin.i32(i32 6, i32 %last)
  %k7 = call i32 @llvm.umin.i32(i32 7, i32 %last)
  %o5 = shl i32 %k5, 11
  %o6 = shl i32 %k6, 11
  %o7 = shl i32 %k7, 11
  br label %loop
loop:
  %b = phi i32 [0,%entry],[%next,%loop]
  %a0 = phi float [0.0,%entry],[%s0,%loop]
  %a1 = phi float [0.0,%entry],[%s1,%loop]
  %a2 = phi float [0.0,%entry],[%s2,%loop]
  %a3 = phi float [0.0,%entry],[%s3,%loop]
  %a4 = phi float [0.0,%entry],[%s4,%loop]
  %a5 = phi float [0.0,%entry],[%s5,%loop]
  %a6 = phi float [0.0,%entry],[%s6,%loop]
  %a7 = phi float [0.0,%entry],[%s7,%loop]
  %w8 = call <8 x float> @unpack_q6_block(ptr addrspace(1) %base, i32 %lane, i32 %b)
  %c0 = shl i32 %b, 8
  %col = add i32 %c0, %lane
  %s0 = call float @mac8(ptr addrspace(1) %x, i32 0, i32 %col, <8 x float> %w8, float %a0)
  %s1 = call float @mac8(ptr addrspace(1) %x, i32 2048, i32 %col, <8 x float> %w8, float %a1)
  %s2 = call float @mac8(ptr addrspace(1) %x, i32 4096, i32 %col, <8 x float> %w8, float %a2)
  %s3 = call float @mac8(ptr addrspace(1) %x, i32 6144, i32 %col, <8 x float> %w8, float %a3)
  %s4 = call float @mac8(ptr addrspace(1) %x, i32 8192, i32 %col, <8 x float> %w8, float %a4)
  %s5 = call float @mac8(ptr addrspace(1) %x, i32 %o5, i32 %col, <8 x float> %w8, float %a5)
  %s6 = call float @mac8(ptr addrspace(1) %x, i32 %o6, i32 %col, <8 x float> %w8, float %a6)
  %s7 = call float @mac8(ptr addrspace(1) %x, i32 %o7, i32 %col, <8 x float> %w8, float %a7)
  %next = add i32 %b, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %save, !llvm.loop !4
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 0, i32 %n, i32 %lane, float %s0)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 1, i32 %n, i32 %lane, float %s1)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 2, i32 %n, i32 %lane, float %s2)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 3, i32 %n, i32 %lane, float %s3)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 4, i32 %n, i32 %lane, float %s4)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 5, i32 %n, i32 %lane, float %s5)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 6, i32 %n, i32 %lane, float %s6)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 248320, i32 7, i32 %n, i32 %lane, float %s7)
  ret void
}


define amdgpu_kernel void @short_q8_2048_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 2176, i32 %rows, i32 8, i32 1)
  ret void
}

define amdgpu_kernel void @short_q8_2048_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 2176, i32 %rows, i32 8, i32 2)
  ret void
}

define amdgpu_kernel void @short_q8_2048_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 2176, i32 %rows, i32 8, i32 3)
  ret void
}

define amdgpu_kernel void @short_q8_4096_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 4096, i32 4352, i32 %rows, i32 8, i32 1)
  ret void
}

define amdgpu_kernel void @short_q8_4096_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 4096, i32 4352, i32 %rows, i32 8, i32 2)
  ret void
}

define amdgpu_kernel void @short_q8_4096_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 4096, i32 4352, i32 %rows, i32 8, i32 3)
  ret void
}


define amdgpu_kernel void @short_q8_8192_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 8192, i32 8704, i32 %rows, i32 8, i32 2)
  ret void
}

define amdgpu_kernel void @short_q8_8192_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 8192, i32 8704, i32 %rows, i32 8, i32 3)
  ret void
}

; One wave covers four output rows. Eight lanes per row read four
; consecutive columns each. XOR 4,2,1 on these lanes reduces the original
; column bits 16,8,4. Finish bits 2 and 1 locally in the same FP32 order.
define internal void @verify_save4(ptr addrspace(1) %dst, i32 %row, i32 %lane, <4 x float> %acc) alwaysinline {
  %x0 = extractelement <4 x float> %acc, i32 0
  %x0_4 = call float @add_peer(float %x0, i32 %lane, i32 4)
  %x0_4_2 = call float @add_peer(float %x0_4, i32 %lane, i32 2)
  %x0_4_2_1 = call float @add_peer(float %x0_4_2, i32 %lane, i32 1)
  %x1 = extractelement <4 x float> %acc, i32 1
  %x1_4 = call float @add_peer(float %x1, i32 %lane, i32 4)
  %x1_4_2 = call float @add_peer(float %x1_4, i32 %lane, i32 2)
  %x1_4_2_1 = call float @add_peer(float %x1_4_2, i32 %lane, i32 1)
  %x2 = extractelement <4 x float> %acc, i32 2
  %x2_4 = call float @add_peer(float %x2, i32 %lane, i32 4)
  %x2_4_2 = call float @add_peer(float %x2_4, i32 %lane, i32 2)
  %x2_4_2_1 = call float @add_peer(float %x2_4_2, i32 %lane, i32 1)
  %x3 = extractelement <4 x float> %acc, i32 3
  %x3_4 = call float @add_peer(float %x3, i32 %lane, i32 4)
  %x3_4_2 = call float @add_peer(float %x3_4, i32 %lane, i32 2)
  %x3_4_2_1 = call float @add_peer(float %x3_4_2, i32 %lane, i32 1)
  %sum2_0 = fadd float %x0_4_2_1, %x2_4_2_1
  %sum2_1 = fadd float %x1_4_2_1, %x3_4_2_1
  %sum1_0 = fadd float %sum2_0, %sum2_1
  %sub = and i32 %lane, 7
  %first = icmp eq i32 %sub, 0
  br i1 %first, label %write, label %end
write:
  %out = getelementptr float, ptr addrspace(1) %dst, i32 %row
  store float %sum1_0, ptr addrspace(1) %out
  br label %end
end:
  ret void
}

define internal void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %width, i32 %step) alwaysinline {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %batch = call i32 @llvm.amdgcn.workgroup.id.y()
  %first = mul i32 %batch, %step
  %xoff = mul i32 %first, %pitch
  %yoff = mul i32 %first, %rows
  %input = getelementptr float, ptr addrspace(1) %x, i32 %xoff
  %output = getelementptr float, ptr addrspace(1) %y, i32 %yoff
  %row0 = mul i32 %group, 4
  %r = udiv i32 %lane, 8
  %row = add i32 %row0, %r
  %offset = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %sub = and i32 %lane, 7
  %start = mul i32 %sub, 4
  %code = add i32 %start, 2
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc0 = phi <4 x float> [zeroinitializer,%entry],[%sum0,%loop]
  %acc1 = phi <4 x float> [zeroinitializer,%entry],[%sum1,%loop]
  %acc2 = phi <4 x float> [zeroinitializer,%entry],[%sum2,%loop]
  %acc3 = phi <4 x float> [zeroinitializer,%entry],[%sum3,%loop]
  %wo = mul i32 %i, 34
  %block = getelementptr i8, ptr addrspace(1) %base, i32 %wo
  %d = call float @scale(ptr addrspace(1) %block, i32 0)
  %q = getelementptr i8, ptr addrspace(1) %block, i32 %code
  %bytes = load <4 x i8>, ptr addrspace(1) %q, align 2
  %wf = sitofp <4 x i8> %bytes to <4 x float>
  %d0 = insertelement <4 x float> poison, float %d, i32 0
  %scale = shufflevector <4 x float> %d0, <4 x float> poison, <4 x i32> zeroinitializer
  %weight = fmul <4 x float> %wf, %scale
  %col = shl i32 %i, 5
  %idx = add i32 %col, %start
  %o0 = mul i32 %pitch, 0
  %pos0 = add i32 %o0, %idx
  %xp0 = getelementptr float, ptr addrspace(1) %input, i32 %pos0
  %v0 = load <4 x float>, ptr addrspace(1) %xp0, align 16
  %prod0 = fmul contract <4 x float> %weight, %v0
  %sum0 = fadd contract <4 x float> %acc0, %prod0
  %o1 = mul i32 %pitch, 1
  %pos1 = add i32 %o1, %idx
  %xp1 = getelementptr float, ptr addrspace(1) %input, i32 %pos1
  %v1 = load <4 x float>, ptr addrspace(1) %xp1, align 16
  %prod1 = fmul contract <4 x float> %weight, %v1
  %sum1 = fadd contract <4 x float> %acc1, %prod1
  %has2 = icmp ugt i32 %width, 2
  %stride2 = select i1 %has2, i32 %pitch, i32 0
  %o2 = mul i32 %stride2, 2
  %pos2 = add i32 %o2, %idx
  %xp2 = getelementptr float, ptr addrspace(1) %input, i32 %pos2
  %v2 = load <4 x float>, ptr addrspace(1) %xp2, align 16
  %prod2 = fmul contract <4 x float> %weight, %v2
  %sum2 = fadd contract <4 x float> %acc2, %prod2
  %has3 = icmp ugt i32 %width, 3
  %stride3 = select i1 %has3, i32 %pitch, i32 0
  %o3 = mul i32 %stride3, 3
  %pos3 = add i32 %o3, %idx
  %xp3 = getelementptr float, ptr addrspace(1) %input, i32 %pos3
  %v3 = load <4 x float>, ptr addrspace(1) %xp3, align 16
  %prod3 = fmul contract <4 x float> %weight, %v3
  %sum3 = fadd contract <4 x float> %acc3, %prod3
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  %base0 = mul i32 %rows, 0
  %r0 = add i32 %row, %base0
  call void @verify_save4(ptr addrspace(1) %output, i32 %r0, i32 %lane, <4 x float> %sum0)
  %base1 = mul i32 %rows, 1
  %r1 = add i32 %row, %base1
  call void @verify_save4(ptr addrspace(1) %output, i32 %r1, i32 %lane, <4 x float> %sum1)
  br i1 %has2, label %save2, label %end
save2:
  %base2 = mul i32 %rows, 2
  %r2 = add i32 %row, %base2
  call void @verify_save4(ptr addrspace(1) %output, i32 %r2, i32 %lane, <4 x float> %sum2)
  br i1 %has3, label %save3, label %end
save3:
  %base3 = mul i32 %rows, 3
  %r3 = add i32 %row, %base3
  call void @verify_save4(ptr addrspace(1) %output, i32 %r3, i32 %lane, <4 x float> %sum3)
  br label %end
end:
  ret void
}

define amdgpu_kernel void @verify_q8_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 2, i32 2)
  ret void
}

define amdgpu_kernel void @verify_q8_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 3, i32 3)
  ret void
}

define amdgpu_kernel void @verify_q8_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 4, i32 4)
  ret void
}
!711 = distinct !{!711, !712}
!712 = !{!"llvm.loop.unroll.count", i32 4}

define internal <4 x float> @verify_load4(ptr addrspace(1) %base, i32 %i, i32 %start, i32 %code, i32 %kind) alwaysinline {
  switch i32 %kind, label %f32 [i32 8, label %q8 i32 30, label %bf16]
q8:
  %wo = mul i32 %i, 34
  %block = getelementptr i8, ptr addrspace(1) %base, i32 %wo
  %d = call float @scale(ptr addrspace(1) %block, i32 0)
  %q = getelementptr i8, ptr addrspace(1) %block, i32 %code
  %bytes = load <4 x i8>, ptr addrspace(1) %q, align 2
  %wf = sitofp <4 x i8> %bytes to <4 x float>
  %d0 = insertelement <4 x float> poison, float %d, i32 0
  %scale = shufflevector <4 x float> %d0, <4 x float> poison, <4 x i32> zeroinitializer
  %wq = fmul <4 x float> %wf, %scale
  ret <4 x float> %wq
bf16:
  %cb = shl i32 %i, 5
  %ib = add i32 %cb, %start
  %bp = getelementptr i16, ptr addrspace(1) %base, i32 %ib
  %bv = load <4 x i16>, ptr addrspace(1) %bp, align 8
  %bw = zext <4 x i16> %bv to <4 x i32>
  %bt = shl <4 x i32> %bw, splat (i32 16)
  %wb = bitcast <4 x i32> %bt to <4 x float>
  ret <4 x float> %wb
f32:
  %cf = shl i32 %i, 5
  %if = add i32 %cf, %start
  %fp = getelementptr float, ptr addrspace(1) %base, i32 %if
  %wf32 = load <4 x float>, ptr addrspace(1) %fp, align 16
  ret <4 x float> %wf32
}

declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)
define internal <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %off, i32 %idx, <4 x float> %weight, <4 x float> %acc) alwaysinline {
  %pos = add i32 %off, %idx
  %xp = getelementptr float, ptr addrspace(1) %input, i32 %pos
  %v = load <4 x float>, ptr addrspace(1) %xp, align 16
  %sum = call <4 x float> @llvm.fma.v4f32(<4 x float> %v, <4 x float> %weight, <4 x float> %acc)
  ret <4 x float> %sum
}

define internal void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind) alwaysinline {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %row0 = shl i32 %group, 2
  %r = lshr i32 %lane, 3
  %row = add i32 %row0, %r
  %offset = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %sub = and i32 %lane, 7
  %start = shl i32 %sub, 2
  %code = add i32 %start, 2
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc0 = phi <4 x float> [zeroinitializer,%entry],[%sum0,%loop]
  %weight = call <4 x float> @verify_load4(ptr addrspace(1) %base, i32 %i, i32 %start, i32 %code, i32 %kind)
  %col = shl i32 %i, 5
  %idx = add i32 %col, %start
  %sum0 = call <4 x float> @verify_mac4(ptr addrspace(1) %x, i32 0, i32 %idx, <4 x float> %weight, <4 x float> %acc0)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %save, !llvm.loop !0
save:
  call void @verify_save4(ptr addrspace(1) %y, i32 %row, i32 %lane, <4 x float> %sum0)
  ret void
}

define amdgpu_kernel void @verify_q8_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 8)
  ret void
}

define amdgpu_kernel void @verify_bf16_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 30)
  ret void
}

define amdgpu_kernel void @verify_f32_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %xstride, i32 %indirect) #0 {
  call void @verify_vec4_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 0)
  ret void
}

define internal void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %fixed, i32 %kind) alwaysinline {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %batch = call i32 @llvm.amdgcn.workgroup.id.y()
  %isfixed = icmp ne i32 %fixed, 0
  %bstart = shl i32 %batch, 3
  %first = select i1 %isfixed, i32 0, i32 %bstart
  %rem = sub i32 %n, %first
  %clamped = call i32 @llvm.umin.i32(i32 %rem, i32 8)
  %width = select i1 %isfixed, i32 %fixed, i32 %clamped
  %xoff = mul i32 %first, %pitch
  %yoff = mul i32 %first, %rows
  %input = getelementptr float, ptr addrspace(1) %x, i32 %xoff
  %output = getelementptr float, ptr addrspace(1) %y, i32 %yoff
  %row0 = shl i32 %group, 2
  %r = lshr i32 %lane, 3
  %row = add i32 %row0, %r
  %offset = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %sub = and i32 %lane, 7
  %start = shl i32 %sub, 2
  %code = add i32 %start, 2
  %groups = lshr i32 %cols, 5
  %has1 = icmp ugt i32 %width, 1
  %has2 = icmp ugt i32 %width, 2
  %has3 = icmp ugt i32 %width, 3
  %has4 = icmp ugt i32 %width, 4
  %has5 = icmp ugt i32 %width, 5
  %has6 = icmp ugt i32 %width, 6
  %has7 = icmp ugt i32 %width, 7
  %o1 = select i1 %has1, i32 %pitch, i32 0
  %p2 = shl i32 %pitch, 1
  %o2 = select i1 %has2, i32 %p2, i32 0
  %p3 = mul i32 %pitch, 3
  %o3 = select i1 %has3, i32 %p3, i32 0
  %p4 = shl i32 %pitch, 2
  %o4 = select i1 %has4, i32 %p4, i32 0
  %p5 = mul i32 %pitch, 5
  %o5 = select i1 %has5, i32 %p5, i32 0
  %p6 = mul i32 %pitch, 6
  %o6 = select i1 %has6, i32 %p6, i32 0
  %p7 = mul i32 %pitch, 7
  %o7 = select i1 %has7, i32 %p7, i32 0
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %acc0 = phi <4 x float> [zeroinitializer,%entry],[%sum0,%loop]
  %acc1 = phi <4 x float> [zeroinitializer,%entry],[%sum1,%loop]
  %acc2 = phi <4 x float> [zeroinitializer,%entry],[%sum2,%loop]
  %acc3 = phi <4 x float> [zeroinitializer,%entry],[%sum3,%loop]
  %acc4 = phi <4 x float> [zeroinitializer,%entry],[%sum4,%loop]
  %acc5 = phi <4 x float> [zeroinitializer,%entry],[%sum5,%loop]
  %acc6 = phi <4 x float> [zeroinitializer,%entry],[%sum6,%loop]
  %acc7 = phi <4 x float> [zeroinitializer,%entry],[%sum7,%loop]
  %weight = call <4 x float> @verify_load4(ptr addrspace(1) %base, i32 %i, i32 %start, i32 %code, i32 %kind)
  %col = shl i32 %i, 5
  %idx = add i32 %col, %start
  %sum0 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 0, i32 %idx, <4 x float> %weight, <4 x float> %acc0)
  %sum1 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o1, i32 %idx, <4 x float> %weight, <4 x float> %acc1)
  %sum2 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o2, i32 %idx, <4 x float> %weight, <4 x float> %acc2)
  %sum3 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o3, i32 %idx, <4 x float> %weight, <4 x float> %acc3)
  %sum4 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o4, i32 %idx, <4 x float> %weight, <4 x float> %acc4)
  %sum5 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o5, i32 %idx, <4 x float> %weight, <4 x float> %acc5)
  %sum6 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o6, i32 %idx, <4 x float> %weight, <4 x float> %acc6)
  %sum7 = call <4 x float> @verify_mac4(ptr addrspace(1) %input, i32 %o7, i32 %idx, <4 x float> %weight, <4 x float> %acc7)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @verify_save4(ptr addrspace(1) %output, i32 %row, i32 %lane, <4 x float> %sum0)
  br i1 %has1, label %s1, label %end
s1:
  %r1 = add i32 %row, %rows
  call void @verify_save4(ptr addrspace(1) %output, i32 %r1, i32 %lane, <4 x float> %sum1)
  br i1 %has2, label %s2, label %end
s2:
  %b2 = shl i32 %rows, 1
  %r2 = add i32 %row, %b2
  call void @verify_save4(ptr addrspace(1) %output, i32 %r2, i32 %lane, <4 x float> %sum2)
  br i1 %has3, label %s3, label %end
s3:
  %b3 = mul i32 %rows, 3
  %r3 = add i32 %row, %b3
  call void @verify_save4(ptr addrspace(1) %output, i32 %r3, i32 %lane, <4 x float> %sum3)
  br i1 %has4, label %s4, label %end
s4:
  %b4 = shl i32 %rows, 2
  %r4 = add i32 %row, %b4
  call void @verify_save4(ptr addrspace(1) %output, i32 %r4, i32 %lane, <4 x float> %sum4)
  br i1 %has5, label %s5, label %end
s5:
  %b5 = mul i32 %rows, 5
  %r5 = add i32 %row, %b5
  call void @verify_save4(ptr addrspace(1) %output, i32 %r5, i32 %lane, <4 x float> %sum5)
  br i1 %has6, label %s6, label %end
s6:
  %b6 = mul i32 %rows, 6
  %r6 = add i32 %row, %b6
  call void @verify_save4(ptr addrspace(1) %output, i32 %r6, i32 %lane, <4 x float> %sum6)
  br i1 %has7, label %s7, label %end
s7:
  %b7 = mul i32 %rows, 7
  %r7 = add i32 %row, %b7
  call void @verify_save4(ptr addrspace(1) %output, i32 %r7, i32 %lane, <4 x float> %sum7)
  br label %end
end:
  ret void
}

define amdgpu_kernel void @verify_q8_5(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 5, i32 8)
  ret void
}

define amdgpu_kernel void @verify_q8_6(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 6, i32 8)
  ret void
}

define amdgpu_kernel void @verify_q8_7(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 7, i32 8)
  ret void
}

define amdgpu_kernel void @verify_q8_8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 8, i32 8)
  ret void
}
; Contiguous Flash-Next GDN and attention projections. Constant pitch
; and loop bounds let the compiler schedule loads across Q8 blocks.
; Keep the standard dense launch ABI and the same per-lane FMA order.
define amdgpu_kernel void @flash_q8_2560_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 2, i32 2)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 3, i32 3)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 4, i32 4)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_5(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 %n, i32 5, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_6(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 %n, i32 6, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_7(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 %n, i32 7, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_2560_8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2560, i32 2720, i32 %rows, i32 2560, i32 %n, i32 8, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 2, i32 2)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 3, i32 3)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_q8_rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 4, i32 4)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_5(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 %n, i32 5, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_6(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 %n, i32 6, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_7(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 %n, i32 7, i32 8)
  ret void
}

define amdgpu_kernel void @flash_q8_6144_8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 6144, i32 6528, i32 %rows, i32 6144, i32 %n, i32 8, i32 8)
  ret void
}

define amdgpu_kernel void @verify_q8_tiles(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @verify_vec4_rows8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0, i32 8)
  ret void
}

define internal void @dot8rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %kind, i32 %rows, i32 %pitch, i32 %n) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = mul i32 %r, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %t0 = shl i32 %tile, 3
  %t1 = add i32 %t0, 1
  %t2 = add i32 %t0, 2
  %t3 = add i32 %t0, 3
  %t4 = add i32 %t0, 4
  %t5 = add i32 %t0, 5
  %t6 = add i32 %t0, 6
  %t7 = add i32 %t0, 7
  %last = sub i32 %n, 1
  %k0 = call i32 @llvm.umin.i32(i32 %t0, i32 %last)
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %k4 = call i32 @llvm.umin.i32(i32 %t4, i32 %last)
  %k5 = call i32 @llvm.umin.i32(i32 %t5, i32 %last)
  %k6 = call i32 @llvm.umin.i32(i32 %t6, i32 %last)
  %k7 = call i32 @llvm.umin.i32(i32 %t7, i32 %last)
  %o0 = mul i32 %k0, %pitch
  %o1 = mul i32 %k1, %pitch
  %o2 = mul i32 %k2, %pitch
  %o3 = mul i32 %k3, %pitch
  %o4 = mul i32 %k4, %pitch
  %o5 = mul i32 %k5, %pitch
  %o6 = mul i32 %k6, %pitch
  %o7 = mul i32 %k7, %pitch
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %a0 = phi float [0.0,%entry],[%s0,%loop]
  %a1 = phi float [0.0,%entry],[%s1,%loop]
  %a2 = phi float [0.0,%entry],[%s2,%loop]
  %a3 = phi float [0.0,%entry],[%s3,%loop]
  %a4 = phi float [0.0,%entry],[%s4,%loop]
  %a5 = phi float [0.0,%entry],[%s5,%loop]
  %a6 = phi float [0.0,%entry],[%s6,%loop]
  %a7 = phi float [0.0,%entry],[%s7,%loop]
  %start = shl i32 %i, 5
  %col = add i32 %start, %lane
  %v = call float @unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i)
  %s0 = call float @mac(ptr addrspace(1) %x, i32 %o0, i32 %col, float %v, float %a0)
  %s1 = call float @mac(ptr addrspace(1) %x, i32 %o1, i32 %col, float %v, float %a1)
  %s2 = call float @mac(ptr addrspace(1) %x, i32 %o2, i32 %col, float %v, float %a2)
  %s3 = call float @mac(ptr addrspace(1) %x, i32 %o3, i32 %col, float %v, float %a3)
  %s4 = call float @mac(ptr addrspace(1) %x, i32 %o4, i32 %col, float %v, float %a4)
  %s5 = call float @mac(ptr addrspace(1) %x, i32 %o5, i32 %col, float %v, float %a5)
  %s6 = call float @mac(ptr addrspace(1) %x, i32 %o6, i32 %col, float %v, float %a6)
  %s7 = call float @mac(ptr addrspace(1) %x, i32 %o7, i32 %col, float %v, float %a7)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %save, !llvm.loop !711
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %s0)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %s1)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %s2)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %s3)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t4, i32 %n, i32 %lane, float %s4)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t5, i32 %n, i32 %lane, float %s5)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t6, i32 %n, i32 %lane, float %s6)
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %t7, i32 %n, i32 %lane, float %s7)
  ret void
}

define amdgpu_kernel void @verify_bf16_8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @dot8rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 30, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @verify_f32_8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @dot8rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 0, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @verify_q8_small8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @dot8rows(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 8, i32 %rows, i32 %pitch, i32 %n)
  ret void
}



define amdgpu_kernel void @verify_router_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 8192, i32 %rows, i32 0, i32 2)
  ret void
}

define amdgpu_kernel void @verify_router_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 8192, i32 %rows, i32 0, i32 3)
  ret void
}

define amdgpu_kernel void @verify_index_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 4096, i32 %rows, i32 30, i32 2)
  ret void
}

define amdgpu_kernel void @verify_index_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 2048, i32 4096, i32 %rows, i32 30, i32 3)
  ret void
}

; Each position has eleven contiguous expert results and 32 route lanes.
; Adjust the bases for the extra shared slot and 22 unused lanes.
define amdgpu_kernel void @flash_next_batch_mix(ptr addrspace(1) %parts, ptr addrspace(1) %weights, ptr addrspace(1) %out, ptr addrspace(1) %gate) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %skip = mul i32 %t, 2560
  %extra = mul i32 %t, 22
  %next = add i32 %t, 1
  %end = mul i32 %next, 25600
  %p = getelementptr float, ptr addrspace(1) %parts, i32 %skip
  %w = getelementptr float, ptr addrspace(1) %weights, i32 %extra
  %shared = getelementptr float, ptr addrspace(1) %parts, i32 %end
  call void @mix_routed(ptr addrspace(1) %p, ptr addrspace(1) %w, ptr addrspace(1) %shared, ptr addrspace(1) %gate, i32 2560, i32 10, ptr addrspace(1) %out)
  ret void
}

; One wave covers 10240 / 32 groups. Unroll 16 loads at a time for this
; fixed width while keeping the original FP32 accumulation order.
define internal void @flash_mix_dot(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %kind, i32 %lane) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [0, %entry], [%next, %loop]
  %sum = phi float [0.0, %entry], [%acc, %loop]
  %acc = call float @group(ptr addrspace(1) %base, ptr addrspace(1) %x, i32 0, i32 %lane, i32 %kind, i32 %i, float %sum)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 320
  br i1 %more, label %loop, label %save, !llvm.loop !14016
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 0, i32 1, i32 %lane, float %acc)
  ret void
}

!14016 = distinct !{!14016, !15016}
!15016 = !{!"llvm.loop.unroll.count", i32 16}

; Flash-Next short batches. Launch the four FP32 injection rows first so
; they overlap the 320 Q8 bottleneck rows reading the same residual.
define amdgpu_kernel void @flash_mix_down(ptr addrspace(1) %down, ptr addrspace(1) %inject, ptr addrspace(1) %x, ptr addrspace(1) %low, ptr addrspace(1) %coeff) #0 {
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %t = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %start = mul i32 %t, 10240
  %in = getelementptr float, ptr addrspace(1) %x, i32 %start
  %extra = icmp ult i32 %id, 4
  br i1 %extra, label %logit, label %project
logit:
  %offset = mul i32 %id, 10240
  %w = getelementptr float, ptr addrspace(1) %inject, i32 %offset
  %i = mul i32 %t, 4
  %c = getelementptr float, ptr addrspace(1) %coeff, i32 %i
  call void @flash_mix_dot(ptr addrspace(1) %w, ptr addrspace(1) %in, ptr addrspace(1) %c, i32 %id, i32 4, i32 0, i32 %lane)
  br label %end
project:
  %r = sub i32 %id, 4
  %b = mul i32 %r, 10880
  %base = getelementptr i8, ptr addrspace(1) %down, i32 %b
  %o = mul i32 %t, 320
  %out = getelementptr float, ptr addrspace(1) %low, i32 %o
  call void @flash_mix_dot(ptr addrspace(1) %base, ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %r, i32 320, i32 8, i32 %lane)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %activate, label %end
activate:
  call void @hc_silu(ptr addrspace(1) %out, i32 %r)
  br label %end
end:
  ret void
}

; Two FP32 projections sharing the same Flash-Next input. One wave
; handles one output row and preserves the original lane reduction.
define amdgpu_kernel void @flash_dual_f32(ptr addrspace(1) %x, ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %ya, ptr addrspace(1) %yb, i32 %na, i32 %nb, i32 %n) #0 {
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %first = icmp ult i32 %id, %na
  %other = sub i32 %id, %na
  %r = select i1 %first, i32 %id, i32 %other
  %w = select i1 %first, ptr addrspace(1) %a, ptr addrspace(1) %b
  %out = select i1 %first, ptr addrspace(1) %ya, ptr addrspace(1) %yb
  %rows = select i1 %first, i32 %na, i32 %nb
  %off = mul i32 %r, 2560
  %base = getelementptr float, ptr addrspace(1) %w, i32 %off
  %has1 = icmp ugt i32 %n, 1
  %has2 = icmp ugt i32 %n, 2
  %has3 = icmp ugt i32 %n, 3
  %o1 = select i1 %has1, i32 2560, i32 0
  %o2 = select i1 %has2, i32 5120, i32 0
  %o3 = select i1 %has3, i32 7680, i32 0
  call void @dot4rows(ptr addrspace(1) %base, ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %r, i32 %rows, i32 2560, i32 0, i32 %lane, i32 %n, i32 0, i32 1, i32 2, i32 3, i32 0, i32 %o1, i32 %o2, i32 %o3)
  ret void
}

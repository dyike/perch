; One wave reduces a 128-wide index head. Pool four consecutive raw
; keys before RMS normalization. Query heads use the current token's angle.
define amdgpu_kernel void @index_norm(ptr addrspace(1) %x, ptr addrspace(1) %out, ptr addrspace(1) %gamma, ptr addrspace(1) %angles, i64 %pool) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %keys = icmp ne i64 %pool, 0
  %k = shl i32 %r, 2
  %q = lshr i32 %r, 2
  %pos = select i1 %keys, i32 %k, i32 %q
  %row = select i1 %keys, i32 %k, i32 %r
  %start = shl i32 %row, 7
  %offset = add i32 %start, %lane
  %base = getelementptr float, ptr addrspace(1) %x, i32 %offset
  %count = select i1 %keys, i32 4, i32 1
  %scale = select i1 %keys, float 0.25, float 1.0
  br label %load
load:
  %j = phi i32 [0,%entry],[%next,%load]
  %a0 = phi float [0.0,%entry],[%s0,%load]
  %a1 = phi float [0.0,%entry],[%s1,%load]
  %a2 = phi float [0.0,%entry],[%s2,%load]
  %a3 = phi float [0.0,%entry],[%s3,%load]
  %line = shl i32 %j, 7
  %src = getelementptr float, ptr addrspace(1) %base, i32 %line
  %p0 = getelementptr float, ptr addrspace(1) %src, i32 0
  %x0 = load float, ptr addrspace(1) %p0
  %s0 = fadd float %a0, %x0
  %p1 = getelementptr float, ptr addrspace(1) %src, i32 32
  %x1 = load float, ptr addrspace(1) %p1
  %s1 = fadd float %a1, %x1
  %p2 = getelementptr float, ptr addrspace(1) %src, i32 64
  %x2 = load float, ptr addrspace(1) %p2
  %s2 = fadd float %a2, %x2
  %p3 = getelementptr float, ptr addrspace(1) %src, i32 96
  %x3 = load float, ptr addrspace(1) %p3
  %s3 = fadd float %a3, %x3
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %load, label %norm
norm:
  %weights = getelementptr float, ptr addrspace(1) %gamma, i32 %lane
  %v0 = fmul float %s0, %scale
  %sq0 = fmul float %v0, %v0
  %gp0 = getelementptr float, ptr addrspace(1) %weights, i32 0
  %g0 = load float, ptr addrspace(1) %gp0
  %v1 = fmul float %s1, %scale
  %sq1 = fmul float %v1, %v1
  %gp1 = getelementptr float, ptr addrspace(1) %weights, i32 32
  %g1 = load float, ptr addrspace(1) %gp1
  %v2 = fmul float %s2, %scale
  %sq2 = fmul float %v2, %v2
  %gp2 = getelementptr float, ptr addrspace(1) %weights, i32 64
  %g2 = load float, ptr addrspace(1) %gp2
  %v3 = fmul float %s3, %scale
  %sq3 = fmul float %v3, %v3
  %gp3 = getelementptr float, ptr addrspace(1) %weights, i32 96
  %g3 = load float, ptr addrspace(1) %gp3
  %l = fadd float %sq0, %sq1
  %h = fadd float %sq2, %sq3
  %part = fadd float %l, %h
  %sum = call float @mv_reduce(float %part, i32 %lane)
  %avg = fmul float %sum, 0.0078125
  %eps = fadd float %avg, 0x3EB0C6F7A0000000
  %root = call float @llvm.sqrt.f32(float %eps)
  %inv = fdiv float 1.0, %root
  %m0 = fmul float %v0, %inv
  %u0 = fmul float %m0, %g0
  %m1 = fmul float %v1, %inv
  %u1 = fmul float %m1, %g1
  %m2 = fmul float %v2, %inv
  %u2 = fmul float %m2, %g2
  %m3 = fmul float %v3, %inv
  %u3 = fmul float %m3, %g3
  %ab = shl i32 %pos, 6
  %ai = add i32 %ab, %lane
  %sp = getelementptr float, ptr addrspace(1) %angles, i32 %ai
  %cp = getelementptr float, ptr addrspace(1) %sp, i32 32
  %sn = load float, ptr addrspace(1) %sp
  %cs = load float, ptr addrspace(1) %cp
  %ac = fmul float %u0, %cs
  %bs = fmul float %u1, %sn
  %as = fmul float %u0, %sn
  %bc = fmul float %u1, %cs
  %rot0 = fsub float %ac, %bs
  %rot1 = fadd float %as, %bc
  %ob = shl i32 %r, 7
  %oi = add i32 %ob, %lane
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %oi
  %half0 = fptrunc float %rot0 to half
  %round0 = fpext half %half0 to float
  %final0 = select i1 %keys, float %round0, float %rot0
  %dst0 = getelementptr float, ptr addrspace(1) %dst, i32 0
  store float %final0, ptr addrspace(1) %dst0
  %half1 = fptrunc float %rot1 to half
  %round1 = fpext half %half1 to float
  %final1 = select i1 %keys, float %round1, float %rot1
  %dst1 = getelementptr float, ptr addrspace(1) %dst, i32 32
  store float %final1, ptr addrspace(1) %dst1
  %half2 = fptrunc float %u2 to half
  %round2 = fpext half %half2 to float
  %final2 = select i1 %keys, float %round2, float %u2
  %dst2 = getelementptr float, ptr addrspace(1) %dst, i32 64
  store float %final2, ptr addrspace(1) %dst2
  %half3 = fptrunc float %u3 to half
  %round3 = fpext half %half3 to float
  %final3 = select i1 %keys, float %round3, float %u3
  %dst3 = getelementptr float, ptr addrspace(1) %dst, i32 96
  store float %final3, ptr addrspace(1) %dst3
  ret void
}

define internal float @index_dot(ptr addrspace(1) %qb, ptr addrspace(1) %pooled, i32 %b, i32 %lane) alwaysinline {
  %k0 = shl i32 %b, 7
  %ki = add i32 %k0, %lane
  %kb = getelementptr float, ptr addrspace(1) %pooled, i32 %ki
  %kp0 = getelementptr float, ptr addrspace(1) %kb, i32 0
  %key0 = load float, ptr addrspace(1) %kp0
  %kp1 = getelementptr float, ptr addrspace(1) %kb, i32 32
  %key1 = load float, ptr addrspace(1) %kp1
  %kp2 = getelementptr float, ptr addrspace(1) %kb, i32 64
  %key2 = load float, ptr addrspace(1) %kp2
  %kp3 = getelementptr float, ptr addrspace(1) %kb, i32 96
  %key3 = load float, ptr addrspace(1) %kp3
  %dot = call float @index_accumulate(ptr addrspace(1) %qb, i32 %lane, float %key0, float %key1, float %key2, float %key3)
  ret float %dot
}

define internal float @index_accumulate(ptr addrspace(1) %qb, i32 %lane, float %key0, float %key1, float %key2, float %key3) alwaysinline {
  %qp0 = getelementptr float, ptr addrspace(1) %qb, i32 0
  %query0 = load float, ptr addrspace(1) %qp0
  %mul0 = fmul contract float %query0, %key0
  %acc0 = fadd contract float %mul0, 0.0
  %qp1 = getelementptr float, ptr addrspace(1) %qb, i32 32
  %query1 = load float, ptr addrspace(1) %qp1
  %mul1 = fmul contract float %query1, %key1
  %acc1 = fadd contract float %mul1, %acc0
  %qp2 = getelementptr float, ptr addrspace(1) %qb, i32 64
  %query2 = load float, ptr addrspace(1) %qp2
  %mul2 = fmul contract float %query2, %key2
  %acc2 = fadd contract float %mul2, %acc1
  %qp3 = getelementptr float, ptr addrspace(1) %qb, i32 96
  %query3 = load float, ptr addrspace(1) %qp3
  %mul3 = fmul contract float %query3, %key3
  %acc3 = fadd contract float %mul3, %acc2
  %dot0 = call float @mv_reduce(float %acc3, i32 %lane)
  %relu0 = call float @llvm.maxnum.f32(float %dot0, float 0.0)
  %sum0 = fadd float %relu0, 0.0
  %qp4 = getelementptr float, ptr addrspace(1) %qb, i32 128
  %query4 = load float, ptr addrspace(1) %qp4
  %mul4 = fmul contract float %query4, %key0
  %acc4 = fadd contract float %mul4, 0.0
  %qp5 = getelementptr float, ptr addrspace(1) %qb, i32 160
  %query5 = load float, ptr addrspace(1) %qp5
  %mul5 = fmul contract float %query5, %key1
  %acc5 = fadd contract float %mul5, %acc4
  %qp6 = getelementptr float, ptr addrspace(1) %qb, i32 192
  %query6 = load float, ptr addrspace(1) %qp6
  %mul6 = fmul contract float %query6, %key2
  %acc6 = fadd contract float %mul6, %acc5
  %qp7 = getelementptr float, ptr addrspace(1) %qb, i32 224
  %query7 = load float, ptr addrspace(1) %qp7
  %mul7 = fmul contract float %query7, %key3
  %acc7 = fadd contract float %mul7, %acc6
  %dot1 = call float @mv_reduce(float %acc7, i32 %lane)
  %relu1 = call float @llvm.maxnum.f32(float %dot1, float 0.0)
  %sum1 = fadd float %relu1, %sum0
  %qp8 = getelementptr float, ptr addrspace(1) %qb, i32 256
  %query8 = load float, ptr addrspace(1) %qp8
  %mul8 = fmul contract float %query8, %key0
  %acc8 = fadd contract float %mul8, 0.0
  %qp9 = getelementptr float, ptr addrspace(1) %qb, i32 288
  %query9 = load float, ptr addrspace(1) %qp9
  %mul9 = fmul contract float %query9, %key1
  %acc9 = fadd contract float %mul9, %acc8
  %qp10 = getelementptr float, ptr addrspace(1) %qb, i32 320
  %query10 = load float, ptr addrspace(1) %qp10
  %mul10 = fmul contract float %query10, %key2
  %acc10 = fadd contract float %mul10, %acc9
  %qp11 = getelementptr float, ptr addrspace(1) %qb, i32 352
  %query11 = load float, ptr addrspace(1) %qp11
  %mul11 = fmul contract float %query11, %key3
  %acc11 = fadd contract float %mul11, %acc10
  %dot2 = call float @mv_reduce(float %acc11, i32 %lane)
  %relu2 = call float @llvm.maxnum.f32(float %dot2, float 0.0)
  %sum2 = fadd float %relu2, %sum1
  %qp12 = getelementptr float, ptr addrspace(1) %qb, i32 384
  %query12 = load float, ptr addrspace(1) %qp12
  %mul12 = fmul contract float %query12, %key0
  %acc12 = fadd contract float %mul12, 0.0
  %qp13 = getelementptr float, ptr addrspace(1) %qb, i32 416
  %query13 = load float, ptr addrspace(1) %qp13
  %mul13 = fmul contract float %query13, %key1
  %acc13 = fadd contract float %mul13, %acc12
  %qp14 = getelementptr float, ptr addrspace(1) %qb, i32 448
  %query14 = load float, ptr addrspace(1) %qp14
  %mul14 = fmul contract float %query14, %key2
  %acc14 = fadd contract float %mul14, %acc13
  %qp15 = getelementptr float, ptr addrspace(1) %qb, i32 480
  %query15 = load float, ptr addrspace(1) %qp15
  %mul15 = fmul contract float %query15, %key3
  %acc15 = fadd contract float %mul15, %acc14
  %dot3 = call float @mv_reduce(float %acc15, i32 %lane)
  %relu3 = call float @llvm.maxnum.f32(float %dot3, float 0.0)
  %sum3 = fadd float %relu3, %sum2
  ret float %sum3
}

; One wave scores one complete block against all four heads.
define amdgpu_kernel void @index_score(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %row = udiv i32 %r, %stride
  %b = urem i32 %r, %stride
  %t = add i32 %start, %row
  %n = add i32 %t, 1
  %complete = lshr i32 %n, 2
  %valid = icmp ult i32 %b, %complete
  br i1 %valid, label %score, label %end
score:
  %q0 = shl i32 %row, 9
  %qi = add i32 %q0, %lane
  %qb = getelementptr float, ptr addrspace(1) %q, i32 %qi
  %sum3 = call float @index_dot(ptr addrspace(1) %qb, ptr addrspace(1) %pooled, i32 %b, i32 %lane)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %scores, i32 %r
  store float %sum3, ptr addrspace(1) %dst
  br label %end
end:
  ret void
}

; Four neighboring blocks share one query. Dense rows need no scores.
define amdgpu_kernel void @index_four(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past) #0 {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %r = shl i32 %group, 2
  %row = udiv i32 %r, %stride
  %b = urem i32 %r, %stride
  %pos = add i32 %start, %row
  %visible = add i32 %pos, 1
  %complete = lshr i32 %visible, 2
  %sparse = icmp ugt i32 %complete, 512
  %inside = icmp ult i32 %b, %complete
  %valid = and i1 %sparse, %inside
  br i1 %valid, label %score, label %end
score:
  %q0 = shl i32 %row, 9
  %qi = add i32 %q0, %lane
  %qb = getelementptr float, ptr addrspace(1) %q, i32 %qi
  %max = sub i32 %complete, 1
  br label %loop
loop:
  %j = phi i32 [0,%score],[%next,%loop]
  %v = phi <4 x float> [poison,%score],[%values,%loop]
  %idx = add i32 %b, %j
  %key = call i32 @llvm.umin.i32(i32 %idx, i32 %max)
  %dot = call float @index_dot(ptr addrspace(1) %qb, ptr addrspace(1) %pooled, i32 %key, i32 %lane)
  %values = insertelement <4 x float> %v, float %dot, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %loop, label %done, !llvm.loop !706
done:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %end
write:
  %dst = getelementptr float, ptr addrspace(1) %scores, i32 %r
  store <4 x float> %values, ptr addrspace(1) %dst, align 16
  br label %end
end:
  ret void
}
!706 = distinct !{!706, !705}
!705 = !{!"llvm.loop.unroll.count", i32 4}

declare i32 @llvm.ctpop.i32(i32)

; Nonnegative scores have monotonically increasing float bit patterns.
; Find the largest cutoff with at least 512 scores at or above it.
; The last rejected upper bound counts all strictly greater scores.
define amdgpu_kernel void @index_select(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %t = add i32 %start, %r
  %shown = add i32 %t, 1
  %complete = lshr i32 %shown, 2
  %base = mul i32 %r, %stride
  %src = getelementptr i32, ptr addrspace(1) %scores, i32 %base
  %offset = mul i32 %r, 513
  %dst = getelementptr i32, ptr addrspace(1) %lists, i32 %offset
  %first = shl i32 1, %lane
  %before = sub i32 %first, 1
  %sparse = icmp ugt i32 %complete, 512
  br i1 %sparse, label %search, label %done
search:
  %bit = phi i32 [1073741824,%entry],[%nextbit,%choose]
  %lo = phi i32 [0,%entry],[%cut,%choose]
  %above = phi i32 [0,%entry],[%greater,%choose]
  %test = or i32 %lo, %bit
  br label %count
count:
  %i = phi i32 [0,%search],[%inc,%count]
  %total = phi i32 [0,%search],[%sum,%count]
  %j = add i32 %i, %lane
  %addr = getelementptr i32, ptr addrspace(1) %src, i32 %j
  %v = load i32, ptr addrspace(1) %addr
  %inside = icmp ult i32 %j, %complete
  %ge = icmp uge i32 %v, %test
  %valid = and i1 %inside, %ge
  %bits = call i32 @llvm.amdgcn.ballot.i32(i1 %valid)
  %num = call i32 @llvm.ctpop.i32(i32 %bits)
  %sum = add i32 %total, %num
  %inc = add i32 %i, 32
  %again = icmp ult i32 %inc, %complete
  br i1 %again, label %count, label %choose
choose:
  %enough = icmp uge i32 %sum, 512
  %cut = select i1 %enough, i32 %test, i32 %lo
  %greater = select i1 %enough, i32 %above, i32 %sum
  %nextbit = lshr i32 %bit, 1
  %more = icmp ne i32 %nextbit, 0
  br i1 %more, label %search, label %compact
compact:
  call void @index_compact(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %complete, i32 %cut, i32 %greater)
  br label %done
done:
  ret void
}

define internal void @index_compact(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %complete, i32 %cut, i32 %greater) alwaysinline {
entry:
  call void @index_range(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %complete, i32 %cut, i32 %greater, i32 0, i32 0, i32 %complete, ptr addrspace(1) null)
  ret void
}

define internal void @index_range(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %complete, i32 %cut, i32 %greater, i32 %start, i32 %offset, i32 %tailBlock, ptr addrspace(1) %ids) alwaysinline {
entry:
  br label %compact
compact:
  %b = phi i32 [%start,%entry],[%next,%advance]
  %added = phi i32 [%offset,%entry],[%newcount,%advance]
  %ties = phi i32 [%greater,%entry],[%newties,%advance]
  %idx = add i32 %b, %lane
  %sp = getelementptr i32, ptr addrspace(1) %src, i32 %idx
  %score = load i32, ptr addrspace(1) %sp
  %eq = icmp eq i32 %score, %cut
  %mask = call i32 @llvm.amdgcn.ballot.i32(i1 %eq)
  %prior = and i32 %mask, %before
  %rank = call i32 @llvm.ctpop.i32(i32 %prior)
  %order = add i32 %ties, %rank
  %take = icmp ult i32 %order, 512
  %tie = and i1 %eq, %take
  %gt = icmp ugt i32 %score, %cut
  %keep = or i1 %gt, %tie
  %ok = icmp ult i32 %idx, %complete
  %save = and i1 %keep, %ok
  %selected = call i32 @llvm.amdgcn.ballot.i32(i1 %save)
  %low = and i32 %selected, %before
  %local = call i32 @llvm.ctpop.i32(i32 %low)
  %at = add i32 %added, %local
  br i1 %save, label %write, label %advance
write:
  %mapped = icmp ne ptr addrspace(1) %ids, null
  br i1 %mapped, label %map, label %output
map:
  %idp = getelementptr i32, ptr addrspace(1) %ids, i32 %idx
  %id = load i32, ptr addrspace(1) %idp
  br label %output
output:
  %value = phi i32 [%idx,%write],[%id,%map]
  %ptr = getelementptr i32, ptr addrspace(1) %dst, i32 %at
  store i32 %value, ptr addrspace(1) %ptr
  br label %advance
advance:
  %pop = call i32 @llvm.ctpop.i32(i32 %selected)
  %newcount = add i32 %added, %pop
  %same = call i32 @llvm.ctpop.i32(i32 %mask)
  %newties = add i32 %ties, %same
  %next = add i32 %b, 32
  %repeat = icmp ult i32 %next, %complete
  br i1 %repeat, label %compact, label %tail
tail:
  %who = or i32 %lane, %start
  %leader = icmp eq i32 %who, 0
  br i1 %leader, label %last, label %done
last:
  %rest = getelementptr i32, ptr addrspace(1) %dst, i32 512
  store i32 %tailBlock, ptr addrspace(1) %rest
  br label %done
done:
  ret void
}

; Each of the original 32 lanes accumulated four terms 32 floats apart.
define internal float @index_partial(ptr addrspace(1) %q, ptr addrspace(1) %k, i32 %offset) alwaysinline {
  %idx0 = add i32 %offset, 0
  %qp0 = getelementptr float, ptr addrspace(1) %q, i32 %idx0
  %kp0 = getelementptr float, ptr addrspace(1) %k, i32 %idx0
  %q0 = load float, ptr addrspace(1) %qp0
  %k0 = load float, ptr addrspace(1) %kp0
  %mul0 = fmul contract float %q0, %k0
  %sum0 = fadd contract float %mul0, 0.0
  %idx1 = add i32 %offset, 32
  %qp1 = getelementptr float, ptr addrspace(1) %q, i32 %idx1
  %kp1 = getelementptr float, ptr addrspace(1) %k, i32 %idx1
  %q1 = load float, ptr addrspace(1) %qp1
  %k1 = load float, ptr addrspace(1) %kp1
  %mul1 = fmul contract float %q1, %k1
  %sum1 = fadd contract float %mul1, %sum0
  %idx2 = add i32 %offset, 64
  %qp2 = getelementptr float, ptr addrspace(1) %q, i32 %idx2
  %kp2 = getelementptr float, ptr addrspace(1) %k, i32 %idx2
  %q2 = load float, ptr addrspace(1) %qp2
  %k2 = load float, ptr addrspace(1) %kp2
  %mul2 = fmul contract float %q2, %k2
  %sum2 = fadd contract float %mul2, %sum1
  %idx3 = add i32 %offset, 96
  %qp3 = getelementptr float, ptr addrspace(1) %q, i32 %idx3
  %kp3 = getelementptr float, ptr addrspace(1) %k, i32 %idx3
  %q3 = load float, ptr addrspace(1) %qp3
  %k3 = load float, ptr addrspace(1) %kp3
  %mul3 = fmul contract float %q3, %k3
  %sum3 = fadd contract float %mul3, %sum2
  ret float %sum3
}

; Each lane folds four partial dots locally (0+16, 8+24) before
; exchanging with lanes 4, 2 and 1. Keep index_dot's FP32 order.
define internal float @index_head8(ptr addrspace(1) %qb, ptr addrspace(1) %kb, i32 %lane) alwaysinline {
  %part0 = call float @index_partial(ptr addrspace(1) %qb, ptr addrspace(1) %kb, i32 0)
  %part1 = call float @index_partial(ptr addrspace(1) %qb, ptr addrspace(1) %kb, i32 8)
  %part2 = call float @index_partial(ptr addrspace(1) %qb, ptr addrspace(1) %kb, i32 16)
  %part3 = call float @index_partial(ptr addrspace(1) %qb, ptr addrspace(1) %kb, i32 24)
  %sum16 = fadd float %part0, %part2
  %other16 = fadd float %part1, %part3
  %sum8 = fadd float %sum16, %other16
  %sum4 = call float @add_peer(float %sum8, i32 %lane, i32 4)
  %sum2 = call float @add_peer(float %sum4, i32 %lane, i32 2)
  %sum1 = call float @add_peer(float %sum2, i32 %lane, i32 1)
  %relu0 = call float @llvm.maxnum.f32(float %sum1, float 0.0)
  ret float %relu0
}

define internal float @index_dot8(ptr addrspace(1) %qb, ptr addrspace(1) %pooled, i32 %b, i32 %lane) alwaysinline {
  %k0 = shl i32 %b, 7
  %ki = add i32 %k0, %lane
  %kb = getelementptr float, ptr addrspace(1) %pooled, i32 %ki
  %head0 = getelementptr float, ptr addrspace(1) %qb, i32 0
  %dot0 = call float @index_head8(ptr addrspace(1) %head0, ptr addrspace(1) %kb, i32 %lane)
  %sum0 = fadd float %dot0, 0.0
  %head1 = getelementptr float, ptr addrspace(1) %qb, i32 128
  %dot1 = call float @index_head8(ptr addrspace(1) %head1, ptr addrspace(1) %kb, i32 %lane)
  %sum1 = fadd float %dot1, %sum0
  %head2 = getelementptr float, ptr addrspace(1) %qb, i32 256
  %dot2 = call float @index_head8(ptr addrspace(1) %head2, ptr addrspace(1) %kb, i32 %lane)
  %sum2 = fadd float %dot2, %sum1
  %head3 = getelementptr float, ptr addrspace(1) %qb, i32 384
  %dot3 = call float @index_head8(ptr addrspace(1) %head3, ptr addrspace(1) %kb, i32 %lane)
  %sum3 = fadd float %dot3, %sum2
  ret float %sum3
}

; Two adjacent queries share sixteen pooled keys. Each eight-lane
; subgroup writes four scores per row. The second row bounds the loads,
; while selection still excludes future blocks independently per row.
define amdgpu_kernel void @index_pair(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past) #0 {
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %stride = trunc i64 %pitch to i32
  %count = udiv i32 %stride, 16
  %base = udiv i32 %group, %count
  %g = urem i32 %group, %count
  call void @index_pair_impl(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past, i32 %base, i32 %g)
  ret void
}

; Traverse 1024 pooled keys (512 KiB) across every pair before advancing.
; This changes only workgroup order, preserving the original reduction tree.
define amdgpu_kernel void @index_pair_tiled(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past) #0 {
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %base = lshr i32 %group, 6
  %within = and i32 %group, 63
  %first = shl i32 %tile, 6
  %g = or i32 %first, %within
  call void @index_pair_impl(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past, i32 %base, i32 %g)
  ret void
}

define internal void @index_pair_impl(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, i64 %pitch, i64 %past, i32 %base, i32 %g) alwaysinline {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = urem i32 %tid, 8
  %side = udiv i32 %tid, 8
  %add = mul i32 %side, 4
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %row = mul i32 %base, 2
  %block = mul i32 %g, 16
  %b = add i32 %block, %add
  %last = add i32 %row, 2
  %pos = add i32 %start, %last
  %complete = lshr i32 %pos, 2
  %sparse = icmp ugt i32 %complete, 512
  %inside = icmp ult i32 %b, %complete
  %valid = and i1 %sparse, %inside
  br i1 %valid, label %score, label %end
score:
  %max = sub i32 %complete, 1
  %leader = icmp eq i32 %lane, 0
  %idx0 = add i32 %b, 0
  %key0 = call i32 @llvm.umin.i32(i32 %idx0, i32 %max)
  %idx1 = add i32 %b, 1
  %key1 = call i32 @llvm.umin.i32(i32 %idx1, i32 %max)
  %idx2 = add i32 %b, 2
  %key2 = call i32 @llvm.umin.i32(i32 %idx2, i32 %max)
  %idx3 = add i32 %b, 3
  %key3 = call i32 @llvm.umin.i32(i32 %idx3, i32 %max)
  %t0 = add i32 %row, 0
  %q0 = shl i32 %t0, 9
  %qi0 = add i32 %q0, %lane
  %qb0 = getelementptr float, ptr addrspace(1) %q, i32 %qi0
  %dot0_0 = call float @index_dot8(ptr addrspace(1) %qb0, ptr addrspace(1) %pooled, i32 %key0, i32 %lane)
  %v0_0 = insertelement <4 x float> poison, float %dot0_0, i32 0
  %dot0_1 = call float @index_dot8(ptr addrspace(1) %qb0, ptr addrspace(1) %pooled, i32 %key1, i32 %lane)
  %v0_1 = insertelement <4 x float> %v0_0, float %dot0_1, i32 1
  %dot0_2 = call float @index_dot8(ptr addrspace(1) %qb0, ptr addrspace(1) %pooled, i32 %key2, i32 %lane)
  %v0_2 = insertelement <4 x float> %v0_1, float %dot0_2, i32 2
  %dot0_3 = call float @index_dot8(ptr addrspace(1) %qb0, ptr addrspace(1) %pooled, i32 %key3, i32 %lane)
  %v0_3 = insertelement <4 x float> %v0_2, float %dot0_3, i32 3
  %t1 = add i32 %row, 1
  %q1 = shl i32 %t1, 9
  %qi1 = add i32 %q1, %lane
  %qb1 = getelementptr float, ptr addrspace(1) %q, i32 %qi1
  %dot1_0 = call float @index_dot8(ptr addrspace(1) %qb1, ptr addrspace(1) %pooled, i32 %key0, i32 %lane)
  %v1_0 = insertelement <4 x float> poison, float %dot1_0, i32 0
  %dot1_1 = call float @index_dot8(ptr addrspace(1) %qb1, ptr addrspace(1) %pooled, i32 %key1, i32 %lane)
  %v1_1 = insertelement <4 x float> %v1_0, float %dot1_1, i32 1
  %dot1_2 = call float @index_dot8(ptr addrspace(1) %qb1, ptr addrspace(1) %pooled, i32 %key2, i32 %lane)
  %v1_2 = insertelement <4 x float> %v1_1, float %dot1_2, i32 2
  %dot1_3 = call float @index_dot8(ptr addrspace(1) %qb1, ptr addrspace(1) %pooled, i32 %key3, i32 %lane)
  %v1_3 = insertelement <4 x float> %v1_2, float %dot1_3, i32 3
  br i1 %leader, label %write, label %end
write:
  %off0 = mul i32 %t0, %stride
  %out0 = add i32 %off0, %b
  %dst0 = getelementptr float, ptr addrspace(1) %scores, i32 %out0
  store <4 x float> %v0_3, ptr addrspace(1) %dst0, align 16
  %off1 = mul i32 %t1, %stride
  %out1 = add i32 %off1, %b
  %dst1 = getelementptr float, ptr addrspace(1) %scores, i32 %out1
  store <4 x float> %v1_3, ptr addrspace(1) %dst1, align 16
  br label %end
end:
  ret void
}

; index_norm already rounds pooled keys to half. Group the four terms
; owned by each lane together so the original FP32 dot order is unchanged.
define amdgpu_kernel void @index_pack_decode(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %start = shl i32 %group, 7
  %off = add i32 %start, %lane
  %ptr = getelementptr float, ptr addrspace(1) %src, i32 %off
  %p1 = getelementptr float, ptr addrspace(1) %ptr, i32 32
  %p2 = getelementptr float, ptr addrspace(1) %ptr, i32 64
  %p3 = getelementptr float, ptr addrspace(1) %ptr, i32 96
  %x0 = load float, ptr addrspace(1) %ptr
  %x1 = load float, ptr addrspace(1) %p1
  %x2 = load float, ptr addrspace(1) %p2
  %x3 = load float, ptr addrspace(1) %p3
  %v0 = insertelement <4 x float> poison, float %x0, i32 0
  %v1 = insertelement <4 x float> %v0, float %x1, i32 1
  %v2 = insertelement <4 x float> %v1, float %x2, i32 2
  %v3 = insertelement <4 x float> %v2, float %x3, i32 3
  %packed = fptrunc <4 x float> %v3 to <4 x half>
  %base = shl i32 %group, 5
  %idx = add i32 %base, %lane
  %out = getelementptr <4 x half>, ptr addrspace(1) %dst, i32 %idx
  store <4 x half> %packed, ptr addrspace(1) %out, align 8
  ret void
}

; Reuse 256 pooled keys across the whole verification batch before
; advancing. Each wave scores four keys with one query.
define amdgpu_kernel void @index_decode(ptr addrspace(1) %q, ptr addrspace(1) %keys, ptr addrspace(1) %scores, i64 %pitch, i64 %past) #0 {
entry:
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %row = lshr i32 %group, 6
  %x = and i32 %group, 63
  %y = shl i32 %tile, 6
  %wave = or i32 %x, %y
  %b = shl i32 %wave, 2
  %start = trunc i64 %past to i32
  %pos = add i32 %start, %row
  %n = add i32 %pos, 1
  %complete = lshr i32 %n, 2
  %valid = icmp ult i32 %b, %complete
  br i1 %valid, label %score, label %end
score:
  %q0 = shl i32 %row, 9
  %qi = add i32 %q0, %lane
  %qb = getelementptr float, ptr addrspace(1) %q, i32 %qi
  %max = sub i32 %complete, 1
  br label %loop
loop:
  %j = phi i32 [0,%score],[%next,%loop]
  %v = phi <4 x float> [poison,%score],[%values,%loop]
  %idx = add i32 %b, %j
  %key = call i32 @llvm.umin.i32(i32 %idx, i32 %max)
  %base = shl i32 %key, 5
  %ki = add i32 %base, %lane
  %kp = getelementptr <4 x half>, ptr addrspace(1) %keys, i32 %ki
  %packed = load <4 x half>, ptr addrspace(1) %kp, align 8
  %vec = fpext <4 x half> %packed to <4 x float>
  %k0 = extractelement <4 x float> %vec, i32 0
  %k1 = extractelement <4 x float> %vec, i32 1
  %k2 = extractelement <4 x float> %vec, i32 2
  %k3 = extractelement <4 x float> %vec, i32 3
  %dot = call float @index_accumulate(ptr addrspace(1) %qb, i32 %lane, float %k0, float %k1, float %k2, float %k3)
  %values = insertelement <4 x float> %v, float %dot, i32 %j
  %next = add i32 %j, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %loop, label %done, !llvm.loop !706
done:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %end
write:
  %stride = trunc i64 %pitch to i32
  %offset = mul i32 %row, %stride
  %r = add i32 %offset, %b
  %dst = getelementptr float, ptr addrspace(1) %scores, i32 %r
  store <4 x float> %values, ptr addrspace(1) %dst, align 16
  br label %end
end:
  ret void
}

; Cache at most 16384 / 4 pooled scores across a 32-lane wave.
; Padding with zero never contributes to a positive search threshold.
; Counts up to 4096 are exactly representable in FP32.
!9871 = distinct !{!9871,!9872}
!9872 = !{!"llvm.loop.unroll.full"}
define amdgpu_kernel void @index_cached(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past) #0 {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %t = add i32 %start, %r
  %shown = add i32 %t, 1
  %complete = lshr i32 %shown, 2
  %base = mul i32 %r, %stride
  %src = getelementptr i32, ptr addrspace(1) %scores, i32 %base
  %offset = mul i32 %r, 513
  %dst = getelementptr i32, ptr addrspace(1) %lists, i32 %offset
  %first = shl i32 1, %lane
  %before = sub i32 %first, 1
  %sparse = icmp ugt i32 %complete, 512
  %cache = alloca [128 x i32], align 4, addrspace(5)
  br i1 %sparse, label %load, label %done
load:
  %p = phi i32 [0,%entry],[%pi,%load]
  %base32 = shl i32 %p, 5
  %idx32 = add i32 %base32, %lane
  %valid = icmp ult i32 %idx32, %complete
  %safe = select i1 %valid, i32 %idx32, i32 0
  %addr = getelementptr i32, ptr addrspace(1) %src, i32 %safe
  %val = load i32, ptr addrspace(1) %addr
  %clean = select i1 %valid, i32 %val, i32 0
  %cp = getelementptr i32, ptr addrspace(5) %cache, i32 %p
  store i32 %clean, ptr addrspace(5) %cp
  %pi = add i32 %p, 1
  %cont = icmp ult i32 %pi, 128
  br i1 %cont, label %load, label %search, !llvm.loop !9871
search:
  %bit = phi i32 [1073741824,%load],[%nextbit,%choose]
  %lo = phi i32 [0,%load],[%cut,%choose]
  %above = phi i32 [0,%load],[%greater,%choose]
  %test = or i32 %lo, %bit
  br label %count
count:
  %i = phi i32 [0,%search],[%inc,%count]
  %total = phi i32 [0,%search],[%localcount,%count]
  %cell = getelementptr i32, ptr addrspace(5) %cache, i32 %i
  %v = load i32, ptr addrspace(5) %cell
  %ge = icmp uge i32 %v, %test
  %num = zext i1 %ge to i32
  %localcount = add i32 %total, %num
  %inc = add i32 %i, 1
  %again = icmp ult i32 %inc, 128
  br i1 %again, label %count, label %choose, !llvm.loop !9871
choose:
  %asfloat = uitofp i32 %localcount to float
  %all = call float @mv_reduce(float %asfloat, i32 %lane)
  %sum = fptoui float %all to i32
  %enough = icmp uge i32 %sum, 512
  %cut = select i1 %enough, i32 %test, i32 %lo
  %greater = select i1 %enough, i32 %above, i32 %sum
  %nextbit = lshr i32 %bit, 1
  ; Exactly 512 scores reach this cut. All ties at the cut fit.
  %refine = icmp ne i32 %sum, 512
  %bitsLeft = icmp ne i32 %nextbit, 0
  %more = and i1 %refine, %bitsLeft
  br i1 %more, label %search, label %compact
compact:
  call void @index_compact(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %complete, i32 %cut, i32 %greater)
  br label %done
done:
  ret void
}

; Complete LDS accesses before synchronizing waves. On gfx1151 the
; barrier alone does not wait for lgkmcnt.
define internal void @index_sync() alwaysinline convergent {
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define internal i32 @index_suffix(i32 %own, i32 %tid, i32 %bucket, ptr addrspace(3) %slot) alwaysinline convergent {
reduce:
  br label %scan
scan:
  %step = phi i32 [1,%reduce],[%twice,%scan]
  %sum = phi i32 [%own,%reduce],[%total,%scan]
  store i32 %sum, ptr addrspace(3) %slot
  call void @index_sync()
  %neighbor = add i32 %tid, %step
  %np = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %neighbor
  %other = load i32, ptr addrspace(3) %np
  %adjacent = add i32 %bucket, %step
  %valid = icmp ult i32 %adjacent, 256
  %extra = select i1 %valid, i32 %other, i32 0
  %total = add i32 %sum, %extra
  call void @index_sync()
  %twice = shl i32 %step, 1
  %more = icmp ult i32 %twice, 256
  br i1 %more, label %scan, label %choose
choose:
  ret i32 %total
}

; Long rows: eight or thirty-two waves cooperate on the exact 512th largest nonnegative
; score. Split each histogram eight ways to reduce contention on common bytes.
@radix_bins = internal addrspace(3) global [2048 x i32] undef, align 16
@radix_cut = internal addrspace(3) global [2 x i32] undef, align 8

attributes #94 = { "amdgpu-flat-work-group-size"="1024,1024" }

define amdgpu_kernel void @index_radix(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past) #93 {
  call void @index_radix_impl(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past, i32 256, i32 8, ptr addrspace(1) null)
  ret void
}

define amdgpu_kernel void @index_radix_narrow(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past) #94 {
  call void @index_radix_impl(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past, i32 1024, i32 10, ptr addrspace(1) null)
  ret void
}

define internal void @index_radix_impl(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past, i32 %threads, i32 %logthreads, ptr addrspace(1) %compact) alwaysinline {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %at = add i32 %start, %row
  %end = add i32 %at, 1
  %visible = lshr i32 %end, 2
  %base = mul i32 %row, %stride
  %full = getelementptr i32, ptr addrspace(1) %scores, i32 %base
  %screened = icmp ne ptr addrspace(1) %compact, null
  br i1 %screened, label %shortlist, label %setup
shortlist:
  %coff = mul i32 %row, 4128
  %values = getelementptr i32, ptr addrspace(1) %compact, i32 %coff
  %map = getelementptr i32, ptr addrspace(1) %values, i32 2048
  %sizep = getelementptr i32, ptr addrspace(1) %values, i32 4096
  %size = load i32, ptr addrspace(1) %sizep
  %room = icmp ule i32 %size, 2048
  %enoughRows = icmp uge i32 %size, 512
  %use = and i1 %room, %enoughRows
  %length = select i1 %use, i32 %size, i32 %visible
  %input = select i1 %use, ptr addrspace(1) %values, ptr addrspace(1) %full
  %indices = select i1 %use, ptr addrspace(1) %map, ptr addrspace(1) null
  br label %setup
setup:
  %complete = phi i32 [%visible,%entry],[%length,%shortlist]
  %src = phi ptr addrspace(1) [%full,%entry],[%input,%shortlist]
  %ids = phi ptr addrspace(1) [null,%entry],[%indices,%shortlist]
  %offset = mul i32 %row, 513
  %dst = getelementptr i32, ptr addrspace(1) %lists, i32 %offset
  %slot = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %tid
  %rankptr = getelementptr i32, ptr addrspace(3) @radix_cut, i32 1
  %replica = and i32 %tid, 7
  %lane = and i32 %tid, 31
  %wave = lshr i32 %tid, 5
  %sparse = icmp ugt i32 %visible, 512
  br i1 %sparse, label %digit, label %done
digit:
  %shift = phi i32 [24,%setup],[%nextshift,%finish]
  %prefix = phi i32 [0,%setup],[%cut,%finish]
  %mask = phi i32 [0,%setup],[%nextmask,%finish]
  %need = phi i32 [512,%setup],[%remaining,%finish]
  br label %clear
clear:
  %z = phi i32 [0,%digit],[%nz,%clear]
  %zp = getelementptr i32, ptr addrspace(3) %slot, i32 %z
  store i32 0, ptr addrspace(3) %zp
  %nz = add i32 %z, %threads
  %morez = icmp ult i32 %nz, 2048
  br i1 %morez, label %clear, label %ready
ready:
  call void @index_sync()
  %active = icmp ult i32 %tid, %complete
  br i1 %active, label %count, label %reduce
count:
  %i = phi i32 [%tid,%ready],[%next,%advance]
  %ptr = getelementptr i32, ptr addrspace(1) %src, i32 %i
  %v = load i32, ptr addrspace(1) %ptr
  %high = and i32 %v, %mask
  %match = icmp eq i32 %high, %prefix
  br i1 %match, label %hit, label %advance
hit:
  %bits = lshr i32 %v, %shift
  %byte = and i32 %bits, 255
  %off = shl i32 %byte, 3
  %bin = add i32 %off, %replica
  %bp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %bin
  %unused = atomicrmw add ptr addrspace(3) %bp, i32 1 monotonic
  br label %advance
advance:
  %next = add i32 %i, %threads
  %again = icmp ult i32 %next, %complete
  br i1 %again, label %count, label %reduce
reduce:
  call void @index_sync()
  %bucket = and i32 %tid, 255
  %block = shl i32 %bucket, 3
  %hist = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %block
  %counts = load <8 x i32>, ptr addrspace(3) %hist, align 16
  %own = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %counts)
  call void @index_sync()
  %total = call i32 @index_suffix(i32 %own, i32 %tid, i32 %bucket, ptr addrspace(3) %slot)
  %above = sub i32 %total, %own
  %a = icmp ult i32 %above, %need
  %b = icmp uge i32 %total, %need
  %found = and i1 %a, %b
  %owner = icmp ult i32 %tid, 256
  %winner = and i1 %found, %owner
  br i1 %winner, label %publish, label %read
publish:
  %part = shl i32 %tid, %shift
  %newcut = or i32 %prefix, %part
  %left = sub i32 %need, %above
  store i32 %newcut, ptr addrspace(3) @radix_cut
  store i32 %left, ptr addrspace(3) %rankptr
  br label %read
read:
  call void @index_sync()
  %cut = load i32, ptr addrspace(3) @radix_cut
  %remaining = load i32, ptr addrspace(3) %rankptr
  call void @index_sync()
  br label %finish
finish:
  %nextmask = shl i32 -1, %shift
  %nextshift = sub i32 %shift, 8
  %refine = icmp ne i32 %shift, 0
  br i1 %refine, label %digit, label %chunks
chunks:
  ; Count greater and equal scores in contiguous chunks. Prefix counts give
  ; each wave a disjoint output range and preserve earliest-index tie breaks.
  %bias = sub i32 %threads, 1
  %rounded = add i32 %complete, %bias
  %tiles = lshr i32 %rounded, %logthreads
  %chunk = shl i32 %tiles, 5
  %first = mul i32 %wave, %chunk
  %last = add i32 %first, %chunk
  %bit = shl i32 1, %lane
  %before = sub i32 %bit, 1
  br label %tally
tally:
  %j = phi i32 [%first,%chunks],[%inc,%tally]
  %gt0 = phi i32 [0,%chunks],[%gt,%tally]
  %eq0 = phi i32 [0,%chunks],[%eq,%tally]
  %pos = add i32 %j, %lane
  %ok = icmp ult i32 %pos, %complete
  %safe = select i1 %ok, i32 %pos, i32 0
  %sp = getelementptr i32, ptr addrspace(1) %src, i32 %safe
  %score = load i32, ptr addrspace(1) %sp
  %higher = icmp ugt i32 %score, %cut
  %same = icmp eq i32 %score, %cut
  %take = and i1 %ok, %higher
  %tie = and i1 %ok, %same
  %gm = call i32 @llvm.amdgcn.ballot.i32(i1 %take)
  %em = call i32 @llvm.amdgcn.ballot.i32(i1 %tie)
  %gc = call i32 @llvm.ctpop.i32(i32 %gm)
  %ec = call i32 @llvm.ctpop.i32(i32 %em)
  %gt = add i32 %gt0, %gc
  %eq = add i32 %eq0, %ec
  %inc = add i32 %j, 32
  %loop = icmp ult i32 %inc, %last
  br i1 %loop, label %tally, label %save
save:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %store, label %sync
store:
  %gp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %wave
  %ep = getelementptr i32, ptr addrspace(3) %gp, i32 32
  store i32 %gt, ptr addrspace(3) %gp
  store i32 %eq, ptr addrspace(3) %ep
  br label %sync
sync:
  call void @index_sync()
  br label %prior
prior:
  %k = phi i32 [0,%sync],[%ki,%accumulate]
  %ng = phi i32 [0,%sync],[%sg,%accumulate]
  %ne = phi i32 [0,%sync],[%se,%accumulate]
  %earlier = icmp ult i32 %k, %wave
  br i1 %earlier, label %accumulate, label %write
accumulate:
  %gptr = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %k
  %eptr = getelementptr i32, ptr addrspace(3) %gptr, i32 32
  %g = load i32, ptr addrspace(3) %gptr
  %e = load i32, ptr addrspace(3) %eptr
  %sg = add i32 %ng, %g
  %se = add i32 %ne, %e
  %ki = add i32 %k, 1
  br label %prior
write:
  %fits = icmp ult i32 %ne, %remaining
  %used = select i1 %fits, i32 %ne, i32 %remaining
  %added = add i32 %ng, %used
  %greater = sub i32 512, %remaining
  %ties = add i32 %greater, %ne
  %partial = icmp ult i32 %last, %complete
  %limit = select i1 %partial, i32 %last, i32 %complete
  %nonempty = icmp ult i32 %first, %limit
  br i1 %nonempty, label %emit, label %done
emit:
  call void @index_range(ptr addrspace(1) %src, ptr addrspace(1) %dst, i32 %lane, i32 %before, i32 %limit, i32 %cut, i32 %ties, i32 %first, i32 %added, i32 %visible, ptr addrspace(1) %ids)
  br label %done
done:
  ret void
}

declare i32 @llvm.vector.reduce.add.v8i32(<8 x i32>)

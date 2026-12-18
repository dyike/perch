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
  %b = phi i32 [0,%choose],[%next,%advance]
  %added = phi i32 [0,%choose],[%newcount,%advance]
  %ties = phi i32 [%greater,%choose],[%newties,%advance]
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
  %ptr = getelementptr i32, ptr addrspace(1) %dst, i32 %at
  store i32 %idx, ptr addrspace(1) %ptr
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
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %last, label %done
last:
  %rest = getelementptr i32, ptr addrspace(1) %dst, i32 512
  store i32 %complete, ptr addrspace(1) %rest
  br label %done
done:
  ret void
}

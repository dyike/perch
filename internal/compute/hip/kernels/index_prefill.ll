; Large prefill rows. Only the screening score is approximate. Re-evaluate
; every possible top-512 key using the same dot product as index_score.
; The key side of index_norm has already rounded to half. Pack by 16-column
; panels so a WMMA wave can load 16 neighboring vectors contiguously.
define amdgpu_kernel void @index_pack(ptr addrspace(1) %src, ptr addrspace(1) %out, ptr addrspace(1) %maxima, i64 %rows, i64 %valid) #0 {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %start = shl i32 %g, 6
  %col = shl i32 %tid, 2
  %panel = lshr i32 %tid, 2
  %sub = and i32 %col, 15
  %n = trunc i64 %rows to i32
  %off = mul i32 %panel, %n
  %pb = shl i32 %off, 4
  %base = add i32 %pb, %sub
  %validRows = trunc i64 %valid to i32
  %stop = add i32 %start, 64
  %end = call i32 @llvm.umin.i32(i32 %stop, i32 %n)
  br label %loop
loop:
  %r = phi i32 [%start,%entry],[%next,%loop]
  %mx = phi <4 x float> [zeroinitializer,%entry],[%new,%loop]
  %i = shl i32 %r, 7
  %idx = add i32 %i, %col
  %ip = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %live = icmp ult i32 %r, %validRows
  %values = load <4 x float>, ptr addrspace(1) %ip, align 16
  %x = select i1 %live, <4 x float> %values, <4 x float> zeroinitializer
  %half = fptrunc <4 x float> %x to <4 x half>
  %o = shl i32 %r, 4
  %dst = add i32 %base, %o
  %op = getelementptr half, ptr addrspace(1) %out, i32 %dst
  store <4 x half> %half, ptr addrspace(1) %op, align 8
  %bits = bitcast <4 x float> %x to <4 x i32>
  %abs = and <4 x i32> %bits, <i32 2147483647,i32 2147483647,i32 2147483647,i32 2147483647>
  %mag = bitcast <4 x i32> %abs to <4 x float>
  ; An unrounded or invalid key forces exact repair of every score.
  %back = fpext <4 x half> %half to <4 x float>
  %exact = fcmp oeq <4 x float> %back, %x
  %safe = select <4 x i1> %exact, <4 x float> %mag, <4 x float> <float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000>
  %gt = fcmp ogt <4 x float> %safe, %mx
  %new = select <4 x i1> %gt, <4 x float> %safe, <4 x float> %mx
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, %end
  br i1 %more, label %loop, label %finish
finish:
  %track = icmp ne ptr addrspace(1) %maxima, null
  br i1 %track, label %publish, label %done
publish:
  %j = phi i32 [0,%finish],[%inc,%publish]
  %a = extractelement <4 x float> %new, i32 %j
  %v = bitcast float %a to i32
  %dim = add i32 %col, %j
  %mp = getelementptr i32, ptr addrspace(1) %maxima, i32 %dim
  %unused = atomicrmw umax ptr addrspace(1) %mp, i32 %v monotonic
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 4
  br i1 %again, label %publish, label %done
done:
  ret void
}

; Per-query absolute error. Sum the actual Q rounding plus a conservative
; accumulation allowance times max |key| in each dimension (Gufo 0.43).
; 2^-15 covers both FP32 reductions. Double for the possible shift of
; the 512th score, with margin for rounding the bound and subtraction.
define amdgpu_kernel void @index_bound(ptr addrspace(1) %q, ptr addrspace(1) %maxima, ptr addrspace(1) %bounds) #0 {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %row, 9
  br label %loop
loop:
  %i = phi i32 [%lane,%entry],[%next,%loop]
  %acc = phi float [0.0,%entry],[%sum,%loop]
  %j = add i32 %base, %i
  %dim = and i32 %i, 127
  %qp = getelementptr float, ptr addrspace(1) %q, i32 %j
  %mp = getelementptr float, ptr addrspace(1) %maxima, i32 %dim
  %x = load float, ptr addrspace(1) %qp
  %m = load float, ptr addrspace(1) %mp
  %h = fptrunc float %x to half
  %f = fpext half %h to float
  %diff = fsub float %x, %f
  %err = call float @llvm.fabs.f32(float %diff)
  %abs = call float @llvm.fabs.f32(float %x)
  %rel = fmul float %abs, 0x3F00000000000000
  %eps = fadd float %rel, 0x3E70000000000000
  %bound = fadd float %err, %eps
  %finite = fcmp olt float %abs, 65504.0
  %product = fmul float %bound, %m
  %term = select i1 %finite, float %product, float 0x7FF0000000000000
  %sum = fadd float %acc, %term
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, 512
  br i1 %more, label %loop, label %finish
finish:
  %total = call float @mv_reduce(float %sum, i32 %lane)
  %wide = fmul float %total, 2.125
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  %dst = getelementptr float, ptr addrspace(1) %bounds, i32 %row
  store float %wide, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; The histogram only needs the high 15 bits. Keep one extra bit to
; tighten the upper endpoint used to reject candidates during repair.
define internal void @screen_store(ptr addrspace(1) %out, i32 %idx, float %value) alwaysinline {
  %op = getelementptr i16, ptr addrspace(1) %out, i32 %idx
  %bits = bitcast float %value to i32
  %top = lshr i32 %bits, 16
  %code = trunc i32 %top to i16
  store i16 %code, ptr addrspace(1) %op
  ret void
}

; A wave covers 8 tokens x 32 keys. Both half waves see identical
; operands. Each lane receives two out of four heads of each token.
define amdgpu_kernel void @index_screen(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %out, i64 %pitch, i64 %qrows) #0 {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %y = call i32 @llvm.amdgcn.workgroup.id.y()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %sub = and i32 %tid, 15
  %tile = shl i32 %y, 10
  %within = and i32 %g, 31
  %b = shl i32 %within, 5
  %first = add i32 %tile, %b
  %stride = trunc i64 %pitch to i32
  %live = icmp ult i32 %first, %stride
  br i1 %live, label %setup, label %done
setup:
  %batch = lshr i32 %g, 5
  %t = shl i32 %batch, 3
  %head = shl i32 %t, 2
  %qi = add i32 %head, %sub
  %ki = add i32 %first, %sub
  %qn = trunc i64 %qrows to i32
  br label %loop
loop:
  %acc00 = phi <8 x float> [zeroinitializer,%setup],[%sum00,%loop]
  %acc01 = phi <8 x float> [zeroinitializer,%setup],[%sum01,%loop]
  %acc10 = phi <8 x float> [zeroinitializer,%setup],[%sum10,%loop]
  %acc11 = phi <8 x float> [zeroinitializer,%setup],[%sum11,%loop]
  %s = phi i32 [0,%setup],[%next,%loop]
  %qoff = mul i32 %s, %qn
  %qbase = add i32 %qoff, %qi
  %qidx0 = add i32 %qbase, 0
  %qp0 = getelementptr <16 x half>, ptr addrspace(1) %q, i32 %qidx0
  %q0 = load <16 x half>, ptr addrspace(1) %qp0, align 16
  %qidx1 = add i32 %qbase, 16
  %qp1 = getelementptr <16 x half>, ptr addrspace(1) %q, i32 %qidx1
  %q1 = load <16 x half>, ptr addrspace(1) %qp1, align 16
  %koff = mul i32 %s, %stride
  %kbase = add i32 %koff, %ki
  %kidx0 = add i32 %kbase, 0
  %kp0 = getelementptr <16 x half>, ptr addrspace(1) %k, i32 %kidx0
  %k0 = load <16 x half>, ptr addrspace(1) %kp0, align 16
  %kidx1 = add i32 %kbase, 16
  %kp1 = getelementptr <16 x half>, ptr addrspace(1) %k, i32 %kidx1
  %k1 = load <16 x half>, ptr addrspace(1) %kp1, align 16
  %sum00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k0, <8 x float> %acc00)
  %sum01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k1, <8 x float> %acc01)
  %sum10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k0, <8 x float> %acc10)
  %sum11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k1, <8 x float> %acc11)
  %next = add i32 %s, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %merge
merge:
  %a000 = extractelement <8 x float> %sum00, i32 0
  %h000 = call float @llvm.maxnum.f32(float %a000, float 0.0)
  %a001 = extractelement <8 x float> %sum00, i32 1
  %h001 = call float @llvm.maxnum.f32(float %a001, float 0.0)
  %a002 = extractelement <8 x float> %sum00, i32 2
  %h002 = call float @llvm.maxnum.f32(float %a002, float 0.0)
  %a003 = extractelement <8 x float> %sum00, i32 3
  %h003 = call float @llvm.maxnum.f32(float %a003, float 0.0)
  %a004 = extractelement <8 x float> %sum00, i32 4
  %h004 = call float @llvm.maxnum.f32(float %a004, float 0.0)
  %a005 = extractelement <8 x float> %sum00, i32 5
  %h005 = call float @llvm.maxnum.f32(float %a005, float 0.0)
  %a006 = extractelement <8 x float> %sum00, i32 6
  %h006 = call float @llvm.maxnum.f32(float %a006, float 0.0)
  %a007 = extractelement <8 x float> %sum00, i32 7
  %h007 = call float @llvm.maxnum.f32(float %a007, float 0.0)
  %pair000 = fadd float %h000, %h001
  %value000 = call float @add_peer(float %pair000, i32 %tid, i32 16)
  %pair001 = fadd float %h002, %h003
  %value001 = call float @add_peer(float %pair001, i32 %tid, i32 16)
  %pair002 = fadd float %h004, %h005
  %value002 = call float @add_peer(float %pair002, i32 %tid, i32 16)
  %pair003 = fadd float %h006, %h007
  %value003 = call float @add_peer(float %pair003, i32 %tid, i32 16)
  %a010 = extractelement <8 x float> %sum01, i32 0
  %h010 = call float @llvm.maxnum.f32(float %a010, float 0.0)
  %a011 = extractelement <8 x float> %sum01, i32 1
  %h011 = call float @llvm.maxnum.f32(float %a011, float 0.0)
  %a012 = extractelement <8 x float> %sum01, i32 2
  %h012 = call float @llvm.maxnum.f32(float %a012, float 0.0)
  %a013 = extractelement <8 x float> %sum01, i32 3
  %h013 = call float @llvm.maxnum.f32(float %a013, float 0.0)
  %a014 = extractelement <8 x float> %sum01, i32 4
  %h014 = call float @llvm.maxnum.f32(float %a014, float 0.0)
  %a015 = extractelement <8 x float> %sum01, i32 5
  %h015 = call float @llvm.maxnum.f32(float %a015, float 0.0)
  %a016 = extractelement <8 x float> %sum01, i32 6
  %h016 = call float @llvm.maxnum.f32(float %a016, float 0.0)
  %a017 = extractelement <8 x float> %sum01, i32 7
  %h017 = call float @llvm.maxnum.f32(float %a017, float 0.0)
  %pair010 = fadd float %h010, %h011
  %value010 = call float @add_peer(float %pair010, i32 %tid, i32 16)
  %pair011 = fadd float %h012, %h013
  %value011 = call float @add_peer(float %pair011, i32 %tid, i32 16)
  %pair012 = fadd float %h014, %h015
  %value012 = call float @add_peer(float %pair012, i32 %tid, i32 16)
  %pair013 = fadd float %h016, %h017
  %value013 = call float @add_peer(float %pair013, i32 %tid, i32 16)
  %a100 = extractelement <8 x float> %sum10, i32 0
  %h100 = call float @llvm.maxnum.f32(float %a100, float 0.0)
  %a101 = extractelement <8 x float> %sum10, i32 1
  %h101 = call float @llvm.maxnum.f32(float %a101, float 0.0)
  %a102 = extractelement <8 x float> %sum10, i32 2
  %h102 = call float @llvm.maxnum.f32(float %a102, float 0.0)
  %a103 = extractelement <8 x float> %sum10, i32 3
  %h103 = call float @llvm.maxnum.f32(float %a103, float 0.0)
  %a104 = extractelement <8 x float> %sum10, i32 4
  %h104 = call float @llvm.maxnum.f32(float %a104, float 0.0)
  %a105 = extractelement <8 x float> %sum10, i32 5
  %h105 = call float @llvm.maxnum.f32(float %a105, float 0.0)
  %a106 = extractelement <8 x float> %sum10, i32 6
  %h106 = call float @llvm.maxnum.f32(float %a106, float 0.0)
  %a107 = extractelement <8 x float> %sum10, i32 7
  %h107 = call float @llvm.maxnum.f32(float %a107, float 0.0)
  %pair100 = fadd float %h100, %h101
  %value100 = call float @add_peer(float %pair100, i32 %tid, i32 16)
  %pair101 = fadd float %h102, %h103
  %value101 = call float @add_peer(float %pair101, i32 %tid, i32 16)
  %pair102 = fadd float %h104, %h105
  %value102 = call float @add_peer(float %pair102, i32 %tid, i32 16)
  %pair103 = fadd float %h106, %h107
  %value103 = call float @add_peer(float %pair103, i32 %tid, i32 16)
  %a110 = extractelement <8 x float> %sum11, i32 0
  %h110 = call float @llvm.maxnum.f32(float %a110, float 0.0)
  %a111 = extractelement <8 x float> %sum11, i32 1
  %h111 = call float @llvm.maxnum.f32(float %a111, float 0.0)
  %a112 = extractelement <8 x float> %sum11, i32 2
  %h112 = call float @llvm.maxnum.f32(float %a112, float 0.0)
  %a113 = extractelement <8 x float> %sum11, i32 3
  %h113 = call float @llvm.maxnum.f32(float %a113, float 0.0)
  %a114 = extractelement <8 x float> %sum11, i32 4
  %h114 = call float @llvm.maxnum.f32(float %a114, float 0.0)
  %a115 = extractelement <8 x float> %sum11, i32 5
  %h115 = call float @llvm.maxnum.f32(float %a115, float 0.0)
  %a116 = extractelement <8 x float> %sum11, i32 6
  %h116 = call float @llvm.maxnum.f32(float %a116, float 0.0)
  %a117 = extractelement <8 x float> %sum11, i32 7
  %h117 = call float @llvm.maxnum.f32(float %a117, float 0.0)
  %pair110 = fadd float %h110, %h111
  %value110 = call float @add_peer(float %pair110, i32 %tid, i32 16)
  %pair111 = fadd float %h112, %h113
  %value111 = call float @add_peer(float %pair111, i32 %tid, i32 16)
  %pair112 = fadd float %h114, %h115
  %value112 = call float @add_peer(float %pair112, i32 %tid, i32 16)
  %pair113 = fadd float %h116, %h117
  %value113 = call float @add_peer(float %pair113, i32 %tid, i32 16)
  %low = icmp ult i32 %tid, 16
  br i1 %low, label %write, label %done
write:
  %rowbase = mul i32 %t, %stride
  %outbase = add i32 %rowbase, %ki
  %r000 = mul i32 %stride, 0
  %v000 = add i32 %outbase, %r000
  %idx000 = add i32 %v000, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx000, float %value000)
  %r001 = mul i32 %stride, 1
  %v001 = add i32 %outbase, %r001
  %idx001 = add i32 %v001, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx001, float %value001)
  %r002 = mul i32 %stride, 2
  %v002 = add i32 %outbase, %r002
  %idx002 = add i32 %v002, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx002, float %value002)
  %r003 = mul i32 %stride, 3
  %v003 = add i32 %outbase, %r003
  %idx003 = add i32 %v003, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx003, float %value003)
  %r010 = mul i32 %stride, 0
  %v010 = add i32 %outbase, %r010
  %idx010 = add i32 %v010, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx010, float %value010)
  %r011 = mul i32 %stride, 1
  %v011 = add i32 %outbase, %r011
  %idx011 = add i32 %v011, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx011, float %value011)
  %r012 = mul i32 %stride, 2
  %v012 = add i32 %outbase, %r012
  %idx012 = add i32 %v012, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx012, float %value012)
  %r013 = mul i32 %stride, 3
  %v013 = add i32 %outbase, %r013
  %idx013 = add i32 %v013, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx013, float %value013)
  %r100 = mul i32 %stride, 4
  %v100 = add i32 %outbase, %r100
  %idx100 = add i32 %v100, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx100, float %value100)
  %r101 = mul i32 %stride, 5
  %v101 = add i32 %outbase, %r101
  %idx101 = add i32 %v101, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx101, float %value101)
  %r102 = mul i32 %stride, 6
  %v102 = add i32 %outbase, %r102
  %idx102 = add i32 %v102, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx102, float %value102)
  %r103 = mul i32 %stride, 7
  %v103 = add i32 %outbase, %r103
  %idx103 = add i32 %v103, 0
  call void @screen_store(ptr addrspace(1) %out, i32 %idx103, float %value103)
  %r110 = mul i32 %stride, 4
  %v110 = add i32 %outbase, %r110
  %idx110 = add i32 %v110, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx110, float %value110)
  %r111 = mul i32 %stride, 5
  %v111 = add i32 %outbase, %r111
  %idx111 = add i32 %v111, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx111, float %value111)
  %r112 = mul i32 %stride, 6
  %v112 = add i32 %outbase, %r112
  %idx112 = add i32 %v112, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx112, float %value112)
  %r113 = mul i32 %stride, 7
  %v113 = add i32 %outbase, %r113
  %idx113 = add i32 %v113, 16
  call void @screen_store(ptr addrspace(1) %out, i32 %idx113, float %value113)
  br label %done
done:
  ret void
}

; Coarse lower bound L on the approximate 512th score. All scores vote.
; 64 bins per exponent, with both tails clipped into the edge bins.
define amdgpu_kernel void @index_floor(ptr addrspace(1) %scores, ptr addrspace(1) %bounds, ptr addrspace(1) %floors, i64 %pitch, i64 %past) #93 {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %start = trunc i64 %past to i32
  %at = add i32 %start, %row
  %end = add i32 %at, 1
  %complete = lshr i32 %end, 2
  %base = mul i32 %row, %stride
  %src = getelementptr i16, ptr addrspace(1) %scores, i32 %base
  %slot = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %tid
  %block = shl i32 %tid, 3
  %hist = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %block
  store <8 x i32> zeroinitializer, ptr addrspace(3) %hist, align 16
  call void @index_sync()
  br label %count
count:
  %i = phi i32 [%tid,%entry],[%next,%count]
  %p = getelementptr i16, ptr addrspace(1) %src, i32 %i
  %code = load i16, ptr addrspace(1) %p
  %score = zext i16 %code to i32
  %key = lshr i32 %score, 1
  %diff = sub i32 %key, 7168
  %small = icmp ult i32 %key, 7168
  %lo = select i1 %small, i32 0, i32 %diff
  %bin = call i32 @llvm.umin.i32(i32 %lo, i32 2047)
  %bp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %bin
  %unused = atomicrmw add ptr addrspace(3) %bp, i32 1 monotonic
  %next = add i32 %i, 256
  %again = icmp ult i32 %next, %complete
  br i1 %again, label %count, label %reduce
reduce:
  call void @index_sync()
  %counts = load <8 x i32>, ptr addrspace(3) %hist, align 16
  %own = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %counts)
  call void @index_sync()
  %total = call i32 @index_suffix(i32 %own, i32 %tid, i32 %tid, ptr addrspace(3) %slot)
  %above = sub i32 %total, %own
  %a = icmp ult i32 %above, 512
  %b = icmp uge i32 %total, 512
  %winner = and i1 %a, %b
  br i1 %winner, label %refine, label %done
refine:
  %bit = phi i32 [7,%reduce],[%prev,%refine]
  %carry = phi i32 [%above,%reduce],[%sum,%refine]
  %num = extractelement <8 x i32> %counts, i32 %bit
  %sum = add i32 %carry, %num
  %prev = sub i32 %bit, 1
  %more = icmp ult i32 %sum, 512
  br i1 %more, label %refine, label %save
save:
  %id = add i32 %block, %bit
  %low = icmp eq i32 %id, 0
  %raw = add i32 %id, 7168
  %nonzero = shl i32 %raw, 17
  %bits = select i1 %low, i32 0, i32 %nonzero
  %lower = bitcast i32 %bits to float
  %ep = getelementptr float, ptr addrspace(1) %bounds, i32 %row
  %margin = load float, ptr addrspace(1) %ep
  %cut = fsub float %lower, %margin
  %op = getelementptr float, ptr addrspace(1) %floors, i32 %row
  store float %cut, ptr addrspace(1) %op
  br label %done
done:
  ret void
}

; At least 512 true scores reach L-E. A score below L-2E cannot win.
; Equality and non-finite bounds force exact computation. Rejected
; scores are never read by the shortlist. Clear them on overflow.
define amdgpu_kernel void @index_repair16(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, ptr addrspace(1) %floors, i64 %pitch, i64 %past, ptr addrspace(1) %masks, ptr addrspace(1) %codes) #0 {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %first = shl i32 %g, 5
  %row = udiv i32 %first, %stride
  %key = urem i32 %first, %stride
  %start = trunc i64 %past to i32
  %at = add i32 %start, %row
  %end = add i32 %at, 1
  %complete = lshr i32 %end, 2
  %b = add i32 %key, %lane
  %ok = icmp ult i32 %b, %complete
  %src = getelementptr float, ptr addrspace(1) %scores, i32 %first
  ; Upper endpoint of the interval encoded by the high 16 score bits.
  %ci = add i32 %first, %lane
  %ip = getelementptr i16, ptr addrspace(1) %codes, i32 %ci
  %code = load i16, ptr addrspace(1) %ip
  %hi = zext i16 %code to i32
  %top = shl i32 %hi, 16
  %upper = or i32 %top, 65535
  %score = bitcast i32 %upper to float
  %fp = getelementptr float, ptr addrspace(1) %floors, i32 %row
  %cut = load float, ptr addrspace(1) %fp
  %possible = fcmp uge float %score, %cut
  %take = and i1 %ok, %possible
  %bits = call i32 @llvm.amdgcn.ballot.i32(i1 %take)
  %qi = shl i32 %row, 9
  %idx = add i32 %qi, %lane
  %qb = getelementptr float, ptr addrspace(1) %q, i32 %idx
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %mark, label %next
mark:
  %mp = getelementptr i32, ptr addrspace(1) %masks, i32 %g
  store i32 %bits, ptr addrspace(1) %mp
  br label %next
next:
  %mask = phi i32 [%bits,%entry],[%bits,%mark],[%rest,%advance]
  %more = icmp ne i32 %mask, 0
  br i1 %more, label %dot, label %done
dot:
  %offset = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %id = add i32 %key, %offset
  %v = call float @index_dot(ptr addrspace(1) %qb, ptr addrspace(1) %pooled, i32 %id, i32 %lane)
  br i1 %leader, label %store, label %advance
store:
  %op = getelementptr float, ptr addrspace(1) %src, i32 %offset
  store float %v, ptr addrspace(1) %op
  br label %advance
advance:
  %dec = sub i32 %mask, 1
  %rest = and i32 %mask, %dec
  br label %next
done:
  ret void
}

; Compact the repair ballots in absolute key order. On overflow the
; selector consumes the original repaired row, without dropping any key.
define amdgpu_kernel void @index_collect(ptr addrspace(1) %scores, ptr addrspace(1) %masks, ptr addrspace(1) %compact, i64 %pitch) #93 {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %base = mul i32 %stride, %row
  %off = lshr i32 %base, 5
  %words = lshr i32 %stride, 5
  %mask = getelementptr i32, ptr addrspace(1) %masks, i32 %off
  %src = getelementptr i32, ptr addrspace(1) %scores, i32 %base
  %coff = mul i32 %row, 4128
  %out = getelementptr i32, ptr addrspace(1) %compact, i32 %coff
  %ids = getelementptr i32, ptr addrspace(1) %out, i32 2048
  %sizep = getelementptr i32, ptr addrspace(1) %out, i32 4096
  %product = mul i32 %words, %tid
  %limit = add i32 %product, %words
  %begin = lshr i32 %product, 8
  %end = lshr i32 %limit, 8
  br label %count
count:
  %i = phi i32 [%begin,%entry],[%next,%count]
  %sum = phi i32 [0,%entry],[%own,%count]
  %p = getelementptr i32, ptr addrspace(1) %mask, i32 %i
  %m = load i32, ptr addrspace(1) %p
  %pop = call i32 @llvm.ctpop.i32(i32 %m)
  %own = add i32 %sum, %pop
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %end
  br i1 %more, label %count, label %scan
scan:
  %rev = sub i32 255, %tid
  %slot = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %rev
  %total = call i32 @index_suffix(i32 %own, i32 %rev, i32 %rev, ptr addrspace(3) %slot)
  %before = sub i32 %total, %own
  %last = icmp eq i32 %tid, 255
  br i1 %last, label %publish, label %wait
publish:
  store i32 %total, ptr addrspace(1) %sizep
  store i32 %total, ptr addrspace(3) @radix_bins
  br label %wait
wait:
  call void @index_sync()
  %size = load i32, ptr addrspace(3) @radix_bins
  %room = icmp ule i32 %size, 2048
  br i1 %room, label %fit, label %fallback
fallback:
  ; A rejected nonnegative score is below all winners. Clear its stale
  ; FP32 slot only when the selector will actually scan the full row.
  %f = phi i32 [%tid,%wait],[%fn,%step]
  %wi = lshr i32 %f, 5
  %mp = getelementptr i32, ptr addrspace(1) %mask, i32 %wi
  %flags = load i32, ptr addrspace(1) %mp
  %lane = and i32 %f, 31
  %flag = shl i32 1, %lane
  %hit = and i32 %flags, %flag
  %skip = icmp ne i32 %hit, 0
  br i1 %skip, label %step, label %zero
zero:
  %fp = getelementptr i32, ptr addrspace(1) %src, i32 %f
  store i32 0, ptr addrspace(1) %fp
  br label %step
step:
  %fn = add i32 %f, 256
  %cont = icmp ult i32 %fn, %stride
  br i1 %cont, label %fallback, label %done
fit:
  %live = icmp ne i32 %own, 0
  br i1 %live, label %word, label %done
word:
  %j = phi i32 [%begin,%fit],[%inc,%advance]
  %start = phi i32 [%before,%fit],[%index,%advance]
  %wp = getelementptr i32, ptr addrspace(1) %mask, i32 %j
  %bits = load i32, ptr addrspace(1) %wp
  %offset = shl i32 %j, 5
  br label %test
test:
  %remaining = phi i32 [%bits,%word],[%rest,%write]
  %index = phi i32 [%start,%word],[%plus,%write]
  %any = icmp ne i32 %remaining, 0
  br i1 %any, label %write, label %advance
write:
  %bit = call i32 @llvm.cttz.i32(i32 %remaining, i1 false)
  %key = add i32 %offset, %bit
  %ip = getelementptr i32, ptr addrspace(1) %src, i32 %key
  %v = load i32, ptr addrspace(1) %ip
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %index
  %id = getelementptr i32, ptr addrspace(1) %ids, i32 %index
  store i32 %v, ptr addrspace(1) %op
  store i32 %key, ptr addrspace(1) %id
  %minus = sub i32 %remaining, 1
  %rest = and i32 %remaining, %minus
  %plus = add i32 %index, 1
  br label %test
advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, %end
  br i1 %again, label %word, label %done
done:
  ret void
}

define amdgpu_kernel void @index_shortlist(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past, ptr addrspace(1) %compact) #93 {
  call void @index_radix_impl(ptr addrspace(1) %scores, ptr addrspace(1) %lists, i64 %pitch, i64 %past, i32 256, i32 8, ptr addrspace(1) %compact)
  ret void
}

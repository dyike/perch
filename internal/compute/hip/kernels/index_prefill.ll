@pack_lds = internal addrspace(3) global [1024 x half] undef, align 16

; Large prefill rows. Only the screening score is approximate. Re-evaluate
; every possible top-512 key using the same dot product as index_score.
; The key side of index_norm has already rounded to half. Pack by 16-column
; panels so a WMMA wave can load 16 neighboring vectors contiguously.
; Buffer 8 rows in 2 KiB LDS so all 32 lanes emit coalesced 256-byte writes.
define amdgpu_kernel void @index_pack_l2(ptr addrspace(1) %src, ptr addrspace(1) %out, ptr addrspace(1) %maxima, i64 %rows, i64 %valid) #0 {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %start = shl i32 %g, 6
  %col = shl i32 %tid, 2
  %panel = lshr i32 %tid, 2
  %sub = and i32 %col, 15
  %n = trunc i64 %rows to i32
  %validRows = trunc i64 %valid to i32
  %stop = add i32 %start, 64
  %end = call i32 @llvm.umin.i32(i32 %stop, i32 %n)
  %track = icmp ne ptr addrspace(1) %maxima, null
  %inBase = shl i32 %panel, 7
  %inOff = add i32 %inBase, %sub
  %outRowOff = lshr i32 %tid, 2
  %outSub = shl i32 %tid, 2
  %outSub16 = and i32 %outSub, 15
  %panelStride = shl i32 %n, 4
  %hasAny = icmp ult i32 %start, %end
  br i1 %hasAny, label %chunk, label %done
chunk:
  %baseR = phi i32 [%start,%entry],[%nextBase,%chunk_next]
  %max2 = phi float [0.0,%entry],[%cMax2,%chunk_next]
  %mx = phi <4 x float> [zeroinitializer,%entry],[%cMx,%chunk_next]
  %rem = sub i32 %end, %baseR
  %chunkN = call i32 @llvm.umin.i32(i32 %rem, i32 8)
  br label %load_row
load_row:
  %k = phi i32 [0,%chunk],[%kNext,%load_next]
  %rMax2 = phi float [%max2,%chunk],[%nextMax,%load_next]
  %rMx = phi <4 x float> [%mx,%chunk],[%newMx,%load_next]
  %r = add i32 %baseR, %k
  %i = shl i32 %r, 7
  %idx = add i32 %i, %col
  %ip = getelementptr float, ptr addrspace(1) %src, i32 %idx
  %live = icmp ult i32 %r, %validRows
  %values = load <4 x float>, ptr addrspace(1) %ip, align 16
  %x = select i1 %live, <4 x float> %values, <4 x float> zeroinitializer
  %half = fptrunc <4 x float> %x to <4 x half>
  %k16 = shl i32 %k, 4
  %ldsIdx = add i32 %inOff, %k16
  %lp = getelementptr half, ptr addrspace(3) @pack_lds, i32 %ldsIdx
  store <4 x half> %half, ptr addrspace(3) %lp, align 8
  br i1 %track, label %do_track, label %load_next
do_track:
  %bits = bitcast <4 x float> %x to <4 x i32>
  %abs = and <4 x i32> %bits, <i32 2147483647,i32 2147483647,i32 2147483647,i32 2147483647>
  %mag = bitcast <4 x i32> %abs to <4 x float>
  %back = fpext <4 x half> %half to <4 x float>
  %exact = fcmp oeq <4 x float> %back, %x
  %safe = select <4 x i1> %exact, <4 x float> %mag, <4 x float> <float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000>
  %squares = fmul <4 x float> %safe, %safe
  %v0 = extractelement <4 x float> %squares, i32 0
  %v1 = extractelement <4 x float> %squares, i32 1
  %v2 = extractelement <4 x float> %squares, i32 2
  %v3 = extractelement <4 x float> %squares, i32 3
  %p0 = fadd float %v0, %v1
  %p1 = fadd float %v2, %v3
  %part = fadd float %p0, %p1
  %norm2 = call float @mv_reduce(float %part, i32 %tid)
  %tMax = call float @llvm.maxnum.f32(float %rMax2, float %norm2)
  %gt = fcmp ogt <4 x float> %safe, %rMx
  %tMx = select <4 x i1> %gt, <4 x float> %safe, <4 x float> %rMx
  br label %load_next
load_next:
  %nextMax = phi float [%rMax2,%load_row],[%tMax,%do_track]
  %newMx = phi <4 x float> [%rMx,%load_row],[%tMx,%do_track]
  %kNext = add i32 %k, 1
  %kMore = icmp ult i32 %kNext, %chunkN
  br i1 %kMore, label %load_row, label %flush_check
flush_check:
  %cMax2 = phi float [%nextMax,%load_next]
  %cMx = phi <4 x float> [%newMx,%load_next]
  %outRow = add i32 %baseR, %outRowOff
  %outLive = icmp ult i32 %outRowOff, %chunkN
  %outRowBase = shl i32 %outRow, 4
  %outBase0 = add i32 %outRowBase, %outSub16
  br i1 %outLive, label %flush_panel, label %chunk_next
flush_panel:
  %p = phi i32 [0,%flush_check],[%pNext,%flush_panel]
  %pLdsBase = shl i32 %p, 7
  %pLdsIdx = add i32 %pLdsBase, %col
  %pLdsPtr = getelementptr half, ptr addrspace(3) @pack_lds, i32 %pLdsIdx
  %hvec = load <4 x half>, ptr addrspace(3) %pLdsPtr, align 8
  %pDstBase = mul i32 %p, %panelStride
  %pDstIdx = add i32 %pDstBase, %outBase0
  %pDstPtr = getelementptr half, ptr addrspace(1) %out, i32 %pDstIdx
  store <4 x half> %hvec, ptr addrspace(1) %pDstPtr, align 8
  %pNext = add i32 %p, 1
  %pMore = icmp ult i32 %pNext, 8
  br i1 %pMore, label %flush_panel, label %chunk_next
chunk_next:
  %nextBase = add i32 %baseR, 8
  %moreChunks = icmp ult i32 %nextBase, %end
  br i1 %moreChunks, label %chunk, label %finish
finish:
  br i1 %track, label %publish, label %done
publish:
  %j = phi i32 [0,%finish],[%inc,%publish]
  %a = extractelement <4 x float> %cMx, i32 %j
  %v = bitcast float %a to i32
  %dim = add i32 %col, %j
  %mp = getelementptr i32, ptr addrspace(1) %maxima, i32 %dim
  %unused = atomicrmw umax ptr addrspace(1) %mp, i32 %v monotonic
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 4
  br i1 %again, label %publish, label %reduce
reduce:
  %leader = icmp eq i32 %tid, 0
  br i1 %leader, label %norm, label %done
norm:
  %np = getelementptr i32, ptr addrspace(1) %maxima, i32 128
  %nb = bitcast float %cMax2 to i32
  %ignored = atomicrmw umax ptr addrspace(1) %np, i32 %nb monotonic
  br label %done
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
  %acc2 = phi float [0.0,%entry],[%sum2,%loop]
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
  %safe = select i1 %finite, float %bound, float 0x7FF0000000000000
  %sq = fmul float %safe, %safe
  %sum2 = fadd float %acc2, %sq
  %product = fmul float %bound, %m
  %term = select i1 %finite, float %product, float 0x7FF0000000000000
  %sum = fadd float %acc, %term
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, 512
  br i1 %more, label %loop, label %finish
finish:
  %total = call float @mv_reduce(float %sum, i32 %lane)
  ; Cauchy-Schwarz over four concatenated heads repeats the key four
  ; times, hence 2 * ||key||. Retain the original safety margin.
  %qp2 = call float @mv_reduce(float %sum2, i32 %lane)
  %np = getelementptr float, ptr addrspace(1) %maxima, i32 128
  %k2 = load float, ptr addrspace(1) %np
  %prod = fmul float %qp2, %k2
  %root = call float @llvm.sqrt.f32(float %prod)
  %l2 = fmul float %root, 2.0
  %better = fcmp olt float %l2, %total
  %tight = select i1 %better, float %l2, float %total
  %wide = fmul float %tight, 2.125
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %done
write:
  %dst = getelementptr float, ptr addrspace(1) %bounds, i32 %row
  store float %wide, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

; ReLU scores are nonnegative. Drop the sign bit and retain the exponent
; and eight mantissa bits. Repair compares cutoffs in this same encoding.
define internal void @screen_store(ptr addrspace(1) %out, i32 %idx, float %value) alwaysinline {
  %op = getelementptr i16, ptr addrspace(1) %out, i32 %idx
  %bits = bitcast float %value to i32
  %top = lshr i32 %bits, 15
  %code = trunc i32 %top to i16
  store i16 %code, ptr addrspace(1) %op
  ret void
}

declare <8 x i32> @llvm.umin.v8i32(<8 x i32>, <8 x i32>)
declare i32 @llvm.vector.reduce.or.v8i32(<8 x i32>)

define internal float @screen_relu_pair(<8 x float> %acc, i32 %i0, i32 %i1) alwaysinline {
  %a0 = extractelement <8 x float> %acc, i32 %i0
  %a1 = extractelement <8 x float> %acc, i32 %i1
  %h0 = call float @llvm.maxnum.f32(float %a0, float 0.0)
  %h1 = call float @llvm.maxnum.f32(float %a1, float 0.0)
  %p = fadd float %h0, %h1
  ret float %p
}

define internal void @screen_emit_quad(ptr addrspace(1) %out, i32 %outBase, i32 %stride, i1 %hasK23, i32 %tid, <8 x float> %s0, <8 x float> %s1, <8 x float> %s2, <8 x float> %s3) alwaysinline {
entry:
  %p00 = call float @screen_relu_pair(<8 x float> %s0, i32 0, i32 1)
  %p10 = call float @screen_relu_pair(<8 x float> %s1, i32 0, i32 1)
  %v0 = call float @fold_rows(float %p00, float %p10, i32 %tid, i32 16)
  %p01 = call float @screen_relu_pair(<8 x float> %s0, i32 2, i32 3)
  %p11 = call float @screen_relu_pair(<8 x float> %s1, i32 2, i32 3)
  %v1 = call float @fold_rows(float %p01, float %p11, i32 %tid, i32 16)
  %p02 = call float @screen_relu_pair(<8 x float> %s0, i32 4, i32 5)
  %p12 = call float @screen_relu_pair(<8 x float> %s1, i32 4, i32 5)
  %v2 = call float @fold_rows(float %p02, float %p12, i32 %tid, i32 16)
  %p03 = call float @screen_relu_pair(<8 x float> %s0, i32 6, i32 7)
  %p13 = call float @screen_relu_pair(<8 x float> %s1, i32 6, i32 7)
  %v3 = call float @fold_rows(float %p03, float %p13, i32 %tid, i32 16)
  %idx0 = add i32 %outBase, %tid
  %idx1 = add i32 %idx0, %stride
  %idx2 = add i32 %idx1, %stride
  %idx3 = add i32 %idx2, %stride
  call void @screen_store(ptr addrspace(1) %out, i32 %idx0, float %v0)
  call void @screen_store(ptr addrspace(1) %out, i32 %idx1, float %v1)
  call void @screen_store(ptr addrspace(1) %out, i32 %idx2, float %v2)
  call void @screen_store(ptr addrspace(1) %out, i32 %idx3, float %v3)
  br i1 %hasK23, label %upper_k, label %done
upper_k:
  %p20 = call float @screen_relu_pair(<8 x float> %s2, i32 0, i32 1)
  %p30 = call float @screen_relu_pair(<8 x float> %s3, i32 0, i32 1)
  %u0 = call float @fold_rows(float %p20, float %p30, i32 %tid, i32 16)
  %p21 = call float @screen_relu_pair(<8 x float> %s2, i32 2, i32 3)
  %p31 = call float @screen_relu_pair(<8 x float> %s3, i32 2, i32 3)
  %u1 = call float @fold_rows(float %p21, float %p31, i32 %tid, i32 16)
  %p22 = call float @screen_relu_pair(<8 x float> %s2, i32 4, i32 5)
  %p32 = call float @screen_relu_pair(<8 x float> %s3, i32 4, i32 5)
  %u2 = call float @fold_rows(float %p22, float %p32, i32 %tid, i32 16)
  %p23 = call float @screen_relu_pair(<8 x float> %s2, i32 6, i32 7)
  %p33 = call float @screen_relu_pair(<8 x float> %s3, i32 6, i32 7)
  %u3 = call float @fold_rows(float %p23, float %p33, i32 %tid, i32 16)
  %uidx0 = add i32 %idx0, 32
  %uidx1 = add i32 %idx1, 32
  %uidx2 = add i32 %idx2, 32
  %uidx3 = add i32 %idx3, 32
  call void @screen_store(ptr addrspace(1) %out, i32 %uidx0, float %u0)
  call void @screen_store(ptr addrspace(1) %out, i32 %uidx1, float %u1)
  call void @screen_store(ptr addrspace(1) %out, i32 %uidx2, float %u2)
  call void @screen_store(ptr addrspace(1) %out, i32 %uidx3, float %u3)
  br label %done
done:
  ret void
}

; A wave covers 16 tokens x 64 keys (4x4 WMMA tiles), cutting global Q/K
; bandwidth in half and coalescing all 32 lanes on 64-byte i16 stores.
define amdgpu_kernel void @index_screen(ptr addrspace(1) %q, ptr addrspace(1) %k, ptr addrspace(1) %out, i64 %pitch, i64 %qrows, i64 %nrows) #0 {
entry:
  %g = call i32 @llvm.amdgcn.workgroup.id.x()
  %y = call i32 @llvm.amdgcn.workgroup.id.y()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %sub = and i32 %tid, 15
  %tile = shl i32 %y, 10
  %within = and i32 %g, 15
  %b = shl i32 %within, 6
  %first = add i32 %tile, %b
  %stride = trunc i64 %pitch to i32
  %live = icmp ult i32 %first, %stride
  br i1 %live, label %setup, label %done
setup:
  %first32 = add i32 %first, 32
  %hasK23 = icmp ult i32 %first32, %stride
  %batch = lshr i32 %g, 4
  %t0 = shl i32 %batch, 4
  %t8 = add i32 %t0, 8
  %cnt = trunc i64 %nrows to i32
  %hasQ23 = icmp ult i32 %t8, %cnt
  %head = shl i32 %t0, 2
  %qi = add i32 %head, %sub
  %qUpperDelta = select i1 %hasQ23, i32 32, i32 0
  %ki = add i32 %first, %sub
  %kUpperDelta = select i1 %hasK23, i32 32, i32 0
  %qn = trunc i64 %qrows to i32
  br label %loop
loop:
  %acc00 = phi <8 x float> [zeroinitializer,%setup],[%sum00,%loop]
  %acc01 = phi <8 x float> [zeroinitializer,%setup],[%sum01,%loop]
  %acc02 = phi <8 x float> [zeroinitializer,%setup],[%sum02,%loop]
  %acc03 = phi <8 x float> [zeroinitializer,%setup],[%sum03,%loop]
  %acc10 = phi <8 x float> [zeroinitializer,%setup],[%sum10,%loop]
  %acc11 = phi <8 x float> [zeroinitializer,%setup],[%sum11,%loop]
  %acc12 = phi <8 x float> [zeroinitializer,%setup],[%sum12,%loop]
  %acc13 = phi <8 x float> [zeroinitializer,%setup],[%sum13,%loop]
  %acc20 = phi <8 x float> [zeroinitializer,%setup],[%sum20,%loop]
  %acc21 = phi <8 x float> [zeroinitializer,%setup],[%sum21,%loop]
  %acc22 = phi <8 x float> [zeroinitializer,%setup],[%sum22,%loop]
  %acc23 = phi <8 x float> [zeroinitializer,%setup],[%sum23,%loop]
  %acc30 = phi <8 x float> [zeroinitializer,%setup],[%sum30,%loop]
  %acc31 = phi <8 x float> [zeroinitializer,%setup],[%sum31,%loop]
  %acc32 = phi <8 x float> [zeroinitializer,%setup],[%sum32,%loop]
  %acc33 = phi <8 x float> [zeroinitializer,%setup],[%sum33,%loop]
  %s = phi i32 [0,%setup],[%next,%loop]
  %qoff = mul i32 %s, %qn
  %qbase0 = add i32 %qoff, %qi
  %qbase2 = add i32 %qbase0, %qUpperDelta
  %qp0 = getelementptr <16 x half>, ptr addrspace(1) %q, i32 %qbase0
  %qp1 = getelementptr <16 x half>, ptr addrspace(1) %qp0, i32 16
  %qp2 = getelementptr <16 x half>, ptr addrspace(1) %q, i32 %qbase2
  %qp3 = getelementptr <16 x half>, ptr addrspace(1) %qp2, i32 16
  %q0 = load <16 x half>, ptr addrspace(1) %qp0, align 16
  %q1 = load <16 x half>, ptr addrspace(1) %qp1, align 16
  %q2 = load <16 x half>, ptr addrspace(1) %qp2, align 16
  %q3 = load <16 x half>, ptr addrspace(1) %qp3, align 16
  %koff = mul i32 %s, %stride
  %kbase0 = add i32 %koff, %ki
  %kbase2 = add i32 %kbase0, %kUpperDelta
  %kp0 = getelementptr <16 x half>, ptr addrspace(1) %k, i32 %kbase0
  %kp1 = getelementptr <16 x half>, ptr addrspace(1) %kp0, i32 16
  %kp2 = getelementptr <16 x half>, ptr addrspace(1) %k, i32 %kbase2
  %kp3 = getelementptr <16 x half>, ptr addrspace(1) %kp2, i32 16
  %k0 = load <16 x half>, ptr addrspace(1) %kp0, align 16
  %k1 = load <16 x half>, ptr addrspace(1) %kp1, align 16
  %sum00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k0, <8 x float> %acc00)
  %sum01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k1, <8 x float> %acc01)
  %sum10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k0, <8 x float> %acc10)
  %sum11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k1, <8 x float> %acc11)
  %sum20 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %k0, <8 x float> %acc20)
  %sum21 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %k1, <8 x float> %acc21)
  %sum30 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %k0, <8 x float> %acc30)
  %sum31 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %k1, <8 x float> %acc31)
  %k2 = load <16 x half>, ptr addrspace(1) %kp2, align 16
  %k3 = load <16 x half>, ptr addrspace(1) %kp3, align 16
  %sum02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k2, <8 x float> %acc02)
  %sum03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %k3, <8 x float> %acc03)
  %sum12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k2, <8 x float> %acc12)
  %sum13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %k3, <8 x float> %acc13)
  %sum22 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %k2, <8 x float> %acc22)
  %sum23 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %k3, <8 x float> %acc23)
  %sum32 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %k2, <8 x float> %acc32)
  %sum33 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %k3, <8 x float> %acc33)
  %next = add i32 %s, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %merge
merge:
  %stride4 = shl i32 %stride, 2
  %rowbase0 = mul i32 %t0, %stride
  %outbase0 = add i32 %rowbase0, %first
  %outbase1 = add i32 %outbase0, %stride4
  call void @screen_emit_quad(ptr addrspace(1) %out, i32 %outbase0, i32 %stride, i1 %hasK23, i32 %tid, <8 x float> %sum00, <8 x float> %sum01, <8 x float> %sum02, <8 x float> %sum03)
  call void @screen_emit_quad(ptr addrspace(1) %out, i32 %outbase1, i32 %stride, i1 %hasK23, i32 %tid, <8 x float> %sum10, <8 x float> %sum11, <8 x float> %sum12, <8 x float> %sum13)
  br i1 %hasQ23, label %emit_upper_q, label %done
emit_upper_q:
  %outbase2 = add i32 %outbase1, %stride4
  %outbase3 = add i32 %outbase2, %stride4
  call void @screen_emit_quad(ptr addrspace(1) %out, i32 %outbase2, i32 %stride, i1 %hasK23, i32 %tid, <8 x float> %sum20, <8 x float> %sum21, <8 x float> %sum22, <8 x float> %sum23)
  call void @screen_emit_quad(ptr addrspace(1) %out, i32 %outbase3, i32 %stride, i1 %hasK23, i32 %tid, <8 x float> %sum30, <8 x float> %sum31, <8 x float> %sum32, <8 x float> %sum33)
  br label %done
done:
  ret void
}

define internal void @floor_vote_bin(i32 %bin) alwaysinline {
  %nz = icmp ne i32 %bin, 0
  br i1 %nz, label %vote, label %done
vote:
  %bp = getelementptr i32, ptr addrspace(3) @radix_bins, i32 %bin
  %unused = atomicrmw add ptr addrspace(3) %bp, i32 1 monotonic
  br label %done
done:
  ret void
}

; Coarse lower bound L on the approximate 512th score. Vectorize <8 x i16>
; reads and skip bin 0 LDS atomics.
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
  %comp0 = insertelement <8 x i32> poison, i32 %complete, i32 0
  %compv = shufflevector <8 x i32> %comp0, <8 x i32> poison, <8 x i32> zeroinitializer
  %inRange0 = icmp ult i32 %block, %complete
  br i1 %inRange0, label %count, label %reduce
count:
  %i = phi i32 [%block,%entry],[%next,%count_next]
  %p = getelementptr i16, ptr addrspace(1) %src, i32 %i
  %raw8 = load <8 x i16>, ptr addrspace(1) %p, align 16
  %iEnd = add i32 %i, 8
  %full = icmp ule i32 %iEnd, %complete
  br i1 %full, label %decode, label %mask_tail
mask_tail:
  %iv0 = insertelement <8 x i32> poison, i32 %i, i32 0
  %iv = shufflevector <8 x i32> %iv0, <8 x i32> poison, <8 x i32> zeroinitializer
  %offs = add <8 x i32> %iv, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %inb = icmp ult <8 x i32> %offs, %compv
  %tail8 = select <8 x i1> %inb, <8 x i16> %raw8, <8 x i16> zeroinitializer
  br label %decode
decode:
  %codes8 = phi <8 x i16> [%raw8,%count],[%tail8,%mask_tail]
  %scores8 = zext <8 x i16> %codes8 to <8 x i32>
  %keys8 = lshr <8 x i32> %scores8, splat (i32 1)
  ; One histogram bin spans two codes. Center the 2048 bins on
  ; [2^-4, 2^12), with conservative endpoints for both saturated bins.
  %diffs8 = sub <8 x i32> %keys8, splat (i32 15744)
  %small8 = icmp ult <8 x i32> %keys8, splat (i32 15744)
  %lo8 = select <8 x i1> %small8, <8 x i32> zeroinitializer, <8 x i32> %diffs8
  %bins8 = call <8 x i32> @llvm.umin.v8i32(<8 x i32> %lo8, <8 x i32> splat (i32 2047))
  %orBins = call i32 @llvm.vector.reduce.or.v8i32(<8 x i32> %bins8)
  %hasNZ = icmp ne i32 %orBins, 0
  br i1 %hasNZ, label %vote_bins, label %count_next
vote_bins:
  %b0 = extractelement <8 x i32> %bins8, i32 0
  %b1 = extractelement <8 x i32> %bins8, i32 1
  %b2 = extractelement <8 x i32> %bins8, i32 2
  %b3 = extractelement <8 x i32> %bins8, i32 3
  %b4 = extractelement <8 x i32> %bins8, i32 4
  %b5 = extractelement <8 x i32> %bins8, i32 5
  %b6 = extractelement <8 x i32> %bins8, i32 6
  %b7 = extractelement <8 x i32> %bins8, i32 7
  call void @floor_vote_bin(i32 %b0)
  call void @floor_vote_bin(i32 %b1)
  call void @floor_vote_bin(i32 %b2)
  call void @floor_vote_bin(i32 %b3)
  call void @floor_vote_bin(i32 %b4)
  call void @floor_vote_bin(i32 %b5)
  call void @floor_vote_bin(i32 %b6)
  call void @floor_vote_bin(i32 %b7)
  br label %count_next
count_next:
  %next = add i32 %i, 2048
  %again = icmp ult i32 %next, %complete
  br i1 %again, label %count, label %reduce
reduce:
  call void @index_sync()
  %rawCounts = load <8 x i32>, ptr addrspace(3) %hist, align 16
  %isTid0 = icmp eq i32 %tid, 0
  %patched0 = insertelement <8 x i32> %rawCounts, i32 512, i32 0
  %counts = select i1 %isTid0, <8 x i32> %patched0, <8 x i32> %rawCounts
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
  %raw = add i32 %id, 15744
  %nonzero = shl i32 %raw, 16
  %bits = select i1 %low, i32 0, i32 %nonzero
  %lower = bitcast i32 %bits to float
  %ep = getelementptr float, ptr addrspace(1) %bounds, i32 %row
  %margin = load float, ptr addrspace(1) %ep
  %cut = fsub float %lower, %margin
  %op = getelementptr float, ptr addrspace(1) %floors, i32 %row
  store float %cut, ptr addrspace(1) %op
  ; The true 512th score lies within E of the approximate 512th.
  ; The next bin bounds it from above, except in the saturated last bin.
  ; Use the same padded 2E margin as the lower cut.
  %saturated = icmp eq i32 %id, 2047
  %nextBin = add i32 %nonzero, 65536
  %binEnd = bitcast i32 %nextBin to float
  %limit = fadd float %binEnd, %margin
  %high = select i1 %saturated, float 0x7FF0000000000000, float %limit
  %hp = getelementptr float, ptr addrspace(1) %op, i32 4096
  store float %high, ptr addrspace(1) %hp
  br label %done
done:
  ret void
}

define internal {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %keyStart, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane) alwaysinline {
entry:
  %inStride = icmp ult i32 %keyStart, %stride
  br i1 %inStride, label %eval, label %out_zero
eval:
  %b = add i32 %keyStart, %lane
  %ok = icmp ult i32 %b, %complete
  %ci = add i32 %rowOff, %b
  %ip = getelementptr i16, ptr addrspace(1) %codes, i32 %ci
  %code = load i16, ptr addrspace(1) %ip, align 2
  %possible = icmp uge i16 %code, %cutCode
  %take = and i1 %ok, %possible
  %bits = call i32 @llvm.amdgcn.ballot.i32(i1 %take)
  %above = icmp ugt i16 %code, %highCode
  %sure = and i1 %take, %above
  %need = xor i1 %take, %sure
  %redo = call i32 @llvm.amdgcn.ballot.i32(i1 %need)
  %pair = insertvalue {i32, i32} poison, i32 %bits, 0
  %result = insertvalue {i32, i32} %pair, i32 %redo, 1
  ret {i32, i32} %result
out_zero:
  ret {i32, i32} zeroinitializer
}

define internal float @index_dot_reg(
    float %q0, float %q1, float %q2, float %q3,
    float %q4, float %q5, float %q6, float %q7,
    float %q8, float %q9, float %q10, float %q11,
    float %q12, float %q13, float %q14, float %q15,
    ptr addrspace(1) %pooled, i32 %b, i32 %lane) alwaysinline {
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
  %mul0 = fmul contract float %q0, %key0
  %acc0 = fadd contract float %mul0, 0.0
  %mul1 = fmul contract float %q1, %key1
  %acc1 = fadd contract float %mul1, %acc0
  %mul2 = fmul contract float %q2, %key2
  %acc2 = fadd contract float %mul2, %acc1
  %mul3 = fmul contract float %q3, %key3
  %acc3 = fadd contract float %mul3, %acc2
  %dot0 = call float @mv_reduce(float %acc3, i32 %lane)
  %relu0 = call float @llvm.maxnum.f32(float %dot0, float 0.0)
  %sum0 = fadd float %relu0, 0.0
  %mul4 = fmul contract float %q4, %key0
  %acc4 = fadd contract float %mul4, 0.0
  %mul5 = fmul contract float %q5, %key1
  %acc5 = fadd contract float %mul5, %acc4
  %mul6 = fmul contract float %q6, %key2
  %acc6 = fadd contract float %mul6, %acc5
  %mul7 = fmul contract float %q7, %key3
  %acc7 = fadd contract float %mul7, %acc6
  %dot1 = call float @mv_reduce(float %acc7, i32 %lane)
  %relu1 = call float @llvm.maxnum.f32(float %dot1, float 0.0)
  %sum1 = fadd float %relu1, %sum0
  %mul8 = fmul contract float %q8, %key0
  %acc8 = fadd contract float %mul8, 0.0
  %mul9 = fmul contract float %q9, %key1
  %acc9 = fadd contract float %mul9, %acc8
  %mul10 = fmul contract float %q10, %key2
  %acc10 = fadd contract float %mul10, %acc9
  %mul11 = fmul contract float %q11, %key3
  %acc11 = fadd contract float %mul11, %acc10
  %dot2 = call float @mv_reduce(float %acc11, i32 %lane)
  %relu2 = call float @llvm.maxnum.f32(float %dot2, float 0.0)
  %sum2 = fadd float %relu2, %sum1
  %mul12 = fmul contract float %q12, %key0
  %acc12 = fadd contract float %mul12, 0.0
  %mul13 = fmul contract float %q13, %key1
  %acc13 = fadd contract float %mul13, %acc12
  %mul14 = fmul contract float %q14, %key2
  %acc14 = fadd contract float %mul14, %acc13
  %mul15 = fmul contract float %q15, %key3
  %acc15 = fadd contract float %mul15, %acc14
  %dot3 = call float @mv_reduce(float %acc15, i32 %lane)
  %relu3 = call float @llvm.maxnum.f32(float %dot3, float 0.0)
  %sum3 = fadd float %relu3, %sum2
  ret float %sum3
}

; One wave screens 256 keys (8 x 32-key mask words) on a 2D (keyBlock, row)
; grid: eliminates udiv/urem, coalesces 8 mask writes, skips >85% empty
; 256-key windows, and caches the 16 query floats in registers across 256 keys.
define amdgpu_kernel void @index_repair16(ptr addrspace(1) %q, ptr addrspace(1) %pooled, ptr addrspace(1) %scores, ptr addrspace(1) %floors, i64 %pitch, i64 %past, ptr addrspace(1) %masks, ptr addrspace(1) %codes) #0 {
entry:
  %row = call i32 @llvm.amdgcn.workgroup.id.x()
  %g8 = call i32 @llvm.amdgcn.workgroup.id.y()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %stride = trunc i64 %pitch to i32
  %words = lshr i32 %stride, 5
  %wordBase = shl i32 %g8, 3
  %keyBase = shl i32 %wordBase, 5
  %rowOff = mul i32 %row, %stride
  %rowWordOff = lshr i32 %rowOff, 5
  %start = trunc i64 %past to i32
  %at = add i32 %start, %row
  %end = add i32 %at, 1
  %complete = lshr i32 %end, 2
  %fp = getelementptr float, ptr addrspace(1) %floors, i32 %row
  %cut = load float, ptr addrspace(1) %fp
  %hp = getelementptr float, ptr addrspace(1) %fp, i32 4096
  %high = load float, ptr addrspace(1) %hp
  %cutPos = fcmp ogt float %cut, 0.0
  %cutBits = bitcast float %cut to i32
  %cutHi32 = lshr i32 %cutBits, 15
  %cutHi16 = trunc i32 %cutHi32 to i16
  %cutCode = select i1 %cutPos, i16 %cutHi16, i16 0
  %highPos = fcmp ogt float %high, 0.0
  %highBits = bitcast float %high to i32
  %highHi32 = lshr i32 %highBits, 15
  %highHi16 = trunc i32 %highHi32 to i16
  %highCode = select i1 %highPos, i16 %highHi16, i16 0
  %ks0 = add i32 %keyBase, 0
  %ks1 = add i32 %keyBase, 32
  %ks2 = add i32 %keyBase, 64
  %ks3 = add i32 %keyBase, 96
  %ks4 = add i32 %keyBase, 128
  %ks5 = add i32 %keyBase, 160
  %ks6 = add i32 %keyBase, 192
  %ks7 = add i32 %keyBase, 224
  %pair0 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks0, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m0 = extractvalue {i32, i32} %pair0, 0
  %r0 = extractvalue {i32, i32} %pair0, 1
  %pair1 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks1, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m1 = extractvalue {i32, i32} %pair1, 0
  %r1 = extractvalue {i32, i32} %pair1, 1
  %pair2 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks2, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m2 = extractvalue {i32, i32} %pair2, 0
  %r2 = extractvalue {i32, i32} %pair2, 1
  %pair3 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks3, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m3 = extractvalue {i32, i32} %pair3, 0
  %r3 = extractvalue {i32, i32} %pair3, 1
  %pair4 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks4, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m4 = extractvalue {i32, i32} %pair4, 0
  %r4 = extractvalue {i32, i32} %pair4, 1
  %pair5 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks5, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m5 = extractvalue {i32, i32} %pair5, 0
  %r5 = extractvalue {i32, i32} %pair5, 1
  %pair6 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks6, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m6 = extractvalue {i32, i32} %pair6, 0
  %r6 = extractvalue {i32, i32} %pair6, 1
  %pair7 = call {i32, i32} @repair_ballot32(i16 %highCode, ptr addrspace(1) %codes, i32 %rowOff, i32 %ks7, i32 %complete, i32 %stride, i16 %cutCode, i32 %lane)
  %m7 = extractvalue {i32, i32} %pair7, 0
  %r7 = extractvalue {i32, i32} %pair7, 1
  %mv0 = insertelement <8 x i32> poison, i32 %m0, i32 0
  %mv1 = insertelement <8 x i32> %mv0, i32 %m1, i32 1
  %mv2 = insertelement <8 x i32> %mv1, i32 %m2, i32 2
  %mv3 = insertelement <8 x i32> %mv2, i32 %m3, i32 3
  %mv4 = insertelement <8 x i32> %mv3, i32 %m4, i32 4
  %mv5 = insertelement <8 x i32> %mv4, i32 %m5, i32 5
  %mv6 = insertelement <8 x i32> %mv5, i32 %m6, i32 6
  %mv7 = insertelement <8 x i32> %mv6, i32 %m7, i32 7
  %rv0 = insertelement <8 x i32> poison, i32 %r0, i32 0
  %rv1 = insertelement <8 x i32> %rv0, i32 %r1, i32 1
  %rv2 = insertelement <8 x i32> %rv1, i32 %r2, i32 2
  %rv3 = insertelement <8 x i32> %rv2, i32 %r3, i32 3
  %rv4 = insertelement <8 x i32> %rv3, i32 %r4, i32 4
  %rv5 = insertelement <8 x i32> %rv4, i32 %r5, i32 5
  %rv6 = insertelement <8 x i32> %rv5, i32 %r6, i32 6
  %rv7 = insertelement <8 x i32> %rv6, i32 %r7, i32 7
  %isLow8 = icmp ult i32 %lane, 8
  %myWord = add i32 %wordBase, %lane
  %validWord = icmp ult i32 %myWord, %words
  %writeMask = and i1 %isLow8, %validWord
  br i1 %writeMask, label %emit_masks, label %check_any
emit_masks:
  %lane7 = and i32 %lane, 7
  %myMask = extractelement <8 x i32> %mv7, i32 %lane7
  %maskIdx = add i32 %rowWordOff, %myWord
  %mp = getelementptr i32, ptr addrspace(1) %masks, i32 %maskIdx
  ; A second mask 40 MiB after the first marks exact scores. A sure
  ; winner needs neither a sparse FP32 store here nor a load in collect.
  store i32 %myMask, ptr addrspace(1) %mp, align 4
  %rp = getelementptr i32, ptr addrspace(1) %mp, i32 10485760
  %rm = extractelement <8 x i32> %rv7, i32 %lane7
  store i32 %rm, ptr addrspace(1) %rp, align 4
  br label %check_any
check_any:
  %anyBits = call i32 @llvm.vector.reduce.or.v8i32(<8 x i32> %rv7)
  %hasAny = icmp ne i32 %anyBits, 0
  br i1 %hasAny, label %load_q, label %done
load_q:
  %qi = shl i32 %row, 9
  %qidx = add i32 %qi, %lane
  %qb = getelementptr float, ptr addrspace(1) %q, i32 %qidx
  %qp0 = getelementptr float, ptr addrspace(1) %qb, i32 0
  %qp1 = getelementptr float, ptr addrspace(1) %qb, i32 32
  %qp2 = getelementptr float, ptr addrspace(1) %qb, i32 64
  %qp3 = getelementptr float, ptr addrspace(1) %qb, i32 96
  %qp4 = getelementptr float, ptr addrspace(1) %qb, i32 128
  %qp5 = getelementptr float, ptr addrspace(1) %qb, i32 160
  %qp6 = getelementptr float, ptr addrspace(1) %qb, i32 192
  %qp7 = getelementptr float, ptr addrspace(1) %qb, i32 224
  %qp8 = getelementptr float, ptr addrspace(1) %qb, i32 256
  %qp9 = getelementptr float, ptr addrspace(1) %qb, i32 288
  %qp10 = getelementptr float, ptr addrspace(1) %qb, i32 320
  %qp11 = getelementptr float, ptr addrspace(1) %qb, i32 352
  %qp12 = getelementptr float, ptr addrspace(1) %qb, i32 384
  %qp13 = getelementptr float, ptr addrspace(1) %qb, i32 416
  %qp14 = getelementptr float, ptr addrspace(1) %qb, i32 448
  %qp15 = getelementptr float, ptr addrspace(1) %qb, i32 480
  %q0 = load float, ptr addrspace(1) %qp0
  %q1 = load float, ptr addrspace(1) %qp1
  %q2 = load float, ptr addrspace(1) %qp2
  %q3 = load float, ptr addrspace(1) %qp3
  %q4 = load float, ptr addrspace(1) %qp4
  %q5 = load float, ptr addrspace(1) %qp5
  %q6 = load float, ptr addrspace(1) %qp6
  %q7 = load float, ptr addrspace(1) %qp7
  %q8 = load float, ptr addrspace(1) %qp8
  %q9 = load float, ptr addrspace(1) %qp9
  %q10 = load float, ptr addrspace(1) %qp10
  %q11 = load float, ptr addrspace(1) %qp11
  %q12 = load float, ptr addrspace(1) %qp12
  %q13 = load float, ptr addrspace(1) %qp13
  %q14 = load float, ptr addrspace(1) %qp14
  %q15 = load float, ptr addrspace(1) %qp15
  %leader = icmp eq i32 %lane, 0
  %rowSrc = getelementptr float, ptr addrspace(1) %scores, i32 %rowOff
  br label %sub_loop
sub_loop:
  %subIdx = phi i32 [0,%load_q],[%subNext,%sub_advance]
  %curMask = extractelement <8 x i32> %rv7, i32 %subIdx
  %subOff = shl i32 %subIdx, 5
  %subKey = add i32 %keyBase, %subOff
  br label %bit_loop
bit_loop:
  %mask = phi i32 [%curMask,%sub_loop],[%rest,%bit_advance]
  %more = icmp ne i32 %mask, 0
  br i1 %more, label %dot, label %sub_advance
dot:
  %offset = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %id = add i32 %subKey, %offset
  %v = call float @index_dot_reg(
      float %q0, float %q1, float %q2, float %q3,
      float %q4, float %q5, float %q6, float %q7,
      float %q8, float %q9, float %q10, float %q11,
      float %q12, float %q13, float %q14, float %q15,
      ptr addrspace(1) %pooled, i32 %id, i32 %lane)
  br i1 %leader, label %store, label %bit_advance
store:
  %op = getelementptr float, ptr addrspace(1) %rowSrc, i32 %id
  store float %v, ptr addrspace(1) %op
  br label %bit_advance
bit_advance:
  %dec = sub i32 %mask, 1
  %rest = and i32 %mask, %dec
  br label %bit_loop
sub_advance:
  %subNext = add i32 %subIdx, 1
  %moreSub = icmp ult i32 %subNext, 8
  br i1 %moreSub, label %sub_loop, label %done
done:
  ret void
}

; Compact the repair ballots in absolute key order. Vectorize <4 x i32>
; mask scans and cache exact 4-word slices in registers (128K fast path).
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
  %span = sub i32 %end, %begin
  %exact4 = icmp eq i32 %span, 4
  br i1 %exact4, label %count_fast4, label %count_vec_check
count_fast4:
  %fp0 = getelementptr i32, ptr addrspace(1) %mask, i32 %begin
  %fvec = load <4 x i32>, ptr addrspace(1) %fp0, align 4
  %fpopv = call <4 x i32> @llvm.ctpop.v4i32(<4 x i32> %fvec)
  %fown = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %fpopv)
  br label %scan
count_vec_check:
  %i4_init = add i32 %begin, 4
  %hasVec4 = icmp ule i32 %i4_init, %end
  br i1 %hasVec4, label %count_vec, label %count_tail_check
count_vec:
  %iv = phi i32 [%begin,%count_vec_check],[%iv_next,%count_vec]
  %vsum = phi i32 [0,%count_vec_check],[%vsum_next,%count_vec]
  %vp = getelementptr i32, ptr addrspace(1) %mask, i32 %iv
  %mv = load <4 x i32>, ptr addrspace(1) %vp, align 4
  %popv = call <4 x i32> @llvm.ctpop.v4i32(<4 x i32> %mv)
  %pop4 = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %popv)
  %vsum_next = add i32 %vsum, %pop4
  %iv_next = add i32 %iv, 4
  %iv_end4 = add i32 %iv_next, 4
  %moreVec4 = icmp ule i32 %iv_end4, %end
  br i1 %moreVec4, label %count_vec, label %count_tail_check
count_tail_check:
  %ti_start = phi i32 [%begin,%count_vec_check],[%iv_next,%count_vec]
  %tsum_start = phi i32 [0,%count_vec_check],[%vsum_next,%count_vec]
  %hasTail = icmp ult i32 %ti_start, %end
  br i1 %hasTail, label %count_tail, label %scan
count_tail:
  %i = phi i32 [%ti_start,%count_tail_check],[%next,%count_tail]
  %sum = phi i32 [%tsum_start,%count_tail_check],[%own_tail,%count_tail]
  %p = getelementptr i32, ptr addrspace(1) %mask, i32 %i
  %m = load i32, ptr addrspace(1) %p
  %pop = call i32 @llvm.ctpop.i32(i32 %m)
  %own_tail = add i32 %sum, %pop
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %end
  br i1 %more, label %count_tail, label %scan
scan:
  %own = phi i32 [%fown,%count_fast4],[%tsum_start,%count_tail_check],[%own_tail,%count_tail]
  %cachedVec = phi <4 x i32> [%fvec,%count_fast4],[zeroinitializer,%count_tail_check],[zeroinitializer,%count_tail]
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
  ; Only overflow scans the dense row. Keep repaired scores and
  ; materialize +inf for sure winners and zero for rejected keys.
  %f = phi i32 [%tid,%wait],[%fn,%step]
  %wi = lshr i32 %f, 5
  %mp = getelementptr i32, ptr addrspace(1) %mask, i32 %wi
  %flags = load i32, ptr addrspace(1) %mp
  %lane = and i32 %f, 31
  %flag = shl i32 1, %lane
  %rp = getelementptr i32, ptr addrspace(1) %mp, i32 10485760
  %redo = load i32, ptr addrspace(1) %rp
  %hit = and i32 %redo, %flag
  %skip = icmp ne i32 %hit, 0
  br i1 %skip, label %step, label %fill_missing
fill_missing:
  %fp = getelementptr i32, ptr addrspace(1) %src, i32 %f
  %candidate = and i32 %flags, %flag
  %sure = icmp ne i32 %candidate, 0
  %fill = select i1 %sure, i32 2139095040, i32 0
  store i32 %fill, ptr addrspace(1) %fp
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
  br i1 %exact4, label %from_cache, label %from_mem
from_cache:
  %cidx = sub i32 %j, %begin
  %cbits = extractelement <4 x i32> %cachedVec, i32 %cidx
  br label %got_bits
from_mem:
  %wp = getelementptr i32, ptr addrspace(1) %mask, i32 %j
  %mbits = load i32, ptr addrspace(1) %wp
  br label %got_bits
got_bits:
  %bits = phi i32 [%cbits,%from_cache],[%mbits,%from_mem]
  %rbase = getelementptr i32, ptr addrspace(1) %mask, i32 10485760
  %rptr = getelementptr i32, ptr addrspace(1) %rbase, i32 %j
  %rmask = load i32, ptr addrspace(1) %rptr
  %offset = shl i32 %j, 5
  br label %test
test:
  %remaining = phi i32 [%bits,%got_bits],[%rest,%put]
  %index = phi i32 [%start,%got_bits],[%plus,%put]
  %any = icmp ne i32 %remaining, 0
  br i1 %any, label %write, label %advance
write:
  %bit = call i32 @llvm.cttz.i32(i32 %remaining, i1 false)
  %key = add i32 %offset, %bit
  %want = shl i32 1, %bit
  %redoBit = and i32 %rmask, %want
  %exact = icmp ne i32 %redoBit, 0
  br i1 %exact, label %get, label %put
get:
  %ip = getelementptr i32, ptr addrspace(1) %src, i32 %key
  %val = load i32, ptr addrspace(1) %ip
  br label %put
put:
  %v = phi i32 [2139095040, %write], [%val, %get] ; +inf or exact FP32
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

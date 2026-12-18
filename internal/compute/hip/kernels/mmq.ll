; Q4_K/Q5_K codes and affine coefficients shared by integer and FP16 tiles.
; Integer tiles use chunk 0 and both result halves. Paired FP16 tiles
; select chunk 0 or 1 and keep only the first half of the returned codes.
define internal {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %base, i32 %i, i32 %bs, i1 %five, i32 %chunk) alwaysinline {
  ; Each GGUF block has eight groups of 32 columns sharing d and dmin.
  %block = lshr i32 %i, 3
  %bo = mul i32 %block, %bs
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %bo
  %g = and i32 %i, 7
  %d = call float @scale(ptr addrspace(1) %p, i32 0)
  %dm = call float @scale(ptr addrspace(1) %p, i32 2)
  %j = and i32 %g, 3
  %ja = add i32 %j, 4
  %jb = add i32 %j, 8
  %jc = add i32 %j, 12
  %sa = call i32 @byte(ptr addrspace(1) %p, i32 %ja)
  %sb = call i32 @byte(ptr addrspace(1) %p, i32 %jb)
  %sc = call i32 @byte(ptr addrspace(1) %p, i32 %jc)
  %pair = lshr i32 %g, 1
  %pg = shl i32 %pair, 5

  %qs = select i1 %five, i32 48, i32 16
  %idx2 = add i32 %pg, %qs
  %qp = getelementptr i8, ptr addrspace(1) %p, i32 %idx2
  %qpc = getelementptr <4 x i32>, ptr addrspace(1) %qp, i32 %chunk
  %bits0 = load <4 x i32>, ptr addrspace(1) %qpc, align 16
  %qp1 = getelementptr <4 x i32>, ptr addrspace(1) %qp, i32 1
  %bits1 = load <4 x i32>, ptr addrspace(1) %qp1, align 16
  %bits = shufflevector <4 x i32> %bits0, <4 x i32> %bits1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %fp = getelementptr i8, ptr addrspace(1) %p, i32 16
  %fpc = getelementptr <4 x i32>, ptr addrspace(1) %fp, i32 %chunk
  %flags0 = load <4 x i32>, ptr addrspace(1) %fpc, align 16
  %fp1 = getelementptr <4 x i32>, ptr addrspace(1) %fp, i32 1
  %flags1 = load <4 x i32>, ptr addrspace(1) %fp1, align 16
  %flags = shufflevector <4 x i32> %flags0, <4 x i32> %flags1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %result = call {<8 x i32>, float, float} @unpack_group(i32 %g, float %d, float %dm, i32 %sa, i32 %sb, i32 %sc, <8 x i32> %bits, <8 x i32> %flags, i1 %five)
  ret {<8 x i32>, float, float} %result
}

define internal {<8 x i32>, float, float} @unpack_group(i32 %g, float %d, float %dm, i32 %sa, i32 %sb, i32 %sc, <8 x i32> %bits, <8 x i32> %flags, i1 %five) alwaysinline {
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
  %o = and i32 %g, 1
  %ls = shl i32 %o, 2
  %sl0 = insertelement <8 x i32> poison, i32 %ls, i32 0
  %sl = shufflevector <8 x i32> %sl0, <8 x i32> poison, <8 x i32> zeroinitializer
  %lb = lshr <8 x i32> %bits, %sl
  %ln = and <8 x i32> %lb, <i32 252645135, i32 252645135, i32 252645135, i32 252645135, i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %sh0 = insertelement <8 x i32> poison, i32 %g, i32 0
  %sh = shufflevector <8 x i32> %sh0, <8 x i32> poison, <8 x i32> zeroinitializer
  %fl = lshr <8 x i32> %flags, %sh
  %flag = and <8 x i32> %fl, <i32 16843009, i32 16843009, i32 16843009, i32 16843009, i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %bit = shl <8 x i32> %flag, <i32 4, i32 4, i32 4, i32 4, i32 4, i32 4, i32 4, i32 4>
  %bit5 = select i1 %five, <8 x i32> %bit, <8 x i32> zeroinitializer
  %raw = or <8 x i32> %ln, %bit5
  %ds = fmul float %d, %s
  %bias = fmul float %dm, %m
  %r0 = insertvalue {<8 x i32>, float, float} poison, <8 x i32> %raw, 0
  %r1 = insertvalue {<8 x i32>, float, float} %r0, float %ds, 1
  %r2 = insertvalue {<8 x i32>, float, float} %r1, float %bias, 2
  ret {<8 x i32>, float, float} %r2
}

; Quantized 16x16 expert tile. Only full pairs of eight-slot descriptors enter.
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 immarg, <4 x i32>, i1 immarg, <4 x i32>, <8 x i32>, i1 immarg)

; Both halves of the wave supply the same 16 operand rows. Output lanes
; own a token and the eight even or odd rows, selected by parity.
define internal void @mmq_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i1 %five) alwaysinline {
entry:
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %desc = getelementptr [8 x i64], ptr addrspace(1) %table, i32 %tile
  %w = load ptr addrspace(1), ptr addrspace(1) %desc
  %second = and i32 %lane, 8
  %slotbase = add i32 %second, 4
  %slotidx = add i32 %slotbase, %lane
  %slotp = getelementptr i16, ptr addrspace(1) %desc, i32 %slotidx
  %id = load i16, ptr addrspace(1) %slotp
  %slot = zext i16 %id to i32
  %token = lshr i32 %slot, %shift
  %blocks = lshr i32 %cols, 5
  %xbase = mul i32 %token, %blocks
  %mb = shl i32 %wave, 4
  %row = add i32 %mb, %lane
  %offset = mul i32 %row, %stride
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %bs = select i1 %five, i32 176, i32 144
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%advance]
  %acc = phi <8 x float> [zeroinitializer,%entry],[%updated,%advance]
  %group = call {<8 x i32>, float, float} @expert_group(ptr addrspace(1) %base, i32 %i, i32 %bs, i1 %five, i32 0)
  %raw = extractvalue {<8 x i32>, float, float} %group, 0
  %ds = extractvalue {<8 x i32>, float, float} %group, 1
  %bias = extractvalue {<8 x i32>, float, float} %group, 2
  %xidx = add i32 %xbase, %i
  %xp = getelementptr <8 x i32>, ptr addrspace(1) %x, i32 %xidx
  %sp = getelementptr <4 x float>, ptr addrspace(1) %stats, i32 %xidx
  %u = load <8 x i32>, ptr addrspace(1) %xp, align 16
  %st = load <4 x float>, ptr addrspace(1) %sp, align 16
  %w0 = shufflevector <8 x i32> %raw, <8 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %x0 = shufflevector <8 x i32> %u, <8 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %dot0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w0, i1 true, <4 x i32> %x0, <8 x i32> zeroinitializer, i1 false)
  %f0 = sitofp <8 x i32> %dot0 to <8 x float>
  %dx0 = extractelement <4 x float> %st, i32 0
  %sx0 = extractelement <4 x float> %st, i32 1
  %w1 = shufflevector <8 x i32> %raw, <8 x i32> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %x1 = shufflevector <8 x i32> %u, <8 x i32> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %dot1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %w1, i1 true, <4 x i32> %x1, <8 x i32> zeroinitializer, i1 false)
  %f1 = sitofp <8 x i32> %dot1 to <8 x float>
  %dx1 = extractelement <4 x float> %st, i32 2
  %sx1 = extractelement <4 x float> %st, i32 3
  ; Combine the two 16-wide dots using their original activation scales.
  ; Both halves share the same weight scale and minimum.
  %corr0 = fmul contract float %sx0, %dx0
  %corr1 = fmul contract float %sx1, %dx1
  %corr = fadd contract float %corr0, %corr1
  %db = bitcast float %ds to i32
  %bb = bitcast float %bias to i32
  br label %apply
apply:
  %part = phi i32 [0,%loop],[%inc,%apply]
  %partial = phi <8 x float> [%acc,%loop],[%updated,%apply]
  %twice = shl i32 %part, 1
  %source = add i32 %twice, %parity
  %addr = shl i32 %source, 2
  ; Fetch the scale and minimum from the lane that decoded this row.
  %di = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %db)
  %bi = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %bb)
  %scale = bitcast i32 %di to float
  %minval = bitcast i32 %bi to float
  %prev = extractelement <8 x float> %partial, i32 %part
  %v0 = extractelement <8 x float> %f0, i32 %part
  %v1 = extractelement <8 x float> %f1, i32 %part
  %prod0 = fmul contract float %dx0, %v0
  %prod1 = fmul contract float %dx1, %v1
  %prod = fadd contract float %prod0, %prod1
  %adj = fmul contract float %minval, %corr
  %diff = fsub contract float %prev, %adj
  %res = fmul contract float %scale, %prod
  %sum1 = fadd contract float %diff, %res
  %updated = insertelement <8 x float> %partial, float %sum1, i32 %part
  %inc = add i32 %part, 1
  %again = icmp ult i32 %inc, 8
  br i1 %again, label %apply, label %advance, !llvm.loop !0
advance:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %blocks
  br i1 %more, label %loop, label %out, !llvm.loop !80
out:
  call void @save_tile(ptr addrspace(1) %y, i32 %mb, i32 %parity, i32 %rows, i32 %n, i32 %slot, <8 x float> %updated)
  ret void
}

define amdgpu_kernel void @mmq_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @mmq_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i1 false)
  ret void
}

define amdgpu_kernel void @mmq_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) noalias %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats) #0 {
  call void @mmq_tile(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %shift, i32 %n, ptr addrspace(1) %stats, i1 true)
  ret void
}
!80 = distinct !{!80, !81}
!81 = !{!"llvm.loop.unroll.count", i32 8}

; Read one 32-element group from a dense GGUF row. The format and short
; batch width are constants after inlining. Existing formats use @unpack.
define internal float @dense_unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i) alwaysinline {
entry:
  %block = lshr i32 %i, 3
  %group = and i32 %i, 7
  %half_lane = lshr i32 %lane, 4
  %shift4 = shl i32 %half_lane, 2
  switch i32 %kind, label %other [i32 11, label %q3 i32 20, label %nl i32 23, label %xs]
other:
  %plain = call float @unpack(ptr addrspace(1) %base, i32 %lane, i32 %kind, i32 %i)
  ret float %plain
q3:
  ; 32 sign masks, 64 bytes of low pairs, 16 packed scales and one half.
  %pos = mul i32 %block, 110
  %p = getelementptr i8, ptr addrspace(1) %base, i32 %pos
  %d = call float @scale(ptr addrspace(1) %p, i32 108)
  %signs = call i32 @byte(ptr addrspace(1) %p, i32 %lane)
  %sign = lshr i32 %signs, %group
  %positive = and i32 %sign, 1
  %bit = shl i32 %positive, 2
  %upper = and i32 %group, 4
  %bank = shl i32 %upper, 3
  %idx = add i32 %bank, %lane
  %qi = add i32 %idx, 32
  %pairs = call i32 @byte(ptr addrspace(1) %p, i32 %qi)
  %twice = shl i32 %group, 1
  %s2 = and i32 %twice, 6
  %pair = lshr i32 %pairs, %s2
  %low = and i32 %pair, 3
  %raw = or i32 %low, %bit
  %signed = sub i32 %raw, 4
  %si = or i32 %twice, %half_lane
  %sl = and i32 %si, 7
  %sh = and i32 %si, 3
  %il = add i32 %sl, 96
  %ih = add i32 %sh, 104
  %lo = call i32 @byte(ptr addrspace(1) %p, i32 %il)
  %hi = call i32 @byte(ptr addrspace(1) %p, i32 %ih)
  %ls = lshr i32 %lo, %upper
  %hs = and i32 %group, 6
  %high = lshr i32 %hi, %hs
  %a = and i32 %ls, 15
  %b = and i32 %high, 3
  %c = shl i32 %b, 4
  %u = or i32 %a, %c
  %s = sub i32 %u, 32
  %sf = sitofp i32 %s to float
  %qf = sitofp i32 %signed to float
  %ds = fmul float %d, %sf
  %w = fmul float %ds, %qf
  ret float %w
nl:
  %no = mul i32 %i, 18
  %np = getelementptr i8, ptr addrspace(1) %base, i32 %no
  %nd = call float @scale(ptr addrspace(1) %np, i32 0)
  %nq = getelementptr i8, ptr addrspace(1) %np, i32 2
  br label %iq
xs:
  %xo = mul i32 %block, 136
  %xp = getelementptr i8, ptr addrspace(1) %base, i32 %xo
  %xd = call float @scale(ptr addrspace(1) %xp, i32 0)
  %hp = getelementptr i8, ptr addrspace(1) %xp, i32 2
  %h16 = load i16, ptr addrspace(1) %hp, align 2
  %h = zext i16 %h16 to i32
  %shift = shl i32 %group, 1
  %ht = lshr i32 %h, %shift
  %hb = and i32 %ht, 3
  %hu = shl i32 %hb, 4
  %li = lshr i32 %group, 1
  %lp = add i32 %li, 4
  %l = call i32 @byte(ptr addrspace(1) %xp, i32 %lp)
  %odd = and i32 %group, 1
  %lshift = shl i32 %odd, 2
  %lt = lshr i32 %l, %lshift
  %lb = and i32 %lt, 15
  %xu = or i32 %hu, %lb
  %xsigned = sub i32 %xu, 32
  %xf = sitofp i32 %xsigned to float
  %xscale = fmul float %xd, %xf
  %xoff = shl i32 %group, 4
  %xidx = add i32 %xoff, 8
  %xq = getelementptr i8, ptr addrspace(1) %xp, i32 %xidx
  br label %iq
iq:
  %qs = phi ptr addrspace(1) [%nq,%nl],[%xq,%xs]
  %scale = phi float [%nd,%nl],[%xscale,%xs]
  %j = and i32 %lane, 15
  %packed = call i32 @byte(ptr addrspace(1) %qs, i32 %j)
  %code = lshr i32 %packed, %shift4
  ; Two eight-byte lookups in the signed IQ4 codebook, little endian:
  ; -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113.
  %sel = and i32 %code, 7
  %v0 = call i32 @llvm.amdgcn.perm(i32 -152379953, i32 -1079142271, i32 %sel)
  %v1 = call i32 @llvm.amdgcn.perm(i32 1901675829, i32 639175937, i32 %sel)
  %is_hi = and i32 %code, 8
  %first = icmp eq i32 %is_hi, 0
  %val = select i1 %first, i32 %v0, i32 %v1
  %v8 = trunc i32 %val to i8
  %vf = sitofp i8 %v8 to float
  %out = fmul float %vf, %scale
  ret float %out
}

define amdgpu_kernel void @dense_quant_11(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 11, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_20(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 20, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_23(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @gemm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 23, i32 %rows, i32 %pitch, i32 %n)
  ret void
}

define amdgpu_kernel void @dense_quant_11_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_11_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_11_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 11, i32 3)
  ret void
}

define amdgpu_kernel void @dense_quant_20_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_20_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_20_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 20, i32 3)
  ret void
}

define amdgpu_kernel void @dense_quant_23_1(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 1)
  ret void
}

define amdgpu_kernel void @dense_quant_23_2(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 2)
  ret void
}

define amdgpu_kernel void @dense_quant_23_3(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @short_mm(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 23, i32 3)
  ret void
}

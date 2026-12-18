; Short dense projections. Four lanes per Q8_0 block, one wave per Q6_K block.
declare float @llvm.fma.f32(float, float, float)

define internal float @probe_scale(ptr addrspace(1) %p) alwaysinline {
  %h = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %h to float
  ret float %f
}

; Each Q6_K lane decodes four weights twice, separated by 64 columns.
define internal float @probe_part(ptr addrspace(1) %x, ptr addrspace(1) %s, i32 %k, i32 %lo, i32 %hi, float %acc) alwaysinline {
  %l = and i32 %lo, 252645135
  %u = and i32 %hi, 50529027
  %h = shl i32 %u, 4
  %raw = or i32 %l, %h
  %bytes = bitcast i32 %raw to <4 x i8>
  %signed = sub <4 x i8> %bytes, <i8 32,i8 32,i8 32,i8 32>
  %w = bitcast <4 x i8> %signed to i32
  %xp = getelementptr i32, ptr addrspace(1) %x, i32 %k
  %v = load i32, ptr addrspace(1) %xp
  %dot = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v, i1 true, i32 %w, i32 0, i1 false)
  %sc = load i8, ptr addrspace(1) %s
  %scale = sext i8 %sc to i32
  %z = mul i32 %dot, %scale
  %f = sitofp i32 %z to float
  %sp = getelementptr i8, ptr addrspace(1) %x, i32 32
  %d = call float @probe_scale(ptr addrspace(1) %sp)
  %r = call float @llvm.fma.f32(float %f, float %d, float %acc)
  ret float %r
}

define amdgpu_kernel void @probe_dot(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows, i32 %kind) #0 {
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %t = udiv i32 %id, %rows
  %r = urem i32 %id, %rows
  %blocks = lshr i32 %cols, 5
  %start = mul i32 %t, %blocks
  %xb = mul i32 %start, 36
  %src = getelementptr i8, ptr addrspace(1) %x, i32 %xb
  %eight = icmp eq i32 %kind, 8
  br i1 %eight, label %init8, label %init6
init8:
  %row8 = mul i32 %r, %blocks
  %first = lshr i32 %lane, 2
  %part = and i32 %lane, 3
  %byte = mul i32 %part, 8
  %woff = add i32 %byte, 2
  br label %loop8
loop8:
  %i = phi i32 [%first,%init8],[%next,%body8]
  %a = phi float [0.0,%init8],[%sum8,%body8]
  %valid = icmp ult i32 %i, %blocks
  br i1 %valid, label %body8, label %save
body8:
  %b = add i32 %row8, %i
  %wi = mul i32 %b, 34
  %xi = mul i32 %i, 36
  %wb = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  %xx = getelementptr i8, ptr addrspace(1) %src, i32 %xi
  %wp = getelementptr i8, ptr addrspace(1) %wb, i32 %woff
  %xp = getelementptr i8, ptr addrspace(1) %xx, i32 %byte
  %ww = load <2 x i32>, ptr addrspace(1) %wp, align 2
  %vv = load <2 x i32>, ptr addrspace(1) %xp, align 4
  %w0 = extractelement <2 x i32> %ww, i32 0
  %w1 = extractelement <2 x i32> %ww, i32 1
  %v0 = extractelement <2 x i32> %vv, i32 0
  %v1 = extractelement <2 x i32> %vv, i32 1
  %p = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %w0, i32 0, i1 false)
  %q = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %w1, i32 %p, i1 false)
  %f = sitofp i32 %q to float
  %dw = call float @probe_scale(ptr addrspace(1) %wb)
  %ds = getelementptr i8, ptr addrspace(1) %xx, i32 32
  %dx = call float @probe_scale(ptr addrspace(1) %ds)
  %prod = fmul float %dw, %f
  %sum8 = call float @llvm.fma.f32(float %prod, float %dx, float %a)
  %next = add i32 %i, 8
  br label %loop8
init6:
  %count = lshr i32 %blocks, 3
  %row6 = mul i32 %r, %count
  %half = lshr i32 %lane, 4
  %sub = and i32 %lane, 15
  %k = and i32 %lane, 7
  %odd = lshr i32 %sub, 3
  %shift = mul i32 %odd, 2
  %group = mul i32 %half, 4
  %block = add i32 %group, %odd
  %hbase = mul i32 %half, 8
  %hidx = add i32 %hbase, %k
  %hi0 = add i32 %hidx, 32
  %sbase = lshr i32 %sub, 2
  %sidx = add i32 %hbase, %sbase
  %si = add i32 %sidx, 192
  br label %loop6
loop6:
  %j = phi i32 [0,%init6],[%inc,%loop6]
  %acc = phi float [0.0,%init6],[%sum6,%loop6]
  %idx = add i32 %row6, %j
  %offset = mul i32 %idx, 210
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %offset
  %lp = getelementptr i32, ptr addrspace(1) %base, i32 %lane
  %hp = getelementptr i32, ptr addrspace(1) %base, i32 %hi0
  %lo = load i32, ptr addrspace(1) %lp, align 2
  %raw = load i32, ptr addrspace(1) %hp, align 2
  %hi = lshr i32 %raw, %shift
  %lo2 = lshr i32 %lo, 4
  %hi2 = lshr i32 %hi, 4
  %s = getelementptr i8, ptr addrspace(1) %base, i32 %si
  %s2 = getelementptr i8, ptr addrspace(1) %s, i32 4
  %start6 = mul i32 %j, 8
  %bi = add i32 %start6, %block
  %off = mul i32 %bi, 36
  %x0 = getelementptr i8, ptr addrspace(1) %src, i32 %off
  %x2 = getelementptr i8, ptr addrspace(1) %x0, i32 72
  %one = call float @probe_part(ptr addrspace(1) %x0, ptr addrspace(1) %s, i32 %k, i32 %lo, i32 %hi, float 0.0)
  %both = call float @probe_part(ptr addrspace(1) %x2, ptr addrspace(1) %s2, i32 %k, i32 %lo2, i32 %hi2, float %one)
  %dp = getelementptr i8, ptr addrspace(1) %base, i32 208
  %d = call float @probe_scale(ptr addrspace(1) %dp)
  %sum6 = call float @llvm.fma.f32(float %d, float %both, float %acc)
  %inc = add i32 %j, 1
  %more = icmp ult i32 %inc, %count
  br i1 %more, label %loop6, label %save
save:
  %sum = phi float [%a,%loop8],[%sum6,%loop6]
  call void @save_row(ptr addrspace(1) %y, i32 %id, i32 1, i32 0, i32 1, i32 %lane, float %sum)
  ret void
}

; Reuse each 8-weight slice across four prefill tokens without changing reduction order.
define amdgpu_kernel void @probe_four(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows) #0 {
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()

  %tile = udiv i32 %id, %rows
  %t = shl i32 %tile, 2
  %r = urem i32 %id, %rows
  %blocks = lshr i32 %cols, 5
  %stride = mul i32 %blocks, 36
  %xb = mul i32 %t, %stride
  %src0 = getelementptr i8, ptr addrspace(1) %x, i32 %xb
  %src1 = getelementptr i8, ptr addrspace(1) %src0, i32 %stride
  %src2 = getelementptr i8, ptr addrspace(1) %src1, i32 %stride
  %src3 = getelementptr i8, ptr addrspace(1) %src2, i32 %stride
  br label %init8
init8:
  %row8 = mul i32 %r, %blocks
  %first = lshr i32 %lane, 2
  %part = and i32 %lane, 3
  %byte = mul i32 %part, 8
  %woff = add i32 %byte, 2
  br label %loop8
loop8:
  %i = phi i32 [%first,%init8],[%next,%body8]
  %a0 = phi float [0.0,%init8],[%sum80,%body8]
  %a1 = phi float [0.0,%init8],[%sum81,%body8]
  %a2 = phi float [0.0,%init8],[%sum82,%body8]
  %a3 = phi float [0.0,%init8],[%sum83,%body8]
  %valid = icmp ult i32 %i, %blocks
  br i1 %valid, label %body8, label %save
body8:
  %b = add i32 %row8, %i
  %wi = mul i32 %b, 34
  %xi = mul i32 %i, 36
  %wb = getelementptr i8, ptr addrspace(1) %w, i32 %wi

  %wp = getelementptr i8, ptr addrspace(1) %wb, i32 %woff
  %ww = load <2 x i32>, ptr addrspace(1) %wp, align 2
  %w0 = extractelement <2 x i32> %ww, i32 0
  %w1 = extractelement <2 x i32> %ww, i32 1
  %dw = call float @probe_scale(ptr addrspace(1) %wb)
  %xx0 = getelementptr i8, ptr addrspace(1) %src0, i32 %xi
  %xp0 = getelementptr i8, ptr addrspace(1) %xx0, i32 %byte
  %vv0 = load <2 x i32>, ptr addrspace(1) %xp0, align 4
  %ds0 = getelementptr i8, ptr addrspace(1) %xx0, i32 32
  %dx0 = call float @probe_scale(ptr addrspace(1) %ds0)
  %xx1 = getelementptr i8, ptr addrspace(1) %src1, i32 %xi
  %xp1 = getelementptr i8, ptr addrspace(1) %xx1, i32 %byte
  %vv1 = load <2 x i32>, ptr addrspace(1) %xp1, align 4
  %ds1 = getelementptr i8, ptr addrspace(1) %xx1, i32 32
  %dx1 = call float @probe_scale(ptr addrspace(1) %ds1)
  %xx2 = getelementptr i8, ptr addrspace(1) %src2, i32 %xi
  %xp2 = getelementptr i8, ptr addrspace(1) %xx2, i32 %byte
  %vv2 = load <2 x i32>, ptr addrspace(1) %xp2, align 4
  %ds2 = getelementptr i8, ptr addrspace(1) %xx2, i32 32
  %dx2 = call float @probe_scale(ptr addrspace(1) %ds2)
  %xx3 = getelementptr i8, ptr addrspace(1) %src3, i32 %xi
  %xp3 = getelementptr i8, ptr addrspace(1) %xx3, i32 %byte
  %vv3 = load <2 x i32>, ptr addrspace(1) %xp3, align 4
  %ds3 = getelementptr i8, ptr addrspace(1) %xx3, i32 32
  %dx3 = call float @probe_scale(ptr addrspace(1) %ds3)
  %v00 = extractelement <2 x i32> %vv0, i32 0
  %v10 = extractelement <2 x i32> %vv0, i32 1
  %p0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v00, i1 true, i32 %w0, i32 0, i1 false)
  %q0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v10, i1 true, i32 %w1, i32 %p0, i1 false)
  %f0 = sitofp i32 %q0 to float
  %prod0 = fmul float %dw, %f0
  %sum80 = call float @llvm.fma.f32(float %prod0, float %dx0, float %a0)
  %v01 = extractelement <2 x i32> %vv1, i32 0
  %v11 = extractelement <2 x i32> %vv1, i32 1
  %p1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v01, i1 true, i32 %w0, i32 0, i1 false)
  %q1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v11, i1 true, i32 %w1, i32 %p1, i1 false)
  %f1 = sitofp i32 %q1 to float
  %prod1 = fmul float %dw, %f1
  %sum81 = call float @llvm.fma.f32(float %prod1, float %dx1, float %a1)
  %v02 = extractelement <2 x i32> %vv2, i32 0
  %v12 = extractelement <2 x i32> %vv2, i32 1
  %p2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v02, i1 true, i32 %w0, i32 0, i1 false)
  %q2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v12, i1 true, i32 %w1, i32 %p2, i1 false)
  %f2 = sitofp i32 %q2 to float
  %prod2 = fmul float %dw, %f2
  %sum82 = call float @llvm.fma.f32(float %prod2, float %dx2, float %a2)
  %v03 = extractelement <2 x i32> %vv3, i32 0
  %v13 = extractelement <2 x i32> %vv3, i32 1
  %p3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v03, i1 true, i32 %w0, i32 0, i1 false)
  %q3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v13, i1 true, i32 %w1, i32 %p3, i1 false)
  %f3 = sitofp i32 %q3 to float
  %prod3 = fmul float %dw, %f3
  %sum83 = call float @llvm.fma.f32(float %prod3, float %dx3, float %a3)
  %next = add i32 %i, 8
  br label %loop8
save:
  %end = add i32 %t, 4
  %token0 = add i32 %t, 0
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %token0, i32 %end, i32 %lane, float %a0)
  %token1 = add i32 %t, 1
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %token1, i32 %end, i32 %lane, float %a1)
  %token2 = add i32 %t, 2
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %token2, i32 %end, i32 %lane, float %a2)
  %token3 = add i32 %t, 3
  call void @save_row(ptr addrspace(1) %y, i32 %r, i32 %rows, i32 %token3, i32 %end, i32 %lane, float %a3)
  ret void
}

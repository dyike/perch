; One wave per token, eight contiguous router scores per lane. Ties go
; to the first matching lane, then to the lowest index in that lane.
declare float @llvm.vector.reduce.fmax.v8f32(<8 x float>)
declare i32 @llvm.amdgcn.ballot.i32(i1)
declare i32 @llvm.cttz.i32(i32, i1 immarg)

define amdgpu_kernel void @route_top8(ptr addrspace(1) %scores, ptr addrspace(1) %out) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %group = shl i32 %t, 5
  %idx = add i32 %group, %lane
  %src = getelementptr <8 x float>, ptr addrspace(1) %scores, i32 %idx
  %values = load <8 x float>, ptr addrspace(1) %src, align 16
  %base = shl i32 %t, 4
  %first = shl i32 %lane, 3
  br label %rank
rank:
  %r = phi i32 [0,%entry],[%next,%advance]
  %v = phi <8 x float> [%values,%entry],[%remaining,%advance]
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
  %f = uitofp i32 %id to float
  %at = add i32 %base, %r
  %ip = getelementptr float, ptr addrspace(1) %out, i32 %at
  %vp = getelementptr float, ptr addrspace(1) %ip, i32 8
  store float %f, ptr addrspace(1) %ip
  store float %best, ptr addrspace(1) %vp
  %updated = insertelement <8 x float> %v, float 0xFFF0000000000000, i32 %j
  br label %advance
advance:
  %remaining = phi <8 x float> [%v,%rank],[%updated,%emit]
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %rank, label %done
done:
  ret void
}

; Router projection: share every input across adjacent experts and every
; weight across several tokens, keeping the exact FP32 lane reduction order.
define amdgpu_kernel void @flash_inject_compact(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, ptr addrspace(1) nonnull %rms, ptr addrspace(1) %wt, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 40960, i32 4, i32 10240, i32 %n, i32 0, i32 10240)
  ret void
}

define amdgpu_kernel void @flash_inject4(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0, i32 10240)
  ret void
}

define amdgpu_kernel void @router_block(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0, i32 2048)
  ret void
}

define amdgpu_kernel void @bf16_block(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block4x4(ptr addrspace(1) null, ptr addrspace(1) null, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 30, i32 2048)
  ret void
}

; Rebuild the same two FP32 multiplications as flash_pack_body. All
; ordinary router calls pass null and fold to a single input load.
define internal float @router_input(ptr addrspace(1) %x, i32 %offset, i32 %col, ptr addrspace(1) %rms, ptr addrspace(1) %wt) alwaysinline {
  %k = add i32 %offset, %col
  %p = getelementptr float, ptr addrspace(1) %x, i32 %k
  %raw = load float, ptr addrspace(1) %p
  %compact = icmp ne ptr addrspace(1) %rms, null
  br i1 %compact, label %rebuild, label %normal
normal:
  ret float %raw
rebuild:
  %row = udiv i32 %k, 2560
  %sp = getelementptr float, ptr addrspace(1) %rms, i32 %row
  %scale = load float, ptr addrspace(1) %sp
  %wp = getelementptr float, ptr addrspace(1) %wt, i32 %col
  %weight = load float, ptr addrspace(1) %wp
  %scaled = fmul float %raw, %scale
  %v = fmul float %scaled, %weight
  ret float %v
}

; Schedule both consumers of each 32-token residual tile together.
; Waves 0..159 mix 16 channels each. Waves 160..167 each project four
; tokens onto the four injection coefficients. Outputs are disjoint.
define amdgpu_kernel void @flash_hc_inject(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %mixed, i32 %n, ptr addrspace(1) nonnull %rms, ptr addrspace(1) %wt, ptr addrspace(1) %inj, ptr addrspace(1) %coeff) #0 {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %main = icmp ult i32 %m, 160
  br i1 %main, label %up, label %inject
up:
  call void @hc_body(i32 2560, i32 320, i1 false, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %norm, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %mixed, i32 %n)
  br label %done
inject:
  %lane = sub i32 %m, 160
  %base = shl i32 %b, 3
  %ty = add i32 %base, %lane
  %row = shl i32 %ty, 2
  %ok = icmp ult i32 %row, %n
  br i1 %ok, label %compute, label %done
compute:
  call void @block4x4_at(i32 0, i32 %ty, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %inj, ptr addrspace(1) %norm, ptr addrspace(1) %coeff, i32 40960, i32 4, i32 10240, i32 %n, i32 0, i32 10240)
  br label %done
done:
  ret void
}

define internal void @block4x4(ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width) alwaysinline {
entry:
  %rx = call i32 @llvm.amdgcn.workgroup.id.x()
  %ty = call i32 @llvm.amdgcn.workgroup.id.y()
  call void @block4x4_at(i32 %rx, i32 %ty, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width)
  ret void
}

define internal void @block4x4_at(i32 %rx, i32 %ty, ptr addrspace(1) %rms, ptr addrspace(1) %wt, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width) alwaysinline {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %last = sub i32 %n, 1
  %rb = mul i32 %rx, 4
  %tb = mul i32 %ty, 4
  %r0 = add i32 %rb, 0
  %w0 = mul i32 %r0, %stride
  %r1 = add i32 %rb, 1
  %w1 = mul i32 %r1, %stride
  %r2 = add i32 %rb, 2
  %w2 = mul i32 %r2, %stride
  %r3 = add i32 %rb, 3
  %w3 = mul i32 %r3, %stride
  %t0 = add i32 %tb, 0
  %k0 = call i32 @llvm.umin.i32(i32 %t0, i32 %last)
  %o0 = mul i32 %k0, %pitch
  %t1 = add i32 %tb, 1
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %o1 = mul i32 %k1, %pitch
  %t2 = add i32 %tb, 2
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %o2 = mul i32 %k2, %pitch
  %t3 = add i32 %tb, 3
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %o3 = mul i32 %k3, %pitch
  br label %loop
loop:
  %col = phi i32 [%lane,%entry],[%next,%loop]
  %a00 = phi float [0.0,%entry],[%v00,%loop]
  %a01 = phi float [0.0,%entry],[%v01,%loop]
  %a02 = phi float [0.0,%entry],[%v02,%loop]
  %a03 = phi float [0.0,%entry],[%v03,%loop]
  %a10 = phi float [0.0,%entry],[%v10,%loop]
  %a11 = phi float [0.0,%entry],[%v11,%loop]
  %a12 = phi float [0.0,%entry],[%v12,%loop]
  %a13 = phi float [0.0,%entry],[%v13,%loop]
  %a20 = phi float [0.0,%entry],[%v20,%loop]
  %a21 = phi float [0.0,%entry],[%v21,%loop]
  %a22 = phi float [0.0,%entry],[%v22,%loop]
  %a23 = phi float [0.0,%entry],[%v23,%loop]
  %a30 = phi float [0.0,%entry],[%v30,%loop]
  %a31 = phi float [0.0,%entry],[%v31,%loop]
  %a32 = phi float [0.0,%entry],[%v32,%loop]
  %a33 = phi float [0.0,%entry],[%v33,%loop]
  %in0 = call float @router_input(ptr addrspace(1) %x, i32 %o0, i32 %col, ptr addrspace(1) %rms, ptr addrspace(1) %wt)
  %in1 = call float @router_input(ptr addrspace(1) %x, i32 %o1, i32 %col, ptr addrspace(1) %rms, ptr addrspace(1) %wt)
  %in2 = call float @router_input(ptr addrspace(1) %x, i32 %o2, i32 %col, ptr addrspace(1) %rms, ptr addrspace(1) %wt)
  %in3 = call float @router_input(ptr addrspace(1) %x, i32 %o3, i32 %col, ptr addrspace(1) %rms, ptr addrspace(1) %wt)
  %base0 = getelementptr i8, ptr addrspace(1) %w, i32 %w0
  %f0 = call float @unpack(ptr addrspace(1) %base0, i32 %col, i32 %kind, i32 0)
  %v00 = call float @llvm.fma.f32(float %in0, float %f0, float %a00)
  %v01 = call float @llvm.fma.f32(float %in1, float %f0, float %a01)
  %v02 = call float @llvm.fma.f32(float %in2, float %f0, float %a02)
  %v03 = call float @llvm.fma.f32(float %in3, float %f0, float %a03)
  %base1 = getelementptr i8, ptr addrspace(1) %w, i32 %w1
  %f1 = call float @unpack(ptr addrspace(1) %base1, i32 %col, i32 %kind, i32 0)
  %v10 = call float @llvm.fma.f32(float %in0, float %f1, float %a10)
  %v11 = call float @llvm.fma.f32(float %in1, float %f1, float %a11)
  %v12 = call float @llvm.fma.f32(float %in2, float %f1, float %a12)
  %v13 = call float @llvm.fma.f32(float %in3, float %f1, float %a13)
  %base2 = getelementptr i8, ptr addrspace(1) %w, i32 %w2
  %f2 = call float @unpack(ptr addrspace(1) %base2, i32 %col, i32 %kind, i32 0)
  %v20 = call float @llvm.fma.f32(float %in0, float %f2, float %a20)
  %v21 = call float @llvm.fma.f32(float %in1, float %f2, float %a21)
  %v22 = call float @llvm.fma.f32(float %in2, float %f2, float %a22)
  %v23 = call float @llvm.fma.f32(float %in3, float %f2, float %a23)
  %base3 = getelementptr i8, ptr addrspace(1) %w, i32 %w3
  %f3 = call float @unpack(ptr addrspace(1) %base3, i32 %col, i32 %kind, i32 0)
  %v30 = call float @llvm.fma.f32(float %in0, float %f3, float %a30)
  %v31 = call float @llvm.fma.f32(float %in1, float %f3, float %a31)
  %v32 = call float @llvm.fma.f32(float %in2, float %f3, float %a32)
  %v33 = call float @llvm.fma.f32(float %in3, float %f3, float %a33)
  %next = add i32 %col, 32
  %more = icmp ult i32 %next, %width
  br i1 %more, label %loop, label %save, !llvm.loop !90
save:
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v00)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v01)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v02)
  call void @save_row(ptr addrspace(1) %y, i32 %r0, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v03)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v10)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v11)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v12)
  call void @save_row(ptr addrspace(1) %y, i32 %r1, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v13)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v20)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v21)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v22)
  call void @save_row(ptr addrspace(1) %y, i32 %r2, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v23)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t0, i32 %n, i32 %lane, float %v30)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t1, i32 %n, i32 %lane, float %v31)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t2, i32 %n, i32 %lane, float %v32)
  call void @save_row(ptr addrspace(1) %y, i32 %r3, i32 %rows, i32 %t3, i32 %n, i32 %lane, float %v33)
  ret void
}
!90 = distinct !{!90, !91}
!91 = !{!"llvm.loop.unroll.count", i32 4}

; At each butterfly step, the two lanes keep different output rows.
; The partner sends the other row, so each pair needs only one exchange.
define internal float @fold_rows(float %lo, float %hi, i32 %lane, i32 %mask) alwaysinline {
  %bit = and i32 %lane, %mask
  %low = icmp eq i32 %bit, 0
  %keep = select i1 %low, float %lo, float %hi
  %send = select i1 %low, float %hi, float %lo
  %peer = call float @xor_peer(float %send, i32 %mask)
  %sum = fadd float %keep, %peer
  ret float %sum
}

; The high three lane bits select the output row. Reduce columns in
; exactly the same order as save_row (16, 8, 4, 2, 1).
define internal void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t, i32 %n, i32 %lane, <8 x float> %v) alwaysinline {
  %a0 = extractelement <8 x float> %v, i32 0
  %a1 = extractelement <8 x float> %v, i32 1
  %a2 = extractelement <8 x float> %v, i32 2
  %a3 = extractelement <8 x float> %v, i32 3
  %a4 = extractelement <8 x float> %v, i32 4
  %a5 = extractelement <8 x float> %v, i32 5
  %a6 = extractelement <8 x float> %v, i32 6
  %a7 = extractelement <8 x float> %v, i32 7
  %b0 = call float @fold_rows(float %a0, float %a4, i32 %lane, i32 16)
  %b1 = call float @fold_rows(float %a1, float %a5, i32 %lane, i32 16)
  %b2 = call float @fold_rows(float %a2, float %a6, i32 %lane, i32 16)
  %b3 = call float @fold_rows(float %a3, float %a7, i32 %lane, i32 16)
  %c0 = call float @fold_rows(float %b0, float %b2, i32 %lane, i32 8)
  %c1 = call float @fold_rows(float %b1, float %b3, i32 %lane, i32 8)
  %d0 = call float @fold_rows(float %c0, float %c1, i32 %lane, i32 4)
  %e = call float @add_peer(float %d0, i32 %lane, i32 2)
  %sum = call float @add_peer(float %e, i32 %lane, i32 1)
  %rem = and i32 %lane, 3
  %first = icmp eq i32 %rem, 0
  %valid = icmp ult i32 %t, %n
  %write = and i1 %valid, %first
  br i1 %write, label %store, label %done
store:
  %base = mul i32 %t, %rows
  %offset = add i32 %base, %rb
  %row = lshr i32 %lane, 2
  %idx = add i32 %offset, %row
  %ptr = getelementptr float, ptr addrspace(1) %y, i32 %idx
  store float %sum, ptr addrspace(1) %ptr
  br label %done
done:
  ret void
}

; One wave computes eight output rows for eight tokens. The vector
; holds independent rows, leaving the FP32 dot product order intact.
define amdgpu_kernel void @flash_router8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block8x8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0, i32 2560)
  ret void
}

define amdgpu_kernel void @router_block8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block8x8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 0, i32 2048)
  ret void
}

define amdgpu_kernel void @flash_index8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block8x8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 30, i32 2560)
  ret void
}

define amdgpu_kernel void @bf16_block8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
  call void @block8x8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 30, i32 2048)
  ret void
}

; Share each 16-token FP32 input tile between the QKV/Z panel packer
; (80 waves) and both 48-row projections (two sets of 12 waves).
; Only the packer writes padded rows in the final 128-token panel.
define amdgpu_kernel void @flash_gdn_input(ptr addrspace(1) %x, ptr addrspace(1) %panel, ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %alpha, ptr addrspace(1) %beta, i32 %n) #0 {
entry:
  %gx = call i32 @llvm.amdgcn.workgroup.id.x()
  %gy = call i32 @llvm.amdgcn.workgroup.id.y()
  %activation = icmp ult i32 %gx, 80
  br i1 %activation, label %pack, label %project
pack:
  call void @pack_half_impl(ptr addrspace(1) %x, ptr addrspace(1) %panel, i32 2560, i32 2560, i32 %n, i1 false)
  br label %done
project:
  %first = icmp ult i32 %gx, 92
  %start = select i1 %first, i32 80, i32 92
  %tile = sub i32 %gx, %start
  %rx = lshr i32 %tile, 1
  %half = and i32 %tile, 1
  %base = shl i32 %gy, 1
  %ty = or i32 %base, %half
  %row = shl i32 %ty, 3
  %live = icmp ult i32 %row, %n
  br i1 %live, label %compute, label %done
compute:
  %w = select i1 %first, ptr addrspace(1) %a, ptr addrspace(1) %b
  %y = select i1 %first, ptr addrspace(1) %alpha, ptr addrspace(1) %beta
  call void @block8x8_at(i32 %rx, i32 %ty, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 10240, i32 48, i32 2560, i32 %n, i32 0, i32 2560)
  br label %done
done:
  ret void
}

define internal void @block8x8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width) alwaysinline {
entry:
  %gx = call i32 @llvm.amdgcn.workgroup.id.x()
  %gy = call i32 @llvm.amdgcn.workgroup.id.y()
  ; Flash-Next router: each group of 16 grid rows spans 128 tokens.
  ; Traverse 16 token tiles per weight tile, then advance to the next
  ; four weight tiles. Keep incomplete groups in their original order.
  %fp32 = icmp eq i32 %kind, 0
  %flash = icmp eq i32 %width, 2560
  %router = icmp eq i32 %rows, 512
  %large = icmp uge i32 %n, 1024
  %group = and i32 %gy, -16
  %end = add i32 %group, 16
  %tiles = lshr i32 %n, 3
  %full = icmp ule i32 %end, %tiles
  %eligible = and i1 %fp32, %flash
  %wide = and i1 %eligible, %router
  %complete = and i1 %large, %full
  %swap = and i1 %wide, %complete
  %token = and i32 %gx, 15
  %mappedY = or i32 %group, %token
  %local = lshr i32 %gx, 4
  %stripe = and i32 %gy, 15
  %base = shl i32 %stripe, 2
  %mappedX = or i32 %base, %local
  %rx = select i1 %swap, i32 %mappedX, i32 %gx
  %ty = select i1 %swap, i32 %mappedY, i32 %gy
  call void @block8x8_at(i32 %rx, i32 %ty, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width)
  ret void
}

define internal void @block8x8_at(i32 %rx, i32 %ty, ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %stride, i32 %rows, i32 %pitch, i32 %n, i32 %kind, i32 %width) alwaysinline {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %last = sub i32 %n, 1
  %rb = mul i32 %rx, 8
  %tb = mul i32 %ty, 8
  %r0 = add i32 %rb, 0
  %w0 = mul i32 %r0, %stride
  %base0 = getelementptr i8, ptr addrspace(1) %w, i32 %w0
  %t0 = add i32 %tb, 0
  %k0 = call i32 @llvm.umin.i32(i32 %t0, i32 %last)
  %o0 = mul i32 %k0, %pitch
  %in0 = getelementptr float, ptr addrspace(1) %x, i32 %o0
  %r1 = add i32 %rb, 1
  %w1 = mul i32 %r1, %stride
  %base1 = getelementptr i8, ptr addrspace(1) %w, i32 %w1
  %t1 = add i32 %tb, 1
  %k1 = call i32 @llvm.umin.i32(i32 %t1, i32 %last)
  %o1 = mul i32 %k1, %pitch
  %in1 = getelementptr float, ptr addrspace(1) %x, i32 %o1
  %r2 = add i32 %rb, 2
  %w2 = mul i32 %r2, %stride
  %base2 = getelementptr i8, ptr addrspace(1) %w, i32 %w2
  %t2 = add i32 %tb, 2
  %k2 = call i32 @llvm.umin.i32(i32 %t2, i32 %last)
  %o2 = mul i32 %k2, %pitch
  %in2 = getelementptr float, ptr addrspace(1) %x, i32 %o2
  %r3 = add i32 %rb, 3
  %w3 = mul i32 %r3, %stride
  %base3 = getelementptr i8, ptr addrspace(1) %w, i32 %w3
  %t3 = add i32 %tb, 3
  %k3 = call i32 @llvm.umin.i32(i32 %t3, i32 %last)
  %o3 = mul i32 %k3, %pitch
  %in3 = getelementptr float, ptr addrspace(1) %x, i32 %o3
  %r4 = add i32 %rb, 4
  %w4 = mul i32 %r4, %stride
  %base4 = getelementptr i8, ptr addrspace(1) %w, i32 %w4
  %t4 = add i32 %tb, 4
  %k4 = call i32 @llvm.umin.i32(i32 %t4, i32 %last)
  %o4 = mul i32 %k4, %pitch
  %in4 = getelementptr float, ptr addrspace(1) %x, i32 %o4
  %r5 = add i32 %rb, 5
  %w5 = mul i32 %r5, %stride
  %base5 = getelementptr i8, ptr addrspace(1) %w, i32 %w5
  %t5 = add i32 %tb, 5
  %k5 = call i32 @llvm.umin.i32(i32 %t5, i32 %last)
  %o5 = mul i32 %k5, %pitch
  %in5 = getelementptr float, ptr addrspace(1) %x, i32 %o5
  %r6 = add i32 %rb, 6
  %w6 = mul i32 %r6, %stride
  %base6 = getelementptr i8, ptr addrspace(1) %w, i32 %w6
  %t6 = add i32 %tb, 6
  %k6 = call i32 @llvm.umin.i32(i32 %t6, i32 %last)
  %o6 = mul i32 %k6, %pitch
  %in6 = getelementptr float, ptr addrspace(1) %x, i32 %o6
  %r7 = add i32 %rb, 7
  %w7 = mul i32 %r7, %stride
  %base7 = getelementptr i8, ptr addrspace(1) %w, i32 %w7
  %t7 = add i32 %tb, 7
  %k7 = call i32 @llvm.umin.i32(i32 %t7, i32 %last)
  %o7 = mul i32 %k7, %pitch
  %in7 = getelementptr float, ptr addrspace(1) %x, i32 %o7
  br label %loop
loop:
  %col = phi i32 [%lane,%entry],[%next,%loop]
  %a0 = phi <8 x float> [zeroinitializer,%entry],[%v0,%loop]
  %a1 = phi <8 x float> [zeroinitializer,%entry],[%v1,%loop]
  %a2 = phi <8 x float> [zeroinitializer,%entry],[%v2,%loop]
  %a3 = phi <8 x float> [zeroinitializer,%entry],[%v3,%loop]
  %a4 = phi <8 x float> [zeroinitializer,%entry],[%v4,%loop]
  %a5 = phi <8 x float> [zeroinitializer,%entry],[%v5,%loop]
  %a6 = phi <8 x float> [zeroinitializer,%entry],[%v6,%loop]
  %a7 = phi <8 x float> [zeroinitializer,%entry],[%v7,%loop]
  %f0 = call float @unpack(ptr addrspace(1) %base0, i32 %col, i32 %kind, i32 0)
  %vec0 = insertelement <8 x float> poison, float %f0, i32 0
  %f1 = call float @unpack(ptr addrspace(1) %base1, i32 %col, i32 %kind, i32 0)
  %vec1 = insertelement <8 x float> %vec0, float %f1, i32 1
  %f2 = call float @unpack(ptr addrspace(1) %base2, i32 %col, i32 %kind, i32 0)
  %vec2 = insertelement <8 x float> %vec1, float %f2, i32 2
  %f3 = call float @unpack(ptr addrspace(1) %base3, i32 %col, i32 %kind, i32 0)
  %vec3 = insertelement <8 x float> %vec2, float %f3, i32 3
  %f4 = call float @unpack(ptr addrspace(1) %base4, i32 %col, i32 %kind, i32 0)
  %vec4 = insertelement <8 x float> %vec3, float %f4, i32 4
  %f5 = call float @unpack(ptr addrspace(1) %base5, i32 %col, i32 %kind, i32 0)
  %vec5 = insertelement <8 x float> %vec4, float %f5, i32 5
  %f6 = call float @unpack(ptr addrspace(1) %base6, i32 %col, i32 %kind, i32 0)
  %vec6 = insertelement <8 x float> %vec5, float %f6, i32 6
  %f7 = call float @unpack(ptr addrspace(1) %base7, i32 %col, i32 %kind, i32 0)
  %vec7 = insertelement <8 x float> %vec6, float %f7, i32 7
  %p0 = getelementptr float, ptr addrspace(1) %in0, i32 %col
  %x0 = load float, ptr addrspace(1) %p0
  %s0 = insertelement <8 x float> poison, float %x0, i32 0
  %b0 = shufflevector <8 x float> %s0, <8 x float> poison, <8 x i32> zeroinitializer
  %prod0 = fmul contract <8 x float> %b0, %vec7
  %v0 = fadd contract <8 x float> %a0, %prod0
  %p1 = getelementptr float, ptr addrspace(1) %in1, i32 %col
  %x1 = load float, ptr addrspace(1) %p1
  %s1 = insertelement <8 x float> poison, float %x1, i32 0
  %b1 = shufflevector <8 x float> %s1, <8 x float> poison, <8 x i32> zeroinitializer
  %prod1 = fmul contract <8 x float> %b1, %vec7
  %v1 = fadd contract <8 x float> %a1, %prod1
  %p2 = getelementptr float, ptr addrspace(1) %in2, i32 %col
  %x2 = load float, ptr addrspace(1) %p2
  %s2 = insertelement <8 x float> poison, float %x2, i32 0
  %b2 = shufflevector <8 x float> %s2, <8 x float> poison, <8 x i32> zeroinitializer
  %prod2 = fmul contract <8 x float> %b2, %vec7
  %v2 = fadd contract <8 x float> %a2, %prod2
  %p3 = getelementptr float, ptr addrspace(1) %in3, i32 %col
  %x3 = load float, ptr addrspace(1) %p3
  %s3 = insertelement <8 x float> poison, float %x3, i32 0
  %b3 = shufflevector <8 x float> %s3, <8 x float> poison, <8 x i32> zeroinitializer
  %prod3 = fmul contract <8 x float> %b3, %vec7
  %v3 = fadd contract <8 x float> %a3, %prod3
  %p4 = getelementptr float, ptr addrspace(1) %in4, i32 %col
  %x4 = load float, ptr addrspace(1) %p4
  %s4 = insertelement <8 x float> poison, float %x4, i32 0
  %b4 = shufflevector <8 x float> %s4, <8 x float> poison, <8 x i32> zeroinitializer
  %prod4 = fmul contract <8 x float> %b4, %vec7
  %v4 = fadd contract <8 x float> %a4, %prod4
  %p5 = getelementptr float, ptr addrspace(1) %in5, i32 %col
  %x5 = load float, ptr addrspace(1) %p5
  %s5 = insertelement <8 x float> poison, float %x5, i32 0
  %b5 = shufflevector <8 x float> %s5, <8 x float> poison, <8 x i32> zeroinitializer
  %prod5 = fmul contract <8 x float> %b5, %vec7
  %v5 = fadd contract <8 x float> %a5, %prod5
  %p6 = getelementptr float, ptr addrspace(1) %in6, i32 %col
  %x6 = load float, ptr addrspace(1) %p6
  %s6 = insertelement <8 x float> poison, float %x6, i32 0
  %b6 = shufflevector <8 x float> %s6, <8 x float> poison, <8 x i32> zeroinitializer
  %prod6 = fmul contract <8 x float> %b6, %vec7
  %v6 = fadd contract <8 x float> %a6, %prod6
  %p7 = getelementptr float, ptr addrspace(1) %in7, i32 %col
  %x7 = load float, ptr addrspace(1) %p7
  %s7 = insertelement <8 x float> poison, float %x7, i32 0
  %b7 = shufflevector <8 x float> %s7, <8 x float> poison, <8 x i32> zeroinitializer
  %prod7 = fmul contract <8 x float> %b7, %vec7
  %v7 = fadd contract <8 x float> %a7, %prod7
  %next = add i32 %col, 32
  %more = icmp ult i32 %next, %width
  br i1 %more, label %loop, label %save, !llvm.loop !92
save:
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t0, i32 %n, i32 %lane, <8 x float> %v0)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t1, i32 %n, i32 %lane, <8 x float> %v1)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t2, i32 %n, i32 %lane, <8 x float> %v2)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t3, i32 %n, i32 %lane, <8 x float> %v3)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t4, i32 %n, i32 %lane, <8 x float> %v4)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t5, i32 %n, i32 %lane, <8 x float> %v5)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t6, i32 %n, i32 %lane, <8 x float> %v6)
  call void @save_rows8(ptr addrspace(1) %y, i32 %rb, i32 %rows, i32 %t7, i32 %n, i32 %lane, <8 x float> %v7)
  ret void
}
!92 = distinct !{!92, !93}
!93 = !{!"llvm.loop.unroll.count", i32 2}

; One wave selects ten of 512 logits. Lane r keeps the r-th winner.
; Contiguous groups and first-set-bit tie breaking favor smaller IDs.
declare float @llvm.vector.reduce.fmax.v16f32(<16 x float>)
define internal {i32, float, float} @flash_rank(ptr addrspace(1) %scores, i32 %lane, i32 %count) alwaysinline {
entry:
  %src = getelementptr <16 x float>, ptr addrspace(1) %scores, i32 %lane
  %raw = load <16 x float>, ptr addrspace(1) %src, align 16
  ; Keep NaN logits from generating an out-of-range address.
  %valid = fcmp ord <16 x float> %raw, %raw
  %neg = insertelement <16 x float> poison, float 0xFFF0000000000000, i32 0
  %floor = shufflevector <16 x float> %neg, <16 x float> poison, <16 x i32> zeroinitializer
  %values = select <16 x i1> %valid, <16 x float> %raw, <16 x float> %floor
  %first = shl i32 %lane, 4
  br label %rank
rank:
  %r = phi i32 [0,%entry],[%next,%rank]
  %v = phi <16 x float> [%values,%entry],[%remaining,%rank]
  %peak = phi float [0.0,%entry],[%maximum,%rank]
  %id = phi i32 [0,%entry],[%expert,%rank]
  %score = phi float [0.0,%entry],[%logit,%rank]
  %local = call float @llvm.vector.reduce.fmax.v16f32(<16 x float> %v)
  %a = call float @max_peer(float %local, i32 %lane, i32 16)
  %b = call float @max_peer(float %a, i32 %lane, i32 8)
  %c = call float @max_peer(float %b, i32 %lane, i32 4)
  %d = call float @max_peer(float %c, i32 %lane, i32 2)
  %best = call float @max_peer(float %d, i32 %lane, i32 1)
  %match = fcmp oeq float %best, %local
  %mask = call i32 @llvm.amdgcn.ballot.i32(i1 %match)
  %winner = call i32 @llvm.cttz.i32(i32 %mask, i1 false)
  %take = icmp eq i32 %winner, %lane
  %single = insertelement <16 x float> poison, float %local, i32 0
  %broadcast = shufflevector <16 x float> %single, <16 x float> poison, <16 x i32> zeroinitializer
  %matches = fcmp oeq <16 x float> %v, %broadcast
  %bits = bitcast <16 x i1> %matches to i16
  %wide = zext i16 %bits to i32
  %j = call i32 @llvm.cttz.i32(i32 %wide, i1 false)
  %index = add i32 %first, %j
  %from = shl i32 %winner, 2
  %selected = call i32 @llvm.amdgcn.ds.bpermute(i32 %from, i32 %index)
  %own = icmp eq i32 %lane, %r
  %expert = select i1 %own, i32 %selected, i32 %id
  %logit = select i1 %own, float %best, float %score
  %top = icmp eq i32 %r, 0
  %maximum = select i1 %top, float %best, float %peak
  %updated = insertelement <16 x float> %v, float 0xFFF0000000000000, i32 %j
  %remaining = select i1 %take, <16 x float> %updated, <16 x float> %v
  %next = add i32 %r, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %rank, label %normalize, !llvm.loop !725
normalize:
  %res0 = insertvalue {i32, float, float} poison, i32 %expert, 0
  %res1 = insertvalue {i32, float, float} %res0, float %logit, 1
  %res2 = insertvalue {i32, float, float} %res1, float %maximum, 2
  ret {i32, float, float} %res2
}

; Retain six extra candidates around the top-ten boundary. Clear the
; approximate scores so only recomputed FP32 scores reach normalization.
define amdgpu_kernel void @flash_shortlist(ptr addrspace(1) %scores, ptr addrspace(1) %ids) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %base = mul i32 %t, 512
  %row = getelementptr float, ptr addrspace(1) %scores, i32 %base
  %rank = call {i32, float, float} @flash_rank(ptr addrspace(1) %row, i32 %lane, i32 16)
  %expert = extractvalue {i32, float, float} %rank, 0
  %ptr = getelementptr <16 x float>, ptr addrspace(1) %row, i32 %lane
  ; A negative ID requests a full FP32 row. Also take that path if
  ; rounding put the 16th candidate within 1/512 of the peak scale
  ; of the tenth score. This is a heuristic, not an error bound.
  %raw = load <16 x float>, ptr addrspace(1) %ptr, align 16
  %check = fsub <16 x float> %raw, %raw
  %invalid = fcmp uno <16 x float> %check, %check
  %bits = bitcast <16 x i1> %invalid to i16
  %bad = icmp ne i16 %bits, 0
  %mask = call i32 @llvm.amdgcn.ballot.i32(i1 %bad)
  %finite = icmp eq i32 %mask, 0
  %peak = extractvalue {i32, float, float} %rank, 2
  %logit = extractvalue {i32, float, float} %rank, 1
  %word = bitcast float %logit to i32
  %a = call i32 @llvm.amdgcn.readlane(i32 %word, i32 9)
  %b = call i32 @llvm.amdgcn.readlane(i32 %word, i32 15)
  %tenth = bitcast i32 %a to float
  %last = bitcast i32 %b to float
  %gap = fsub float %tenth, %last
  %abs = call float @llvm.fabs.f32(float %peak)
  %margin = fmul float %abs, 0.001953125
  %clear = fcmp ogt float %gap, %margin
  %ok = and i1 %clear, %finite
  %id = select i1 %ok, i32 %expert, i32 -1
  %neg = insertelement <16 x float> poison, float 0xFFF0000000000000, i32 0
  %floor = shufflevector <16 x float> %neg, <16 x float> poison, <16 x i32> zeroinitializer
  store <16 x float> %floor, ptr addrspace(1) %ptr, align 16
  %active = icmp ult i32 %lane, 16
  br i1 %active, label %write, label %done
write:
  %start = mul i32 %t, 16
  %slot = add i32 %start, %lane
  %dst = getelementptr i32, ptr addrspace(1) %ids, i32 %slot
  store i32 %id, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

define amdgpu_kernel void @flash_next_route(ptr addrspace(1) %scoresFN, ptr addrspace(1) %banks, ptr addrspace(1) %tableFN, ptr addrspace(1) %coeffFN) #0 {
entry:
  %tokenFN = call i32 @llvm.amdgcn.workgroup.id.x()
  %scoresOffFN = mul i32 %tokenFN, 512
  %scores = getelementptr float, ptr addrspace(1) %scoresFN, i32 %scoresOffFN
  %tableOffFN = mul i32 %tokenFN, 33
  %table = getelementptr i64, ptr addrspace(1) %tableFN, i32 %tableOffFN
  %coeffOffFN = mul i32 %tokenFN, 32
  %coeff = getelementptr float, ptr addrspace(1) %coeffFN, i32 %coeffOffFN
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %rank = call {i32, float, float} @flash_rank(ptr addrspace(1) %scores, i32 %lane, i32 10)
  %expert = extractvalue {i32, float, float} %rank, 0
  %logit = extractvalue {i32, float, float} %rank, 1
  %maximum = extractvalue {i32, float, float} %rank, 2
  br label %normalize
normalize:
  %active = icmp ult i32 %lane, 10
  %delta = fsub float %logit, %maximum
  %base2 = fmul float %delta, 0x3FF7154760000000
  %e = call float @llvm.exp2.f32(float %base2)
  %w = select i1 %active, float %e, float 0.0
  %total = call float @mv_reduce(float %w, i32 %lane)
  %weight = fdiv float %w, %total
  %wp = getelementptr float, ptr addrspace(1) %coeff, i32 %lane
  store float %weight, ptr addrspace(1) %wp
  %use = icmp ult i32 %lane, 11
  br i1 %use, label %bank, label %done
bank:
  ; Each bank descriptor contains routed base, bytes per expert, shared base.
  %i = phi i32 [0,%normalize],[%inc,%bank]
  %offset = mul i32 %i, 3
  %rp = getelementptr i64, ptr addrspace(1) %banks, i32 %offset
  %sp = getelementptr i64, ptr addrspace(1) %rp, i32 1
  %hp = getelementptr i64, ptr addrspace(1) %rp, i32 2
  %base = load i64, ptr addrspace(1) %rp
  %size = load i64, ptr addrspace(1) %sp
  %shared = load i64, ptr addrspace(1) %hp
  %ext = zext i32 %expert to i64
  %bytes = mul i64 %size, %ext
  %routed = add i64 %base, %bytes
  %addr = select i1 %active, i64 %routed, i64 %shared
  %start = mul i32 %i, 11
  %slot = add i32 %start, %lane
  %dst = getelementptr i64, ptr addrspace(1) %table, i32 %slot
  store i64 %addr, ptr addrspace(1) %dst
  %inc = add i32 %i, 1
  %again = icmp ult i32 %inc, 3
  br i1 %again, label %bank, label %done
done:
  ret void
}

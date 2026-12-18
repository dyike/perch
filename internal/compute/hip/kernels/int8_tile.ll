; One K8 segment, rounded in the same order as probe_dot.
define internal float @k8_step(ptr addrspace(1) %x, i32 %byte, i32 %w0, i32 %w1, float %dw, float %acc) alwaysinline {
  %xp = getelementptr i8, ptr addrspace(1) %x, i32 %byte
  %vv = load <2 x i32>, ptr addrspace(1) %xp, align 4
  %ds = getelementptr i8, ptr addrspace(1) %x, i32 32
  %dx = call float @probe_scale(ptr addrspace(1) %ds)
  %v0 = extractelement <2 x i32> %vv, i32 0
  %v1 = extractelement <2 x i32> %vv, i32 1
  %p = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %w0, i32 0, i1 false)
  %q = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %w1, i32 %p, i1 false)
  %f = sitofp i32 %q to float
  %prod = fmul float %dw, %f
  %sum = call float @llvm.fma.f32(float %prod, float %dx, float %acc)
  ret float %sum
}

; A vector holds eight tokens for one output row. Inlining shares all
; activation loads across rows and each weight across all eight tokens.
define internal <8 x float> @k8_row(ptr addrspace(1) %w, ptr addrspace(1) %x, i32 %stride, i32 %byte, <8 x float> %acc) alwaysinline {
  %woff = add i32 %byte, 2
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %woff
  %ww = load <2 x i32>, ptr addrspace(1) %wp, align 2
  %w0 = extractelement <2 x i32> %ww, i32 0
  %w1 = extractelement <2 x i32> %ww, i32 1
  %dw = call float @probe_scale(ptr addrspace(1) %w)
  %offset0 = mul i32 %stride, 0
  %x0 = getelementptr i8, ptr addrspace(1) %x, i32 %offset0
  %a0 = extractelement <8 x float> %acc, i32 0
  %p0 = call float @k8_step(ptr addrspace(1) %x0, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a0)
  %v0 = insertelement <8 x float> poison, float %p0, i32 0
  %offset1 = mul i32 %stride, 1
  %x1 = getelementptr i8, ptr addrspace(1) %x, i32 %offset1
  %a1 = extractelement <8 x float> %acc, i32 1
  %p1 = call float @k8_step(ptr addrspace(1) %x1, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a1)
  %v1 = insertelement <8 x float> %v0, float %p1, i32 1
  %offset2 = mul i32 %stride, 2
  %x2 = getelementptr i8, ptr addrspace(1) %x, i32 %offset2
  %a2 = extractelement <8 x float> %acc, i32 2
  %p2 = call float @k8_step(ptr addrspace(1) %x2, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a2)
  %v2 = insertelement <8 x float> %v1, float %p2, i32 2
  %offset3 = mul i32 %stride, 3
  %x3 = getelementptr i8, ptr addrspace(1) %x, i32 %offset3
  %a3 = extractelement <8 x float> %acc, i32 3
  %p3 = call float @k8_step(ptr addrspace(1) %x3, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a3)
  %v3 = insertelement <8 x float> %v2, float %p3, i32 3
  %offset4 = mul i32 %stride, 4
  %x4 = getelementptr i8, ptr addrspace(1) %x, i32 %offset4
  %a4 = extractelement <8 x float> %acc, i32 4
  %p4 = call float @k8_step(ptr addrspace(1) %x4, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a4)
  %v4 = insertelement <8 x float> %v3, float %p4, i32 4
  %offset5 = mul i32 %stride, 5
  %x5 = getelementptr i8, ptr addrspace(1) %x, i32 %offset5
  %a5 = extractelement <8 x float> %acc, i32 5
  %p5 = call float @k8_step(ptr addrspace(1) %x5, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a5)
  %v5 = insertelement <8 x float> %v4, float %p5, i32 5
  %offset6 = mul i32 %stride, 6
  %x6 = getelementptr i8, ptr addrspace(1) %x, i32 %offset6
  %a6 = extractelement <8 x float> %acc, i32 6
  %p6 = call float @k8_step(ptr addrspace(1) %x6, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a6)
  %v6 = insertelement <8 x float> %v5, float %p6, i32 6
  %offset7 = mul i32 %stride, 7
  %x7 = getelementptr i8, ptr addrspace(1) %x, i32 %offset7
  %a7 = extractelement <8 x float> %acc, i32 7
  %p7 = call float @k8_step(ptr addrspace(1) %x7, i32 %byte, i32 %w0, i32 %w1, float %dw, float %a7)
  %v7 = insertelement <8 x float> %v6, float %p7, i32 7
  ret <8 x float> %v7
}

; Preserve the original XOR order 16,8,4,2,1. After the first two
; exchanges each quarter-wave owns a different output row.
define internal float @k8_reduce(float %a, float %b, float %c, float %d, i32 %lane) alwaysinline {
  %upper = icmp uge i32 %lane, 16
  %bit = and i32 %lane, 8
  %odd = icmp ne i32 %bit, 0
  %ac = call float @pair_sum(float %a, float %c, i1 %upper, i32 16)
  %bd = call float @pair_sum(float %b, float %d, i1 %upper, i32 16)
  %all = call float @pair_sum(float %ac, float %bd, i1 %odd, i32 8)
  %u = call float @add_peer(float %all, i32 %lane, i32 4)
  %v = call float @add_peer(float %u, i32 %lane, i32 2)
  %z = call float @add_peer(float %v, i32 %lane, i32 1)
  ret float %z
}

; One wave produces eight tokens by four output rows.
define amdgpu_kernel void @int8_tile(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %rows) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %tiles = lshr i32 %rows, 2
  %ty = udiv i32 %id, %tiles
  %tx = urem i32 %id, %tiles
  %t = shl i32 %ty, 3
  %r = shl i32 %tx, 2
  %blocks = lshr i32 %cols, 5
  %stride = mul i32 %blocks, 36
  %ws = mul i32 %blocks, 34
  %xb = mul i32 %t, %stride
  %wb = mul i32 %r, %ws
  %first = lshr i32 %lane, 2
  %part = and i32 %lane, 3
  %byte = mul i32 %part, 8
  br label %loop
loop:
  %i = phi i32 [%first,%entry],[%next,%body]
  %a0 = phi <8 x float> [zeroinitializer,%entry],[%v0,%body]
  %a1 = phi <8 x float> [zeroinitializer,%entry],[%v1,%body]
  %a2 = phi <8 x float> [zeroinitializer,%entry],[%v2,%body]
  %a3 = phi <8 x float> [zeroinitializer,%entry],[%v3,%body]
  %valid = icmp ult i32 %i, %blocks
  br i1 %valid, label %body, label %save
body:
  %wi = mul i32 %i, 34
  %xi = mul i32 %i, 36
  %wo = add i32 %wb, %wi
  %xo = add i32 %xb, %xi
  %xx = getelementptr i8, ptr addrspace(1) %x, i32 %xo
  %step0 = mul i32 %ws, 0
  %off0 = add i32 %wo, %step0
  %w0 = getelementptr i8, ptr addrspace(1) %w, i32 %off0
  %v0 = call <8 x float> @k8_row(ptr addrspace(1) %w0, ptr addrspace(1) %xx, i32 %stride, i32 %byte, <8 x float> %a0)
  %step1 = mul i32 %ws, 1
  %off1 = add i32 %wo, %step1
  %w1 = getelementptr i8, ptr addrspace(1) %w, i32 %off1
  %v1 = call <8 x float> @k8_row(ptr addrspace(1) %w1, ptr addrspace(1) %xx, i32 %stride, i32 %byte, <8 x float> %a1)
  %step2 = mul i32 %ws, 2
  %off2 = add i32 %wo, %step2
  %w2 = getelementptr i8, ptr addrspace(1) %w, i32 %off2
  %v2 = call <8 x float> @k8_row(ptr addrspace(1) %w2, ptr addrspace(1) %xx, i32 %stride, i32 %byte, <8 x float> %a2)
  %step3 = mul i32 %ws, 3
  %off3 = add i32 %wo, %step3
  %w3 = getelementptr i8, ptr addrspace(1) %w, i32 %off3
  %v3 = call <8 x float> @k8_row(ptr addrspace(1) %w3, ptr addrspace(1) %xx, i32 %stride, i32 %byte, <8 x float> %a3)
  %next = add i32 %i, 8
  br label %loop
save:
  %a0_0 = extractelement <8 x float> %a0, i32 0
  %a1_0 = extractelement <8 x float> %a1, i32 0
  %a2_0 = extractelement <8 x float> %a2, i32 0
  %a3_0 = extractelement <8 x float> %a3, i32 0
  %s0 = call float @k8_reduce(float %a0_0, float %a1_0, float %a2_0, float %a3_0, i32 %lane)
  %a0_1 = extractelement <8 x float> %a0, i32 1
  %a1_1 = extractelement <8 x float> %a1, i32 1
  %a2_1 = extractelement <8 x float> %a2, i32 1
  %a3_1 = extractelement <8 x float> %a3, i32 1
  %s1 = call float @k8_reduce(float %a0_1, float %a1_1, float %a2_1, float %a3_1, i32 %lane)
  %a0_2 = extractelement <8 x float> %a0, i32 2
  %a1_2 = extractelement <8 x float> %a1, i32 2
  %a2_2 = extractelement <8 x float> %a2, i32 2
  %a3_2 = extractelement <8 x float> %a3, i32 2
  %s2 = call float @k8_reduce(float %a0_2, float %a1_2, float %a2_2, float %a3_2, i32 %lane)
  %a0_3 = extractelement <8 x float> %a0, i32 3
  %a1_3 = extractelement <8 x float> %a1, i32 3
  %a2_3 = extractelement <8 x float> %a2, i32 3
  %a3_3 = extractelement <8 x float> %a3, i32 3
  %s3 = call float @k8_reduce(float %a0_3, float %a1_3, float %a2_3, float %a3_3, i32 %lane)
  %a0_4 = extractelement <8 x float> %a0, i32 4
  %a1_4 = extractelement <8 x float> %a1, i32 4
  %a2_4 = extractelement <8 x float> %a2, i32 4
  %a3_4 = extractelement <8 x float> %a3, i32 4
  %s4 = call float @k8_reduce(float %a0_4, float %a1_4, float %a2_4, float %a3_4, i32 %lane)
  %a0_5 = extractelement <8 x float> %a0, i32 5
  %a1_5 = extractelement <8 x float> %a1, i32 5
  %a2_5 = extractelement <8 x float> %a2, i32 5
  %a3_5 = extractelement <8 x float> %a3, i32 5
  %s5 = call float @k8_reduce(float %a0_5, float %a1_5, float %a2_5, float %a3_5, i32 %lane)
  %a0_6 = extractelement <8 x float> %a0, i32 6
  %a1_6 = extractelement <8 x float> %a1, i32 6
  %a2_6 = extractelement <8 x float> %a2, i32 6
  %a3_6 = extractelement <8 x float> %a3, i32 6
  %s6 = call float @k8_reduce(float %a0_6, float %a1_6, float %a2_6, float %a3_6, i32 %lane)
  %a0_7 = extractelement <8 x float> %a0, i32 7
  %a1_7 = extractelement <8 x float> %a1, i32 7
  %a2_7 = extractelement <8 x float> %a2, i32 7
  %a3_7 = extractelement <8 x float> %a3, i32 7
  %s7 = call float @k8_reduce(float %a0_7, float %a1_7, float %a2_7, float %a3_7, i32 %lane)
  %sub = and i32 %lane, 7
  %write = icmp eq i32 %sub, 0
  br i1 %write, label %store, label %done
store:
  %quarter = lshr i32 %lane, 3
  %row = add i32 %r, %quarter
  %yb = mul i32 %t, %rows
  %firstout = add i32 %yb, %row
  %ys0 = mul i32 %rows, 0
  %yi0 = add i32 %firstout, %ys0
  %yp0 = getelementptr float, ptr addrspace(1) %y, i32 %yi0
  store float %s0, ptr addrspace(1) %yp0
  %ys1 = mul i32 %rows, 1
  %yi1 = add i32 %firstout, %ys1
  %yp1 = getelementptr float, ptr addrspace(1) %y, i32 %yi1
  store float %s1, ptr addrspace(1) %yp1
  %ys2 = mul i32 %rows, 2
  %yi2 = add i32 %firstout, %ys2
  %yp2 = getelementptr float, ptr addrspace(1) %y, i32 %yi2
  store float %s2, ptr addrspace(1) %yp2
  %ys3 = mul i32 %rows, 3
  %yi3 = add i32 %firstout, %ys3
  %yp3 = getelementptr float, ptr addrspace(1) %y, i32 %yi3
  store float %s3, ptr addrspace(1) %yp3
  %ys4 = mul i32 %rows, 4
  %yi4 = add i32 %firstout, %ys4
  %yp4 = getelementptr float, ptr addrspace(1) %y, i32 %yi4
  store float %s4, ptr addrspace(1) %yp4
  %ys5 = mul i32 %rows, 5
  %yi5 = add i32 %firstout, %ys5
  %yp5 = getelementptr float, ptr addrspace(1) %y, i32 %yi5
  store float %s5, ptr addrspace(1) %yp5
  %ys6 = mul i32 %rows, 6
  %yi6 = add i32 %firstout, %ys6
  %yp6 = getelementptr float, ptr addrspace(1) %y, i32 %yi6
  store float %s6, ptr addrspace(1) %yp6
  %ys7 = mul i32 %rows, 7
  %yi7 = add i32 %firstout, %ys7
  %yp7 = getelementptr float, ptr addrspace(1) %y, i32 %yi7
  store float %s7, ptr addrspace(1) %yp7
  br label %done
done:
  ret void
}

; A wave handles four independent state rows. Each 8-lane group folds
; virtual lanes 0/16 and 8/24 locally, then repeats dot128's 4/2/1 tree.
; This preserves the addition order and the FP32 state used by decode.
define internal float @dot128_8(<4 x float> %a0, <4 x float> %a1, <4 x float> %a2, <4 x float> %a3, <4 x float> %b0, <4 x float> %b1, <4 x float> %b2, <4 x float> %b3, i32 %lane) alwaysinline {
  %sump0 = fmul <4 x float> %a0, %b0
  %sum32_0 = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %sump0)
  %sump1 = fmul <4 x float> %a1, %b1
  %sum32_1 = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %sump1)
  %sump2 = fmul <4 x float> %a2, %b2
  %sum32_2 = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %sump2)
  %sump3 = fmul <4 x float> %a3, %b3
  %sum32_3 = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %sump3)
  %sum16_0 = fadd float %sum32_0, %sum32_2
  %sum16_1 = fadd float %sum32_1, %sum32_3
  %sum8_0 = fadd float %sum16_0, %sum16_1
  %sum4_0 = call float @add_peer(float %sum8_0, i32 %lane, i32 4)
  %sum2_0 = call float @add_peer(float %sum4_0, i32 %lane, i32 2)
  %sum1_0 = call float @add_peer(float %sum2_0, i32 %lane, i32 1)
  ret float %sum1_0
}

define amdgpu_kernel void @delta8(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
entry:
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %rb = mul i32 %wave, 4
  %rid = udiv i32 %tid, 8
  %r = add i32 %rb, %rid
  %lane = and i32 %tid, 7
  %h = lshr i32 %r, 7
  %head = and i32 %h, 15
  %off = shl i32 %head, 5
  %idx = add i32 %off, %lane
  %start = shl i32 %r, 5
  %col = add i32 %start, %lane
  %col0 = add i32 %col, 0
  %sp0 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col0
  %idx0 = add i32 %idx, 0
  %col1 = add i32 %col, 8
  %sp1 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col1
  %idx1 = add i32 %idx, 8
  %col2 = add i32 %col, 16
  %sp2 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col2
  %idx2 = add i32 %idx, 16
  %col3 = add i32 %col, 24
  %sp3 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %col3
  %idx3 = add i32 %idx, 24
  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %steps, label %history
history:
  %old0 = load <4 x float>, ptr addrspace(1) %sp0
  %old1 = load <4 x float>, ptr addrspace(1) %sp1
  %old2 = load <4 x float>, ptr addrspace(1) %sp2
  %old3 = load <4 x float>, ptr addrspace(1) %sp3
  br label %steps
; Keep each state row in registers across positions. Only the last row
; update goes back to memory, but each position needs a separate score.
steps:
  %t = phi i32 [0,%entry],[0,%history],[%next,%advance]
  %stateRow0 = phi <4 x float> [zeroinitializer,%entry],[%old0,%history],[%new0,%advance]
  %stateRow1 = phi <4 x float> [zeroinitializer,%entry],[%old1,%history],[%new1,%advance]
  %stateRow2 = phi <4 x float> [zeroinitializer,%entry],[%old2,%history],[%new2,%advance]
  %stateRow3 = phi <4 x float> [zeroinitializer,%entry],[%old3,%history],[%new3,%advance]
  %xo = mul i32 %t, 12288
  %yo = mul i32 %t, 4096
  %po = mul i32 %t, 64
  %x = getelementptr float, ptr addrspace(1) %inputs, i32 %xo
  %y = getelementptr float, ptr addrspace(1) %outputs, i32 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po
  %qp0 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx0
  %kp0 = getelementptr float, ptr addrspace(1) %qp0, i32 2048
  %q0 = load <4 x float>, ptr addrspace(1) %qp0
  %k0 = load <4 x float>, ptr addrspace(1) %kp0
  %qp1 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx1
  %kp1 = getelementptr float, ptr addrspace(1) %qp1, i32 2048
  %q1 = load <4 x float>, ptr addrspace(1) %qp1
  %k1 = load <4 x float>, ptr addrspace(1) %kp1
  %qp2 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx2
  %kp2 = getelementptr float, ptr addrspace(1) %qp2, i32 2048
  %q2 = load <4 x float>, ptr addrspace(1) %qp2
  %k2 = load <4 x float>, ptr addrspace(1) %kp2
  %qp3 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx3
  %kp3 = getelementptr float, ptr addrspace(1) %qp3, i32 2048
  %q3 = load <4 x float>, ptr addrspace(1) %qp3
  %k3 = load <4 x float>, ptr addrspace(1) %kp3
  %di = add i32 %h, 0
  %dp = getelementptr float, ptr addrspace(1) %params, i32 %di
  %d = load float, ptr addrspace(1) %dp
  %d0 = insertelement <4 x float> poison, float %d, i32 0
  %decay = shufflevector <4 x float> %d0, <4 x float> poison, <4 x i32> zeroinitializer
  %row0 = fmul <4 x float> %stateRow0, %decay
  %row1 = fmul <4 x float> %stateRow1, %decay
  %row2 = fmul <4 x float> %stateRow2, %decay
  %row3 = fmul <4 x float> %stateRow3, %decay
  %pred1_0 = call float @dot128_8(<4 x float> %row0, <4 x float> %row1, <4 x float> %row2, <4 x float> %row3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane)
  %vi = add i32 %r, 4096
  %vp = getelementptr float, ptr addrspace(1) %x, i32 %vi
  %v = load float, ptr addrspace(1) %vp
  %bi = add i32 %h, 32
  %bp = getelementptr float, ptr addrspace(1) %params, i32 %bi
  %beta = load float, ptr addrspace(1) %bp
  %err = fsub float %v, %pred1_0
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %change0 = fmul <4 x float> %k0, %f
  %new0 = fadd <4 x float> %row0, %change0
  %change1 = fmul <4 x float> %k1, %f
  %new1 = fadd <4 x float> %row1, %change1
  %change2 = fmul <4 x float> %k2, %f
  %new2 = fadd <4 x float> %row2, %change2
  %change3 = fmul <4 x float> %k3, %f
  %new3 = fadd <4 x float> %row3, %change3
  %score1_0 = call float @dot128_8(<4 x float> %new0, <4 x float> %new1, <4 x float> %new2, <4 x float> %new3, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, i32 %lane)
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %r
  store float %score1_0, ptr addrspace(1) %dst
  br label %advance
advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %steps, label %done
done:
  store <4 x float> %new0, ptr addrspace(1) %sp0
  store <4 x float> %new1, ptr addrspace(1) %sp1
  store <4 x float> %new2, ptr addrspace(1) %sp2
  store <4 x float> %new3, ptr addrspace(1) %sp3
  ret void
}

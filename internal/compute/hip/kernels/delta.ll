; A wave handles four independent state rows. Each 8-lane group folds
; virtual lanes 0/16 and 8/24 locally, then repeats dot128's 4/2/1 tree.
; This preserves the addition order and the FP32 state used by decode.
define internal float @delta_dot4(<4 x float> %a, <4 x float> %b, i1 %fused) alwaysinline {
  br i1 %fused, label %fast, label %strict
strict:
  %p = fmul <4 x float> %a, %b
  %sum = call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %p)
  ret float %sum
fast:
  ; FP32 multiply-add rounds once per component. Keep the original reduction tree.
  %a0 = extractelement <4 x float> %a, i32 0
  %b0 = extractelement <4 x float> %b, i32 0
  %s0 = fmul float %a0, %b0
  %a1 = extractelement <4 x float> %a, i32 1
  %b1 = extractelement <4 x float> %b, i32 1
  %s1 = call float @llvm.fma.f32(float %a1, float %b1, float %s0)
  %a2 = extractelement <4 x float> %a, i32 2
  %b2 = extractelement <4 x float> %b, i32 2
  %s2 = call float @llvm.fma.f32(float %a2, float %b2, float %s1)
  %a3 = extractelement <4 x float> %a, i32 3
  %b3 = extractelement <4 x float> %b, i32 3
  %s3 = call float @llvm.fma.f32(float %a3, float %b3, float %s2)
  ret float %s3
}

define internal float @dot128_8(<4 x float> %a0, <4 x float> %a1, <4 x float> %a2, <4 x float> %a3, <4 x float> %b0, <4 x float> %b1, <4 x float> %b2, <4 x float> %b3, i32 %lane, i1 %fused) alwaysinline {
  %sum32_0 = call float @delta_dot4(<4 x float> %a0, <4 x float> %b0, i1 %fused)
  %sum32_1 = call float @delta_dot4(<4 x float> %a1, <4 x float> %b1, i1 %fused)
  %sum32_2 = call float @delta_dot4(<4 x float> %a2, <4 x float> %b2, i1 %fused)
  %sum32_3 = call float @delta_dot4(<4 x float> %a3, <4 x float> %b3, i1 %fused)
  %sum16_0 = fadd float %sum32_0, %sum32_2
  %sum16_1 = fadd float %sum32_1, %sum32_3
  %sum8_0 = fadd float %sum16_0, %sum16_1
  %sum4_0 = call float @add_peer(float %sum8_0, i32 %lane, i32 4)
  %sum2_0 = call float @add_peer(float %sum4_0, i32 %lane, i32 2)
  %sum1_0 = call float @add_peer(float %sum2_0, i32 %lane, i32 1)
  ret float %sum1_0
}

define amdgpu_kernel void @delta8(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 false, i32 32, i32 12288, ptr addrspace(1) null, ptr addrspace(1) %state)
  ret void
}

define amdgpu_kernel void @delta8_fma(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
  call void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 true, i32 32, i32 12288, ptr addrspace(1) null, ptr addrspace(1) %state)
  ret void
}

define internal void @delta_body(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens, i1 %fused, i32 %heads, i32 %pitch, ptr addrspace(1) %snap, ptr addrspace(1) %dest) alwaysinline {
entry:
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  ; Heads h and h+16 share Q and K. Schedule their matching rows together.
  %bank = and i32 %wave, 1
  %half = shl i32 %bank, 11
  %top = and i32 %wave, -2
  %major = shl i32 %top, 1
  %paired = add i32 %half, %major
  %serial = mul i32 %wave, 4
  %twoBanks = icmp eq i32 %heads, 32
  %interleave = and i1 %twoBanks, %fused
  %rb = select i1 %interleave, i32 %paired, i32 %serial
  %rid = lshr i32 %tid, 3
  %r = add i32 %rb, %rid
  %lane = and i32 %tid, 7
  %h = lshr i32 %rb, 7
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
  %xo = mul i32 %t, %pitch
  %outPitch = shl i32 %heads, 7
  %yo = mul i32 %t, %outPitch
  %gatePitch = shl i32 %heads, 1
  %po = mul i32 %t, %gatePitch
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
  br i1 %fused, label %pred_fast, label %pred_strict
pred_strict:
  %srow0 = fmul <4 x float> %stateRow0, %decay
  %srow1 = fmul <4 x float> %stateRow1, %decay
  %srow2 = fmul <4 x float> %stateRow2, %decay
  %srow3 = fmul <4 x float> %stateRow3, %decay
  %spred = call float @dot128_8(<4 x float> %srow0, <4 x float> %srow1, <4 x float> %srow2, <4 x float> %srow3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane, i1 false)
  br label %pred_join
pred_fast:
  %raw_pred = call float @dot128_8(<4 x float> %stateRow0, <4 x float> %stateRow1, <4 x float> %stateRow2, <4 x float> %stateRow3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane, i1 true)
  %frow0 = fmul <4 x float> %stateRow0, %decay
  %frow1 = fmul <4 x float> %stateRow1, %decay
  %frow2 = fmul <4 x float> %stateRow2, %decay
  %frow3 = fmul <4 x float> %stateRow3, %decay
  %fpred = fmul float %raw_pred, %d
  br label %pred_join
pred_join:
  %row0 = phi <4 x float> [%srow0,%pred_strict],[%frow0,%pred_fast]
  %row1 = phi <4 x float> [%srow1,%pred_strict],[%frow1,%pred_fast]
  %row2 = phi <4 x float> [%srow2,%pred_strict],[%frow2,%pred_fast]
  %row3 = phi <4 x float> [%srow3,%pred_strict],[%frow3,%pred_fast]
  %pred1_0 = phi float [%spred,%pred_strict],[%fpred,%pred_fast]
  %vi = add i32 %r, 4096
  %vp = getelementptr float, ptr addrspace(1) %x, i32 %vi
  %v = load float, ptr addrspace(1) %vp
  %bi = add i32 %h, %heads
  %bp = getelementptr float, ptr addrspace(1) %params, i32 %bi
  %beta = load float, ptr addrspace(1) %bp
  %err = fsub float %v, %pred1_0
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %new0 = call <4 x float> @delta_update(<4 x float> %row0, <4 x float> %k0, <4 x float> %f, i1 %fused)
  %new1 = call <4 x float> @delta_update(<4 x float> %row1, <4 x float> %k1, <4 x float> %f, i1 %fused)
  %new2 = call <4 x float> @delta_update(<4 x float> %row2, <4 x float> %k2, <4 x float> %f, i1 %fused)
  %new3 = call <4 x float> @delta_update(<4 x float> %row3, <4 x float> %k3, <4 x float> %f, i1 %fused)
  %score1_0 = call float @dot128_8(<4 x float> %new0, <4 x float> %new1, <4 x float> %new2, <4 x float> %new3, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, i32 %lane, i1 %fused)
  %keep = icmp ne ptr addrspace(1) %snap, null
  %nextPos = add i32 %t, 1
  %notLast = icmp ult i32 %nextPos, %tokens
  %checkpoint = and i1 %keep, %notLast
  br i1 %checkpoint, label %snapshot, label %emit
snapshot:
  ; Each 27B slot holds 48*128*128 state floats and three raw QKV rows.
  %slotOffset = mul i32 %t, 817152
  %slotBase = getelementptr float, ptr addrspace(1) %snap, i32 %slotOffset
  %save0 = getelementptr <4 x float>, ptr addrspace(1) %slotBase, i32 %col0
  store <4 x float> %new0, ptr addrspace(1) %save0
  %save1 = getelementptr <4 x float>, ptr addrspace(1) %slotBase, i32 %col1
  store <4 x float> %new1, ptr addrspace(1) %save1
  %save2 = getelementptr <4 x float>, ptr addrspace(1) %slotBase, i32 %col2
  store <4 x float> %new2, ptr addrspace(1) %save2
  %save3 = getelementptr <4 x float>, ptr addrspace(1) %slotBase, i32 %col3
  store <4 x float> %new3, ptr addrspace(1) %save3
  br label %emit
emit:
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %r
  store float %score1_0, ptr addrspace(1) %dst
  br label %advance
advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %steps, label %done, !llvm.loop !9680
done:
  %dst0 = getelementptr <4 x float>, ptr addrspace(1) %dest, i32 %col0
  store <4 x float> %new0, ptr addrspace(1) %dst0
  %dst1 = getelementptr <4 x float>, ptr addrspace(1) %dest, i32 %col1
  store <4 x float> %new1, ptr addrspace(1) %dst1
  %dst2 = getelementptr <4 x float>, ptr addrspace(1) %dest, i32 %col2
  store <4 x float> %new2, ptr addrspace(1) %dst2
  %dst3 = getelementptr <4 x float>, ptr addrspace(1) %dest, i32 %col3
  store <4 x float> %new3, ptr addrspace(1) %dst3
  ret void
}

define internal <4 x float> @delta_update(<4 x float> %row, <4 x float> %k, <4 x float> %f, i1 %fused) alwaysinline {
  br i1 %fused, label %fast, label %strict
strict:
  %change = fmul <4 x float> %k, %f
  %new = fadd <4 x float> %row, %change
  ret <4 x float> %new
fast:
  %sum = call <4 x float> @llvm.fma.v4f32(<4 x float> %k, <4 x float> %f, <4 x float> %row)
  ret <4 x float> %sum
}

!9680 = distinct !{!9680,!9681}
!9681 = !{!"llvm.loop.unroll.count", i32 4}

; 512-wave GDN FMA prefill: each 8-lane subgroup updates 2 state rows
; (V-head h and V-head h+16) sharing one Q[head] and K[head] fetch,
; halving Q/K VMEM traffic while keeping 6-7 waves/SIMD active and 0 spills
; with 4-token loop unrolling for software-pipelined VMEM prefetch.
!9682 = distinct !{!9682, !9683}
!9683 = !{!"llvm.loop.unroll.count", i32 4}

define internal {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %s0, <4 x float> %s1, <4 x float> %s2, <4 x float> %s3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %d, <4 x float> %decay, float %beta, float %v, i32 %lane) alwaysinline {
  %raw = call float @dot128_8(<4 x float> %s0, <4 x float> %s1, <4 x float> %s2, <4 x float> %s3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane, i1 true)
  %r0 = fmul <4 x float> %s0, %decay
  %r1 = fmul <4 x float> %s1, %decay
  %r2 = fmul <4 x float> %s2, %decay
  %r3 = fmul <4 x float> %s3, %decay
  %pred = fmul float %raw, %d
  %err = fsub float %v, %pred
  %diff = fmul float %err, %beta
  %f0 = insertelement <4 x float> poison, float %diff, i32 0
  %f = shufflevector <4 x float> %f0, <4 x float> poison, <4 x i32> zeroinitializer
  %n0 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k0, <4 x float> %f, <4 x float> %r0)
  %n1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k1, <4 x float> %f, <4 x float> %r1)
  %n2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k2, <4 x float> %f, <4 x float> %r2)
  %n3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k3, <4 x float> %f, <4 x float> %r3)
  %sc = call float @dot128_8(<4 x float> %n0, <4 x float> %n1, <4 x float> %n2, <4 x float> %n3, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, i32 %lane, i1 true)
  %t0 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} poison, <4 x float> %n0, 0
  %t1 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %t0, <4 x float> %n1, 1
  %t2 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %t1, <4 x float> %n2, 2
  %t3 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %t2, <4 x float> %n3, 3
  %t4 = insertvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %t3, float %sc, 4
  ret {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %t4
}

define amdgpu_kernel void @delta8_fma2(ptr addrspace(1) %state, ptr addrspace(1) %inputs, ptr addrspace(1) %outputs, i32 %reset, ptr addrspace(1) %coeffs, i32 %tokens) #0 {
entry:
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %rbA = shl i32 %wave, 2
  %head = lshr i32 %wave, 5
  %rid = lshr i32 %tid, 3
  %lane = and i32 %tid, 7
  %rA = add i32 %rbA, %rid
  %rB = add i32 %rA, 2048

  %off = shl i32 %head, 5
  %idx0 = add i32 %off, %lane
  %idx1 = add i32 %idx0, 8
  %idx2 = add i32 %idx0, 16
  %idx3 = add i32 %idx0, 24

  %sBaseA = shl i32 %rA, 5
  %cA = add i32 %sBaseA, %lane
  %spA_0 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %cA
  %spA_1 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 8
  %spA_2 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 16
  %spA_3 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 24
  %spB_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 65536
  %spB_1 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 8
  %spB_2 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 16
  %spB_3 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 24

  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %steps, label %history

history:
  %iA_0 = load <4 x float>, ptr addrspace(1) %spA_0, align 16
  %iA_1 = load <4 x float>, ptr addrspace(1) %spA_1, align 16
  %iA_2 = load <4 x float>, ptr addrspace(1) %spA_2, align 16
  %iA_3 = load <4 x float>, ptr addrspace(1) %spA_3, align 16
  %iB_0 = load <4 x float>, ptr addrspace(1) %spB_0, align 16
  %iB_1 = load <4 x float>, ptr addrspace(1) %spB_1, align 16
  %iB_2 = load <4 x float>, ptr addrspace(1) %spB_2, align 16
  %iB_3 = load <4 x float>, ptr addrspace(1) %spB_3, align 16
  br label %steps

steps:
  %t = phi i32 [0,%entry],[0,%history],[%next,%advance]
  %sA_0 = phi <4 x float> [zeroinitializer,%entry],[%iA_0,%history],[%nA_0,%advance]
  %sA_1 = phi <4 x float> [zeroinitializer,%entry],[%iA_1,%history],[%nA_1,%advance]
  %sA_2 = phi <4 x float> [zeroinitializer,%entry],[%iA_2,%history],[%nA_2,%advance]
  %sA_3 = phi <4 x float> [zeroinitializer,%entry],[%iA_3,%history],[%nA_3,%advance]
  %sB_0 = phi <4 x float> [zeroinitializer,%entry],[%iB_0,%history],[%nB_0,%advance]
  %sB_1 = phi <4 x float> [zeroinitializer,%entry],[%iB_1,%history],[%nB_1,%advance]
  %sB_2 = phi <4 x float> [zeroinitializer,%entry],[%iB_2,%history],[%nB_2,%advance]
  %sB_3 = phi <4 x float> [zeroinitializer,%entry],[%iB_3,%history],[%nB_3,%advance]

  %t64 = zext i32 %t to i64
  %xo = mul i64 %t64, 12288
  %yo = shl i64 %t64, 12
  %po = shl i32 %t, 6
  %x = getelementptr float, ptr addrspace(1) %inputs, i64 %xo
  %y = getelementptr float, ptr addrspace(1) %outputs, i64 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po

  %qp0 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx0
  %kp0 = getelementptr float, ptr addrspace(1) %qp0, i32 2048
  %q0 = load <4 x float>, ptr addrspace(1) %qp0, align 16
  %k0 = load <4 x float>, ptr addrspace(1) %kp0, align 16
  %qp1 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx1
  %kp1 = getelementptr float, ptr addrspace(1) %qp1, i32 2048
  %q1 = load <4 x float>, ptr addrspace(1) %qp1, align 16
  %k1 = load <4 x float>, ptr addrspace(1) %kp1, align 16
  %qp2 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx2
  %kp2 = getelementptr float, ptr addrspace(1) %qp2, i32 2048
  %q2 = load <4 x float>, ptr addrspace(1) %qp2, align 16
  %k2 = load <4 x float>, ptr addrspace(1) %kp2, align 16
  %qp3 = getelementptr <4 x float>, ptr addrspace(1) %x, i32 %idx3
  %kp3 = getelementptr float, ptr addrspace(1) %qp3, i32 2048
  %q3 = load <4 x float>, ptr addrspace(1) %qp3, align 16
  %k3 = load <4 x float>, ptr addrspace(1) %kp3, align 16

  %dpA = getelementptr float, ptr addrspace(1) %params, i32 %head
  %dpB = getelementptr float, ptr addrspace(1) %dpA, i32 16
  %bpA = getelementptr float, ptr addrspace(1) %dpA, i32 32
  %bpB = getelementptr float, ptr addrspace(1) %dpA, i32 48
  %dA = load float, ptr addrspace(1) %dpA, align 4
  %dB = load float, ptr addrspace(1) %dpB, align 4
  %betaA = load float, ptr addrspace(1) %bpA, align 4
  %betaB = load float, ptr addrspace(1) %bpB, align 4
  %dA0 = insertelement <4 x float> poison, float %dA, i32 0
  %decA = shufflevector <4 x float> %dA0, <4 x float> poison, <4 x i32> zeroinitializer
  %dB0 = insertelement <4 x float> poison, float %dB, i32 0
  %decB = shufflevector <4 x float> %dB0, <4 x float> poison, <4 x i32> zeroinitializer

  %viA = add i32 %rA, 4096
  %vpA = getelementptr float, ptr addrspace(1) %x, i32 %viA
  %vpB = getelementptr float, ptr addrspace(1) %vpA, i32 2048
  %vA = load float, ptr addrspace(1) %vpA, align 4
  %vB = load float, ptr addrspace(1) %vpB, align 4

  %rawA = call float @dot128_8(<4 x float> %sA_0, <4 x float> %sA_1, <4 x float> %sA_2, <4 x float> %sA_3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane, i1 true)
  %rawB = call float @dot128_8(<4 x float> %sB_0, <4 x float> %sB_1, <4 x float> %sB_2, <4 x float> %sB_3, <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3, i32 %lane, i1 true)
  %rA_0 = fmul <4 x float> %sA_0, %decA
  %rA_1 = fmul <4 x float> %sA_1, %decA
  %rA_2 = fmul <4 x float> %sA_2, %decA
  %rA_3 = fmul <4 x float> %sA_3, %decA
  %rB_0 = fmul <4 x float> %sB_0, %decB
  %rB_1 = fmul <4 x float> %sB_1, %decB
  %rB_2 = fmul <4 x float> %sB_2, %decB
  %rB_3 = fmul <4 x float> %sB_3, %decB
  %predA = fmul float %rawA, %dA
  %predB = fmul float %rawB, %dB
  %errA = fsub float %vA, %predA
  %errB = fsub float %vB, %predB
  %diffA = fmul float %errA, %betaA
  %diffB = fmul float %errB, %betaB
  %fA0 = insertelement <4 x float> poison, float %diffA, i32 0
  %fA = shufflevector <4 x float> %fA0, <4 x float> poison, <4 x i32> zeroinitializer
  %fB0 = insertelement <4 x float> poison, float %diffB, i32 0
  %fB = shufflevector <4 x float> %fB0, <4 x float> poison, <4 x i32> zeroinitializer
  %nA_0 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k0, <4 x float> %fA, <4 x float> %rA_0)
  %nB_0 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k0, <4 x float> %fB, <4 x float> %rB_0)
  %nA_1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k1, <4 x float> %fA, <4 x float> %rA_1)
  %nB_1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k1, <4 x float> %fB, <4 x float> %rB_1)
  %nA_2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k2, <4 x float> %fA, <4 x float> %rA_2)
  %nB_2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k2, <4 x float> %fB, <4 x float> %rB_2)
  %nA_3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k3, <4 x float> %fA, <4 x float> %rA_3)
  %nB_3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %k3, <4 x float> %fB, <4 x float> %rB_3)
  %scA = call float @dot128_8(<4 x float> %nA_0, <4 x float> %nA_1, <4 x float> %nA_2, <4 x float> %nA_3, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, i32 %lane, i1 true)
  %scB = call float @dot128_8(<4 x float> %nB_0, <4 x float> %nB_1, <4 x float> %nB_2, <4 x float> %nB_3, <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3, i32 %lane, i1 true)

  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dstA = getelementptr float, ptr addrspace(1) %y, i32 %rA
  %dstB = getelementptr float, ptr addrspace(1) %dstA, i32 2048
  store float %scA, ptr addrspace(1) %dstA, align 4
  store float %scB, ptr addrspace(1) %dstB, align 4
  br label %advance

advance:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %steps, label %done, !llvm.loop !9682

done:
  store <4 x float> %nA_0, ptr addrspace(1) %spA_0, align 16
  store <4 x float> %nA_1, ptr addrspace(1) %spA_1, align 16
  store <4 x float> %nA_2, ptr addrspace(1) %spA_2, align 16
  store <4 x float> %nA_3, ptr addrspace(1) %spA_3, align 16
  store <4 x float> %nB_0, ptr addrspace(1) %spB_0, align 16
  store <4 x float> %nB_1, ptr addrspace(1) %spB_1, align 16
  store <4 x float> %nB_2, ptr addrspace(1) %spB_2, align 16
  store <4 x float> %nB_3, ptr addrspace(1) %spB_3, align 16
  ret void
}

; Four waves share a window of four tokens. Each wave loads one token's
; Q/K head and 16 values from each of the paired V heads. The state stays
; in registers. Alternate LDS slots so a single barrier publishes this
; window and retires all reads from the preceding one.
; Q/K occupy 2 * 256 float4, followed by 2 * 128 scalar values.
@gdn_window = internal addrspace(3) global [576 x <4 x float>] undef, align 16
!9690 = distinct !{!9690, !9691}
!9691 = !{!"llvm.loop.unroll.full"}
!9692 = distinct !{!9692, !9693}
!9693 = !{!"llvm.loop.unroll.disable"}

define amdgpu_kernel void @delta8_lds(ptr addrspace(1) %state, ptr addrspace(1) noalias readonly %inputs, ptr addrspace(1) noalias writeonly %outputs, i32 %reset, ptr addrspace(1) noalias readonly %coeffs, i32 %tokens) "amdgpu-flat-work-group-size"="128,128" {
entry:
  %wg = call i32 @llvm.amdgcn.workgroup.id.x()
  %local = call i32 @llvm.amdgcn.workitem.id.x()
  %tid = and i32 %local, 31
  %sub = lshr i32 %local, 5
  %base = mul i32 %wg, 4
  %wave = add i32 %base, %sub
  %rbA = shl i32 %wave, 2
  %head = lshr i32 %wave, 5
  %rid = lshr i32 %tid, 3
  %lane = and i32 %tid, 7
  %rA = add i32 %rbA, %rid
  %rB = add i32 %rA, 2048

  %off = shl i32 %head, 5

  %sBaseA = shl i32 %rA, 5
  %cA = add i32 %sBaseA, %lane
  %spA_0 = getelementptr <4 x float>, ptr addrspace(1) %state, i32 %cA
  %spA_1 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 8
  %spA_2 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 16
  %spA_3 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 24
  %spB_0 = getelementptr <4 x float>, ptr addrspace(1) %spA_0, i32 65536
  %spB_1 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 8
  %spB_2 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 16
  %spB_3 = getelementptr <4 x float>, ptr addrspace(1) %spB_0, i32 24

  %gi = add i32 %off, %tid
  %vbase = shl i32 %wg, 4
  %vr = and i32 %tid, 15
  %vh = and i32 %tid, 16
  %vhalf = shl i32 %vh, 7
  %vrow = add i32 %vbase, %vr
  %vi = add i32 %vrow, %vhalf
  %vix = add i32 %vi, 4096
  %vrid = lshr i32 %local, 3

  ; Prologue: load first 4-token window (t=0..3) into LDS slot 0.
  %go0 = mul i32 %sub, 3072
  %gix0 = add i32 %go0, %gi
  %gqp0 = getelementptr <4 x float>, ptr addrspace(1) %inputs, i32 %gix0
  %gkp0 = getelementptr <4 x float>, ptr addrspace(1) %gqp0, i32 512
  %gq0 = load <4 x float>, ptr addrspace(1) %gqp0, align 16
  %gk0 = load <4 x float>, ptr addrspace(1) %gkp0, align 16
  %vgo0 = mul i32 %sub, 12288
  %vindex0 = add i32 %vgo0, %vix
  %vgp0 = getelementptr float, ptr addrspace(1) %inputs, i32 %vindex0
  %vg0 = load float, ptr addrspace(1) %vgp0, align 4
  %lqp0 = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %local
  %lkp0 = getelementptr <4 x float>, ptr addrspace(3) %lqp0, i32 128
  store <4 x float> %gq0, ptr addrspace(3) %lqp0, align 16
  store <4 x float> %gk0, ptr addrspace(3) %lkp0, align 16
  %vlid0 = add i32 %local, 2048
  %vlp0 = getelementptr float, ptr addrspace(3) @gdn_window, i32 %vlid0
  store float %vg0, ptr addrspace(3) %vlp0, align 4

  %zero = icmp ne i32 %reset, 0
  br i1 %zero, label %sync_init, label %history

history:
  %iA_0 = load <4 x float>, ptr addrspace(1) %spA_0, align 16
  %iA_1 = load <4 x float>, ptr addrspace(1) %spA_1, align 16
  %iA_2 = load <4 x float>, ptr addrspace(1) %spA_2, align 16
  %iA_3 = load <4 x float>, ptr addrspace(1) %spA_3, align 16
  %iB_0 = load <4 x float>, ptr addrspace(1) %spB_0, align 16
  %iB_1 = load <4 x float>, ptr addrspace(1) %spB_1, align 16
  %iB_2 = load <4 x float>, ptr addrspace(1) %spB_2, align 16
  %iB_3 = load <4 x float>, ptr addrspace(1) %spB_3, align 16
  br label %sync_init

sync_init:
  %initA_0 = phi <4 x float> [zeroinitializer,%entry],[%iA_0,%history]
  %initA_1 = phi <4 x float> [zeroinitializer,%entry],[%iA_1,%history]
  %initA_2 = phi <4 x float> [zeroinitializer,%entry],[%iA_2,%history]
  %initA_3 = phi <4 x float> [zeroinitializer,%entry],[%iA_3,%history]
  %initB_0 = phi <4 x float> [zeroinitializer,%entry],[%iB_0,%history]
  %initB_1 = phi <4 x float> [zeroinitializer,%entry],[%iB_1,%history]
  %initB_2 = phi <4 x float> [zeroinitializer,%entry],[%iB_2,%history]
  %initB_3 = phi <4 x float> [zeroinitializer,%entry],[%iB_3,%history]
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %steps

steps:
  %t = phi i32 [0,%sync_init],[%next,%stage_next]
  %startA_0 = phi <4 x float> [%initA_0,%sync_init],[%nA_0,%stage_next]
  %startA_1 = phi <4 x float> [%initA_1,%sync_init],[%nA_1,%stage_next]
  %startA_2 = phi <4 x float> [%initA_2,%sync_init],[%nA_2,%stage_next]
  %startA_3 = phi <4 x float> [%initA_3,%sync_init],[%nA_3,%stage_next]
  %startB_0 = phi <4 x float> [%initB_0,%sync_init],[%nB_0,%stage_next]
  %startB_1 = phi <4 x float> [%initB_1,%sync_init],[%nB_1,%stage_next]
  %startB_2 = phi <4 x float> [%initB_2,%sync_init],[%nB_2,%stage_next]
  %startB_3 = phi <4 x float> [%initB_3,%sync_init],[%nB_3,%stage_next]

  %slot = and i32 %t, 4
  %buf = mul i32 %slot, 64
  %vbuf = mul i32 %slot, 32
  %vboff = add i32 %vbuf, %vrid

  ; Prefetch next 4-token window from global memory while computing current window.
  %next = add i32 %t, 4
  %more = icmp ult i32 %next, %tokens
  br i1 %more, label %prefetch, label %token_enter

prefetch:
  %gt = add i32 %next, %sub
  %go = mul i32 %gt, 3072
  %gix = add i32 %go, %gi
  %gqp = getelementptr <4 x float>, ptr addrspace(1) %inputs, i32 %gix
  %gkp = getelementptr <4 x float>, ptr addrspace(1) %gqp, i32 512
  %gqP = load <4 x float>, ptr addrspace(1) %gqp, align 16
  %gkP = load <4 x float>, ptr addrspace(1) %gkp, align 16
  %vgo = mul i32 %gt, 12288
  %vindex = add i32 %vgo, %vix
  %vgp = getelementptr float, ptr addrspace(1) %inputs, i32 %vindex
  %vgP = load float, ptr addrspace(1) %vgp, align 4
  br label %token_enter

token_enter:
  %gqNext = phi <4 x float> [zeroinitializer,%steps],[%gqP,%prefetch]
  %gkNext = phi <4 x float> [zeroinitializer,%steps],[%gkP,%prefetch]
  %vgNext = phi float [0.0,%steps],[%vgP,%prefetch]
  br label %token

token:
  %j = phi i32 [0,%token_enter],[%inc,%advance]
  %sA_0 = phi <4 x float> [%startA_0,%token_enter],[%nA_0,%advance]
  %sA_1 = phi <4 x float> [%startA_1,%token_enter],[%nA_1,%advance]
  %sA_2 = phi <4 x float> [%startA_2,%token_enter],[%nA_2,%advance]
  %sA_3 = phi <4 x float> [%startA_3,%token_enter],[%nA_3,%advance]
  %sB_0 = phi <4 x float> [%startB_0,%token_enter],[%nB_0,%advance]
  %sB_1 = phi <4 x float> [%startB_1,%token_enter],[%nB_1,%advance]
  %sB_2 = phi <4 x float> [%startB_2,%token_enter],[%nB_2,%advance]
  %sB_3 = phi <4 x float> [%startB_3,%token_enter],[%nB_3,%advance]
  ; Each eight-lane subgroup owns the same pair of state rows across windows.
  %tt = add i32 %t, %j
  %row = mul i32 %j, 32
  %qslot = add i32 %buf, %row
  %vslot = add i32 %vboff, %row
  %t64 = zext i32 %tt to i64
  %yo = shl i64 %t64, 12
  %po = shl i32 %tt, 6
  %y = getelementptr float, ptr addrspace(1) %outputs, i64 %yo
  %params = getelementptr float, ptr addrspace(1) %coeffs, i32 %po

  %lp = add i32 %qslot, %lane
  %lix0 = add i32 %lp, 0
  %qp0 = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %lix0
  %kp0 = getelementptr <4 x float>, ptr addrspace(3) %qp0, i32 128
  %q0 = load <4 x float>, ptr addrspace(3) %qp0, align 16
  %k0 = load <4 x float>, ptr addrspace(3) %kp0, align 16
  %lix1 = add i32 %lp, 8
  %qp1 = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %lix1
  %kp1 = getelementptr <4 x float>, ptr addrspace(3) %qp1, i32 128
  %q1 = load <4 x float>, ptr addrspace(3) %qp1, align 16
  %k1 = load <4 x float>, ptr addrspace(3) %kp1, align 16
  %lix2 = add i32 %lp, 16
  %qp2 = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %lix2
  %kp2 = getelementptr <4 x float>, ptr addrspace(3) %qp2, i32 128
  %q2 = load <4 x float>, ptr addrspace(3) %qp2, align 16
  %k2 = load <4 x float>, ptr addrspace(3) %kp2, align 16
  %lix3 = add i32 %lp, 24
  %qp3 = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %lix3
  %kp3 = getelementptr <4 x float>, ptr addrspace(3) %qp3, i32 128
  %q3 = load <4 x float>, ptr addrspace(3) %qp3, align 16
  %k3 = load <4 x float>, ptr addrspace(3) %kp3, align 16
  %dpA = getelementptr float, ptr addrspace(1) %params, i32 %head
  %dpB = getelementptr float, ptr addrspace(1) %dpA, i32 16
  %bpA = getelementptr float, ptr addrspace(1) %dpA, i32 32
  %bpB = getelementptr float, ptr addrspace(1) %dpA, i32 48
  %dA = load float, ptr addrspace(1) %dpA, align 4
  %dB = load float, ptr addrspace(1) %dpB, align 4
  %betaA = load float, ptr addrspace(1) %bpA, align 4
  %betaB = load float, ptr addrspace(1) %bpB, align 4
  %dA0 = insertelement <4 x float> poison, float %dA, i32 0
  %decA = shufflevector <4 x float> %dA0, <4 x float> poison, <4 x i32> zeroinitializer
  %dB0 = insertelement <4 x float> poison, float %dB, i32 0
  %decB = shufflevector <4 x float> %dB0, <4 x float> poison, <4 x i32> zeroinitializer

  %via0 = add i32 %vslot, 2048
  %vpa0 = getelementptr float, ptr addrspace(3) @gdn_window, i32 %via0
  %vpb0 = getelementptr float, ptr addrspace(3) %vpa0, i32 16
  %vA = load float, ptr addrspace(3) %vpa0, align 4
  %vB = load float, ptr addrspace(3) %vpb0, align 4
  %stepA = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %sA_0, <4 x float> %sA_1, <4 x float> %sA_2, <4 x float> %sA_3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %dA, <4 x float> %decA, float %betaA, float %vA, i32 %lane)
  %nA_0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 0
  %nA_1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 1
  %nA_2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 2
  %nA_3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 3
  %scA = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepA, 4
  %stepB = call {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} @delta_step_row(
    <4 x float> %sB_0, <4 x float> %sB_1, <4 x float> %sB_2, <4 x float> %sB_3,
    <4 x float> %q0, <4 x float> %q1, <4 x float> %q2, <4 x float> %q3,
    <4 x float> %k0, <4 x float> %k1, <4 x float> %k2, <4 x float> %k3,
    float %dB, <4 x float> %decB, float %betaB, float %vB, i32 %lane)
  %nB_0 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 0
  %nB_1 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 1
  %nB_2 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 2
  %nB_3 = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 3
  %scB = extractvalue {<4 x float>, <4 x float>, <4 x float>, <4 x float>, float} %stepB, 4
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %write, label %advance
write:
  %dstA = getelementptr float, ptr addrspace(1) %y, i32 %rA
  %dstB = getelementptr float, ptr addrspace(1) %dstA, i32 2048
  store float %scA, ptr addrspace(1) %dstA, align 4
  store float %scB, ptr addrspace(1) %dstB, align 4
  br label %advance

advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 4
  br i1 %again, label %token, label %window_end, !llvm.loop !9690

window_end:
  br i1 %more, label %stage_next, label %done

stage_next:
  %nextSlot = and i32 %next, 4
  %nextBuf = mul i32 %nextSlot, 64
  %li = add i32 %nextBuf, %local
  %lqp = getelementptr <4 x float>, ptr addrspace(3) @gdn_window, i32 %li
  %lkp = getelementptr <4 x float>, ptr addrspace(3) %lqp, i32 128
  store <4 x float> %gqNext, ptr addrspace(3) %lqp, align 16
  store <4 x float> %gkNext, ptr addrspace(3) %lkp, align 16
  %nextVbuf = mul i32 %nextSlot, 32
  %vli = add i32 %nextVbuf, %local
  %vlid = add i32 %vli, 2048
  %vlp = getelementptr float, ptr addrspace(3) @gdn_window, i32 %vlid
  store float %vgNext, ptr addrspace(3) %vlp, align 4
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  call void asm sideeffect "", "~{memory}"()
  br label %steps, !llvm.loop !9692

done:
  store <4 x float> %nA_0, ptr addrspace(1) %spA_0, align 16
  store <4 x float> %nA_1, ptr addrspace(1) %spA_1, align 16
  store <4 x float> %nA_2, ptr addrspace(1) %spA_2, align 16
  store <4 x float> %nA_3, ptr addrspace(1) %spA_3, align 16
  store <4 x float> %nB_0, ptr addrspace(1) %spB_0, align 16
  store <4 x float> %nB_1, ptr addrspace(1) %spB_1, align 16
  store <4 x float> %nB_2, ptr addrspace(1) %spB_2, align 16
  store <4 x float> %nB_3, ptr addrspace(1) %spB_3, align 16
  ret void
}

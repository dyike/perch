; gfx1151 WMMA. A wave produces a 16-row x 16-position tile. Both half
; waves present identical operands and receive alternating rows of C.
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)

define amdgpu_kernel void @wmma_q8(ptr addrspace(1) %w, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %cols, i32 %stride, i32 %rows, i32 %pitch, i32 %n) #0 {
entry:
  %m = call i32 @llvm.amdgcn.workgroup.id.x()
  %b = call i32 @llvm.amdgcn.workgroup.id.y()
  %l = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = and i32 %l, 15
  %parity = lshr i32 %l, 4
  %mb = shl i32 %m, 4
  %tb = shl i32 %b, 4
  %r = add i32 %mb, %lane
  %t = add i32 %tb, %lane
  %rm = sub i32 %rows, 1
  %tm = sub i32 %n, 1
  %rr = call i32 @llvm.umin.i32(i32 %r, i32 %rm)
  %tt = call i32 @llvm.umin.i32(i32 %t, i32 %tm)
  %wi = mul i32 %rr, %stride
  %xi = mul i32 %tt, %pitch
  %wp = getelementptr i8, ptr addrspace(1) %w, i32 %wi
  %xp = getelementptr float, ptr addrspace(1) %x, i32 %xi
  %groups = lshr i32 %cols, 5
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %sum = phi <8 x float> [zeroinitializer,%entry],[%acc,%loop]
  %offset = mul i32 %i, 34
  %block = getelementptr i8, ptr addrspace(1) %wp, i32 %offset
  %d = load half, ptr addrspace(1) %block, align 2
  %f = insertelement <16 x half> poison, half %d, i32 0
  %scale = shufflevector <16 x half> %f, <16 x half> poison, <16 x i32> zeroinitializer
  %p0 = getelementptr i8, ptr addrspace(1) %block, i32 2
  %p1 = getelementptr i8, ptr addrspace(1) %block, i32 18
  %q0 = load <16 x i8>, ptr addrspace(1) %p0, align 2
  %q1 = load <16 x i8>, ptr addrspace(1) %p1, align 2
  %h0 = sitofp <16 x i8> %q0 to <16 x half>
  %h1 = sitofp <16 x i8> %q1 to <16 x half>
  %a0 = fmul <16 x half> %scale, %h0
  %a1 = fmul <16 x half> %scale, %h1
  %k = shl i32 %i, 5
  %x0 = getelementptr float, ptr addrspace(1) %xp, i32 %k
  %x1 = getelementptr float, ptr addrspace(1) %x0, i32 16
  %v0 = load <16 x float>, ptr addrspace(1) %x0, align 16
  %v1 = load <16 x float>, ptr addrspace(1) %x1, align 16
  %b0 = fptrunc <16 x float> %v0 to <16 x half>
  %b1 = fptrunc <16 x float> %v1 to <16 x half>
  %partial = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0, <16 x half> %b0, <8 x float> %sum)
  %acc = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1, <16 x half> %b1, <8 x float> %partial)
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %groups
  br i1 %more, label %loop, label %output, !llvm.loop !4
output:
  %valid = icmp ult i32 %t, %n
  %yi = mul i32 %t, %rows
  %first = add i32 %mb, %parity
  br label %save
save:
  %j = phi i32 [0,%output],[%inc,%advance]
  %pair = mul i32 %j, 2
  %row = add i32 %first, %pair
  %inside = icmp ult i32 %row, %rows
  %ok = and i1 %inside, %valid
  br i1 %ok, label %store, label %advance
store:
  %idx = add i32 %yi, %row
  %dst = getelementptr float, ptr addrspace(1) %y, i32 %idx
  %val = extractelement <8 x float> %acc, i32 %j
  store float %val, ptr addrspace(1) %dst
  br label %advance
advance:
  %inc = add i32 %j, 1
  %again = icmp ult i32 %inc, 8
  br i1 %again, label %save, label %done, !llvm.loop !0
done:
  ret void
}
!4 = distinct !{!4, !5}
!5 = !{!"llvm.loop.unroll.count", i32 2}

; PLE: one wave owns a token and one of four residual streams.
; As on the host, dot products accumulate in double before rounding to float.
define internal float @ple_reduce(double %v, i32 %lane) alwaysinline {
  %a = call double @peer64(double %v, i32 %lane, i32 16)
  %b = call double @peer64(double %a, i32 %lane, i32 8)
  %c = call double @peer64(double %b, i32 %lane, i32 4)
  %d = call double @peer64(double %c, i32 %lane, i32 2)
  %e = call double @peer64(double %d, i32 %lane, i32 1)
  %s = fptrunc double %e to float
  ret float %s
}

define internal float @ple_rms(ptr addrspace(1) %src, i32 %lane, i32 %width) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i32 [%lane,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%acc,%loop]
  %p = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v = load float, ptr addrspace(1) %p
  %x = fpext float %v to double
  %sq = fmul double %x, %x
  %acc = fadd double %sum, %sq
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, %width
  br i1 %more, label %loop, label %done, !llvm.loop !0
done:
  %s = call float @ple_reduce(double %acc, i32 %lane)
  %size = uitofp i32 %width to float
  %avg = fdiv float %s, %size
  %eps = fadd float %avg, 0x3EB0C6F7A0000000
  %wide = fpext float %eps to double
  %root = call double @llvm.sqrt.f64(double %wide)
  %inv = fdiv double 1.0, %root
  %scale = fptrunc double %inv to float
  ret float %scale
}

define amdgpu_kernel void @ple_gate(ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %res, ptr addrspace(1) %weights, ptr addrspace(1) %norm) #0 {
  call void @ple_gate_impl(ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %res, ptr addrspace(1) %weights, ptr addrspace(1) %norm, i32 2048)
  ret void
}

define amdgpu_kernel void @ple_gate_2560(ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %res, ptr addrspace(1) %weights, ptr addrspace(1) %norm) #0 {
  call void @ple_gate_impl(ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %res, ptr addrspace(1) %weights, ptr addrspace(1) %norm, i32 2560)
  ret void
}

define internal void @ple_gate_impl(ptr addrspace(1) %keys, ptr addrspace(1) %values, ptr addrspace(1) %res, ptr addrspace(1) %weights, ptr addrspace(1) %norm, i32 %width) alwaysinline {
entry:
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %token = lshr i32 %r, 2
  %stream = and i32 %r, 3
  %rb = mul i32 %r, %width
  %tb = mul i32 %token, %width
  %wb = mul i32 %stream, %width
  %k = getelementptr float, ptr addrspace(1) %keys, i32 %rb
  %q = getelementptr float, ptr addrspace(1) %res, i32 %rb
  %w = getelementptr float, ptr addrspace(1) %weights, i32 %wb
  %val = getelementptr float, ptr addrspace(1) %values, i32 %tb
  %dst = getelementptr float, ptr addrspace(1) %norm, i32 %rb
  %ks = call float @ple_rms(ptr addrspace(1) %k, i32 %lane, i32 %width)
  %qs = call float @ple_rms(ptr addrspace(1) %q, i32 %lane, i32 %width)
  br label %dot
dot:
  %i = phi i32 [%lane,%entry],[%next,%dot]
  %sum = phi double [0.0,%entry],[%acc,%dot]
  %kp = getelementptr float, ptr addrspace(1) %k, i32 %i
  %qp = getelementptr float, ptr addrspace(1) %q, i32 %i
  %wk = getelementptr float, ptr addrspace(1) %w, i32 %i
  %stride = mul i32 %width, 4
  %wq = getelementptr float, ptr addrspace(1) %wk, i32 %stride
  %ka = load float, ptr addrspace(1) %kp
  %qa = load float, ptr addrspace(1) %qp
  %kw = load float, ptr addrspace(1) %wk
  %qw = load float, ptr addrspace(1) %wq
  %kb = fmul float %ka, %ks
  %qb = fmul float %qa, %qs
  %kc = fmul float %kb, %kw
  %qc = fmul float %qb, %qw
  %kd = fpext float %kc to double
  %qd = fpext float %qc to double
  %prod = fmul double %kd, %qd
  %acc = fadd double %sum, %prod
  %next = add i32 %i, 32
  %more = icmp ult i32 %next, %width
  br i1 %more, label %dot, label %gate, !llvm.loop !0
gate:
  %s = call float @ple_reduce(double %acc, i32 %lane)
  %size = uitofp i32 %width to float
  %divisor = call float @llvm.sqrt.f32(float %size)
  %a = fdiv float %s, %divisor
  %mag = call float @llvm.fabs.f32(float %a)
  %clamp = call float @llvm.maxnum.f32(float %mag, float 0x3EB0C6F7A0000000)
  %root = call float @llvm.sqrt.f32(float %clamp)
  %neg = fneg float %root
  %lt = fcmp olt float %a, 0.0
  %sign = select i1 %lt, float %neg, float %root
  %zero = fcmp oeq float %a, 0.0
  %arg = select i1 %zero, float 0.0, float %sign
  %g = call float @sigmoid(float %arg)
  br label %apply
apply:
  %j = phi i32 [%lane,%gate],[%inc,%apply]
  %vp = getelementptr float, ptr addrspace(1) %val, i32 %j
  %gp = getelementptr float, ptr addrspace(1) %k, i32 %j
  %v = load float, ptr addrspace(1) %vp
  %gv = fmul float %g, %v
  store float %gv, ptr addrspace(1) %gp
  %inc = add i32 %j, 32
  %again = icmp ult i32 %inc, %width
  br i1 %again, label %apply, label %normalize, !llvm.loop !0
normalize:
  %gs = call float @ple_rms(ptr addrspace(1) %k, i32 %lane, i32 %width)
  %normOff = mul i32 %width, 8
  %conv = getelementptr float, ptr addrspace(1) %w, i32 %normOff
  br label %save
save:
  %h = phi i32 [%lane,%normalize],[%step,%save]
  %src = getelementptr float, ptr addrspace(1) %k, i32 %h
  %wp = getelementptr float, ptr addrspace(1) %conv, i32 %h
  %op = getelementptr float, ptr addrspace(1) %dst, i32 %h
  %raw = load float, ptr addrspace(1) %src
  %wc = load float, ptr addrspace(1) %wp
  %scaled = fmul float %raw, %gs
  %out = fmul float %scaled, %wc
  store float %out, ptr addrspace(1) %op
  %step = add i32 %h, 32
  %keep = icmp ult i32 %step, %width
  br i1 %keep, label %save, label %done, !llvm.loop !0
done:
  ret void
}

; Prefix the normalized batch with nine history rows. Four taps at
; offsets 0, 3, 6 and 9 are independent across time, with no in-place shift.
define amdgpu_kernel void @ple_conv(ptr addrspace(1) %history, ptr addrspace(1) %w, ptr addrspace(1) %gated, ptr addrspace(1) %res) #0 {
  call void @ple_conv_impl(ptr addrspace(1) %history, ptr addrspace(1) %w, ptr addrspace(1) %gated, ptr addrspace(1) %res, i32 2048)
  ret void
}

define amdgpu_kernel void @ple_conv_2560(ptr addrspace(1) %history, ptr addrspace(1) %w, ptr addrspace(1) %gated, ptr addrspace(1) %res) #0 {
  call void @ple_conv_impl(ptr addrspace(1) %history, ptr addrspace(1) %w, ptr addrspace(1) %gated, ptr addrspace(1) %res, i32 2560)
  ret void
}

define internal void @ple_conv_impl(ptr addrspace(1) %history, ptr addrspace(1) %w, ptr addrspace(1) %gated, ptr addrspace(1) %res, i32 %width) alwaysinline {
  %i = call i32 @feature()
  %stride = mul i32 %width, 4
  %channel = urem i32 %i, %stride
  %wp = getelementptr <4 x float>, ptr addrspace(1) %w, i32 %channel
  %ws = load <4 x float>, ptr addrspace(1) %wp
  %p0 = getelementptr float, ptr addrspace(1) %history, i32 %i
  %off1 = mul i32 %stride, 3
  %p1 = getelementptr float, ptr addrspace(1) %p0, i32 %off1
  %off2 = mul i32 %stride, 6
  %p2 = getelementptr float, ptr addrspace(1) %p0, i32 %off2
  %off3 = mul i32 %stride, 9
  %p3 = getelementptr float, ptr addrspace(1) %p0, i32 %off3
  %x0 = load float, ptr addrspace(1) %p0
  %x1 = load float, ptr addrspace(1) %p1
  %x2 = load float, ptr addrspace(1) %p2
  %x3 = load float, ptr addrspace(1) %p3
  %w0 = extractelement <4 x float> %ws, i32 0
  %w1 = extractelement <4 x float> %ws, i32 1
  %w2 = extractelement <4 x float> %ws, i32 2
  %w3 = extractelement <4 x float> %ws, i32 3
  %a = fmul float %x3, %w3
  %b = fmul float %x0, %w0
  %c = fmul float %x1, %w1
  %d = fmul float %x2, %w2
  %ab = fadd float %a, %b
  %abc = fadd float %ab, %c
  %z = fadd float %abc, %d
  %sig = call float @sigmoid(float %z)
  %act = fmul float %sig, %z
  %gp = getelementptr float, ptr addrspace(1) %gated, i32 %i
  %rp = getelementptr float, ptr addrspace(1) %res, i32 %i
  %g = load float, ptr addrspace(1) %gp
  %r = load float, ptr addrspace(1) %rp
  %delta = fadd float %g, %act
  %result = fadd float %r, %delta
  store float %result, ptr addrspace(1) %rp
  ret void
}

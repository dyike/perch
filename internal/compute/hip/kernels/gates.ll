; One wave transforms the 32 DeltaNet heads of one position.
declare double @__ocml_exp_f64(double)
declare double @__ocml_log1p_f64(double)
declare double @llvm.fabs.f64(double)
define amdgpu_kernel void @delta_gates(ptr addrspace(1) %ab, ptr addrspace(1) %a, ptr addrspace(1) %dt, ptr addrspace(1) %out, ptr addrspace(1) %inject, ptr addrspace(1) %coeff) #0 {
  %t = call i32 @llvm.amdgcn.workgroup.id.x()
  %h = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %t, 6
  %i = add i32 %base, %h
  %lo = getelementptr float, ptr addrspace(1) %ab, i32 %i
  %hi = getelementptr float, ptr addrspace(1) %lo, i32 32
  %ap = getelementptr float, ptr addrspace(1) %a, i32 %h
  %dp = getelementptr float, ptr addrspace(1) %dt, i32 %h
  %beta = load float, ptr addrspace(1) %lo
  %alpha = load float, ptr addrspace(1) %hi
  %av = load float, ptr addrspace(1) %ap
  %bias = load float, ptr addrspace(1) %dp
  %b = fpext float %beta to double
  %nb = fneg double %b
  %e = call double @__ocml_exp_f64(double %nb)
  %den = fadd double %e, 1.0
  %sig = fdiv double 1.0, %den
  %s = fptrunc double %sig to float
  %sum = fadd float %alpha, %bias
  %v = fpext float %sum to double
  %abs = call double @llvm.fabs.f64(double %v)
  %neg = fneg double %abs
  %ex = call double @__ocml_exp_f64(double %neg)
  %log = call double @__ocml_log1p_f64(double %ex)
  %pos = fcmp ogt double %v, 0.0
  %relu = select i1 %pos, double %v, double 0.0
  %softplus = fadd double %relu, %log
  %scale = fpext float %av to double
  %z = fmul double %scale, %softplus
  %decay = call double @__ocml_exp_f64(double %z)
  %d = fptrunc double %decay to float
  %dout = getelementptr float, ptr addrspace(1) %out, i32 %i
  %sout = getelementptr float, ptr addrspace(1) %dout, i32 32
  store float %d, ptr addrspace(1) %dout
  store float %s, ptr addrspace(1) %sout
  %active = icmp ult i32 %h, 4
  br i1 %active, label %scale4, label %done
scale4:
  %start = shl i32 %t, 2
  %idx = add i32 %start, %h
  %src = getelementptr float, ptr addrspace(1) %inject, i32 %idx
  %dst = getelementptr float, ptr addrspace(1) %coeff, i32 %idx
  %g = load float, ptr addrspace(1) %src
  %q = fmul float %g, -0.25
  %x = fpext float %q to double
  %gx = call double @__ocml_exp_f64(double %x)
  %gd = fadd double %gx, 1.0
  %gs = fdiv double 1.0, %gd
  %sf = fptrunc double %gs to float
  %c = fmul float %sf, 2.0
  store float %c, ptr addrspace(1) %dst
  br label %done
done:
  ret void
}

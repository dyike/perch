; Test-only filter. Descriptors contain a dense prefix followed by 0xffff.
; A descriptor belongs to (lo, hi] if slot lo exists and slot hi does not.
define internal void @filter_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i32 %lo, i32 %hi) alwaysinline {
  %tile = call i32 @llvm.amdgcn.workgroup.id.y()
  %cp = getelementptr i32, ptr addrspace(1) %table, i32 -1
  %count = load i32, ptr addrspace(1) %cp
  %valid = icmp ult i32 %tile, %count
  br i1 %valid, label %begin, label %skip
begin:
  %desc = getelementptr [35 x i64], ptr addrspace(1) %table, i32 %tile
  %slots = getelementptr i16, ptr addrspace(1) %desc, i32 8
  %lp = getelementptr i16, ptr addrspace(1) %slots, i32 %lo
  %l = load i16, ptr addrspace(1) %lp
  %empty = icmp eq i16 %l, -1
  br i1 %empty, label %skip, label %upper
upper:
  %last = icmp eq i32 %hi, 128
  br i1 %last, label %compute, label %check
check:
  %hp = getelementptr i16, ptr addrspace(1) %slots, i32 %hi
  %h = load i16, ptr addrspace(1) %hp
  %end = icmp eq i16 %h, -1
  br i1 %end, label %compute, label %skip
compute:
  call void @dispatch_pair(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 %five, i1 false, i1 true, i32 8)
  ret void
skip:
  ret void
}

define amdgpu_kernel void @profile_gate_12(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %lo, i32 %hi) #93 {
  call void @filter_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 false, i32 %lo, i32 %hi)
  ret void
}

define amdgpu_kernel void @profile_gate_13(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %lo, i32 %hi) #93 {
  call void @filter_gate(ptr addrspace(1) %table, ptr addrspace(1) %x, ptr addrspace(1) %y, i1 true, i32 %lo, i32 %hi)
  ret void
}

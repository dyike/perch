; Graph inputs: current ID, previous two IDs, absolute position, output ID.
; Both embedding tables use IQ4_NL, 18 bytes for each group of 32 values.
define internal float @iq4_value(ptr addrspace(1) %table, i64 %block, i32 %lane) alwaysinline {
  %offset = mul i64 %block, 18
  %p = getelementptr i8, ptr addrspace(1) %table, i64 %offset
  %s = call float @scale(ptr addrspace(1) %p, i32 0)
  %lo = and i32 %lane, 15
  %i = add i32 %lo, 2
  %b = call i32 @byte(ptr addrspace(1) %p, i32 %i)
  %top = lshr i32 %lane, 4
  %shift = shl i32 %top, 2
  %v = lshr i32 %b, %shift
  %idx = and i32 %v, 15
  %code = extractelement <16 x i8> <i8 -127,i8 -104,i8 -83,i8 -65,i8 -49,i8 -35,i8 -22,i8 -10,i8 1,i8 13,i8 25,i8 38,i8 53,i8 69,i8 89,i8 113>, i32 %idx
  %f = sitofp i8 %code to float
  %value = fmul float %s, %f
  ret float %value
}

define amdgpu_kernel void @decode_embedding(ptr addrspace(1) %control, ptr addrspace(1) %table, ptr addrspace(1) %res) #0 {
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %id = load i32, ptr addrspace(1) %control
  %base = shl i32 %id, 6
  %b = add i32 %base, %wave
  %block = zext i32 %b to i64
  %v = call float @iq4_value(ptr addrspace(1) %table, i64 %block, i32 %lane)
  %i = call i32 @feature()
  %p0 = getelementptr float, ptr addrspace(1) %res, i32 %i
  %p1 = getelementptr float, ptr addrspace(1) %p0, i32 2048
  %p2 = getelementptr float, ptr addrspace(1) %p1, i32 2048
  %p3 = getelementptr float, ptr addrspace(1) %p2, i32 2048
  store float %v, ptr addrspace(1) %p0
  store float %v, ptr addrspace(1) %p1
  store float %v, ptr addrspace(1) %p2
  store float %v, ptr addrspace(1) %p3
  ret void
}

; 16 hash heads, four IQ4 blocks each. The byte offset exceeds 32 bits.
define amdgpu_kernel void @decode_ple(ptr addrspace(1) %control, ptr addrspace(1) %params, ptr addrspace(1) %table, ptr addrspace(1) %out) #0 {
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ids = load <4 x i32>, ptr addrspace(1) %control, align 16
  %tokens = zext <4 x i32> %ids to <4 x i64>
  %mult = load <4 x i64>, ptr addrspace(1) %params, align 8
  %hashes = mul <4 x i64> %tokens, %mult
  %a = extractelement <4 x i64> %hashes, i32 0
  %b = extractelement <4 x i64> %hashes, i32 1
  %c = extractelement <4 x i64> %hashes, i32 2
  %short = xor i64 %a, %b
  %long = xor i64 %short, %c
  %last = icmp uge i32 %wave, 32
  %hash = select i1 %last, i64 %long, i64 %short
  %h = lshr i32 %wave, 2
  %index = add i32 %h, 4
  %mp = getelementptr i64, ptr addrspace(1) %params, i32 %index
  %op = getelementptr i64, ptr addrspace(1) %mp, i32 16
  %m = load i64, ptr addrspace(1) %mp
  %o = load i64, ptr addrspace(1) %op
  %r = urem i64 %hash, %m
  %row = add i64 %r, %o
  %base = shl i64 %row, 2
  %j = and i32 %wave, 3
  %sub = zext i32 %j to i64
  %block = add i64 %base, %sub
  %v = call float @iq4_value(ptr addrspace(1) %table, i64 %block, i32 %lane)
  %i = call i32 @feature()
  %dst = getelementptr float, ptr addrspace(1) %out, i32 %i
  store float %v, ptr addrspace(1) %dst
  ret void
}

; Each lane shifts one channel. The convolution has finished reading all taps.
define amdgpu_kernel void @decode_shift(ptr addrspace(1) %history) #0 {
entry:
  %i = call i32 @feature()
  br label %copy
copy:
  %off = phi i32 [%i,%entry],[%next,%copy]
  %next = add i32 %off, 8192
  %src = getelementptr float, ptr addrspace(1) %history, i32 %next
  %dst = getelementptr float, ptr addrspace(1) %history, i32 %off
  %v = load float, ptr addrspace(1) %src
  store float %v, ptr addrspace(1) %dst
  %more = icmp ult i32 %next, 73728
  br i1 %more, label %copy, label %done
done:
  ret void
}

define amdgpu_kernel void @decode_append(ptr addrspace(1) %control, ptr addrspace(1) %kv, ptr addrspace(1) %keys, ptr addrspace(1) %values) #0 {
  %i = call i32 @feature()
  %pp = getelementptr i32, ptr addrspace(1) %control, i32 3
  %pos = load i32, ptr addrspace(1) %pp
  %base = shl i32 %pos, 9
  %j = add i32 %base, %i
  %k = getelementptr float, ptr addrspace(1) %kv, i32 %i
  %v = getelementptr float, ptr addrspace(1) %k, i32 512
  %key = load float, ptr addrspace(1) %k
  %val = load float, ptr addrspace(1) %v
  %kp = getelementptr float, ptr addrspace(1) %keys, i32 %j
  %vp = getelementptr float, ptr addrspace(1) %values, i32 %j
  store float %key, ptr addrspace(1) %kp
  store float %val, ptr addrspace(1) %vp
  ret void
}

; Advance only after every attention layer has used the original position.
; Argmax writes the next input directly into the control block.
define amdgpu_kernel void @decode_advance(ptr addrspace(1) %control) #0 {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %leader = icmp eq i32 %lane, 0
  br i1 %leader, label %advance, label %end
advance:
  %old = load <4 x i32>, ptr addrspace(1) %control, align 16
  %p = getelementptr i32, ptr addrspace(1) %control, i32 4
  %next = load i32, ptr addrspace(1) %p
  %pos = extractelement <4 x i32> %old, i32 3
  %step = add i32 %pos, 1
  %shift = shufflevector <4 x i32> %old, <4 x i32> poison, <4 x i32> <i32 0,i32 0,i32 1,i32 3>
  %current = insertelement <4 x i32> %shift, i32 %next, i32 0
  %new = insertelement <4 x i32> %current, i32 %step, i32 3
  store <4 x i32> %new, ptr addrspace(1) %control, align 16
  br label %end
end:
  ret void
}

; One wave per IQ4_NL block. The trunk starts from four identical streams.
; PLE and the draft projection consume only one copy of each vector.
define amdgpu_kernel void @prefill_iq4(ptr addrspace(1) %packed, ptr addrspace(1) %out, i32 %streams) #0 {
  %wave = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %block = zext i32 %wave to i64
  %v = call float @iq4_value(ptr addrspace(1) %packed, i64 %block, i32 %lane)
  %row = lshr i32 %wave, 6
  %stride = shl i32 %streams, 11
  %base = mul i32 %row, %stride
  %sub = and i32 %wave, 63
  %col = shl i32 %sub, 5
  %i = add i32 %col, %lane
  %idx = add i32 %base, %i
  %p = getelementptr float, ptr addrspace(1) %out, i32 %idx
  store float %v, ptr addrspace(1) %p
  %four = icmp eq i32 %streams, 4
  br i1 %four, label %repeat, label %done
repeat:
  %p1 = getelementptr float, ptr addrspace(1) %p, i32 2048
  %p2 = getelementptr float, ptr addrspace(1) %p, i32 4096
  %p3 = getelementptr float, ptr addrspace(1) %p, i32 6144
  store float %v, ptr addrspace(1) %p1
  store float %v, ptr addrspace(1) %p2
  store float %v, ptr addrspace(1) %p3
  br label %done
done:
  ret void
}

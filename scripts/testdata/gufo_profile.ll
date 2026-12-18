; Linux x86-64 HIP launch ABI. Only used inside the Gufo benchmark container.
declare ptr @dlsym(ptr, ptr)
declare i32 @hipStreamIsCapturing(ptr, ptr)
declare i32 @hipEventCreate(ptr)
declare i32 @hipEventRecord(ptr,ptr)
declare i32 @hipEventElapsedTime(ptr,ptr,ptr)
declare ptr @hipKernelNameRefByPtr(ptr,ptr)
declare i32 @dprintf(i32,ptr,...)
@launch = private constant [16 x i8] c"hipLaunchKernel\00"
@sync = private constant [21 x i8] c"hipStreamSynchronize\00"
@fmt = private constant [22 x i8] c"GPU,%p,%u,%u,%.6f,%s\0A\00"
@end = private constant [11 x i8] c"ENDGPU,%u\0A\00"
%event = type {ptr,ptr,ptr,ptr,i32,i32}
@events = internal thread_local global [16384 x %event] zeroinitializer
@count = internal thread_local global i32 0

define i32 @hipLaunchKernel(ptr %fn,i64 %grid,i32 %gz,i64 %block,i32 %bz,ptr %args,i64 %lds,ptr %stream) {
  %real = call ptr @dlsym(ptr inttoptr(i64 -1 to ptr),ptr @launch)
  %status = alloca i32
  store i32 1, ptr %status
  %rc = call i32 @hipStreamIsCapturing(ptr %stream,ptr %status)
  %cap = load i32,ptr %status
  %free = icmp eq i32 %cap,0
  %n = load i32,ptr @count
  %room = icmp ult i32 %n,16384
  %ok = and i1 %free,%room
  br i1 %ok,label %record,label %skip
skip:
  %r0 = call i32 %real(ptr %fn,i64 %grid,i32 %gz,i64 %block,i32 %bz,ptr %args,i64 %lds,ptr %stream)
  ret i32 %r0
record:
  %e = getelementptr [16384 x %event],ptr @events,i32 0,i32 %n
  %b = getelementptr %event,ptr %e,i32 0,i32 1
  %old = load ptr,ptr %e
  %new = icmp eq ptr %old,null
  br i1 %new,label %init,label %run
init:
  call i32 @hipEventCreate(ptr %e)
  call i32 @hipEventCreate(ptr %b)
  br label %run
run:
  %s = load ptr,ptr %e
  %t = load ptr,ptr %b
  call i32 @hipEventRecord(ptr %s,ptr %stream)
  %r = call i32 %real(ptr %fn,i64 %grid,i32 %gz,i64 %block,i32 %bz,ptr %args,i64 %lds,ptr %stream)
  call i32 @hipEventRecord(ptr %t,ptr %stream)
  %f = getelementptr %event,ptr %e,i32 0,i32 2
  %q = getelementptr %event,ptr %e,i32 0,i32 3
  %g = getelementptr %event,ptr %e,i32 0,i32 4
  store ptr %fn,ptr %f
  store ptr %stream,ptr %q
  store i64 %grid,ptr %g
  %next = add i32 %n,1
  store i32 %next,ptr @count
  ret i32 %r
}

define i32 @hipStreamSynchronize(ptr %stream) {
entry:
  %real = call ptr @dlsym(ptr inttoptr(i64 -1 to ptr),ptr @sync)
  %r = call i32 %real(ptr %stream)
  %ms = alloca float
  %n = load i32,ptr @count
  %empty = icmp eq i32 %n,0
  br i1 %empty,label %done,label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%loop]
  %e = getelementptr [16384 x %event],ptr @events,i32 0,i32 %i
  %b = getelementptr %event,ptr %e,i32 0,i32 1
  %f = getelementptr %event,ptr %e,i32 0,i32 2
  %q = getelementptr %event,ptr %e,i32 0,i32 3
  %g = getelementptr %event,ptr %e,i32 0,i32 4
  %h = getelementptr %event,ptr %e,i32 0,i32 5
  %s = load ptr,ptr %e
  %t = load ptr,ptr %b
  %fn = load ptr,ptr %f
  %queue = load ptr,ptr %q
  %x = load i32,ptr %g
  %y = load i32,ptr %h
  %name = call ptr @hipKernelNameRefByPtr(ptr %fn,ptr %queue)
  %rc = call i32 @hipEventElapsedTime(ptr %ms,ptr %s,ptr %t)
  %v = load float,ptr %ms
  %d = fpext float %v to double
  %ok = icmp eq i32 %rc,0
  %time = select i1 %ok,double %d,double -1.0
  call i32(i32,ptr,...) @dprintf(i32 2,ptr @fmt,ptr %queue,i32 %x,i32 %y,double %time,ptr %name)
  %next = add i32 %i,1
  %more = icmp ult i32 %next,%n
  br i1 %more,label %loop,label %end
end:
  call i32(i32,ptr,...) @dprintf(i32 2,ptr @end,i32 %n)
  store i32 0,ptr @count
  br label %done
done:
  ret i32 %r
}

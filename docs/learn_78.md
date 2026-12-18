# 78. 用 AMD 矩阵指令加速长输入 Prefill

固定第 77 步的 512 Token 分块，4K 输入耗时从 2402.527 ms 降到 1934.725 ms。这里的 Prefill 指处理输入直到选出第一个输出 Token，和后续逐字生成的 Decode 分开计时。

## 一次处理两个位置

参考 Gufo v0.43.0 的 `src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp`，在 [flash_prefill.ll](../internal/compute/hip/kernels/flash_prefill.ll) 中用 WMMA（AMD 波前协作矩阵乘加指令）计算注意力。一个波前有 32 个并行线程，两个相邻位置各有 8 个查询头共享同一组键和值，正好凑齐矩阵的 16 行。

每次读 16 个历史位置，先计算查询和键的相似度，屏蔽未来位置和稀疏索引未选中的完整块，再按权重累加值。每块更新最大值时同步缩放此前的权重和与累积输出，最后统一归一化。这样无需写出整张注意力分数表。矩阵输入用 FP16，累加、归一化及持久 KV 缓存保留 FP32。

[Go 调度](../internal/compute/hip/prefill.go)只在混合精度、允许配对、当前块至少 64 个且长度为偶数、含当前块的历史长度为 256 到 4096 且对齐 16 时启用。其他长度沿用原路径。另在 [router.ll](../internal/compute/hip/kernels/router.ll) 中让 2048 列 BF16 投影一次计算 4 个输出行和 4 个位置，复用输入与权重。下表包含两项改动的合计收益。

## 同进程交替实测

Radeon 8060S（gfx1151），Qwen4-35B-A3B UD-Q4_K_XL。复用同一份常驻权重，每轮清空前缀缓存，交替先后顺序。输入由同一段 256 Token 英文重复构成。每档预热时对比前 8 个生成 ID，正式轮对比首个 ID，全部一致。256 取 7 轮中位数，其余取 3 轮。[逐轮数据](learn_78.csv)中 optimized=0 为原路径，1 为新路径。

| 输入 Token | 原耗时 ms | 新耗时 ms | 耗时减少 |
|---:|---:|---:|---:|
|256|146.663|139.636|4.79%|
|512|253.175|234.387|7.42%|
|1024|510.082|465.459|8.75%|
|2048|1104.571|951.793|13.83%|
|4096|2402.527|1934.725|19.47%|

[第 76 步](learn_76.md)同机 Gufo 0.43.0 的 4K 服务端 prompt_ms 为 1235.595 ms，本次 Perch 仍多用 699.130 ms。两边计时边界略有不同，本轮未重跑 Gufo。

## 复现

在 HIP 环境中依次执行，避免并发争用 GPU。

```bash
./scripts/test-prefill --wmma
./scripts/profile-attention
./scripts/test-mixed
./scripts/test-context
./scripts/test-batch
```

[注意力测试](../internal/compute/hip/attention_bench_test.go)用固定随机输入，覆盖因果屏蔽、稀疏选择和开头整块不可见。已有 3584 个位置再输入 512 个时，连续 10 次注意力计算从 68.742 ms 降至 20.825 ms。所有样例相对 FP32 的最大相对 L2 误差（差值向量长度除以参考向量长度）为 0.00030176。混合精度并非逐位等价，单组提示的生成一致性不能保证任意输入都一致。

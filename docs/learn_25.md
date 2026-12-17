# 25. 在 GPU 内连续更新 DeltaNet 状态

[第 24 步](learn_24.md)显示，预填充的循环层占约 19%。能否让模型按时间顺序更新状态，同时减少读写和提交次数？

## 对照 Gufo 的时间循环

同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp` 里，`GdnPrefillKernel` 把独立的状态行交给不同线程，沿时间推进。Perch 复用原来一组 32 个线程负责一行的布局。每个线程保留 4 个浮点数，合起来是一行 128 项。寄存器是线程执行时存放这些局部值的高速存储。

[Recurrent](../internal/compute/hip/packed.go) 两端仍用批量矩阵乘法。中间有四次 [GPU 内核](../internal/compute/hip/kernels/quant.ll) 调用。

1. `causal_conv` 对每个通道依次读取当前批的输入，保留最近三个原始值，结束后才写回卷积历史。
2. `normalize_head` 对查询和键做归一化。不同位置可以并行，第二个网格维度选择位置。
3. `delta` 每行只在批首读取一次状态，新会话从零开始。每一步先衰减旧状态，再计算预测误差并修正状态。每个位置都写出当前结果，只有最后一步写回整行状态。
4. `normalize_head` 对输出归一化并应用门控。每个位置的输出宽 4096，门控位于宽 12288 的输入行末，索引要分别计算。

批大小为 8 时，原来每层的这部分需要 8 × 4 次启动，现在只需 4 次。输入 32 个位置、30 个循环层，共减少 3360 次启动。两端矩阵乘法和主机同步次数不变。解码只有一个位置，两条路径都执行 4 次。

## 复现与验证

```sh
./scripts/profile-stages
./scripts/test-qwen4 -compare-transfers=false -compare-state -runs 5 \
  -prompt "When the sun came up over the hills we could see the river from our house and the old bridge that led to the town on the other side of the water"
```

`-compare-state` 只改变循环层内部的提交方式。带 `-step` 的路径逐位置提交，其他路径整批提交，二者使用相同的批量投影和同一版本的内核。`-compare-prefill` 则对照整个模型逐位置执行的方式。[测试](../internal/model/qwen4/gpu_test.go)比较分批和逐位置执行的最后一个隐藏向量，以及再推进一个位置的结果，还覆盖图重放和临时专家映射。

[分项结果](learn_25_profile.csv)中，4 GiB 专家缓存下预填充的循环层耗时中位数从 70.87 ms 降到 57.95 ms，减少 18.2%。这是三轮调用的主机计时，包含两端投影和等待。整个预填充从 387.38 ms 降到 373.13 ms，减少 3.7%。由于两端投影、专家和其他层仍占大部分时间，启动次数的降幅不能直接换算成端到端加速。

## 与 Gufo 的差距

关闭分项计时后，使用同一份 Qwen4-35B-A3B UD-Q4_K_XL 权重，输入 32 个 token，生成 16 个。每条路径预热一次，正式测五轮。[原始记录](learn_25.csv)含无缓存对照。下表取各列中位数，Perch 启用 4 GiB 缓存。

| 路径 | 预填充 ms | 首段延迟 ms | 解码 ms | 解码 token/s | 总耗时 ms |
|---|---:|---:|---:|---:|---:|
| Gufo | 70.08 | 77.71 | 305.03 | 49.18 | 382.61 |
| Perch 逐位置更新 | 385.17 | 385.17 | 526.08 | 28.51 | 910.63 |
| Perch 批量更新 | 374.71 | 374.71 | 524.33 | 28.61 | 899.83 |

本轮两边生成文本相同，Perch 各路径输出 ID 一致。预填充耗时下降 2.7%，仍为 Gufo 的 5.35 倍。解码速度变化不到 1%。Gufo 服务开启多 token 预测，接受了 10 个候选中的 2 个。此处按[第 22 步](learn_22.md)的服务端与进程内口径比较。后续仍要优先处理专家权重访问和频繁的主机交互。

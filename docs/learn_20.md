# 20. 在 8060S 上减少同步，把 DeltaNet 的计算接起来

## 同一块物理内存，为什么还要等？

第 19 步已经让投影内核快了许多，但主机仍要为每个小向量调用 HIP 拷贝函数。8060S 和 CPU 共享物理内存，消除一次拷贝调用仍能减少提交和等待。关键是弄清楚哪一方正在使用这段内存，什么时候另一方才能读写。

本轮用本地 Gufo 的同一份 Qwen4-35B-A3B UD-Q4_K_XL，输入 `Hello`，生成 16 个 token。使用 4 GiB 专家缓存时，Perch 从 23.74 提升到 31.79 token/s，约快 34%。关闭缓存时从 17.03 提升到 20.82 token/s。

## 复现

在仓库根目录运行，模型、ROCm 环境和本地服务见[第 17 篇](learn_17.md)。

```sh
PERCH_PROFILE=1 ./scripts/test-qwen4
./scripts/test-qwen4 -tokens 7
```

[测试脚本](../scripts/test-qwen4)自动重建 GPU 机器码，执行真实权重测试，运行[生成基准](../cmd/qwen4bench/main.go)并保存到 `build/bench/`。这次 `delta` 内核增加了一个参数，需要重新构建。只想跑 Perch 时加 `-gufo=false`。默认开启 `-compare-transfers`，加 `-compare-transfers=false` 可以只测最新实现。分项计时仍固定用 16 个 token 和 4 GiB 缓存。

| 长度 | Perch 专家缓存 | 拷贝 `-copy` | 映射 `-mapped` | 映射加 GPU 循环层 | Gufo |
|---|---|---:|---:|---:|---:|
| 16 | 关闭 | 17.03 | 19.11 | 20.82 | 60.23 |
| 16 | 4 GiB | 23.74 | 27.73 | 31.79 | 60.23 |
| 7 | 关闭 | 17.63 | 19.38 | 20.60 | 62.66 |
| 7 | 4 GiB | 23.66 | 27.67 | 32.15 | 62.66 |

单位是解码 token/s，每组预热一次再测三次，取中位数。本次实验中 `Perch` 和 `Perch-cache` 对应本篇最终实现（第 21 步后请读 `Perch-logits` 和 `Perch-cache-logits`），后者缓存专家权重。同一长度的 Gufo 只测一组，沿用服务的 MTP 推测解码。Perch 逐个生成，仍有主机计算。16 个 token 的缓存组首个 token 耗时从 49.96 降到 33.18 毫秒，整段从 681.71 降到 505.01 毫秒。反复使用相同输入时专家权重全部命中，不能直接当作新对话的速度。

## 第一步，给输入输出划一块共用区

[mapped.go](../internal/compute/hip/mapped.go) 通过 purego 调用本机 ROCm 的 `hipHostMalloc` 和 `hipHostGetDevicePointer`，分别拿到主机和 GPU 能使用的地址。两边的地址不必相等。模型权重、卷积历史和循环状态仍由 GPU 管理。Go 仍会在自己的切片和映射区之间复制数值。

先试了保持一致性的主机内存，单轮约从 45.0 降到 44.5 毫秒/token，复测收益很小。仅映射输入、单独创建流、主动轮询也做了试验，最后选用本机 HIP 头文件 `hip_runtime_api.h` 定义的 `hipHostMallocNonCoherent` 和默认流。这里的“非一致性”表示双方按同步点交接数据，不能假定另一方随时能看到刚写的内容。

- Go 写入输入，GPU 按提交顺序读取。主机在 `hipStreamSynchronize` 成功后才读结果或复用缓冲区。
- 之前每次上传专家地址表都会经过 HIP。直接写入共用区后，上一组可能仍在读地址，给 gate、up、down 三次投影各留一张表，每张 8 个地址。
- [分项计时](../internal/model/qwen4/profile_test.go)中，同一轮预热后平均每个 token 从 42.80 降到 36.54 毫秒。这是包含首个 token 的同步调用测量，和表里的解码速度口径不同。

## 第二步，把 30 层中的中间值留在 GPU

对照同级 Gufo 的 `src/families/qwen/qwen4exp_model/reference.cpp` 和 `weights.cpp`，从 [recurrent](../internal/model/qwen4/model.go) 跟到 [HIP 后端](../internal/compute/hip/packed.go) 和 [GPU 内核](../internal/compute/hip/kernels/quant.ll)。

1. Go 侧保留 32 个头的衰减和更新系数计算。输入投影在 GPU 产生 12288 个数，前 8192 个是查询、键和值，后 4096 个用于门控。
2. `causal_conv` 让每个线程处理一个通道。当前输入和过去三个位置各乘一个权重再相加，随后更新历史。首个 token 从零历史开始。
3. `normalize_head` 让 32 个线程合作处理一个 128 维向量，先将查询和键归一化。`delta` 更新状态。第二次归一化再乘通道权重和门控值，接着直接做输出投影。
4. 旧路径中，输入投影结果和状态更新结果各读回一次。现在每个循环层少两次读回，每个 token 合计少 60 次。分项计时进一步降到 31.56 毫秒/token。

[GPU 测试](../internal/model/qwen4/gpu_test.go)分别检查第一个和最后一个循环层，逐通道对照连续五个位置及重置后的结果，最大绝对误差为 1.49 × 10⁻⁷。两种长度下各六组 Perch 的生成 ID 均一致。Gufo 的前 7 个 token 文本相同，第 8 个仍有分歧。后续对齐时应固定相同前缀，查看候选词分数。

# 26. 让 GPU 直接读取 GGUF 专家权重，减少路由同步

[第 24 步](learn_24.md)发现，4 GiB 缓存已经能覆盖大部分预填充请求，但 15 步解码还要搬运约 2.9 GiB 的专家权重。本次分开验证两个问题。未命中的权重能否留在原来的文件页上供 GPU 访问？每层选择专家之前，能否少等一次 GPU？

## 三种数据路径

参考同级 Gufo 的 `src/models/qwen/hip/model_loader.cpp`。其中 `CopyMappedRegion` 使用多个工作线程搬运权重，`MapRegisteredRegion` 会把文件内容复制到匿名内存，再注册给 GPU。Gufo 的 `src/models/qwen3_tts/hip/talker_runtime.cpp` 还示范了直接注册文件映射。本次在 Perch 里用 purego 调用 HIP，沿用已打开的只读 GGUF 文件映射。

1. 设备缓存用 hipMalloc 预留空间，第一次选中某个专家矩阵时调用 hipMemcpy，之后复用设备地址。
2. [按需注册](../internal/compute/hip/registered.go)通过 hipHostRegister 告诉 HIP 哪一段文件内存允许 GPU 只读访问，再用 hipHostGetDevicePointer 取得设备地址。GPU 仍要从内存读权重，但 Perch 不必为这段数据再执行显式上传。地址保留到设备关闭，在模型解除文件映射前注销。
3. [混合路径](../internal/compute/hip/packed.go)优先使用设备缓存，再用注册额度。两者都放不下的矩阵沿用临时上传。两个预算按权重字节计算，页对齐和驱动管理还有额外开销。注册可能固定主机物理页，因此默认注册预算为零，按需显式开启。设备或驱动拒绝注册时返回错误。

也试了用最多 8 个 Go 工作协程把未命中的量化字节并行复制到[映射临时区](../internal/compute/hip/mapped.go)。推理仍在 GPU 上执行。[三轮实测](learn_26_parallel.csv)中，4 GiB 缓存下解码从 553.4 ms 增到 591.2 ms，关闭缓存后从 684.8 ms 增到 781.0 ms。这条路径只作实验对照。

## 少等一次 GPU

原来每层先读回四路混合结果，送回 GPU 为 256 个专家打分，再读回分数选 8 个。现在 [MixStreams](../internal/compute/hip/packed.go) 将两个计算连续提交到同一条 HIP 流，后一项直接读前一项的输出。每个位置的 2048 个特征之后还有 4 个残差写回系数，计算分数时必须跨过它们。降维缓冲区用完后复用来存放分数。[模型](../internal/model/qwen4/model.go)一次取回特征、系数和分数，仍在 Go 侧选择专家。图重放的缓存键包含路由权重地址。

[分项记录](learn_26_profile.csv)显示，32 个位置分成 4 批，40 层共减少 160 次同步，预填充从 1106 次降到 946 次。后续每步从 264 次降到 224 次，15 步共少 600 次。合并后路由打分计入 mix_ms，单独执行时计入 projection_ms。同步次数下降可以复现，耗时受负载影响，在部分无缓存和分项测试里合并后反而稍慢。

## 同模型、同输出的五轮对照

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL，输入 32 个 token，生成 16 个。每条路径预热一次，正式测五轮，取各列中位数。[数据](learn_26.csv)中 hybrid、device、registered 对应三个独立进程。Perch 各组生成 ID 全部相同，和本机 Gufo 生成的文本也一致。

| 方案 | 预填充 ms | 首段延迟 ms | 解码 ms | 解码 token/s | 总计 ms |
|---|---:|---:|---:|---:|---:|
| Gufo | 72.35 | 79.97 | 317.72 | 47.21 | 396.54 |
| 4 GiB 设备缓存，单独路由 | 393.01 | 393.02 | 542.42 | 27.65 | 931.09 |
| 4 GiB 设备缓存，合并路由 | 375.11 | 375.11 | 521.70 | 28.75 | 896.74 |
| 4 GiB 设备缓存 + 2 GiB 注册，单独路由 | 361.84 | 361.84 | 444.65 | 33.73 | 803.82 |
| 4 GiB 设备缓存 + 2 GiB 注册，合并路由 | 361.52 | 361.53 | 438.45 | 34.21 | 800.63 |
| 6 GiB 设备缓存，合并路由 | 426.16 | 426.16 | 489.13 | 30.67 | 923.57 |
| 6 GiB 注册，合并路由 | 369.26 | 369.26 | 444.27 | 33.76 | 814.12 |

固定合并路由，增加注册额度后解码吞吐提升约 19%。这一段输入和生成轨迹累计访问 5853.6 MiB 不同的专家矩阵，混合方案实际新增注册 1757.7 MiB。预热后共 45120 次专家矩阵请求全部命中，专家显式上传量从每个位置 73.8 MiB 降为零。换一段文本可能选中不同专家。三个进程的无缓存解码基线在 20.16 到 21.82 token/s 间波动，混合和纯注册的微小差距不足以确定哪种更快。

纯注册第一次执行用 919.1 ms，含注册，预热后为 814.1 ms。纯设备缓存第一次用 1106.0 ms，预热后为 923.6 ms。两者启动前都已经走过无缓存对照，因此文件页可能已在内存中。这些数值不含模型加载，也不能直接当作注册调用的独立耗时。Gufo 保持多 token 预测，接受了 10 个候选中的 2 个。服务端和进程内计时边界见[第 22 步](learn_22.md)。

## 注册额度耗尽会发生什么

[64 个输入位置的三轮对照](learn_26_long.csv)实际注册 2047.8 MiB。预热后 75840 次请求中命中 75339 次，其余请求走临时区。平均每个位置上传 4.1 MiB，原来为 64.9 MiB。预填充从 843.2 ms 降至 787.8 ms，解码从 28.25 提高到 31.00 token/s。各条 Perch 路径输出 ID 一致。Gufo 生成了不同的文本且接受了 9 个候选中的 8 个，不能用这组数据推断同一解码轨迹的差距。

## 复现

在项目根目录按顺序运行，避免多个任务争用 GPU。使用 [bench-experts](../scripts/bench-experts) 会重建内核，逐轮日志、输出 ID 和中位数写入 `build/bench/experts-*/`。只有第一组访问本机 Gufo。设 `GUFO=false` 可单测 Perch。

```sh
./scripts/bench-experts
PERCH_PROFILE_EXPERTS=parallel ./scripts/profile-stages
PERCH_PROFILE_EXPERTS=router ./scripts/profile-stages
river='When the sun came up over the hills we could see the river from our house and the old bridge that led to the town on the other side of the water'
./scripts/hip-go run ./cmd/qwen4bench -cache-mib 4096 -register-mib 2048 -runs 3 \
  -prompt "$river. We had made plans to cross the bridge before the first train came in but a man with a red hat was standing in the middle of the road and he"
```

[真实权重测试](../internal/model/qwen4/gpu_test.go)把设备池和注册额度各限制为一个专家矩阵，核对三个不同专家和一个重复专家的输出、命中次数与上传字节数。关闭后重新注册同一段地址，检查资源释放。提示词末尾和下一步解码的隐藏向量还会与独立路由路径逐分量核对。

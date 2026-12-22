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

## Qwen3.8-27B 的 48 个循环块

[本机稠密 GGUF](../internal/model/qwen4/dense27.go) 的 64 个主干块中，每四个块的前三个用 Gated DeltaNet，第四个用全注意力。预测头不计入这 64 个块。27B 的 QKV 投影有 10240 个输出通道，包含 16 个查询头、16 个键头和 48 个值头，每头 128 维。值头 h 对应查询和键头 h mod 16。门控向量、衰减和写入参数各有独立投影。

[卷积](../internal/compute/hip/kernels/quant.ll)和[循环更新](../internal/compute/hip/kernels/delta.ll)复用原有的计算顺序，在编译期分别指定 35B 和 27B 的行跨度与头数。[27B 门控](../internal/compute/hip/kernels/gdn27.ll)对每个输出头做 RMSNorm 后乘以 SiLU 门值。每个循环层独立保留 48 × 128 × 128 个 FP32 状态值和三行卷积历史。每条序列共需 149.625 MiB，不随输入长度增长。

[DenseGDN.Block](../internal/compute/hip/dense_gdn.go) 将输入残差放在工作区末尾，避开 [FFN 升维投影](learn_63.md#从单张矩阵到完整前馈块)的输出。块内两次 RMSNorm、两次残差相加、GDN 和 FFN 均在设备执行。每个块的入口和出口仍与主机交换数据。

[真实权重测试](../internal/model/qwen4/gdn27_hip_test.go)使用确定性合成输入。第 0 层 5 个位置逐一对照 CPU，输出最大相对 L2 误差为 6.18 × 10⁻⁷，最终循环状态和卷积历史分别为 3.78 × 10⁻⁷ 和 2.41 × 10⁻⁷。按 3 加 2 分批续算也通过。第 0 个完整块另用单位置输入与 CPU 比较，相对 L2 误差为 9.18 × 10⁻⁸。全部 48 个循环层各自一次处理 17 个位置与逐位置处理的输出完全一致。前三个完整块在映射缓冲区原地串联时也通过这项检查。

在 Radeon 8060S 上分别对 48 个完整循环块输入相同数据，每块从零状态开始。两条路径各预热一次，再交替顺序取 5 轮中位数。对照开关 `DisableShortMM` 同时影响循环投影与 FFN，包括按尾批实际位置数选择内核。每档核对全部块的输出。

| 位置数 | 关闭短批优化 | 开启短批优化 | 合计耗时降幅 |
| ---: | ---: | ---: | ---: |
| 2 | 135.849 ms | 94.922 ms | 30.1% |
| 5 | 260.821 ms | 200.735 ms | 23.0% |

单位置和八位置使用相同内核。计时包含各块主机传输，排除权重加载、另外 16 个注意力块、词嵌入和词表投影。48 个循环块的耗时已包含各自的 FFN，不能与 64 层 FFN 的单独计时相加。

```bash
./scripts/build-quant
PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
    ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27GDN$'
```

输出 `GDN27` 后依次是位置数、轮次、短批优化开关和累计毫秒数。第 0 轮预热。

## 把 Qwen3.8-27B 的 64 个块串起来

每三个循环块接一个全注意力块。[Attention](../internal/model/qwen4/dense27.go) 从固定 GGUF 读取 24 个查询头、4 个 KV 头，每头 256 维。每个查询的后 256 项是门值。纯文本输入下，Q 和 K 分头做 RMSNorm，前 64 维使用底数为 10⁷ 的 RoPE。同一个 KV 头连续服务 6 个查询头。每个位置的 16 层 FP16 KV 合计 64 KiB，另加前面的固定循环状态。

[DenseAttention](../internal/compute/hip/dense_attention.go) 将新 K、V 写到已有前缀之后。前缀至少 64 个位置且新输入不超过 8 个位置时，[注意力内核](../internal/compute/hip/kernels/attention.ll)将每个头的可见历史分成 16 段。各段维护自己的最大值、分母和加权和，归并后乘一次 sigmoid 门值。真实权重测试中，第 3 层前 5 个位置对照 CPU FP32 KV 的最大相对 L2 误差为 2.82 × 10⁻⁴。一次处理 69 个位置与先 64 后 5 的末五行相比，相对 L2 误差为 2.61 × 10⁻⁷。

[Dense27Session.Next](../internal/model/qwen4/dense27_session.go) 在 CPU 解包当前词嵌入，[DenseTrunk.Greedy](../internal/compute/hip/dense_trunk.go) 在设备端依次执行 64 个块，层间不再回传。最后仅对末行做 RMSNorm 和 248320 行词表投影，返回最大分数的词元。当前每次最多输入 4096 个词元，续算时保留 KV 和循环状态。这里没有使用第 64 号预测块。

### 预填充的矩阵指令

当后端开启 `WMMA` 且输入至少 16 行时，[投影分派](../internal/compute/hip/prefill.go)让匹配 27B 形状的 Q4_K、Q5_K 和 Q6_K 走 [16 × 16 WMMA](../internal/compute/hip/kernels/wmma.ll)。两个半波各解包 16 列，在寄存器中交换数据后共享同一组 32 列权重。复用的 `pair_codes` 按 0、2、1、3 排列，连续输入需要先将权重恢复成 0、1、2、3。六张真实 FFN 矩阵均用 19 个位置覆盖末块，FP16 操作数、FP32 累加对照原路径的相对 L2 误差均低于 3.57 × 10⁻⁴。

Radeon 8060S、Qwen3.8-27B UD-Q4_K_XL、FP16 KV、贪心解码、无投机。关闭 WMMA 时，三次首词为 2053、2115、2073 ms。开启后为 1063、1092、1056 ms，中位数从 2073 ms 降至 1063 ms，缩短 48.7%。开启后的三次生成速度为 9.99、10.08、10.09 tok/s。单词解码仍走矩阵向量内核，不能把生成速度的波动归因于 WMMA。预填充的中间结果有舍入差异，长回答可能选择不同词元。

在仓库根目录执行以下命令。测试用固定 GGUF 的单轮非思考模板，先做算术预热，再用三条 44 词元中文提示各生成 128 个词元。每条提示重置序列。首词从收到词元 ID 到返回首个 ID，排除分词、模型加载和 HTTP。生成速度取余下 127 个词元除以所用时间。设置 `PERCH_DENSE_FP32=1` 可在整模测试中关闭 WMMA，KV 仍为 FP16。

```bash
./scripts/build-quant
export PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf"
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestQwen38Dense$'
PERCH_DENSE_BENCH=1 PERCH_DENSE_TASKS=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27(Attention|Session)$'
```

### 一次解包覆盖最多 64 个输入位置

27B 的 [WMMA 分派](../internal/compute/hip/prefill.go)原来只给 K 量化矩阵使用 16 行矩阵指令，IQ4_XS 和 IQ4_NL 仍然每四个位置重读权重。现在对三个及以上位置，先将输入按 16 行转成 FP16，末块补零。[wmma_packed](../internal/compute/hip/kernels/wmma.ll) 每次解包 32 列权重，复用于一、二或四组 16 行输入。K 量化保留原来的解包顺序，IQ4 使用[合并查表](learn_63.md#单词解码时合并-iq4-查表)还原权重并舍入到 FP16。累加器仍为 FP32。直接读原始 GGUF 权重，无须常驻额外的半精度权重。单词解码不经过此路径。

[实测](../internal/model/qwen4/dense27_session_hip_test.go)在同一进程切换 `DisableDensePanel`，两侧都开启 WMMA。每次清空前缀，两条路径各预热一次，随后交替运行三轮取中位数。44 个词元来自单轮中文提示，其他长度取重复该序列后的前缀。计时从收到词元 ID 到返回首个 ID，不含加载、分词和 HTTP。

| 输入词元 | 原路径 | 批量复用权重 | 加速比 |
| ---: | ---: | ---: | ---: |
| 8 | 361.94 ms | 128.02 ms | 2.83× |
| 44 | 1026.47 ms | 197.88 ms | 5.19× |
| 128 | 2970.93 ms | 323.06 ms | 9.20× |

[矩阵测试](../internal/compute/hip/dense_mv_test.go)覆盖五种量化格式和 3、16、19、32、44、64、65、129 行，输出对照关闭 WMMA 的原路径，最大相对 L2 误差为 3.51 × 10⁻⁴ 以内。混合精度可能改变接近并列的候选排名。复现时沿用上面的权重路径和构建命令。

```bash
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27Panels$'
PERCH_DENSE_PREFILL_AB=1 PERCH_DENSE_TASKS=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Session$'
```

### 27B 内置 MTP 批量验证

[会话](../internal/model/qwen4/dense27_mtp.go)把主干最终归一化前的隐藏状态和后一词的嵌入配对，交给 GGUF 的第 64 号预测块。预测块独立维护 KV，主干一次处理已知词和最多三个候选。[HIP 验证](../internal/compute/hip/dense_mtp.go)在首次不匹配时返回主干纠正词，回退注意力位置，恢复 48 层的循环矩阵和卷积历史。三个检查点共占 448.875 MiB，首次启用时分配，另需预测块权重和 KV。

同机同权重开启 WMMA，三条仅编号不同的 44 词元中文提示交替安排两条路径的先后顺序。每条生成 128 个词元，从返回首词起计时，按后续 127 个词元计算，包含预测块处理提示、草稿、验证、回退和末批超出长度的计算。

| 路径 | 三次生成速度（tok/s） | 中位数（tok/s） | 主干调用次数（首词后） |
| --- | --- | ---: | --- |
| 逐词贪心 | 11.824、11.838、11.854 | 11.838 | 127、127、127 |
| 三候选 MTP | 15.472、15.295、14.694 | 15.295 | 53、54、56 |

中位吞吐提高 29.2%，收益取决于候选接受率。三组输出的相同前缀长度分别为 51、128、128，开启批量混合精度时不保证与逐词路径完全一致。三候选通过 10 道算术题。[回归测试](../internal/model/qwen4/dense27_mtp_hip_test.go)关闭 WMMA 后强制在各位置拒绝候选或全部接受，分别用拷贝和映射内存检查下一步隐藏状态与逐词结果逐元素相等。

沿用上面的权重环境变量，重新构建包含验证内核的 GPU 模块后运行。

```bash
./scripts/build-quant
PERCH_DENSE_BENCH=1 PERCH_DENSE_TASKS=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27MTP$'
```

### 27B 长提示分批与首词后的等待

[PrefillMTP](../internal/model/qwen4/dense27_mtp.go) 每批最多处理 4096 个词元。中间批的最后一行隐藏状态与下一批的首个真实词元配对，更新预测块独立的 KV。末批由主干给出首词，预测块处理末批提示的时间计入第一次 `StepMTP`。因此短输出下只看首词时间会漏掉一段明显的等待。

[长提示测试](../internal/model/qwen4/dense27_long_hip_test.go)使用同一 27B 权重、FP16 KV、WMMA 和三候选 MTP。模型预热后每档重置前缀，重复中文资料并保留末尾问题。下表每档一次，进程内生成 64 个词元，生成速度用首词后的 63 个词元除以剩余总时间，包含首批等待。

| 输入词元 | 首词（秒） | 输入 tok/s | 首词后等到首批追加输出（秒） | 生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 2.86 | 357.50 | 0.33 | 14.43 |
| 4096 | 14.57 | 281.06 | 0.99 | 13.67 |
| 8192 | 37.57 | 218.05 | 1.45 | 12.19 |
| 16384 | 128.87 | 127.14 | 3.68 | 7.96 |

独立的 4421 词元检索用例跨越批边界，从 320 条记录中取回第 17、159、303 项，结果为 `1530,7344,8592`。首词用时 17.92 秒。[注意力实现](../internal/compute/hip/dense_attention.go)分批后仍然扫描全部可见历史。32768 词元测试期间出现 GPU Hang，内核日志记录图形队列超时并重置成功，未定位根因，也未获得有效成绩。复现命令仅列已完成的档位。

```bash
PERCH_DENSE_LENGTHS=1024,4096,8192,16384,lookup ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Long$' -timeout 15m
```

### 27B 分块 Flash Attention

[HIP 调度](../internal/compute/hip/dense_attention.go)在 WMMA 开启、历史起点按 16 行对齐、完整行数至少 64 且连同历史达到 256 行时，将 FP16 K 打包到 256 MiB 临时区，V 放在已打包的 Q 与末端残差之间。两个缓冲区保持原大小，查询少于 1024 行时，四个 KV 头同批最多容纳 131072 行历史。更长的历史按两个 KV 头一组打包两次。查询达到 1024 行时固定按单个 KV 头打包，所有分组都保留完整可见历史。解码 KV 保持原布局。[flash27_kv](../internal/compute/hip/kernels/flash_prefill.ll) 每个波前计算同一查询头的 16 个连续位置，六个相邻查询头共用一个 KV 头，逐位置应用因果遮罩。按 KV 头划分网格的 Y 维，X 维遍历同一 KV 头的六个查询头和各位置分块。单头分组每次调度最多 1024 个查询位置。其余路径历史至 32K 时每次调度最多 240 个查询位置，32K 至 128K 为 192 个，更长历史的双头分组为 384 个，尾行、未对齐的前缀和超出临时区的历史走分段逐行路径。

[单层对照](../internal/model/qwen4/attention27_hip_test.go)覆盖 256、1031 和 4096 行，1031 行拆成 512 和 519 两批。最大逐行相对 L2 误差为 0.000399 以内。4096 行包含投影和数据传输的单层耗时由约 184 ms 降到 66 ms。整模沿用上一节的提示和计时方法，各档单次实测。

| 输入词元 | 原首词 | Flash 首词 | 新输入 tok/s | 新生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 14.57 s | 12.13 s | 337.61 | 13.69 |
| 8192 | 37.57 s | 25.54 s | 320.76 | 13.71 |
| 16384 | 128.87 s | 53.89 s | 304.05 | 12.57 |

16K 首词后等待首批追加输出由 3.68 秒降至 0.96 秒，生成吞吐包含这段等待。4421 词元的检索用例仍然答对，首词 14.53 秒。后续 32K 整模数据见下文的 MTP 历史构建。沿用上面的权重环境变量复现。

```bash
./scripts/build-quant
./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Flash$'
PERCH_DENSE_LENGTHS=4096,lookup,8192,16384 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Long$' -timeout 10m
```

扩大临时区可用范围并按 KV 头调度后，同一台 Radeon 8060S 上第 63 层已有 28672 行、追加 4096 行时，[单层历史测试](../internal/compute/hip/dense_history_test.go)的三次耗时中位数从 `cab3338` 的 254.17 ms 降至 241.86 ms。128K 模式逐批核对实际调度行数，32 批完整的 4096 行均走 Flash，随后 325 行走逐行路径。各批末行相对独立单查询的最大相对 L2 误差为 0.000477 以内。

整模检索使用 4500 条记录共 66444 个词元，跨过原有上限。单次进程内首词 174.94 秒（379.82 tok/s），第 17、2249、4483 条的编号 1530、5874、5652 全部取回。

```bash
PERCH_DENSE_HISTORY=128k PERCH_DENSE_LENGTHS=lookup-4500 ./scripts/test-dense27
```

### 27B 长提示的 128 词元矩阵分块

[矩阵调度](../internal/compute/hip/prefill.go)在 WMMA 开启、批次至少 512 行且输出满足对齐条件时，把输入打包为每组八个 16 行子块，末组补零。[wide_mm](../internal/compute/hip/kernels/wmma.ll) 的八个波前通过 LDS 共享输入，每个波前计算 32 个输出通道和 128 个位置，直接从原始 GGUF 解量化，无需保留另一份权重。第一层的 Q3_K 上投影原先走逐行 FP32 路径，也能使用这条批量路径。

沿用上一节的单次整模测试，保留 Flash Attention。新旧路径均使用 FP16 KV 和三候选 MTP。4421 词元检索题继续返回正确的三个编号，首词从 14.53 秒降到 9.84 秒。

| 输入词元 | 原首词 | 128 词元分块首词 | 新输入 tok/s | 新生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 12.13 s | 8.20 s | 499.69 | 14.39 |
| 8192 | 25.54 s | 17.49 s | 468.50 | 13.95 |
| 16384 | 53.89 s | 37.18 s | 440.67 | 12.80 |

[投影对照](../internal/compute/hip/dense_mv_test.go)选取每种格式的首个 FFN 矩阵，覆盖 513 行尾批和 4096 行整批。Q4_K、Q5_K、Q6_K、IQ4_NL、IQ4_XS 在两档均与原 64 词元路径逐元素相等。Q3_K 对照原 FP32 路径的相对 L2 误差低于 0.000203，4096 行单矩阵耗时从 746.62 ms 降到 67.80 ms。各路径预热一次，交替计时三轮取中位数。沿用上节的构建、权重和整模命令，投影测试运行以下命令。

```bash
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27Wide$'
```

### 27B 长批次复用权重和输入

原 128 词元分块在 4096 行输入上会重复解量化同一块权重 32 次。[pre27](../internal/compute/hip/kernels/wmma.ll) 将当前矩阵展开为 WMMA 使用的 FP16 排列，复用现有临时区，逐个矩阵覆盖。最大 FFN 矩阵临时占用 170 MiB，无需把整模的半精度权重常驻显存。[调度](../internal/compute/hip/prefill.go)对 Q3_K 从 512 行开始展开，其他五种格式从 3072 行开始展开。相邻同输入投影复用打包结果，[FFN](../internal/compute/hip/dense_ffn.go) 将 SwiGLU 结果直接写成下投影的输入布局。

[同进程对照](../internal/compute/hip/dense_mv_test.go)使用重复中文提示的 4096 词元前缀，256 词元预热后，交替顺序执行三轮。两侧都使用 128 词元分块、FP16 KV 和 Flash Attention。计时从输入 ID 到主干返回首个 ID，包含临时展开和输入打包。首词中位数从 8.148 秒降至 7.286 秒，吞吐提高 11.8% 至 562.19 tok/s，六次返回相同的首个 ID。单测投影耗时包含当前启用的权重展开，上一节的历史数据对应提交 `003de29`。

沿用长提示测试，另做每档一次的整模复测。4421 词元检索返回正确的三个编号，首词 8.91 秒。

| 输入词元 | 优化前首词 | 优化后首词 | 输入 tok/s | 生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 8.20 s | 7.31 s | 560.12 | 14.32 |
| 8192 | 17.49 s | 15.70 s | 521.90 | 13.95 |
| 16384 | 37.18 s | 33.72 s | 485.94 | 12.80 |

第 0 层 FFN 在 513、3073、4096 行测试中，单独展开权重和复用输入与原输出逐元素相等。开启融合 SwiGLU 后最大相对 L2 误差为 1.47 × 10⁻⁶ 以内。沿用上文的权重环境变量和整模命令，重新构建 GPU 模块后运行以下对照。

```bash
./scripts/build-quant
PERCH_DENSE_WIDE_AB=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27(PackedFFN|PrefillAB)$'
```

### 27B FP16 权重预取和 Q8 投影复用

[逐内核计时](../internal/compute/hip/dense27_profile_test.go)在 HIP 流上记录每次启动的起止事件。提交 `2a4adf5` 的 4096 词元输入中，379 次 FP16 矩阵乘法合计约 5.05 秒，48 次 GDN 递推合计约 0.28 秒。事件统计用于定位耗时，整模速度另测。

[宽矩阵内核](../internal/compute/hip/kernels/wmma.ll)把下一组 FP16 权重与输入一起预取。[投影调度](../internal/compute/hip/prefill.go)让 Q8 的 K/V 复用已打包的查询输入，两个 Q8 输出投影也使用宽矩阵内核。256 行起使用宽分块，第一层 Q3_K 从 128 行起使用，短尾批的 Q3_K 因此也会发生 FP16 舍入。[主干](../internal/compute/hip/dense_trunk.go)将中间层残差加法推迟到下一层的输入归一化，首层和末层保持原接口。513 行对照覆盖第 0、11、63 层，逐层比较两次串接的输出，Q8 分块和残差合并与原路径逐元素相等。

同一台 Radeon 8060S、相同的长提示用例和计时口径，4096 行三次首词中位数为 6.95 秒（589.19 tok/s），8192 和 16384 行单次分别为 14.93 秒（548.62 tok/s）和 32.23 秒（508.35 tok/s）。4421 行检索的最后一批有 325 行，三次首词中位数为 8.33 秒，均取回正确编号。复现沿用上文的权重环境变量。

```bash
./scripts/build-quant
PERCH_DENSE_PROFILE=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27(Profile|LayerChain)$'
PERCH_DENSE_LENGTHS=4096,8192,16384 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Long$'
PERCH_DENSE_LENGTHS=lookup,4096,lookup,4096,lookup ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Long$'
```

### 27B 长提示的 MTP 历史构建

[预测层](../internal/compute/hip/dense_mtp.go)的 `eh_proj` 为 10240 × 5120，[投影调度](../internal/compute/hip/prefill.go)将它纳入 WMMA 路径。启用 WMMA 和宽分块时，128 行起仍为所有位置生成并保存 K/V，但只对末行做[注意力求和与输出投影](../internal/compute/hip/dense_attention.go)和 FFN。主干仍计算全部行。最后一批提示的预测层延迟到第一次 StepMTP，因此应分别观察首词和下一批输出。

同机 Radeon 8060S、Qwen3.8-27B UD-Q4_K_XL、FP16 KV、MTP 深度 3，预热后重置序列，重复段落加固定问题，输出 64 个词元。进程内首词耗时不含分词和加载。生成速度按首词之后的 63 个词元计算，包含首次 StepMTP 的历史构建。下表为单次测量，旧版为 `06593c6`。

| 输入词元 | 首词耗时（秒） | 输入 tok/s | 首词到下一批（旧 → 新，毫秒） | 生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 6.97 | 587.60 | 755 → 271 | 16.18 |
| 8192 | 14.46 | 566.42 | 762 → 258 | 15.82 |
| 16384 | 30.95 | 529.28 | 856 → 276 | 14.56 |
| 32768 | 69.34 | 472.59 | — → 305 | 11.94 |

[历史对照](../internal/compute/hip/dense_history_test.go)按 8 批 4096 行再加 325 行测试第 63 层，末行与全量注意力的相对 L2 误差低于 0.0004。[预测层对照](../internal/model/qwen4/dense27_mtp_hip_test.go)用相同的 257 行主干状态，对比 FP32 全量计算，末行和再续写一步的相对 L2 误差均低于 0.00012。三组短提示在开关 MTP 时的相同前缀分别为 51、128、128 个词元，不能假定逐词一致。

运行 [test-dense27](../scripts/test-dense27) 会重建内核，检查回滚、算术和清单检索，在 `build/dense27-*` 保存日志和 CSV。可用 `PERCH_DENSE_LENGTHS` 选择长度，`lookup-1100` 表示在 1100 条记录中按顺序提取前、中、后三个编号。

```bash
PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf" ./scripts/test-dense27
```

### 27B 输入准备和长历史调度

[会话输入](../internal/model/qwen4/dense27_session.go)直接把解量化的嵌入和对应主干状态写入复用缓冲区，按行并行归一化。每个并行任务至少 64 行，最多 12 个并行任务，短提示保持串行。对比 `6852a20`，同机 4096 行的两次输入准备（主干及预测层，排除 GPU）三组各十次的组均值中位数从 82.63 ms 降至 10.64 ms。会话复用缓冲区的容量上限从 80 MiB 增至 160 MiB，省去每个完整预测批次重新分配的 160 MiB 拼接数组。

[归一化内核](../internal/compute/hip/kernels/gdn27.ll)在每条通道保留 40 组四元残差，维持原来的 FP32 累加顺序。[Flash 调度](../internal/compute/hip/dense_attention.go)在 gfx1151 上每次处理最多 15 个查询分块。28672 行历史追加 4096 行，三次单层耗时中位数由每次调度 512 行时的 236 ms 降至 201 ms。复现时先设置上述模型环境变量。

```bash
go test -race ./internal/model/qwen4 -run '^TestDense27Input$'
go test ./internal/model/qwen4 -run '^$' -bench '^BenchmarkDense27Input$' -benchtime=10x -count=3
PERCH_DENSE_HISTORY=1 ./scripts/hip-go test -count=3 -v ./internal/compute/hip -run '^TestDense27LastQuery$'
```

合并三项改动后，单次 32768 词元固定问题的首词耗时 66.08 秒（495.88 tok/s），首词到下一批 253 ms。4096 词元的同一等待时间为 207 ms。15443 词元检索首词 28.44 秒，三个编号均正确。运行 `PERCH_DENSE_HISTORY=128k PERCH_DENSE_LENGTHS=4096,lookup-1100,32768 ./scripts/test-dense27` 可复现。

[长历史测试](../internal/compute/hip/dense_history_test.go)在短前缀上强制切换两轮打包，与四头同时计算的所有输出逐元素一致。在 256K 模式下连续追加 64 批 4096 行，核对 Flash 网格和各批最后一行。新分组策略下各批末行最大相对 L2 误差为 0.000656 以内。对比同样两轮打包但按历史长度持续缩小网格的实现，第 64 批单层从 3.83 秒降至 1.48 秒。这里计时包含投影和传输。256K 只验证了单层。

[GDN 系数投影](../internal/compute/hip/kernels/gdn27.ll)对 5120 列、48 行的 Q8 权重一次计算四个输出行和四个位置，复用输入并保持 FP32 累加次序。[分层对照](../internal/compute/hip/dense_mv_test.go)检查非整块的 513 行输入，在激活函数之前逐元素比较两个系数矩阵。复现时先设置模型环境变量。

```bash
./scripts/build-quant
PERCH_DENSE_HISTORY=256k ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27(LastQuery|LayerChain)$'
```

### 27B 长上下文的 MTP 验证

[查询投影](../internal/compute/hip/prefill.go)仍为全部 K/V 保留打包输入。预测层使用宽矩阵内核且批次至少 256 行时，只投影含末词的 128 行分块，前面的词元只对 K 做 RoPE。目标主干继续投影所有行。

[解码注意力](../internal/compute/hip/kernels/attention.ll)的 `split27_trio` 把共用一个 KV 头的六个查询头分为两组。每个波前只读一次 K/V，三个头独立维护 FP32 在线 softmax，保留原来的 16 段划分和归并顺序。初版[调度](../internal/compute/hip/dense_attention.go)在历史达到 8192 行时用于 3 至 8 词元，达到 32768 行时也用于 2 词元，单词元继续走原路径。[回归](../internal/compute/hip/dense_history_test.go)以 4K、32K 和 128K 为起点，依次追加 1、2、3、4、8 个位置，检查实际调度并逐元素比较共享与单头内核的输出。

同机对比 `dc0372d` 和上述两项改动，131072 词元固定提示，MTP 深度 3，各运行一次。两次都用了 24 步，64 个输出词元解码后的文本相同，首词后的 63 个词元吞吐提升 75.6%。首词耗时基本持平，长输入的等待仍主要在主干预填充。

| 版本 | 首词（秒） | 首词到下一批（毫秒） | 生成 tok/s |
| --- | ---: | ---: | ---: |
| dc0372d | 423.22 | 507.32 | 5.618 |
| 三头共享与末块投影 | 423.57 | 295.79 | 9.868 |

在两个版本分别重建内核后测量，不能复用旧版 hsaco。沿用上述权重环境变量。

```bash
./scripts/build-quant
PERCH_DENSE_LENGTHS=131072 ./scripts/hip-go test -count=1 -timeout 20m -v ./internal/model/qwen4 -run '^TestDense27Long$'
```

后续在 `split27_trio` 中将历史循环展开四次，让多个 K/V 读取重叠，并将同一历史分段的四个 KV 头相邻调度。历史达到 4096 行时，1 至 8 个位置都使用此路径。16 段的边界、段内 FP32 累加和归并顺序保持不变。

对比 `96a15b3`，在第 63 层用 4096 行一批构建历史，交替测量新旧 `Forward` 各 12 次，去掉首轮后取中位数。131072 行追加 1 行从 4.080 ms 降到 2.891 ms，131078 行追加 4 行从 6.188 ms 降到 5.238 ms。整模固定长提示各一次，生成 64 个词元的文本和步数一致，64K 生成从 11.805 提至 12.298 tok/s，128K 从 9.901 提至 10.051 tok/s。复现整模对比时在两个版本分别执行下列命令。

```bash
./scripts/build-quant
PERCH_DENSE_HISTORY=128k ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27LastQuery$'
for n in 4096 32768 65536 131072; do
    PERCH_DENSE_LENGTHS=$n ./scripts/hip-go test -count=1 -timeout 20m -v ./internal/model/qwen4 -run '^TestDense27Long$'
done
```

### 27B 长提示按单个 KV 头预填充

[HIP 调度](../internal/compute/hip/dense_attention.go)对 1024 行及以上的查询每次只打包一个 KV 头，用 1024 行的六个查询头填充网格。[flash27_single](../internal/compute/hip/kernels/flash_prefill.ll)每个工作组有两个波前，各计算 16 个位置，相邻查询头读取同一组连续的 FP16 K/V。投影、因果掩码和 FP32 累加顺序沿用原实现。每次 4096 行的[第 63 层对照](../internal/compute/hip/dense_history_test.go)覆盖至 262144 行，短历史另与双头分组逐元素比较完整输出。

在同一台 Radeon 8060S 上对比 `ab6b95b`，131072 词元的固定提示，整模各运行一次，首词由 423.57 秒降至 371.89 秒，输入由 309.45 提至 352.45 tok/s。生成 64 个词元的文本相同，均使用 24 步，生成速度分别为 9.87 和 9.88 tok/s。复现时在两个版本分别运行上节的构建和长提示命令。

### 27B 预填充融合 Up 投影和 SwiGLU

[FFN 调度](../internal/compute/hip/dense_ffn.go)在 Up 投影使用展开权重且 Down 能直接读取 FP16 分块输入时，调用 [up_fused](../internal/compute/hip/kernels/wmma.ll)。内核在写回前读取 FP32 Gate，计算 SwiGLU，将结果直接按 Down 的布局写入 Up 缓冲区，末块空行补零。这样省去了整张 FP32 Up 矩阵的写回与重读。其他路径沿用原实现。

[实模对照](../internal/compute/hip/dense_mv_test.go)在第 0 层分别输入 325、513、3073 和 4096 行，开关融合后的 FFN 输出逐元素相等。在 Radeon 8060S 上使用同一份 Qwen3.8-27B UD-Q4_K_XL 权重，固定 4096 词元，只切换 Up 融合并交替运行三轮，整模首词中位数由 6.825 秒降至 6.617 秒（减少 3.0%），六次首词 ID 均为 97577。此处重复短问题以填满输入，与上节长提示的文本不同。

```bash
./scripts/build-quant
PERCH_DENSE_WIDE_AB=up ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27(PrefillAB|PackedFFN)$'
```

### 27B MTP 短批投影按 256 列展开

[逐内核计时](../internal/compute/hip/dense27_profile_test.go)设置 `PERCH_DENSE_PROFILE=step` 时，先预填充 256 个词元并完成一次预测和验证，再测第二次 `StepMTP(3)`。在 Radeon 8060S 上，Q5_K 和 IQ4_XS 的单分块投影分别调用 199 和 91 次。两者合计从约 96 ms 降到 72 ms。事件开销计入剖析，整模另测。

[单分块内核](../internal/compute/hip/kernels/wmma.ll)的 `dense_single_tile` 每个波前只保留一组 FP32 累加器，将八个连续的 32 列分组一起展开，保持 WMMA 累加顺序。多分块和 Q8 继续采用四次展开。[回归](../internal/compute/hip/dense_mv_test.go)覆盖五种权重格式，把四行验证输入补到 17 行以触发双分块路径，检查前四行输出逐元素相等。

与 `f1b63bb` 对比，同一份 Qwen3.8-27B UD-Q4_K_XL，FP16 KV，MTP 深度 3。沿用长提示测试的预热和计时口径，生成 64 个词元，文本和步数均一致。4096 词元交替测三轮取中位数，其他长度各测一次。以下为生成吞吐，单位 tok/s。

| 输入词元 | 原版 | 八次展开 |
| ---: | ---: | ---: |
| 4096 | 16.588 | 20.024 |
| 32768 | 14.452 | 17.081 |
| 65536 | 12.298 | 14.220 |
| 131072 | 10.051 | 11.185 |

在两个版本分别重建内核并运行 `TestDense27Long`。单步剖析使用新版测试程序。

```bash
./scripts/build-quant
PERCH_DENSE_PROFILE=step ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27(Profile|Panels)$'
for n in 4096 32768 65536 131072; do
    PERCH_DENSE_LENGTHS=$n ./scripts/hip-go test -count=1 -timeout 20m -v ./internal/model/qwen4 -run '^TestDense27Long$'
done
```

### 27B MTP 四位置输出投影

[输出内核](../internal/compute/hip/kernels/dense_quant.ll) `head27_q6_4` 的每个波前同时处理四个词表行和四个位置，复用输入和解量化后的权重，维持每个点积的 FP32 累加次序。[调度](../internal/compute/hip/prefill.go)仅在四位置、连续输入、248320 × 5120 的 Q6_K 输出矩阵上启用。单位置草稿预测仍走原路径。内核缺失或关闭短批优化时回退到通用实现。[MTP 回归](../internal/model/qwen4/dense27_mtp_hip_test.go)用四行真实隐藏状态逐位比较全部 993280 个 logits。

Radeon 8060S，Qwen3.8-27B UD-Q4_K_XL，FP16 KV，MTP 深度 3。单步 HIP 事件中，主干验证的输出投影由 8.80 ms 降至 4.84 ms。与 `eb15134` 交替进行三轮 4096 词元整模测试，首词后生成吞吐中位数由 20.108 提至 20.764 tok/s（+3.26%）。六次均用 24 步生成 64 个词元，文本相同。复现时分别构建两版内核，使用同一份模型权重。

```bash
./scripts/build-quant
PERCH_DENSE_PROFILE=step ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27Profile$'
PERCH_DENSE_TASKS=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27MTP$'
PERCH_DENSE_LENGTHS=4096 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Long$'
```

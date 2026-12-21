# 第 83 步　长上下文注意力与 MTP 验证

[第 82 步的 Gufo 基线和优化清单](learn_82.md#对照基线后的优化清单)给出了两个优先问题。超过 4096 个词元后，怎样继续使用 GPU 矩阵指令做稀疏注意力？一次验证多个候选时，哪些逐行提交可以合并？以下结果使用相同的 Qwen4-35B-A3B UD-Q4_K_XL 模型和 Gufo 对齐配置。

## 长上下文预填充

[长上下文注意力](../internal/compute/hip/kernels/flash_prefill.ll)沿用 4K 的矩阵指令，把每行掩码扩为 4096 字节。每个字节标记 4 个历史位置。只有相邻两行查询都不需要某个 16 词元块时，整组线程才一起跳过该块。末块仍检查因果边界。奇数起点的首行和不足 16 个位置的尾部由 FP32 处理，KV 缓存维持原精度。

[交替对照原始值](benchmarks/gufo-0.43.0/perch-long-attention.csv)使用同一份常驻模型，关闭 MTP，每次清空前缀，两个路径各预热一轮，取三轮中位数。只切换超过 4096 后的注意力。两档各生成 8 个词元，新旧路径的 8 个 ID 全部相同。

| 输入词元 | 旧路径 ms | 新路径 ms | 预填充耗时降幅 |
|---|---:|---:|---:|
| 8192 | 4461.782 | 3670.260 | 17.74% |
| 16376 | 10619.330 | 7876.366 | 25.83% |

合成测试中，长上下文相对 L2 误差（输出差值的长度除以 FP32 参考输出的长度）最大为 0.00029315。递增前缀复用到 16128 后追加到 16376，生成结果与从头计算相同。长文检索返回了预埋的 `ORCHID-729`。

## MTP 输出头批处理

[MTP 验证](../internal/model/qwen4/mtp.go)把候选逐行混合改成一次批量混合，再选取各行最高分词元。[输出头对照](benchmarks/gufo-0.43.0/perch-verify-head.csv)每轮重复 20 次，取五轮中位数。2 行从 129.476 降到 91.517 微秒，8 行从 440.403 降到 197.983 微秒。2 到 8 行逐元素相同，35 种接受和回滚组合与贪心输出一致。这部分只占验证时间的一小段。

## 92 组整模回归

[完整对照](benchmarks/p0-19b7e0e/comparison.csv)复用 Gufo 0.43.0 同机存档。本轮包含 436 条 Perch 请求和 436 条 Gufo 样本，含预热。[新旧 Perch 对比](benchmarks/p0-19b7e0e/perch-delta.csv)中，排除预热后，92 组的文本、输出长度和缓存命中量均一致。采样开始时工作树为 `8a0c8ed-dirty`，对应的 P0 修改随后收录在 `19b7e0e`。

下表关闭 MTP，4096 和 8192 生成一个词元，16376 生成八个词元。独立运行受系统负载影响，判断改动本身的收益用上面的交替测试。

| 输入 | Gufo ms | 旧 Perch ms | 新 Perch ms | 新版比 Gufo 多耗时 |
|---|---:|---:|---:|---:|
| 4096 | 1343.227 | 1692.348 | 1776.779 | 32.28% |
| 8192 | 3759.807 | 4375.155 | 3766.996 | 0.19% |
| 16376 | 5803.810 | 9770.975 | 8195.879 | 41.22% |

开启 MTP 后，16376 的预填充耗时为 9120.471 ms，Gufo 为 5722.497 ms。下表的吐字速度按首字之后的词元数除以解码秒数计算。

| MTP 场景 | 接受数 / 候选数 | 新版验证 ms | 旧 Perch 词元/秒 | 新 Perch 词元/秒 | Gufo 词元/秒 |
|---|---:|---:|---:|---:|---:|
| 英文复读 | 52 / 56 | 592.943 | 107.732 | 101.877 | 206.942 |
| 数字 | 29 / 43 | 508.424 | 75.707 | 69.098 | 124.956 |
| 代码 | 23 / 32 | 453.220 | 77.505 | 75.255 | 97.203 |
| 4096 续写 | 10 / 13 | 217.006 | 65.361 | 62.101 | 105.663 |

四项吐字速度都低于上次存档，输出头的局部收益未转化为可见的整模提速。关闭 MTP 的英文复读也从 50.233 降至 47.251 词元/秒，无法仅凭跨轮结果归因。下一步按验证宽度交替测量主干、输出头和词表投影，优先分析英文复读中约占解码时间 96% 的验证阶段。长上下文继续测量各历史分块的实际跳过比例与 KV 打包耗时。

## 按历史位置拆分 MTP 验证

参照 Gufo 的 `AttentionKernel` 和 `AttentionMergeKernel`，在 [attention.ll](../internal/compute/hip/kernels/attention.ll) 里把每个头可见的历史均分成 16 段。每段分别计算最大分数、指数和、加权向量。归并时先把各段的结果缩放到同一个最大分数，再做归一化和门控。稀疏注意力按已选位置切分，最后不满四词的部分仍然可见。

[调度](../internal/compute/hip/prefill.go)只在混合精度验证中启用分段，要求批次为 2 至 8 行，已有历史至少 128 个词元。中间结果复用已有工作区，最多占 2112 KiB。分段改变 FP32 累加顺序，[28 组测试](../internal/compute/hip/context_test.go)的最大相对 L2 误差约为 0.00000120。

[同进程交替对照](benchmarks/p0-attention/verify.csv)每次清空前缀，开关各预热一次，取三轮中位数。前两档生成 16 个词元，最后一档生成 8 个。每次生成的完整 ID 序列均与关闭 MTP 的贪心参考相同。

| 输入 | 验证耗时 ms，前 → 后 | 吐字速度，词元/秒，前 → 后 | 速度提升 | 接受数 / 候选数 |
|---|---:|---:|---:|---:|
| 256 | 190.016 → 182.771 | 73.768 → 76.676 | 3.94% | 7 / 9 |
| 4096 | 203.869 → 182.426 | 66.078 → 72.707 | 10.03% | 10 / 13 |
| 16376 | 71.564 → 61.028 | 62.302 → 68.140 | 9.37% | 4 / 4 |

[验证内核原始计时](benchmarks/p0-attention/verify-before.csv)与[分段后计时](benchmarks/p0-attention/verify-after.csv)显示，256 词元样本中 80 次注意力计算从 7.977 ms 降至含归并的 1.623 ms。GPU 事件计时会增加提交开销，吐字速度另跑。验证主干中最大单项仍是两行 Q8 投影。

16K 预填充的 [index_four](../internal/compute/hip/kernels/index.ll) 让四个相邻历史块共用同一个查询，并跳过无需选块的行。有效块分数与原内核逐项一致。[原始](benchmarks/p0-attention/long-before.csv)和[新版](benchmarks/p0-attention/long-after.csv)单次事件计时中，四批共 40 次选块打分从 219.745 降至 148.026 ms，长上下文注意力主内核仍需约 1011 ms。整段预填充交替实测为 7705.418 → 7757.131 ms，尚未看到稳定收益。

## 压紧稀疏 Flash Attention 和向量化 Q8 投影

[Flash Attention](../internal/compute/hip/kernels/flash_prefill.ll) 原来按连续 16 个历史位置计算，哪怕只有 4 个被选中，也要做满一次矩阵乘法。现在对已有至少 4096 个历史词元的宽批，把相邻两行查询选中的四词块按时间顺序合并，每四个块凑成一组。每个块记录两行各自能看到的位置。最后一个块可能对第一行只开放三个位置，而第二行已经可以整块选入或舍弃。V 也按四词块转置，直接读取选中的块。沿用已有工作区，KV 缓存布局不变。

[旧版](benchmarks/p0-attention/long-after.csv)和[新版](benchmarks/p0-attention/compact-kernels.csv)的单次事件计时中，16376 词元的 30 次长上下文主内核合计从 1011.330 降到 458.937 ms，块合并另用 3.300 ms。分组变化会改变浮点舍入，合成测试相对 FP32 最大相对 L2 误差为 0.00029319，覆盖两个查询的选块完全不重叠、奇数起点和 16K 边界。

[Q8 投影](../internal/compute/hip/kernels/quant.ll)由一个波前处理四个输出行，每行分配八个线程，每线程连续读取四列。先跨线程归并，再在线程内相加，保留原有浮点求和顺序。只对满足对齐条件且输出至少 2048 行的验证投影启用。2、3、4 个候选行直接计算，6、8 行均分成两组，5、7 行分别拆成 3+2 和 4+3。[12288×2048 实测](benchmarks/p0-attention/verify-odd.csv)的 5 行中位数从 329.06 降至 130.94 微秒，7 行从 332.70 降至 156.32 微秒。用 `./scripts/profile-verify --q8` 复现。[五种矩阵形状和七种验证宽度](benchmarks/p0-attention/verify-q8.csv)的输出逐项相等。12288×2048 投影的 2 行耗时从 78.11 降到 60.91 微秒，8 行从 327.57 降到 170.94 微秒。短提示下，整模[两行投影](benchmarks/p0-attention/verify-q8-kernels.csv)仍是主要开销。

[整模交替对照](benchmarks/p0-attention/compact-q8.csv)两侧都启用上一节的分段验证和四块打分，只切换本节两项。各路径预热一次，表中取三轮中位数，所有词元 ID 与旧路径的贪心参考相同。

| 输入 → 输出 | 预填充 ms，前 → 后 | MTP 验证 ms，前 → 后 | 吐字速度，词元/秒，前 → 后 |
|---|---:|---:|---:|
| 英文复读 104 → 64 | 98.09 → 97.96 | 540.89 → 504.22 | 111.41 → 119.21 |
| 256 → 16 | 138.87 → 140.06 | 180.48 → 182.06 | 77.79 → 77.13 |
| 4096 → 16 | 1652.49 → 1654.96 | 174.61 → 173.28 | 75.86 → 76.35 |
| 16376 → 8 | 7482.86 → 6963.14 | 60.74 → 60.20 | 68.28 → 68.83 |

16K 预填充耗时减少 6.95%。英文复读接受数保持 52/56，吐字速度提高 7.00%。其他三档吐字速度变化均在 1% 内。以 Gufo 存档中开启 MTP 的 5722.497 ms 为参照，16K 预填充仍多用约 21.7%。本轮没有重跑 Gufo。

## 复用相邻查询和缓存稀疏注意力分数

超过 2048 个历史词元后，模型从每四个词元组成的历史块中选出 512 个。主要问题是如何避免每次调整筛选阈值时都从显存重读分数，同时保留原来的选块顺序。

参考 Gufo 0.43.0 的 [SelectScoreWmmaKernel 和 SelectMarkKernel](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp)，把打分和选块分开测量。Gufo 会对接近筛选阈值的部分重新打分。Perch 的[索引内核](../internal/compute/hip/kernels/index.ll)保留 FP32 计算顺序。

- `index_pair` 让一个波前的 32 个线程同时计算两行查询和 16 个历史块。每 8 个线程负责其中 4 个块。每个线程先按原来的加法顺序合并四份局部点积，再和相邻线程交换结果。两行可以复用历史键，选块时各自只使用因果边界以内的分数。
- `index_cached` 让每个线程最多保留 128 个分数，合起来覆盖 4096 个历史块。在寄存器里统计达到阈值的块数。恰好有 512 个时，可以直接收集这些块。若第 512 名有并列，按时间先后取满 512 个。末尾未成块的词元沿用原处理方式。
- [Go 调度](../internal/compute/hip/context.go)在至少 64 个输入词元时启用缓存，偶数行使用成对打分，奇数行沿用单行打分。短请求、逐词元解码和 MTP 验证沿用原内核。

[内核对照](benchmarks/p0-attention/index.csv)固定每批 4096 行，预热时逐项比较有效分数和所选块号。另用稳定排序检查全零、恰好 512 个并列、513 个并列及尾块。整模测试关闭 MTP，两条路径轮换，每次清空前缀，取三轮预填充中位数。低精度列开启 [FP16 路由和 BF16 投影](learn_82.md#可选的-fp16-路由与-bf16-投影)。各列只在同一精度下切换上述索引内核，Gufo 取[存档值](benchmarks/gufo-0.43.0/comparison.csv)。

| 输入词元 | [默认精度 ms，前 → 后](benchmarks/p0-attention/index-default.csv) | [低精度投影 ms，前 → 后](benchmarks/p0-attention/index-narrow.csv) | Gufo 0.43.0 ms |
|---|---:|---:|---:|
| 4096 | 1498.206 → 1480.278 | 1440.763 → 1434.153 | 1343.227 |
| 8192 | 3028.324 → 2991.652 | 2929.646 → 2911.106 | 3759.807 |
| 16376 | 6276.604 → 6128.040 | 6056.051 → 5949.683 | 5803.810 |

各精度内的生成结果一致。4096 和 8192 档检查首个词元，16376 档检查 8 个。16376 档在默认精度下减少了 148.6 ms，在低精度投影下减少了 106.4 ms。后者比 Gufo 存档多用 145.9 ms，差距 2.51%。4K 的变化较小，单轮波动会影响比较。

已有 12288 个历史词元时，再输入 4096 个词元。按五轮内核测试中位数，打分从 6.750 降到 3.354 ms，选块从 3.252 降到 0.504 ms。16376 词元请求中，40 次打分和 40 次选块的 HIP 事件计时合计从[之前的 227.157 ms](benchmarks/qkv/recurrent-kernels.csv)降到[本轮的 80.971 ms](benchmarks/p0-attention/index-kernels.csv)。事件计时只用于定位开销。

十个注意力层各处理四批，共调用 40 次打分和 40 次选块。运行 `./scripts/test-context --gufo`，复用 16128 个前缀词元后追加到 16376，MTP 生成的 8 个词元与无缓存的贪心参考全部一致。5253 词元的长文检索也返回了预期的 `ORCHID-729`。

## 不足整块的预填充

[注意力调度](../internal/compute/hip/prefill.go)在混合精度下将 256 至 4096 长度的历史按边界拆开。查询批至少 64 行时，奇数起点的首行和最后不足 16 行的部分单独计算，其余行继续用 WMMA。没有稀疏索引时，偏移查询不能改变空列表指针。计算精度可能改变，所以 [SSD 前缀格式](../internal/compute/hip/prefix.go)升为 `hip-v2`，旧缓存不会命中。[循环层](../internal/compute/hip/packed.go)对至少 512 行的融合乘加批次使用四行 LDS 窗口，余下 1 到 3 行由 `delta8_fma2` 在同一流延续状态。

[三轮原始数据](benchmarks/p0-attention/unaligned-prefill.csv)使用 Radeon 8060S、Qwen4-35B-A3B UD-Q4_K_XL 和单请求 MTP。两版 Perch 共用 FP16 KV、4096 分块和同一份 GPU 模块，旧版仅还原上述两处调度。Gufo 0.43.0、优化后 Perch、优化前 Perch 依次独立运行。每组清空前缀，生成 16 个词元，预热一次后取三轮 Prefill 中位数。七档输出文本均一致。

| 输入词元 | 原 Perch ms | 优化后 ms | Gufo ms | Perch 耗时降幅 |
|---:|---:|---:|---:|---:|
| 1023 | 374.31 | 348.16 | 380.85 | 6.99% |
| 1025 | 398.03 | 361.72 | 373.35 | 9.12% |
| 2047 | 773.12 | 666.20 | 656.88 | 13.83% |
| 4095 | 1727.46 | 1367.74 | 1369.89 | 20.82% |

4096 的调度没有变化，两次运行仍相差约 5.5%，所以小幅差距不能视作稳定领先。用 `./scripts/bench-reference --single` 复测两端，查看 `results/comparison.csv` 的 `prompt_ms` 对应列。用 `./scripts/profile-attention` 对照 FP32，覆盖奇数起点、有无稀疏索引和不完整尾块，本轮最大相对 L2 误差为 0.00028731。用 `./scripts/test-prefill --gdn-lds` 核对循环层，含 513、514、515 和 4095 行的输出、状态和续算，逐位一致。

## 4K 首批的注意力调度与门控融合

因果注意力中，靠后的查询要扫描更长的历史。原来按位置从前往后分配工作组，最后只剩少数长任务，部分计算单元会提前空闲。[4K 内核](../internal/compute/hip/kernels/flash_prefill.ll)用 `4095 - 工作组编号` 分配查询，优先处理长任务。每个查询内部仍按原顺序计算。写回前直接读取门控值并完成缩放，省去每层一次 64 MiB 中间结果的写入和读回。[Go 调度](../internal/compute/hip/prefill.go)仅在无历史、恰好 4096 行且新内核可用时启用，长请求的首个完整批次也能受益。

与 [Gufo 0.43.0 存档](benchmarks/gufo-0.43.0/comparison.csv)的 `off,prefill-4096` 使用相同输入，关闭 MTP，每次清空前缀。每种精度下，新旧路径在同一进程交替运行，预热核对 8 个输出词元，计时每次生成 1 个，取七轮预填充中位数。

| 投影精度 | 原路径 ms | 新路径 ms | 同轮节省 ms | 与 Gufo 1343.227 ms 的差距 |
|---|---:|---:|---:|---:|
| [默认](benchmarks/p0-attention/4k-default.csv) | 1526.912 | 1454.209 | 72.703 | +8.26% |
| [可选低精度](benchmarks/p0-attention/4k-narrow.csv) | 1420.776 | 1367.639 | 53.137 | +1.82% |

两种精度各自的新旧输出均一致。合成测试中，融合与分开执行的 4096 × 4096 个输出逐项相等。[默认精度 HIP 事件](benchmarks/p0-attention/4k-kernels.csv)按轮合计十层注意力和门控，三轮中位数从 125.292 降至 70.038 ms。[Gufo 注意力内核](benchmarks/gufo-0.43.0/gufo-kernels.csv)记录为 70.900 ms。事件计时用于定位开销，不能据此判定整模胜负。

## 复现

```bash
./scripts/test-context --index
./scripts/test-prefill --4k
PERCH_4K_NARROW=1 ./scripts/test-prefill --4k
./scripts/test-prefill --gufo-profile
./scripts/test-prefill --index
PERCH_INDEX_NARROW=1 ./scripts/test-prefill --index
./scripts/test-prefill --kernel-compare
./scripts/profile-verify --q8
PERCH_REFERENCE_KERNELS=1 ./scripts/test-prefill --long-profile
PERCH_REFERENCE_KERNELS=1 ./scripts/test-prefill --verify-profile
./scripts/test-prefill --verify-compare
./scripts/test-prefill --verify-profile
./scripts/test-prefill --long-profile
PERCH_REFERENCE_ATTENTION=1 ./scripts/test-prefill --verify-profile
PERCH_REFERENCE_ATTENTION=1 ./scripts/test-prefill --long-profile
./scripts/profile-attention
PERCH_ATTN_LONG=1 ./scripts/profile-attention
./scripts/test-context --attention
./scripts/test-context --gufo
./scripts/test-verify --head
./scripts/bench-reference --reuse-gufo
```

最后一条命令保留 Gufo 和旧 Perch 存档，在新的 results 目录生成 comparison.csv 和 perch-delta.csv。后者按模式、场景和轮次核对两版 Perch，排除预热，分别比较原文、输出长度、缓存命中量和各阶段中位数。

## 验证与回滚

[短批卷积](../internal/compute/hip/kernels/quant.ll)每个线程处理四个通道，同一波前直接归一化 Q/K，并保留七份原始历史快照。每个循环层少一次内核启动。[路由](../internal/compute/hip/kernels/gates.ll)按专家出现顺序两两配对，非相邻位置也可共用一次权重解包。[验证子图](../internal/compute/hip/graph.go)只录制固定地址的混合与路由，动态变化的 KV、循环状态和回滚快照留在图外。`PERCH_VERIFY_GRAPH=1 ./scripts/test-verify --head` 通过 2 到 8 行全部 35 种接受和回滚组合。专家输出用 `./scripts/profile-verify` 逐项检查。

[同模型三组短对话](benchmarks/p0-attention/verify-graph.csv)每组输出 48 个词元。运行 `./scripts/test-verify --graph`，第 0 轮预热，后续交替测量。旧版 a696510 移植同一测试的无图分支，每组 3 次，新版两次启动共 6 次。下表为吐字速度中位数，单位为词元/秒。不同进程间的时钟波动会影响结果。

| 对话 | a696510 | 当前默认 | 验证子图 | 接受 / 验证 |
|---|---:|---:|---:|---:|
| 英文故事 | 58.36 | 64.35 | 63.33 | 19 / 39 |
| Python 链表 | 72.63 | 76.25 | 75.32 | 28 / 38 |
| 中文问答 | 56.74 | 58.81 | 58.53 | 19 / 38 |

子图未显示稳定收益，默认关闭。[历史复制](../internal/model/qwen4/gufo.go)对长输入增量索引五词后缀，避免常见的三词组合挤掉较早的有效匹配。专门的重复后缀测试能找回旧路径遗漏的候选。这三组对话的接受数均未改变。

### 单请求 MTP 与 Gufo 0.43.0 对照

`./scripts/bench-reference --mtp-alignment` 校验模型和题集，读取已归档的 Gufo 0.43.0 单卡成绩，只重测 Perch。[当前逐题结果](benchmarks/p0-attention/mtp-projections.csv)保留了首词时间、缓存长度和输出是否相同。每题剔除预热后取中位数，吐字速度用首词之后的输出数除以首末词间隔。统计包含追问和扩展上下文，排除只输出一个词元的请求。[较早的对照](benchmarks/p0-attention/mtp-alignment.csv)使用了不同版本的验证投影。

23 个有吐字速度的场景中，按题计算 Perch 与 Gufo 速度比值，中位数为 93.4%。其中 17 个场景每轮输出文本完全一致，速度比值中位数为 94.6%。只对这些相同输出加总每题接受数和草稿数的中位数，Perch 为 202/227（89.0%），Gufo 为 189/235（80.4%）。生成文本不同时，验证的工作量也会变化。

| 任务 | Gufo 接受/草稿 | Perch 接受/草稿 | Gufo 词元/秒 | Perch 词元/秒 | Perch 验证行/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 英文复读 | 55/55 | 57/58 | 206.94 | 152.14 | 163.63 |
| 连续报数 | 30/43 | 33/35 | 124.96 | 134.11 | 150.02 |
| 4096 词元复读 | 11/12 | 13/13 | 105.66 | 113.29 | 129.96 |
| 代码 | 24/36 | 24/30 | 97.2 | 84.13 | 108.75 |
| 16376 词元上下文 | 5/5 | 6/6 | 82.07 | 85.8 | 115.32 |

西湖介绍的 29 词元输入使用[共享专家短批路径](../internal/compute/hip/packed.go)。不足 64 行时保留紧凑布局，未对齐的 Down 投影继续读 FP32 激活。该题从 5/12 提高到 20/25，吐字从 52.23 提高到 70.26 词元/秒。Gufo 为 89.53 词元/秒，生成文本有差异，未并入上表。

验证行数包含每个批次的起始词和送验候选。验证耗时包括主干、完整输出头和选词，不含回滚与草稿补齐。英文复读的 65 行验证用了 397 毫秒，已超过 Gufo 输出首词后 63 个词元的总耗时约 304 毫秒。Gufo 存档没有单独的验证计时。

- [草稿词表](../internal/compute/hip/draft.go)按 [Gufo DraftVocab](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/draft_vocab/draft_vocab.hpp)选择 98304 行 Q4_K 前缀和[按文字系统启用的 12 组词元](../internal/model/qwen4/draft_scripts.go)。特殊词和低频词共用 1024 行额度。补充词用原始 Q6_K 权重。只扫描已提交的历史，最近 32 个位置遇到两个新低频词或本轮起始词未收录时，整轮使用完整词表。
- [复制策略](../internal/model/qwen4/gufo.go)在选出首词时，将其与提示末尾 7 个词元拼成后缀。最近 4096 个词元内至少有四处互不重叠的完整匹配、所有匹配的续文都完整且一致、后缀和候选都不含控制词元，才提议 3 至 7 个候选。[长前缀对照](learn_66.md#长历史短批打分与首批验证)中该路径减少了重复文本的首轮验证次数。其余情况仍走神经草稿。后续批次在回答开头连续匹配至少 6 个词元、末尾 5 个词元在已提交历史中只有一处匹配、且提示原文能填满候选时提前复制。重复段落从 5 个词元开始检查，最多回查 16 处匹配。至少三处匹配且所有检查到的位置都能提供相同的完整续文时才提前复制。主模型逐词验证。两轮纯复制填满且全部命中后，将验证宽度从 8 行逐级翻倍到 64 行。出现拒绝就退回 8 行。神经预测仍最多 7 个候选。超过 8 行只保存一份起点状态，拒绝后按短批重放正确前缀。
- [数字序列草稿](../internal/model/qwen4/sequence.go)只看本轮已生成的内容。三个整数的间隔和分隔符都一致时，最多提出 7 个候选，主模型逐词验证。基准中的 `math` 要求从 1 数到 30，不能据此推断一般数学推理能力。用 `./scripts/test-verify --tasks` 另测[六组独立输入](benchmarks/p0-attention/mtp-tasks.csv)，每组最多输出 64 个词元，开关推测解码的输出逐词一致。两道中文应用题分别得到 162 箱和每小时 48 公里。这组测试只比较 Perch 内部两条路径。
- [验证投影](../internal/compute/hip/prefill.go)把超过 8 行的 Q8 主干投影和 Q6_K 词表投影按 8 行分组，保持每个位置的累加顺序。运行 `./scripts/profile-verify --q8` 核对 2 到 64 行中的代表性宽度，包含 9 行和 17 行的单行尾批。
- [融合专家解码](../internal/compute/hip/experts_mv.go)将每个位置的共享门值紧接在 9 份专家输出后。写入内核从隐藏区起点向前寻址，若沿用预填充的 16 字节对齐，会在行数不是 4 的倍数时写错位置。单独比较两个使用相同地址布局的内核无法发现这个问题，需要验证回滚后的连续生成。
- `./scripts/test-verify --head` 检查 54 组接受与回滚，再用 202 个输出触发 64 行验证。最后一个输出已经验证时，缓存包含该词。续写结果和从头运行的贪心输出逐词一致。

`./scripts/test-verify --mtp` 用[六组交错测试](benchmarks/p0-attention/mtp-request.csv)检查请求词表和短批优化开关，两种模式都逐词核对关闭 MTP 的贪心结果。

用 `./scripts/test-verify --trunk` 单独对照[短批路由与索引投影](../internal/compute/hip/kernels/quant.ll)和[会话工作区复用](../internal/model/qwen4/model.go)。[三组固定候选对照](benchmarks/p0-attention/verify-trunk.csv)两条路径各验证 184 行，合计吞吐量从 103.23 到 103.63 行/秒，变化不足 1%。用 `./scripts/profile-verify --q8` 对照通用矩阵乘法，检查两行和三行投影的每个输出值。

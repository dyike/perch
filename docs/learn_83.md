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

[Q8 投影](../internal/compute/hip/kernels/quant.ll)由一个波前处理四个输出行，每行分配八个线程，每线程连续读取四列。先跨线程归并，再在线程内相加，保留原有浮点求和顺序。只对满足对齐条件且输出至少 2048 行的验证投影启用。2、3、4 个候选行直接计算，6、8 行均分成两组，5、7 行保留旧路径。[五种矩阵形状和七种验证宽度](benchmarks/p0-attention/verify-q8.csv)的输出逐项相等。12288×2048 投影的 2 行耗时从 78.11 降到 60.91 微秒，8 行从 327.57 降到 170.94 微秒。短提示下，整模[两行投影](benchmarks/p0-attention/verify-q8-kernels.csv)仍是主要开销。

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

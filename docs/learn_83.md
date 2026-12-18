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

## 复现

```bash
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

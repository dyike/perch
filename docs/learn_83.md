# 第 83 步　长上下文注意力与 MTP 验证

[第 82 步的 Gufo 基线和优化清单](learn_82.md#对照基线后的优化清单)给出了两个优先问题。超过 4096 个词元后，怎样继续使用 GPU 矩阵指令做稀疏注意力？一次验证多个候选时，哪些逐行提交可以合并？以下结果使用相同的 Qwen4-35B-A3B UD-Q4_K_XL 模型和 Gufo 对齐配置。

## 长上下文预填充

[长上下文注意力](../internal/compute/hip/kernels/flash_prefill.ll)沿用 4K 的矩阵指令，把每行掩码扩为 4096 字节。每个字节标记 4 个历史位置。只有相邻两行查询都不需要某个 16 词元块时，整组线程才一起跳过该块。末块仍检查因果边界。奇数起点的首行和不足 16 个位置的尾部由 FP32 处理，KV 缓存维持原精度。

[交替对照原始值](benchmarks/gufo-0.43.0/perch-long-attention.csv)使用同一份常驻模型，关闭 MTP，每次清空前缀，两个路径各预热一轮，取三轮中位数。只切换超过 4096 后的注意力。两档各生成 8 个词元，新旧路径的 8 个 ID 全部相同。

| 输入词元 | 旧路径 ms | 新路径 ms | 预填充耗时降幅 |
|---|---:|---:|---:|
| 8192 | 4461.782 | 3670.260 | 17.74% |
| 16376 | 10619.330 | 7876.366 | 25.83% |

合成测试中，长上下文相对 L2 误差（输出差值的长度除以 FP32 参考输出的长度）最大为 0.00029141。递增前缀复用到 16128 后追加到 16376，生成结果与从头计算相同。长文检索返回了预埋的 `ORCHID-729`。

## MTP 输出头批处理

[MTP 验证](../internal/model/qwen4/mtp.go)把候选逐行混合改成一次批量混合，再选取各行最高分词元。[输出头对照](benchmarks/gufo-0.43.0/perch-verify-head.csv)每轮重复 20 次，取五轮中位数。2 行从 129.476 降到 91.517 微秒，8 行从 440.403 降到 197.983 微秒。2 到 8 行逐元素相同，35 种接受和回滚组合与贪心输出一致。这部分只占验证时间的一小段。

## 复现

```bash
./scripts/profile-attention
PERCH_ATTN_LONG=1 ./scripts/profile-attention
./scripts/test-context --attention
./scripts/test-context --gufo
./scripts/test-verify --head
./scripts/bench-reference --reuse-gufo
```

最后一条命令保留 Gufo 和旧 Perch 存档，在新的 results 目录生成 comparison.csv 和 perch-delta.csv。后者按模式、场景和轮次核对两版 Perch，排除预热，分别比较原文、输出长度、缓存命中量和各阶段中位数。

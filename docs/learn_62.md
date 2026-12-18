# 62. 对照 Gufo v0.43.0，找出单卡 Qwen4 还值得学的地方

## 正式版和我们上次看的代码相差多少

[官方发布记录](https://github.com/gufo-org/gufo/releases/tag/v0.43.0)和仓库更新日志列出的发布日期为 2026 年 12 月 17 日，标签指向 `b4ffa663`。本次只取回标签，没有切换同级仓库的工作分支，也没有启动服务。

有两个不同的比较起点。从 v0.42.0 看，正式版加入 Q6_K 词表投影优化、多会话解码、长上下文推测解码优化和双机张量并行。从[第 61 步](learn_61.md)使用的 `098f47ae` 看，量化计算目录 `qwen4exp_mmq` 没有差异。ROCm 执行器后续三次提交集中于双机并行和 DFlash2 配置。单卡 Q4_K、Q5_K 门控和升维使用的 `RoutedPairF16Kernel`、降维使用的 `RoutedDownF16Kernel` 函数体都没变。

因此，不能把上一轮 Perch 和 Gufo 历史成绩的差距归因于正式版刚换了专家矩阵内核。旧成绩也不能作为 v0.43.0 实测。

## 在单卡 Radeon 8060S 上优先研究什么

1. **短批解码的专家权重复用。** [Gufo 的 mmvq.hip.cpp](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp#L795-L817) 里，`mul_mat_vec_moe_down_runs_dispatch` 针对输入宽度 512 的降维区分 Q5_K 和 Q6_K。默认少于 16 个槽时继续逐槽处理。每个词元有 8 个专家槽，两个位置就达到尝试分组的门槛。Q5_K 使用工作组共享内存暂存，Q6_K 直接读。Gufo 的测试条件包含多会话，单次 MTP 验证中的重复程度还要单独测。Perch 的 `internal/compute/hip/kernels/experts_mv.ll` 在两个位置时交错发出行块，仍逐槽取权重。可以先按层记录同一专家重复出现的比例，再比较同一行只读取一次能省多少时间。
2. **单位置和双位置的 Q6_K 输出层。** 词表投影把隐藏向量转为每个候选词的分数。[Gufo 的分派代码](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp#L1706-L1729) 在输入宽度 2048 且只有一行或两行时使用专用内核。八个波前分担整数点积，再按固定次序累加缩放结果。更多行走整数矩阵指令。Perch 需要对照 `decode.go` 的 `FinishDecode`、`packed.go` 的 `GreedyBatch`、`prefill.go` 的双行路径和[第 56 步](learn_56.md)的整数点积实验。Gufo 保证的是它自己的两条路径结果一致，迁移到 Perch 仍需核对首选词、完整输出和草稿命中率。
3. **长上下文优化单独评估。** [提交 0a419a2f](https://github.com/gufo-org/gufo/commit/0a419a2fa3d7b679bc02d625019f4a4f33e06235) 涉及稀疏注意力的位置筛选、与投影并行执行以及带惩罚项的选词。先确认模型会走对应分支，再做长上下文测量。双机张量并行把一层计算拆到两台机器上，无法直接解释单卡短提示的耗时。

## 复现源码对照

在 Perch 根目录执行。第一条命令只取标签。第三条查看自上次读源码以来的提交，第四条预期没有输出。

```bash
git -C ../gufo fetch --no-tags origin refs/tags/v0.43.0:refs/tags/v0.43.0
q=src/families/qwen
git -C ../gufo log --oneline 098f47ae..v0.43.0 -- "$q/qwen4exp_engine/rocm"
git -C ../gufo diff --stat 098f47ae v0.43.0 -- "$q/qwen4exp_mmq"
git -C ../gufo diff -U0 098f47ae v0.43.0 -- "$q/qwen4exp_engine/rocm/kernels_gemm.hip.cpp"
git -C ../gufo log --oneline v0.42.0..v0.43.0 -- "$q/qwen4exp_mmq"
git -C ../gufo show "v0.43.0:$q/qwen4exp_mmq/mmvq.hip.cpp" | sed -n '795,819p;1581,1608p;1706,1729p'
```

# 第 40 步　沿 Gufo 的预填充调用链找专家内核

## 要弄懂什么

同一批输入里，多个 token 会选到同一个专家。Gufo 怎么复用这个专家的权重？第 38 步的整数 MMQ 和第 39 步参考的批处理代码，分别对应哪一部分？

这次只读源码，比较本地 Gufo `098f47ae` 和 Perch `5145ef4`。性能数字沿用[第 39 步](learn_39.md)。没有采集历史 Gufo 服务的内核轨迹，不能据此把时间差归因到某一个函数。

## 从哪里读

从 Perch 根目录执行下面的命令，按函数名核对同级 Gufo。先看阶段选择，再看专家分组和实际启动的 GPU 内核。

```bash
git -C ../gufo rev-parse --short HEAD
d=../gufo/src/families/qwen/qwen4exp_engine/rocm
rg -n 'PrefillPhase phase|ExpertMatrixRows' "$d"/{executor_passes.cpp,executor_internal.hpp}
rg -n 'DefaultMoeFfn|RouteHints|append\(128\)|WmmaExperts|MoeExperts|RoutedGatedF16Gemm|DenseF16SsmGemm' "$d/executor_layers.cpp"
rg -n 'RoutedCompact|RoutedPairF16Kernel|RoutedGatedF16Gemm' "$d"/kernels_{moe,gemm}.hip.cpp
rg -n 'proj\(f\.|packSwiGLU|pairRoutes|p.MMQ|startSide' internal/compute/hip/{packed,prefill}.go
```

1. `PrefillPhase` 记录当前是否在处理提示词。`ExpertMatrixRows` 对预填充开启矩阵路径。`WmmaExperts` 还会检查权重格式和尺寸。第 39 步的 `batch.cpp → MoeBatch` 可用来学习双队列，但读普通预填充要跟到 `executor_layers.cpp → DefaultMoeFfn → MoeExperts`。
2. `RouteHints` 等待每个专家的选中次数，在主机上建立任务表。`RoutedCompact` 在 GPU 上把同一专家的输入排在一起，按 16 行对齐。预填充每块最多容纳 128 个分配给该专家的位置。这个上限与整条提示词的长度是两个概念。
3. 例如某专家收到 19 个位置。Perch 的实验路径对适用的 Q4_K、Q5_K 投影用整数矩阵指令处理 16 个，余下 3 个走点积。Gufo 的半精度路径将 19 行对齐到 32 行，放进同一个任务块。填充有额外开销，收益取决于复用权重能省下多少工作。
4. `RoutedGatedF16Gemm` 启动 `RoutedPairF16Kernel`。Gate 和 Up 是同一输入的两个投影，SwiGLU 将它们合成 `SiLU(Gate) × Up`。Gufo 边读取压缩权重边还原，在一个内核里算完并写出半精度结果，省掉完整 Gate 中间数组的写回和重读。Down 把结果投回模型宽度，也能处理 Q6_K。第 39 步尝试提前展开整份 Q8 权重是另一种做法。
5. 循环层可继续读 `DefaultLinearAttention` 对 `DenseF16SsmGemm` 的调用。适用时把投影和短卷积一起算，块边界只保留必要的原始行，减少中间数据往返。

## 优先验证什么

[第 39 步的投影采样](learn_39_projections.csv)中，256 个 token 下 Gate、Up、激活的三项中位数相加约 59.1 ms。整数矩阵内核处理了三次投影合计 134688 / 245760 个分配位置，约 54.8%。这些数字说明该段值得优先测量，59.1 ms 包括必要计算，不能全部算成可省时间。

优先对同一组真实路由比较现有路径与半精度 Gate、Up、SwiGLU 融合路径。分别记录不同专家收到的位置数、补齐行数、三步合计耗时和整段预填充耗时。最后核对完整词表分数、首选 token 和后续解码。半精度改变舍入方式，不能只看速度。

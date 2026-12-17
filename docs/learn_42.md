# 第 42 步　让 Down 直接读半精度激活，缩小循环层的线程分组

## 要弄懂什么

[第 41 步](learn_41.md)融合了 Gate、Up 和 SwiGLU，但产出的浮点数仍需重新量化才能做 Down。能否让三个投影共用同一张专家分组表？另一个问题是循环层中每个位置都依赖上一个位置的状态，怎样减少线程之间的等待？

## 专家投影

对照同级 Gufo 的 `qwen4exp_engine/rocm/executor_layers.cpp` 中的 `MoeExperts` 和 `kernels_gemm.hip.cpp` 中的 `RoutedF16Gemm`。在 [pair.go](../internal/compute/hip/pair.go) 的每个分组末尾加上 Down 权重地址。[pair.ll](../internal/compute/hip/kernels/pair.ll) 在写入 SwiGLU 结果时就将每四个数按 0、2、1、3 排列，和解出的权重顺序一致，不用单独重排。FP16 表示半精度，每个数占两字节，矩阵乘法仍用单精度累加。

例如一个 token 选中八个专家，Gate 和 Up 共享这个 token 的输入，Down 则要读取八份不同的激活。因此前两次投影按 token 号找输入，Down 按原始槽号找输入。每个槽对应一个 token 和一个专家。权重是 Q5_K 或 Q6_K 时分别按各自的格式还原。Q6_K 每 16 列有一个带符号的缩放系数，编码值要先减 32。最终每槽的 2048 维结果仍用单精度，按原来选中专家的顺序加权。

这条路径需要完整预载，基准开关是 `PERCH_HALF_DOWN=1`，会同时启用融合。未启用时保留原来的激活与 Down 计算。开启后仍可在权重不匹配时回退。投影表里的 half_down_slots 是实际走这条路径的槽数。groups_per_projection 只统计旧的 Down 分组，使用新路径时为零。

## 循环层

参考 Gufo 的 `kernels_gdn.hip.cpp` 中的 `GdnPrefillKernel`，让一个波前内的线程分组处理多行。一个波前是这里一起执行指令的 32 个线程。旧版每行 128 个数用 32 个线程，每个线程持有 4 个数。新版 [delta.ll](../internal/compute/hip/kernels/delta.ll) 每行用 8 个线程，每个线程持有 16 个数，一个波前同时处理 4 行。

为保持浮点加法顺序，线程 0 先合并旧版线程 0 与 16、8 与 24 各自的部分和，然后把两项相加。这样前两轮求和只访问当前线程的寄存器，剩下三轮才需要交换数据。[packed.go](../internal/compute/hip/packed.go) 在超过 8 个位置时启用。单步解码仍用原内核。[quant.ll](../internal/compute/hip/kernels/quant.ll) 的因果卷积循环展开 8 次，让编译器能提前安排相邻位置的读取。

试过每行 4、8、16、32 个线程。选取的 8 线程版在独立测试中，128 档连续 30 次状态更新从 7.144 降至 4.054 ms，256 档从 14.308 降至 8.083 ms。计时为七轮中位数，输入为合成数据。卷积循环展开 2、4、8、16 次时，256 档同样 30 次调用分别约为 1.08、0.79、0.65、0.69 ms。只保留选定的实现和原有解码内核。

## 如何复现

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/build-quant
./scripts/hip-go test -count=1 -p 1 -v ./...
PERCH_PROFILE_DELTA=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDeltaPrefill$'
PERCH_HALF_DOWN=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestWidePrefillScores$'
PROFILE_MOE=false ./scripts/compare-prefill c2c687c
BASE_PAIR=1 PERCH_PAIR=1 BASE_MMQ=1 PERCH_MMQ=1 PERCH_HALF_DOWN=1 PROFILE_BASELINE=true PROFILE_MOE=true ./scripts/compare-prefill c2c687c
```

完整模型对比需要足够内存预载全部专家。脚本不会自行暂停服务。先用固定路由的 [TestPairedExperts](../internal/model/qwen4/gpu_test.go) 检查第 0 层和第 30 层，分别覆盖 Q5_K 和 Q6_K。

## 同机结果

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL。测试期间临时停止空闲的 Gufo。两边都完整预载 20400 MiB 专家，每条提示预热一次再测九轮，只预测首个 token。下表是[预填充中位数](learn_42.csv)，单位为毫秒。每一组都单独重测了基线 `c2c687c`。

|输入 token|默认路径前后|融合路径前后|融合路径耗时降幅|Gufo 历史值|
|---:|---:|---:|---:|---:|
|32|62.201 → 59.870|60.776 → 61.657|−1.45%|72.148|
|64|82.267 → 81.121|81.025 → 78.111|3.60%|83.219|
|128|131.360 → 126.808|123.227 → 118.156|4.12%|109.663|
|256|220.421 → 220.633|204.841 → 188.057|8.19%|146.730|

- default 使用点积，只有循环层和卷积变化。256 档几乎持平，单独内核的提速没有在这组端到端测试中复现。
- combined 两边都开启第 41 步的融合与 MMQ，新版再启用半精度 Down 和新的循环层。128 与 256 档分别达到 1083 和 1361 token/s。32 档反而稍慢。
- down_only 是开发中途尚未改循环层的对照，128 从 125.139 降到 121.671 ms，256 从 200.673 降到 197.258 ms。该组独立测量，不能与 combined 的时间直接相减来估算单项收益。

[投影采样](learn_42_projections.csv)与[阶段采样](learn_42_stages.csv)单独各取三轮的中位数，计时点会带来额外同步。combined 的 256 档全部 81920 个槽都走半精度 Down。Down 从 34.844 降到 27.782 ms，专家整体从 88.201 降到 82.663 ms。每轮先把循环层与混合相加再取中位数，从 88.556 降到 81.816 ms。这两部分合计仍有 164.479 ms。Gufo 的服务端 prompt_ms 来自[第 28 步](learn_28.csv)和[第 36 步](learn_36_gufo.csv)，与 Perch 到首个预测的计时边界不同。

## 数值检查

- [TestDeltaPrefill](../internal/compute/hip/delta_test.go) 对比 9、17、128、255、256 个位置的两种线程布局。所有位置及紧接着的单步解码输出逐项一致。
- [TestPairKernel](../internal/compute/hip/pair_test.go) 用合成权重比较普通单精度投影和直接读取半精度激活的 Down。Q5_K 和 Q6_K 的相对误差分别为 0.0075% 和 0.0251%。
- 在真实模型上，半精度路径与整数 MMQ 参考在 128、256 档的首选 token 都是 3125。完整词表分数的余弦相似度分别为 0.9865353、0.9815586。256 一批和 128 两批的末位置与下一步隐藏向量逐项一致。测试样本有限，半精度 Down 继续默认关闭。

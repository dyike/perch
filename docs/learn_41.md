# 第 41 步　用半精度矩阵指令融合专家 Gate、Up 和激活

## 要弄懂什么

[第 40 步](learn_40.md)读到 Gufo 的 `RoutedPairF16Kernel`。同一个位置经过同一个专家的 Gate 和 Up 时，两次投影使用相同的输入。能否只读一份输入，在寄存器里直接算出两次投影的组合结果？这能给整段预填充节省多少时间？

## 实际测了什么

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL。临时停止空闲 Gufo，依次运行 `1176e80` 和本次代码。两边都启用 MMQ 和 Q8 分块，预载全部 20400 MiB 专家权重。每条提示预热一次、测九轮，只预测首个 token。下表为[预填充中位数](learn_41.csv)，单位毫秒。baseline 是原版，mixed 是开启融合的版本。

|输入 token|原版|融合版|耗时降幅|融合版 token/s|
|---:|---:|---:|---:|---:|
|32|60.688|60.320|0.61%|530.5|
|64|81.384|80.477|1.11%|795.3|
|128|129.797|122.572|5.57%|1044.3|
|256|207.538|203.543|1.92%|1257.7|

短提示的差异很小。256 档仍比 [Gufo 历史 prompt_ms](learn_36_gufo.csv) 的 146.730 ms 多 56.813 ms。两者计时边界不同，未重测 Gufo 或解码。

## 一个波前怎样处理两次投影

- [pair.go](../internal/compute/hip/pair.go) 按专家整理路由槽。一个槽是一个 token 与它选中的一个专家的配对。每块先存 Gate 和 Up 权重的两个设备地址，再存最多 32 个槽号。空位用 65535 标记，禁止写回。只有完整预载、形状与格式匹配的权重才用这条路径。
- [pair.ll](../internal/compute/hip/kernels/pair.ll) 先将输入转换为 FP16，即半精度浮点数。一个波前的 32 个线程协作计算矩阵乘法。16 行权重中前 8 行来自 Gate，后 8 行来自对应的 Up。两半波前各解出 16 列权重，再交换寄存器，拼齐 32 列。两次投影共享同一份输入，结果用 FP32 累加。
- [mmq.ll](../internal/compute/hip/kernels/mmq.ll) 中的 expert_group 供整数与半精度两条路径共用，按需解出 Q4_K 和 Q5_K 的编码、缩放系数和偏移量。原始权重仍按压缩格式保存。
- [packed.go](../internal/compute/hip/packed.go) 选择融合或旧路径。融合内核直接写出 `Gate × sigmoid(Gate) × Up`，也就是 SwiGLU 激活结果，按原槽号排列。Down 仍使用原来的整数点积或 MMQ，需要重新量化激活。Gufo 还能将半精度输出直接交给后续矩阵计算，这一步尚未实现。

## 为什么没有固定用更宽的块

256 档每层有 256 × 8 个槽，40 层合计 81920 个。单独试验交换寄存器的版本时，固定 16 槽补齐到 130816 个，三项合计中位数 48.179 ms。固定 32 槽补齐到 192544 个，用时 50.089 ms。最终根据第 17 个槽是否有效，在 16 和 32 之间选择。这样高频专家能复用一次权重，尾块也能少算空位。最终采样与固定 16 槽的差异不足以证明自适应更快。

## 分项收益去了哪里

[投影采样](learn_41_projections.csv)和[分阶段采样](learn_41_stages.csv)另跑三轮。先对每轮的 Gate、Up、激活求和再取中位数，融合版把三者合计记在 gate_ms。pair_slots 和 pair_padded 分别是有效槽和补齐后的槽数。

|输入|Gate + Up + 激活 ms|Down ms|整个专家阶段 ms|
|---:|---:|---:|---:|
|128|41.442 → 34.234|21.955 → 23.191|67.233 → 61.311|
|256|60.719 → 48.716|32.740 → 33.817|99.242 → 88.755|

256 的前三项合计下降 19.8%，整段预填充只下降 1.92%。分项采样在投影之间额外等待 GPU，融合版少了两处计时等待。半精度舍入也会影响后续层选中的专家，256 档逐层不同专家数的总和从 4761 变为 4795。不能直接把分项差值当成端到端节省的时间，也无法从这些数据精确拆出每个原因的贡献。

## 如何复现

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/build-quant
./scripts/hip-go test -count=1 -p 1 -v ./...
PERCH_PAIR=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestWidePrefillScores$'
BASE_MMQ=1 PERCH_MMQ=1 PERCH_PAIR=1 PROFILE_BASELINE=true PROFILE_MOE=true ./scripts/compare-prefill 1176e80
```

最后两项需要有足够内存预载专家。脚本不会管理其他服务。对比目录的 projection-savings.csv 新增 gate_up_activation_saved_ms，可直接检查每轮三项之和。

[TestPairKernel](../internal/compute/hip/pair_test.go) 用合成权重与未量化输入的 FP32 投影对照，Q4_K 和 Q5_K 相对误差分别为 0.058% 和 0.048%。[TestPairedExperts](../internal/model/qwen4/gpu_test.go) 用真实首层和固定路由对比两种专家输出，相对误差约 0.64%。完整模型的 128 和 256 档首选 token 都是 3125，融合前后词表分数的余弦相似度分别为 0.9873021、0.9809858。串行与并行的融合结果逐项一致。两条提示无法证明长文本生成质量，融合路径默认关闭。

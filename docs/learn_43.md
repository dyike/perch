# 第 43 步　融合残差升维与混合，将专家块扩至 64 槽并常驻归一化权重

## 要弄懂什么

[第 42 步](learn_42.md)之后，256 档预填充仍比 Gufo 历史值慢约 40 ms。对照同级 Gufo 的 `qwen4exp_engine/rocm/executor_layers.cpp` 和 `kernels_gemm.hip.cpp`，有三个直接可落地的带宽和复用差距：

1. 每层 `hc_attn` 和 `hc_ffn`（共 80 次）先把 256 维瓶颈投影到 8192 维门控张量写回显存，再启动 `hc_mix` 读回做四路加权混合，仅中间 `gate` 就带来 1.34 GB 读写。能否直接复用已有分块 Q8 权重，在同一个内核里完成升维与四路混合？
2. 路由专家融合块上限只有 32 个槽，256 档下高频专家常有 40~100+ 槽，导致同一份 Gate/Up/Down 权重被拆成多块重复读取。把块上限扩到 64 槽并按 16 / 32 / 48 / 64 自适应分派能省下多少时间？
3. 残差归一化每轮在主机端解包并上传 80 次 `hc_*_norm` 和 60 次 `ssm_a` / `ssm_dt.bias`，且 `residual_norm` 使用标量读写。能否把这些小权重常驻显存，并将读写向量化？

## 改动了哪些代码

- **融合 HC 升维与四路混合**：参照 Gufo `DenseF16GEMMKernel<kHcMix>`，在 [wmma.ll](../internal/compute/hip/kernels/wmma.ll) 新增 `@wmma_hc_mix`，在 [packed.go](../internal/compute/hip/packed.go) 的 `MixStreams` 中对已分块的 `hc_up`（`8192×256` Q8_0）直接按四条残差流循环计算 WMMA 并累加 `normalized * sigmoid(gate) * 0.25`，省去中间 `gate` 写回与 `hc_mix` 启动。
- **64 槽自适应专家块与向量化半精度写回**：参照 Gufo `RoutedPairF16Kernel` 的大块复用思路，将 [pair.go](../internal/compute/hip/pair.go) 的 `pairRows` 从 32 扩到 64（`pairWords = 19`），[mapped.go](../internal/compute/hip/mapped.go) 的 `tableBytes` 扩至 48 KiB；[pair.ll](../internal/compute/hip/kernels/pair.ll) 的 `@dispatch_pair` 根据第 16、32、48 槽是否有效分别进入 1 / 2 / 3 / 4 组累加路径，同时把 `@pair_store` 的半精度输出合并为 32-bit `<2 x half>` 存储。
- **常驻归一化与门控权重、向量化残差归一化**：在 [gguf.go](../internal/model/qwen4/gguf.go) 的 `Prepare` 中将 `.hc_attn_norm.weight`、`.hc_ffn_norm.weight`、`.ssm_a`、`.ssm_dt.bias` 一并上传显存，经 [experts.go](../internal/compute/experts.go)、[model.go](../internal/model/qwen4/model.go)、[prefill.go](../internal/compute/hip/prefill.go) 和 [packed.go](../internal/compute/hip/packed.go) 直接传递设备指针，省去主机端重复 `values()` 分配和 `writeInput` 上传；[residual.ll](../internal/compute/hip/kernels/residual.ll) 改为 `<4 x float>` 向量加载与写回，累加仍保留 FP64 以与主机参考逐项一致。
- **复用半精度输入打包**：在 [prefill.go](../internal/compute/hip/prefill.go) 增加 `denseWith`，使注意力层的 Q/K/V 以及共享专家的 Gate/Up 复用同一份 `pack_half` 结果。

## 排除了哪些负优化

实测中同时验证过两项未保留的改动：
- 将 `residual_norm` 累加改为 FP32 会在 `TestMultiTokenPrefill` 和 `TestWidePrefillScores` 引入 1 ULP 偏差，因此保留 FP64 累加、仅向量化读写。
- 四波前共享 4 KiB LDS 的 Q8_0 GEMM（`@wmma_lds4`）在 `profile-dense` 实测中因每个 K32 块需两次工作组栅栏同步，256 档 `qkv` 反而从 554 µs 升至 643 µs，且 256 档输入本身已常驻 L2/MALL，因此未保留。

## 如何复现

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/build-quant
./scripts/hip-go test -count=1 -p 1 ./...
PERCH_HALF_DOWN=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestWidePrefillScores$'
PROFILE_MOE=false ./scripts/compare-prefill a7c91e4
BASE_HALF_DOWN=1 BASE_PAIR=1 BASE_MMQ=1 PERCH_HALF_DOWN=1 PERCH_PAIR=1 PERCH_MMQ=1 PROFILE_BASELINE=true PROFILE_MOE=true ./scripts/compare-prefill a7c91e4
```

## 同机结果

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL。测试期间临时停止空闲的 Gufo 服务。两边均预载全部 20400 MiB 专家，每条提示预热 1 次、测 9 轮取中位数，只预测首个 token。下表来自[预填充中位数](learn_43.csv)，单位毫秒，基线为 `a7c91e4`。

|输入 token|默认路径前后|融合路径前后|融合路径降幅|融合版 token/s|Gufo 历史值|
|---:|---:|---:|---:|---:|---:|
|32|58.893 → 57.308|59.600 → 57.926|2.81%|552.4|72.148|
|64|79.663 → 76.966|79.259 → 73.675|7.05%|868.7|83.219|
|128|124.551 → 119.900|117.348 → 110.384|5.93%|1159.6|109.663|
|256|207.634 → 208.839|186.398 → 171.666|7.90%|1491.3|146.730|

在三轮独立的[分阶段采样](learn_43_stages.csv)与[投影采样](learn_43_projections.csv)中，融合路径 256 档的分项变化为：
- 循环层与残差混合合计从 77.9 ms 降至 70.7 ms（单轮节省 6.26~9.56 ms）。
- 专家阶段从 81.2 ms 降至 75.8 ms（单轮节省 4.74~7.52 ms），其中融合 Gate+Up+SwiGLU 从 49.3 ms 降至 44.9 ms，半精度 Down 从 26.5 ms 降至 25.7 ms。
- 其他主机开销单轮节省 1.52~1.83 ms。

128 档已基本追平 Gufo 历史值（110.384 vs 109.663 ms，差距 0.66%）；256 档吞吐提升至 1491 token/s，与 Gufo 历史值的差距从 28.2% 缩窄至 17.0%（24.9 ms）。

## 数值检查

- [TestFusedHCMix](../internal/compute/hip/prefill_test.go) 在 `n = 9, 17, 32, 64, 256` 下对比分离的 `wmma_tile2 + hc_mix` 与融合的 `wmma_hc_mix`，所有输出逐 bit 一致。
- [TestPairTable](../internal/compute/hip/pair_test.go) 验证 64 槽上限（284 块）无漏槽、无重复；[TestPairKernel](../internal/compute/hip/pair_test.go) 覆盖 1~4 组全部自适应路径，Q4_K / Q5_K 融合相对误差约 0.058% / 0.048%，Q5_K / Q6_K 半精度 Down 相对误差约 0.0071% / 0.0254%。
- 真实模型 `TestWidePrefillScores`（`PERCH_HALF_DOWN=1`）下，128 与 256 档首选 token 仍为 3125，词表分数余弦相似度分别为 `0.9865353` 与 `0.9815586`，与第 42 步完全一致。

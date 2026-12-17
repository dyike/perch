# 第 44 步　独立复测第 43 步的预填充优化

## 这次要验证什么

第 43 步报告了融合路径下的加速。这次保留原工作区，不改推理实现，重新将它和提交 `a7c91e4` 对照。除了预填充耗时，还要看同一种计算路径在改动前后是否给出相同的词表分数，以及下一步解码是否受影响。

查看了 [wmma.ll](../internal/compute/hip/kernels/wmma.ll) 的升维与四路混合融合、[pair.go](../internal/compute/hip/pair.go) 的 64 槽分组和 [prefill.go](../internal/compute/hip/prefill.go) 的输入复用。下面比较这些改动一起生效的结果，没有逐项开关，无法把全部收益归给某一个内核。

## 复现命令

在 Radeon 8060S 上使用同一份 Qwen4-35B-A3B UD-Q4_K_XL。每条提示预热一次，测九次取中位数，均完整预载 20400 MiB 路由专家。每次只预测第一个 token。两个版本分别构建，先跑基线再跑工作区。未重测 Gufo 服务，也没有停止本机其他服务。

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
export RUNS=9 REQUIRE_EAGER=true
BASE_HALF_DOWN=1 BASE_PAIR=1 BASE_MMQ=1 PERCH_HALF_DOWN=1 PERCH_PAIR=1 PERCH_MMQ=1 PROFILE_BASELINE=true PROFILE_MOE=true ./scripts/compare-prefill a7c91e4
PROFILE_MOE=false ./scripts/compare-prefill a7c91e4
PERCH_HALF_DOWN=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestWidePrefillScores$'
./scripts/hip-go test -count=1 -p 1 -v ./...
./scripts/compare-prefill-scores a7c91e4
```

[逐轮结果](learn_44.csv)中 default 是默认整数点积，combined 同时打开专家融合、半精度 Down 和 MMQ。baseline 表示旧提交，current 表示第 43 步的工作区。两次比较都保持各自的开关一致。

## 预填充结果

|输入 token|默认路径前后 ms|耗时下降|融合路径前后 ms|耗时下降|融合版 token/s|
|---:|---:|---:|---:|---:|---:|
|32|58.130 → 57.546|1.00%|59.757 → 59.120|1.07%|541.3|
|64|78.334 → 77.347|1.26%|77.012 → 75.472|2.00%|848.0|
|128|123.953 → 123.703|0.20%|119.720 → 111.088|7.21%|1152.2|
|256|213.841 → 202.321|5.39%|188.045 → 173.143|7.92%|1478.5|

融合路径的 128 档旧版九轮为 117.643 至 122.539 ms，新版为 106.734 至 112.847 ms。256 档旧版为 184.237 至 191.622 ms，新版为 170.088 至 181.574 ms。两档各自的样本区间都没有重叠。[第 43 步](learn_43.csv)记录的降幅为 5.93% 和 7.90%，本次再次观察到加速。

默认路径的结果较不稳定。128 档本次仅下降 0.20%，256 档本次下降 5.39%，上轮却增加 0.58%。每组只测了一次进程启动后的九轮，无法排除温度、频率以及固定测试顺序的影响。

[分阶段采样](learn_44_stages.csv)另跑三轮。融合路径 256 档的专家阶段中位数从 81.014 降到 77.498 ms。每轮先合并循环层和残差混合再取中位数，得到 79.693 → 76.217 ms。分项采样增加了同步，不能把各项中位数相加来还原正式计时。

[第 28 步](learn_28.csv)和[第 36 步](learn_36_gufo.csv)中 Gufo 的 128、256 档分别是 109.663 和 146.730 ms。融合版仍分别多用 1.425 和 26.413 ms，约 1.3% 和 18.0%。Gufo 使用服务端 prompt_ms，Perch 计到预测首个 token，不能凭 128 档判定两者已经同速。

## 跨版本数值检查

新增 [compare-prefill-scores](../scripts/compare-prefill-scores) 和[测试代码](../scripts/testdata/prefill_scores_test.go)。脚本从 Git 导出基线，通过 Go 的 overlay 机制让两个版本运行同一份测试，分别编译并加载各自的 GPU 内核。对固定提示的前 17、65、128、255 和 256 个 token，检查预填充和接下来一步解码。先排除非有限值，再按小端顺序记录全部 FP32 词表分数的 SHA-256 摘要，同时比较首选 token。step 为 0 表示预填充，为 1 表示输入首选 token 后再解码一步。

两条路径、五个长度和两个步骤合计 20 组，每组 248320 个分数。[全部摘要](learn_44_scores.csv)和首选 token 在相同路径的新旧版本间均一致。该结果只覆盖上述提示与步骤，不代表不同精度路径彼此等价，也没有测量持续解码速度。Go 测试、HIP 全量测试、开启半精度 Down 的 TestWidePrefillScores 和 HIP vet 均通过。

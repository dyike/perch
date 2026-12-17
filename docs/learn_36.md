# 第 36 步　把 256 个位置放进一批，减少专家和循环层的中间读写

## 128 和 256 的差距从哪里来

上一版最多一次处理 128 个位置。输入 256 个 token 时，前 128 个位置跑完 40 层，再带着历史状态处理后 128 个。同一层即使两次选中了相同的专家，也得分别读取权重。把两批合并后，层内可以一起给这些位置分组。对原本就能放进一批的 128 个位置，还需要减少每层实际做的工作。

本机 Radeon 8060S 上使用 Gufo 同一份 Qwen4-35B-A3B UD-Q4_K_XL。临时停止空闲的 Gufo 服务，先跑提交 `7a5a581`，再跑工作区。两边都预载 20400 MiB 路由专家，另有约 1779 MiB 的 Q8 重排权重。每种输入先预热一次，再取 9 次中位数。表内为毫秒，降幅按旧版耗时计算。

|输入 token|旧版 Perch|本轮 Perch|耗时降幅|Gufo|本轮 / Gufo|
|---:|---:|---:|---:|---:|---:|
|32|67.033|63.925|4.64%|72.148|0.886|
|64|94.009|91.862|2.28%|83.219|1.104|
|128|155.172|147.044|5.24%|109.663|1.341|
|256|305.323|270.753|11.32%|146.730|1.845|

[Perch 中位数](learn_36.csv)计到首个预测。Gufo 用服务报告的 prompt_ms，前三项沿用[第 28 步](learn_28.csv)，[256 的 5 次实测](learn_36_gufo.csv)单独补测，关闭提示缓存。两者的计时边界不同，倍数只作参考。固定长输入重复了同一段文本，专家分布可能比一般长文集中。这轮只生成一个 token，未测持续解码吞吐。

## 动了哪些地方

1. [批次上限](../internal/compute/experts.go)改为 256。[预填充](../internal/model/qwen4/bench.go)仍按时间顺序推进。每个位置选 8 个专家，最多 2048 个路由槽。工作区和映射区随上限增长，单个 FP32 工作区从 16 MiB 增到 32 MiB。每批的专家槽按同一层同一专家合并，写回时恢复原顺序。
2. [专家激活](../internal/compute/hip/kernels/quant.ll)和[整数打包](../internal/compute/hip/kernels/dot.ll)共享计算。SwiGLU 用一路输出控制另一路通过多少。过去先把乘积写成浮点数组，再读回来按 16 个值一组转成 8 位整数。现在直接从寄存器打包。256 个位置每层省掉一次 4 MiB 写入和一次 4 MiB 读出。计时里这部分量化已计入激活，比较旧数据要合看激活和 Down 投影。
3. [矩阵分块](../internal/compute/hip/kernels/wmma.ll)让同一组线程最多用一份权重处理四块输入，每块 16 个位置。WMMA 是 GPU 的矩阵乘加指令。用 `scripts/profile-dense` 试验时，128 个位置的 QKV 投影从约 329 降到 297 微秒，但 2048 行的输出投影从 117 升到 137 微秒。[调度](../internal/compute/hip/prefill.go)因此按输入长度和矩阵形状选一、二或四块。
4. [循环层](../internal/model/qwen4/model.go)用 32 对门控参数决定保留多少历史、写入多少新信息。[HIP 后端](../internal/compute/hip/packed.go)把原始投影留在设备上，[门控内核](../internal/compute/hip/kernels/gates.ll)直接写出下一次状态更新需要的系数。OCML 是 ROCm 提供的设备数学库，构建时链接双精度指数和对数函数，保持 Go 原先的计算精度。缺少相应文件时仍由 Go 变换这 64 项。主干投影仍在 GPU 执行，无需 cgo。

## 下一处瓶颈

[分阶段测试](learn_36_profile.csv)另跑三次，按列取中位数。128 的专家、循环层和残差混合各用 77.9、26.6、31.2 ms，256 则为 121.7、50.5、52.9 ms。分项测试会同步 GPU，不能直接拿各列之和代替正式基准。

[专家分项](learn_36_moe.csv)里，256 的 Gate、Up、Down 三次投影各约 37.9、34.2、35.7 ms。[逐层路由](learn_36_routes.csv)显示 81920 个槽中有 65586 个属于一次被至少 16 个位置选中的专家，占 80%。目前一组最多复用 8 个位置。下一步值得单独测试高频专家使用矩阵分块，保留低频专家的小组点积路径。即便缩短专家时间，循环层和残差混合也仍需优化。

## 复现

在仓库根目录执行。对照脚本从 Git 导出旧版本，双方共用[四条输入](../scripts/prefill-prompts)，各用自己的默认批次。脚本不会操作其他服务，可用内存不足以完全预载时会报错。

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/compare-prefill 7a5a581
./scripts/profile-dense
./scripts/build-quant
./scripts/hip-go test -p 1 -count=1 ./...
```

只测 256 时可以用下面的命令拆开比较。最后一条需要已运行的 Gufo 服务，平时直接使用历史数据。

```bash
source scripts/prefill-prompts
BATCH=128 RUNS=9 ./scripts/bench-prefill "${prompts[3]}"
BATCH=256 RUNS=9 ./scripts/bench-prefill "${prompts[3]}"
PERCH_DEVICE_GATES=false RUNS=9 ./scripts/bench-prefill "${prompts[3]}"
GUFO=true MODES=mixed BATCH=128 RUNS=5 ./scripts/bench-prefill "${prompts[3]}"
```

[GPU 单测](../internal/compute/hip/prefill_test.go)检查 129、255、256 等长度的尾块，并逐字比较融合前后的整数、缩放系数和整数和。[真实模型测试](../internal/model/qwen4/gpu_test.go)比较 128 两批与 256 一批的最后一个隐藏向量及再输入一个 token 后的向量，合计 4096 个分量逐项相同。另有五组中英文提示检查设备路径和主机中转路径的全词表分数。

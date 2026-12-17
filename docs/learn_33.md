# 第 33 步　跨层复用 GPU 输入，一次计算多行专家投影

## 目标

第 32 步的 128 token 预填充耗时 196.822 毫秒，专家阶段接近整个过程的一半。先检查两个每层都会遇到的问题。一个专家组的输入能否拿来算多个输出行？上一个算子的输出能否留在 GPU，直接作为下一个算子的输入？

## 专家矩阵的两个复用方向

阅读同级 Gufo 的 `src/families/qwen/qwen4exp_mmq/moe_wave32.hip.cpp`，注意 `sum[t][r]` 的两个下标。t 是选中同一专家的不同位置，r 是同一个矩阵的不同输出行。上一步主要调节 t，一行权重服务多个位置。这次调节 r，让多个输出行共用同一批位置和输入。

- [dot.ll](../internal/compute/hip/kernels/dot.ll) 的 route_rows 让一个波前，也就是同时执行指令的 32 个线程，计算 Gate 和 Up 的 2 行或 Down 的 8 行。[prefill.go](../internal/compute/hip/prefill.go) 配套缩小网格。Gate 和 Up 分为四块，每块 64 个波前。Down 保持连续调度。其他形状沿用通用计算路径。
- [quant.ll](../internal/compute/hip/kernels/quant.ll) 的 add_peer 把各线程的局部和按 16、8、4、2、1 的距离依次相加。原先每轮按地址交换数据，反汇编中可见 ds_bpermute 和等待指令。改用 permlanex16 对调前后半组，组内由 DPP 指令直接选取其他线程的寄存器。加法顺序保持不变。这个函数也用于其他投影，因此整段性能变化包含专家以外的收益。

开发时对同一条 128 token 提示测三次，Gate 和 Up 固定每波前 2 行。Down 分别计算 4、8、16 行的中位数为 31.003、28.592、29.948 毫秒。试验期间 Gufo 仍然驻留，最终采用 8 行。要复测这组选择，同时改 route_rows 的 batch 和 groupedProject 中 Down 的网格除数，然后执行下方脚本。两处必须保持一致，否则会漏算或越界。

## 哪些数据需要主机读取

[模型调度](../internal/model/qwen4/model.go)在第 0 层及 PLE 之后使用设备残差。此后 39 次专家调用、29 次循环层调用都需要 2048 维主向量。过去每次合成主向量后都先复制到 Go，用到它时又复制回 GPU 工作区。128 个位置的主向量正好是 1 MiB。

1. [MixStreams](../internal/compute/hip/packed.go) 预留输入区开头给主向量，将归一化结果后移。下一次 Experts 或 Recurrent 传入 nil，后端核对批大小和投影类型后直接复用这块内存。[图缓存](../internal/compute/hip/graph.go) 把是否保留主向量纳入键，避免重放时写错地址。
2. 专家层仍需 Go 根据 256 个分数选出 8 个专家。循环层仍需 Go 变换 64 个门控参数。把这两种小投影放在主向量生成之后，统一取回小投影和四个写回系数。循环层因此每层减少一次同步。
3. 每个专家层省两份主向量拷贝，每个循环层省三份，后者原先还要把主向量传给单独的门控投影。因此每次 128 token 预填充少复制约 165 MiB。这个数按切片长度估算，映射内存中的实际总线流量还受缓存影响。

## 复现

```sh
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
# 同一台设备先跑第 32 步的版本
mkdir -p build
old=$(mktemp -d build/base33-XXXXXX)
git archive 70ed4b7 | tar -x -C "$old"
(cd "$old" && REQUIRE_EAGER=true RUNS=9 ./scripts/bench-prefill)
# 同一套新内核，分别开关主向量回传
REQUIRE_EAGER=true RUNS=9 MODES="hostmix mixed" PROFILE_MOE=true ./scripts/bench-prefill
./scripts/hip-go test -p 1 -count=1 -v ./...
```

[脚本](../scripts/bench-prefill)只运行 Perch。完整预载前需留出足够 GPU 可用内存。hostmix 保留原来的主机回传路径，mixed 启用设备复用。两条路径都使用 GPU 做矩阵运算。[真实模型测试](../internal/model/qwen4/gpu_test.go)对五组中英文输入比较两条混合精度路径的完整词表分数，要求逐项相等。与单精度参考比较时，五组首选 token 一致，最低余弦相似度为 0.985484。单精度测试还覆盖 129 个位置跨批续算以及图重放。

## 同轮结果

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL。临时停止空闲 Gufo 服务，完整预载 20400 MiB 专家权重，每种组合独立启动，预热一次，再跑九次取中位数。只生成一个 token。以下单位为毫秒。旧版和新版均在本轮测试，[完整中位数](learn_33.csv)里 step32 对应提交 70ed4b7。

|输入 token|旧版|新内核加主机回传|新内核加设备复用|相对旧版耗时降低|[Gufo 历史](learn_28.csv)|当前耗时比|
|---:|---:|---:|---:|---:|---:|---:|
|32|79.458|72.504|70.136|11.7%|72.148|0.972×|
|64|117.960|110.370|105.266|10.8%|83.219|1.265×|
|128|196.120|181.288|181.284|7.6%|109.663|1.653×|

三种配置的首词 ID 均为 13、1018、3125。Gufo 取历史服务端 prompt_ms，Perch 计至进程内首词选择完成。32 token 的差异很小，不能据此判断谁更快。128 token 仍有 71.621 毫秒差距，主向量复用在这个长度只差 0.004 毫秒，无法从这组数据确认其单独收益。

[分项计时](learn_33_profile.csv)中，128 token 的映射内存同步从[上次](learn_32_profile.csv)的 193 次降到 164 次，专家阶段从 98.364 降到 86.276 毫秒。[专家分项](learn_33_moe.csv)的 Gate、Up、Down 中位数为 26.059、22.517、28.590 毫秒。分项计时会在算子间额外同步。减少同步次数并不保证同步总时间等比例减少，等候时间包含前面尚未完成的 GPU 计算。后续优先解决专家层反复读权重的成本，暂缓单个激活函数等局部微调。

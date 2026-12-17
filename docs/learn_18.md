# 18. 让专家中间值留在 GPU 上

## 已经在 GPU 上做矩阵乘法，为什么还要改？

第 17 步里，GPU 每算完一次投影，就把向量传回 Go。下一次投影又把输入传回 GPU。选出 8 个专家之后，路由专家有 gate、up、down 三次投影，共享专家也有三次，再加一个控制共享专家贡献的标量，一层需要读回 7 次。

本次对照同级 Gufo 的 `src/families/qwen/qwen4exp_model/reference.cpp` 中两类专家的计算顺序，把中间向量保留在设备上。每层只读回一次混合结果，40 层每生成一个 token 少读回 `(7 - 1) × 40 = 240` 次。这里仅统计选出专家之后的结果读回。输入、路由系数和专家地址表仍要上传，缓存未命中时也要上传权重。

## 一条命令复测

在 Linux amd64 的 Radeon 8060S 上，从仓库根目录执行。环境和本地 Gufo 服务配置见[第 17 篇](learn_17.md)。

```sh
./scripts/test-qwen4 -compare-split -compare-transfers=false
```

[脚本](../scripts/test-qwen4 -compare-split -compare-transfers=false)先重新编译 gfx1151 GPU 内核，记录 Go 版本、Git 版本、内核摘要和命令，关闭 Go 测试缓存执行真实模型测试，成功后才启动[基准程序](../cmd/qwen4bench/main.go)。每次在 `build/bench/` 新建一份带时间戳的日志，包含预热输出、逐轮耗时、缓存命中、上传量和中位数。日志保存在本机，脚本和实验结论随代码入库。

| 目的 | 命令 |
|---|---|
| 双方生成相同的短文本 | `./scripts/test-qwen4 -compare-split -compare-transfers=false -tokens 7` |
| 复测小缓存 | `./scripts/test-qwen4 -compare-split -compare-transfers=false -cache-mib 1024` |
| 跳过 Gufo，只比较 Perch 两条 GPU 路径 | `./scripts/test-qwen4 -compare-split -compare-transfers=false -gufo=false -cache-mib 0` |
| 每组预热后多测几轮 | `./scripts/test-qwen4 -compare-split -compare-transfers=false -runs 5` |
| 换模型目录，测试和基准共用 | `PERCH_QWEN4_DIR=/path/to/UD-Q4_K_XL ./scripts/test-qwen4 -compare-split -compare-transfers=false` |

本篇命令传入 `-compare-split`。日志里带 `split` 的行是第 17 步的分步 GPU 投影，带 `cache` 的行启用专家权重缓存。第 20 步起，本篇的 GPU 混合对照读 `-copy` 行。下表来自第 18 步，复现当时的完整代码请查看提交 `e395566`。直接运行 `./scripts/hip-go run ./cmd/qwen4bench` 默认只测最新版和 Gufo，需要先运行 `./scripts/build-quant`。

## 这次改了哪段计算

- [model.go](../internal/model/qwen4/model.go) 中 `moe` 仍用 GPU 计算路由分数，在主机上选出 8 个专家并归一化。旧路径 `splitExperts` 作为对照。新路径通过[设备无关的矩阵描述](../internal/compute/experts.go)把权重交给后端。
- [packed.go](../internal/compute/hip/packed.go) 的 `project` 直接接收设备地址。`Experts` 依次提交两类专家的投影、激活和加权求和。它们在同一条 GPU 执行队列上按顺序运行，所以共享专家可以复用路由专家已经用完的临时空间。
- [quant.ll](../internal/compute/hip/kernels/quant.ll) 中 `swiglu` 把激活和逐元素相乘合在一起。每个线程计算一个特征，执行 `gate × sigmoid(gate) × up`。`mix_experts` 把 8 个输出按路由系数相加，再加上共享专家输出乘以它自己的门控系数。整段仍由多个 GPU 内核完成。

## 实测与核对

同一份 UD-Q4_K_XL，输入 `Hello`，生成 16 个 token。每组预热一次、正式跑三次，各列取中位数。每轮重置生成历史，缓存组共享已预热的专家权重。

| 实现 | 首个 token 毫秒 | 到末个 token 毫秒 | 解码 token/s |
|---|---:|---:|---:|
| Perch 分步 | 100.65 | 1515.34 | 10.61 |
| Perch 中间值留在 GPU | 94.04 | 1417.58 | 11.38 |
| Perch 分步，4 GiB 缓存 | 88.96 | 1325.99 | 12.13 |
| Perch 中间值留在 GPU，4 GiB 缓存 | 82.10 | 1217.61 | 13.21 |
| 本机 Gufo，开启 MTP | 49.76 | 311.46 | 57.39 |

无缓存提升约 7.3%，4 GiB 缓存下提升约 8.9%。正式测量时两条缓存路径都命中 15360/15360。重复固定提示词有利于命中，不能直接预测长对话速度。Gufo 使用本机 HTTP 流式服务和多 token 推测解码，Perch 使用进程内逐 token 计时。

[真实权重测试](../internal/model/qwen4/gpu_test.go)在编号 0 和 30 的两层比较新旧路径各 2048 个输出特征，最大绝对误差均为 `2.98e-8`。另外用只有 8 MiB 的缓存检查同时存在常驻权重和临时权重的情况。基准的四组 Perch 输出 ID 逐个相同。Gufo 从第 8 个 token 起仍与 Perch 分叉，程序会报告文本是否相同，不能据此认定两套引擎已经数值对齐。

把长度改为 7 后，两边文本相同。4 GiB 缓存组的分步路径为 12.34 token/s，新路径为 13.64 token/s，Gufo 为 58.06 token/s。

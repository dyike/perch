# 82. Gufo 0.43.0 与 Perch 的 4K 专家投影对照

同一台 Radeon 8060S、同一份 Qwen4-35B-A3B UD-Q4_K_XL。把批次、专家槽数和中间精度调到 Gufo 的设置后，Perch 能否用同样的时间算完一层？

## 参数如何对应

[命令行](../cmd/perch/qwen4_hip.go)的普通单请求 GPU 路径默认选择 `-profile gufo`。用 `-profile mixed` 对照原来的分块与精度，用 `-profile mixed -half-output` 单独切换降维输出精度。整步图与主机解码仍使用旧路径。两边测试都关闭 MTP，聊天默认开启。

| 参数 | Gufo 0.43.0 对照 | Perch gufo 配置 |
|---|---|---|
| 上下文、会话、测试采样 | 16384，单会话，贪心 | 相同 |
| 本次 4096 Token 输入 | 一批 | 一批，旧配置最多 1024 |
| 每个位置选出的专家 | 8 | 8 |
| 同一专家每块最多处理的槽 | 128 | 128，旧路径 64 |
| 门控和升维的工作组 | 256 线程，64 行输出 | 相同 |
| 专家降维输出 | FP16 | 宽批 FP16，末层只取最后位置时仍用原内核 |
| 残差与混合 | 支持 BF16 残差、FP16 归一化向量和 INT8 投影输入 | 对齐的宽批上按层切换，保留 FP32 回退 |
| 单请求贪心 MTP | 最多 7 个候选，低于 0.75 停止扩展，第二个起低于 0.30 舍弃末候选 | 相同，历史复制另行判断 |

Gufo 的 [投影实现](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp)以 128 个槽为一块。Perch 旧入口 gate128 中的 128 指输出行数。[新内核](../internal/compute/hip/kernels/pair.ll)把一份任务表扩到 128 个槽，供门控、升维和降维共用。每个槽对应一个输入位置选中的一个专家。降维时分开写偶数列和奇数列，[合并内核](../internal/compute/hip/kernels/quant.ll)用 FP32 对八个专家加权求和，再恢复列顺序。

[残差更新](../internal/compute/hip/kernels/residual.ll)在合适的专家输出之后写 BF16，下一次更新读回，舍入中点取偶数。当前行归一化仍使用尚未截短的值。[混合内核](../internal/compute/hip/kernels/wmma.ll)读取 FP16 归一化向量。该路径要求输入至少 96 行、行数为 32 的倍数、映射区和对应的投影权重可用。短批、首层 PLE 与末层有独立处理。FP16 和 BF16 都占两个字节，前者保留更多有效数字，后者能表示更大的数值范围。

[草稿策略](../internal/model/qwen4/gufo.go)参照 Gufo 的 [单请求阈值](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/mtp_policy.hpp)、[模型配置](https://github.com/gufo-org/gufo/blob/v0.43.0/src/models/qwen4_35b_a3b/traits.cpp)和[历史匹配](https://github.com/gufo-org/gufo/blob/v0.43.0/src/runtime/speculative/prompt_lookup.hpp)。匹配 3 个词元的键，最多检查最近 16 个候选，通常匹配 12 至 64 个词元，恢复复制时最少 5 个。已接受至少一半复制词元时，下一次可在上次结束位置向前 8、向后 512 的窗口内恢复。这里只对照单请求贪心模式，未实现 Gufo 的结构化字段拼接、采样和多会话推测策略。

## 相同参数下的时间差

[三轮 GPU 事件数据](learn_82_kernels.csv)为热身后每轮主队列的分组耗时。每轮分别求和后再取中位数。Perch 的专家时间包含末层只取最后位置的调用。

| 4096 Token | Gufo ms | Perch gufo ms | 差值 ms |
|---|---:|---:|---:|
| 门控和升维 | 178.435 | 339.569 | 161.134 |
| 降维 | 116.344 | 165.587 | 49.243 |
| 两项合计 | 294.779 | 505.156 | 210.377 |
| 注意力主体 | 66.235 | 120.359 | 54.124 |

两边门控和降维各调用 40 次。Gufo 在工作组内用共享内存分阶段装载输入并预取下一个权重块，Perch 的各波前仍直接读入。Gufo 还将专家合并和残差更新融合，Perch 仍分开提交。两边注意力的工作划分也不同。这些数据定位了差距所在，无法把整段差距归因于某一个参数。

[Gufo 探针](../scripts/testdata/gufo_profile.ll)仅加载在临时 Linux x86-64 测试容器里，记录普通 hipLaunchKernel 调用，在已有的流同步点读取时间，跳过图捕获。[统计脚本](../scripts/testdata/gufo_profile.py)筛选包含 40 层专家投影的同步区间。其他库内部的提交、图回放和区间外的操作可能没有计入。主队列和并行队列的耗时不能直接相加。Gufo 带探针的三轮请求为 1299.438、1270.166、1279.073 ms，首个输出均为 When。

## 无计时事件的 Perch 复测

在同一进程交替运行两套配置，清空前缀，使用相同的英文输入。每档预热生成 8 个词元，正式测七轮，每轮只生成一个，取中位数。[逐轮数据](learn_82.csv)中 optimized=0 是 mixed，1 是 gufo。两条路径的预热输出在五档上都一致，仍可能因舍入在其他输入上产生不同文本。

| 输入 | mixed ms | gufo ms | gufo 耗时增幅 |
|---:|---:|---:|---:|
| 128 | 93.050 | 94.807 | 1.89% |
| 256 | 138.074 | 141.506 | 2.49% |
| 512 | 225.800 | 232.957 | 3.17% |
| 1024 | 430.296 | 433.876 | 0.83% |
| 4096 | 1789.974 | 1856.002 | 3.69% |

4K 的映射区同步从 14 次降到 5 次。连续运行时机器存在内存压力，[主干](../internal/model/qwen4/model.go)跨请求复用了部分临时向量，保留给 MTP 和多会话的输出独立分配。复测仍有一轮 2380.392 ms。4096 上限会扩大 GPU 和映射工作区，切回 mixed 会缩小实际分块，但不会缩小已按上限分配的工作区。

## 复现

逐条执行，避免两个基准同时使用 GPU。Gufo 探针额外需要 clang 和 Podman。前两条分别测内核，第三条比较两种 Perch 路径，最后两条验证满批槽号、BF16 舍入、MTP、前缀和长上下文。

```bash
./scripts/test-gufo-prefill --profile
./scripts/test-prefill --gufo-profile
./scripts/test-prefill --gufo
./scripts/test-mixed --gufo
./scripts/test-context --gufo
```

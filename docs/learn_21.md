# 21. 跟 Gufo 学 GPU 选词和图重放

## 第 8 个 token 为什么不同？

先固定已经看到的文字 `Hello, I'm trying to use the`，只看紧随其后的一个位置。这是从 `Hello` 开始连续生成时的第 8 个 token。两位候选都是带前导空格的片段，一个是双引号，另一个是 `new`。

```sh
./scripts/test-qwen4 -probe-prefix
```

[诊断程序](../cmd/qwen4bench/probe.go)向本地 Gufo 请求前五个候选的对数概率，并检查提示长度、缓存和生成前缀。Perch 按 ID `9419 11 353 2688 4313 310 958 279` 重放输入，最后计算一次完整词表分数，核对 GPU 选出的 ID。这个实验不参与测速。

| 方式 | 双引号的对数概率 | new 的对数概率 | 前者减后者 | 赢家 |
|---|---:|---:|---:|---|
| Gufo 输入 Hello，生成 16 个 | -3.450632 | -3.421325 | -0.029307 | new |
| Gufo 输入 Hello，生成 8 个 | -3.450632 | -3.421325 | -0.029307 | new |
| Gufo 输入完整前缀，生成 16 个 | -3.387129 | -3.488619 | +0.101490 | 双引号 |
| Gufo 输入完整前缀，生成 1 个 | -3.387129 | -3.488619 | +0.101490 | 双引号 |
| Perch 重放 8 个 ID | -3.383443 | -3.510232 | +0.126789 | 双引号 |

对数概率越大，模型越偏好这个词。相减能抵消两个词共用的归一化项。Gufo 在同一个位置的候选排序随输入方式变化。两组都请求生成 16 个时依然如此。Perch 和 Gufo 一次读入完整前缀时的赢家相同，分数还有差距。

这不能单独证明 MTP（先拟出多个 token 再验证）导致分歧。两种请求也改变了模型一次处理的 token 数量及中间状态。服务不支持通过请求字段 `speculative` 关闭推测解码。本次没有重启服务，也没有修改服务配置。

## 从 Gufo 的源码读到 Perch

本次参考同级 Gufo 的 `098f47ae`，以下路径均相对其 `src/families/qwen/`。本地服务沿用第 17 篇的镜像，源码和服务版本分别记录。

1. **两阶段选词**。读 `qwen4exp_engine/rocm/kernels_moe.hip.cpp` 中的 `BetterCandidate`、`ArgmaxPartialKernel` 和 `ArgmaxFinishKernel`。Argmax 就是找最大分数对应的下标。Perch 的 [argmax](../internal/compute/hip/kernels/quant.ll) 先用 512 组线程分别选出一个 ID，再用一组线程比较这 512 个 ID 所对应的分数。同分优先较小的 ID。Perch 延续原有的异常检查，遇到 NaN 或无穷立即把对应位置作为错误报告。
2. **减少读回**。原来每一步都要让 Go 接收 `248320 × 4 = 993280` 字节的分数再选词。[Greedy](../internal/compute/hip/packed.go) 让输出投影复用 GPU 专家临时区，用完才向 Go 返回一个 4 字节 ID。完整输出投影仍需计算，减少的是读回和遍历。诊断模式和 `-logits` 组仍可读回全部分数。
3. **为高频形状调整投影**。读 `qwen4exp_kernels/hc_mix_fused.hip.hpp`，留意它让多批权重读取同时进行的做法。Perch 对 8192 列的 Q8_0 投影把循环展开请求从 8 组改成 32 组，给编译器更多机会提前安排读取，同时为专家路由器增加 FP32 专用入口。Gufo 还会使用 Q8_1 量化激活和整数点积。本次保留 Perch 的 FP32 激活和累加顺序，方便逐元素核对。
4. **HIP 图重放**。读 `qwen4exp_engine/rocm/executor_passes.cpp` 中的 `Executor::Run`。图记录一串 GPU 操作及其参数，后续可一次提交。Perch 在 [graph.go](../internal/compute/hip/graph.go) 中把线程局部捕获绑定到同一个系统线程。只对映射缓冲区上的残差混合、循环层捕获，权重地址、层号、是否重置历史决定复用哪张图。每次仍需写入新数据，等待混合或循环层完成。Gufo 能捕获更大范围的前向计算，不能把这里的局部图结果推广到整模型。

## 怎样测速度

使用第 17 篇的同一份 UD-Q4_K_XL 和 Radeon 8060S。脚本重新编译 GPU 内核，运行 HIP、真实权重及数值测试，把日志保存在 `build/bench/`。

```sh
./scripts/test-qwen4 -compare-transfers=false -compare-argmax -compare-graphs -runs 5
./scripts/test-qwen4 -compare-transfers=false -compare-argmax -compare-graphs -tokens 7
```

输入 `Hello`，每组预热一次，16 个 token 测五轮，7 个 token 测三轮。表格是解码速度中位数，单位为 token/s。三条 Perch 路径均包含本次投影调整。

| 生成长度 | 专家缓存 | 读回全部分数 | GPU 选词 | GPU 选词加局部图 | Gufo |
|---|---|---:|---:|---:|---:|
| 16 | 关闭 | 22.43 | 22.68 | 22.52 | 59.88 |
| 16 | 4 GiB | 34.41 | 35.59 | 35.32 | 59.88 |
| 7 | 关闭 | 22.49 | 22.41 | 22.82 | 62.69 |
| 7 | 4 GiB | 35.15 | 35.92 | 36.05 | 62.69 |

两种长度各自的六组 Perch 输出 ID 一致。GPU 选词减少了读回量，但整段速度收益有限。局部图有时稍快、有时稍慢，默认关闭。首轮捕获和实例化的成本不计入表中。重复输入让缓存组的专家权重全部命中。Gufo 使用本机 HTTP 和 MTP，Perch 仍逐个生成。7 个 token 两边文本一致，16 个 token 在第 8 个位置分叉。

[边界测试](../internal/compute/hip/argmax_test.go)覆盖全负分数、相同分数、最后一个词、跨组并列和非有限数值。[模型测试](../internal/model/qwen4/gpu_test.go)比较专用投影与通用投影，验证图重放和新会话重置，并用小缓存同时覆盖命中和临时上传。

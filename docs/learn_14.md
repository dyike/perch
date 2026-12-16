# 14 · 注意力算完以后，一个位置里的 896 个数怎样变化？

[第 12 篇](learn_12.md)算到注意力输出与原始输入相加。这一步已经把前文的信息带到了当前位置。接下来要用**前馈网络**（FFN，也称 MLP）单独处理每个位置的数字。注意力和前馈网络各有一次归一化和一次残差相加，合起来就是这个模型的一层，也叫一个 **Block**。

## 先手算一次

假设注意力处理后，某个位置只剩两个数 `[2, 0]`。用[这个测试](../internal/model/qwen/block_test.go)里的小矩阵走一遍。

1. **RMSNorm** 调整数字的整体大小。为方便手算，测试把防止除零的小量设为 2，缩放系数都取 1。除数为 √((2² + 0²) / 2 + 2) = 2，所以归一化后得到 `[1, 0]`。保留原始的 `[2, 0]`，最后还会用到它。
2. 同一份输入分别乘两个矩阵。一路叫 **up**，给出待处理的数 `[2, 9, 2]`。另一路叫 **gate**，给出调节各项的数 `[1, 0, -1]`。
3. **SiLU** 是函数 `x / (1 + exp(-x))`，其中 exp 表示以自然常数 e 为底的指数函数。把 gate 的每一项送入 SiLU，再与 up 的对应项相乘，这个组合叫 **SwiGLU**。

| 项目 | gate | SiLU(gate) | up | 相乘结果 |
|---|---:|---:|---:|---:|
| 第 1 项 | 1 | 0.7311 | 2 | 1.4621 |
| 第 2 项 | 0 | 0 | 9 | 0 |
| 第 3 项 | -1 | -0.2689 | 2 | -0.5379 |

第二项原本最大，却变成了 0。第三项从正数变成负数。可见 gate 能改变大小和符号，取值也不受概率范围的限制。

4. **down** 用矩阵把三个数变回两个数。测试里第一行取前两项之和，第二行取后两项之和，得到 `[1.4621, -0.5379]`。
5. **残差连接**把变化量加回这一步的原始输入，最终得到 `[3.4621, -0.5379]`。如果误把归一化后的输入加回来，第一项就会少 1。

## 对照 Gufo 和 Perch

在 Perch 根目录读同级 Gufo 的 `098f47ae` 版本。

```sh
sed -n '19,86p' ../gufo/src/families/qwen/kernels/swiglu.hip
```

在 `Wave32FusedSwiGLUGEMVKernel_1Row` 中，找到 `dot_gate` 和 `dot_up`。两个点积读同一段输入，最后一行计算 `(dot_gate * sig_g) * dot_up`。Gufo 把两次投影和门控放进同一个 GPU 函数里，这种做法叫**算子融合**，可以避免先把两路完整的中间结果写出再读回。

[Perch 的 block.go](../internal/model/qwen/block.go) 把步骤拆开写，方便逐步核对。真实模型从配置读取中间宽度 4864，先把 896 个数分别投影成两组 4864 个数，逐项相乘后再投影回 896 个数。归一化用模型配置中的 0.000001。HIP 路径通过 rocBLAS 做矩阵乘向量，Go 在 CPU 上执行归一化、门控和残差相加。此次没有测量融合带来的收益。

[attention.go](../internal/model/qwen/attention.go) 现在也能为每个位置算出注意力结果。处理输入 `0,1,2` 时，位置 0 只能读自己，位置 1 能读前两项，位置 2 能读全部三项。这叫**因果注意力**。下一层需要每个位置的输出，才能为前文计算新的 K 和 V。

## 用真实权重复现

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2
go run ./cmd/perch block -model "$PERCH_QWEN_DIR" -ids 0,1,2
./scripts/hip-go run ./cmd/perch block -model "$PERCH_QWEN_DIR" -ids 0,1,2 -backend hip
```

先看 CPU 的最后一个位置。`attention` 显示前两项约为 `[-0.02560, -0.01327]`，跑完 `block` 变为 `[0.10318, -0.14383]`。两者的差值约为 `[0.12878, -0.13056]`，就是前馈网络给这两项加上的变化量。每个位置仍有 896 个数，可以交给下一层。模型还需经过其余 23 层等步骤才能预测下一个 token。

## 验证计算和位置顺序

沿用上面的环境变量。没有模型目录时，真实权重测试会跳过。

```sh
go test -count=1 -v ./internal/model/qwen -run 'Test(SwiGLU|FeedForward|Block)'
./scripts/hip-go test -count=1 -v ./internal/model/qwen -run TestBlock
```

- [CPU 测试](../internal/model/qwen/block_test.go)核对手算例子和真实权重的九个参考值，并检查输入从 `0,1` 变为 `0,1,2` 后前两个位置的全部输出保持不变。
- [HIP 测试](../internal/model/qwen/hip_test.go)逐项比较三个位置的 2,688 个数。本机最大绝对差约为 2.86 × 10⁻⁶，低于测试阈值 10⁻⁵。
- 开发时另外用 NumPy 双精度矩阵乘法独立计算三行结果，先算所有位置的匹配分数，再屏蔽未来位置。与它逐项比较，CPU 和 HIP 最大绝对差分别约为 2.38 × 10⁻⁶ 和 1.34 × 10⁻⁶。常规 Go 测试保留其中九个参考值，不依赖 Python。

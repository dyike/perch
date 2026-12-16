# 5 · 从 Perch 的 MatVec 读到 Gufo 的 GPU 内核

第 4 篇数过 K、V 投影的次数。现在挑一次更容易核对的输出投影来看。CPU 逐行算点积，换到 AMD GPU 上，一行里的乘法由谁做，最后又由谁写回分数？

## 先在本机复现

在 Perch 根目录运行下面的命令。第一条检查 ROCm 能看到的设备，第二条运行 Perch 的 CPU 示例。

```sh
rocminfo | grep -E 'Name: +gfx|Marketing Name|Wavefront Size'
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 1 -scores
```

本机 GPU 显示为 AMD Radeon 8060S Graphics，架构为 `gfx1151`，Wavefront Size 为 32。示例的分数是 `abc [1 0 0] -> a`，生成字符是 `a`。这条命令使用默认 CPU 后端，`rocminfo` 只检查设备是否可见。[第 6 篇](learn_6.md)会显式选择 GPU 后端。

## 跟一行点积

[Transformer](../internal/model/transformer.go) 最后调用 `MatVec(logits, w.Output, hidden[:])`。按[接口约定](../internal/compute/backend.go)，输出有三个分数，输入有两个元素，所以[示例权重](../examples/attention/model.json)中的六个数按行排成 3 × 2 矩阵。对提示词 `ac`，第 3 篇算出的隐藏向量是 `[1, 0]`。

| 候选字符 | 权重行 | 与隐藏向量的点积 |
|---|---|---|
| a | [1, 0] | 1 × 1 + 0 × 0 = 1 |
| b | [0, 1] | 0 × 1 + 1 × 0 = 0 |
| c | [0, 0] | 0 × 1 + 0 × 0 = 0 |

[CPU 实现](../internal/compute/cpu/cpu.go)的外层循环选一行，内层循环把两个乘积累加到 `sum`，最后写入 `dst[i]`。

## 在 Gufo 里找同一行

本次对照同级 Gufo 仓库的 `098f47ae` 版本。下面的命令只读取源码。

```sh
sed -n '/void Wave32GEMVKernel_1Row(/,/^}/p' ../gufo/src/families/qwen/kernels/gemv.hip
```

这个内核用一组 32 个线程（一个 wave）算一行。矩阵权重用 BF16，输入和累加值用 FP32。沿着代码看三个位置：

1. `A + m * K` 找到第 m 行的起点。K 是列数，对应 Go 里的 `len(vector)`。
2. `K_vec = K / 8` 算出每行有多少组完整的 8 个元素。把本例的 K = 2 代入，完整组数为 0，直接看处理剩余元素的循环。线程 0 和 1 各算一个乘积，其余 30 个线程的局部和保持为零。
3. `__shfl_xor` 让线程交换局部和，按 16、8、4、2、1 的间距逐轮相加。最后只有线程 0 写入 `y[m]`，对应 CPU 的 `dst[i]`。

这是把小矩阵代入 Gufo 源码做的手算。Perch 调用 rocBLAS，实际使用的内核由库选择。它也说明了为什么这个例子适合核对结果，却很难体现 GPU 的吞吐能力。可以把 K 换成 8 和 9 再手算一次。前者恰好有一组完整的 8 个元素，后者还要处理一个剩余元素。

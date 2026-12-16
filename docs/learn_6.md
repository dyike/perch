# 6 · 在 Radeon 8060S 上逐步对照 CPU 和 GPU 分数

第 5 篇在 Gufo 源码里跟了一行点积。这次用 Perch 回答另一个问题。把模型里的矩阵向量乘法交给 GPU 后，三个候选字符的分数是否和 CPU 一致？

## 固定输入，只换后端

在项目根目录执行。GPU 命令需要 Linux amd64、HIP 和 rocBLAS，环境设置见[第 8 篇](learn_8.md)。

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 3 -scores >/dev/null
./scripts/hip-go run ./cmd/perch run -backend hip -model examples/attention/model.json -prompt ac -tokens 3 -scores >/dev/null
```

生成的字符写入标准输出，分数写入标准错误。上面暂时隐藏了生成的字符，方便逐行对照。两次都能看到下面三行。

```text
abc [1 0 0] -> a
abc [3.6044483 0 0] -> a
abc [3.7176874 0 0] -> a
```

去掉 `-scores >/dev/null`，两次都会输出 `aaa`。只看字符会漏掉一种错误。假如第一步的 a 从 1 变成 0.9，它仍然得分最高，但计算已经出现偏差。

## 一步生成要做几次矩阵向量乘法？

沿着 [ForwardCached](../internal/model/transformer.go) 数 `MatVec`。默认开启缓存，首次处理 a 和 c，每个位置分别算 K 和 V，一共 4 次。末尾字符还要算查询向量、前馈层的两次投影和输出投影，共 4 次。第二步和第三步只新增一个位置，每步共 6 次。生成三个字符合计 8 + 6 + 6 = 20 次 MatVec。一次库调用可能涉及多个 GPU 操作，这里只统计模型发出的 MatVec 调用。

[HIP 后端](../internal/compute/hip/hip.go)每次都把结果复制回 Go。注意力打分、softmax、KV cache 和选字符仍在 CPU 上完成。

## 扩大检查范围

```sh
./scripts/hip-go test -count=1 -v -run '^(TestMatVec|TestHIPGeneration)$' ./internal/compute/hip ./cmd/perch
```

[矩阵测试](../internal/compute/hip/hip_test.go)逐个比较 3 行、2 到 65 列共七种形状的结果。输入是小整数，FP32 可以精确表示这些中间和。[生成测试](../cmd/perch/hip_test.go)对两个模型分别核对五步的字符和全部分数，其中 Transformer 覆盖开启和关闭缓存两种情况。这里验证的是示例的计算结果，速度还需要单独测量。

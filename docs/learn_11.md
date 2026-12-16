# 11 · 按需读取 BF16 权重，核对 Qwen 第 0 层的 Q、K、V

第 10 篇用合成矩阵计时。这次用 [Qwen2.5-0.5B-Instruct 的固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 验证三件事。怎样只读一个 token 的嵌入？怎样把 BF16 权重交给现有的 FP32 后端？为什么 Q 和 K 的长度不同？

> **先看这些词。** token 是模型处理的文本单位，ID 是它的编号。嵌入就是根据编号查到的一串数字。投影用矩阵把这串数字重新组合成不同用途的向量。BF16 和 FP32 是每个数分别占 2 字节和 4 字节的浮点格式。[完整术语说明](learn_13.md)

## 从文件偏移找到 token

[下载脚本](../scripts/fetch-qwen)校验配置文件和权重的 SHA-256，已有同名文件会先校验，校验失败就退出。模型保存在仓库外。以下命令在项目根目录执行。

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch qkv -model "$PERCH_QWEN_DIR" -token 0
```

按 [Safetensors 格式](https://github.com/huggingface/safetensors#format)，文件开头的 8 个字节是小端无符号整数，表示 JSON 头的字节数。本次文件头长 32,280 字节，数据区从文件偏移 32,288 开始。头里有 290 个张量和一项元数据。每个张量的偏移从数据区起点计算，右端点不包含在内。

[读取器](../internal/weights/safetensors/reader.go)先检查名称、形状、类型和数据范围。嵌入表 `model.embed_tokens.weight` 的形状是 [151936, 896]，数据区偏移从 0 开始。每个 BF16 元素占 2 字节，因而 token t 的起点是 32288 + t × 1792。调用 `Row` 只读取 1,792 字节，整张表占 272,269,312 字节。把每个小端的 16 位数左移 16 位作为 FP32 的位模式，例如 0x3f80 变成 0x3f800000，表示 1.0。

目前读取器面向单个文件内的非空 BF16 张量，未实现分片或混合类型。矩阵按需解码为 FP32，所以每个常驻权重占用原始 BF16 数据的两倍空间。

## 跟到第 0 层的注意力入口

[投影代码](../internal/model/qwen/projection.go)从配置读取隐藏宽度、头数和 epsilon。令 x 为 token 的嵌入，g 为第 0 层输入归一化权重。RMSNorm 对每个分量计算 `u[i] = x[i] × g[i] / sqrt(mean(x²) + 0.000001)`。三个投影都使用这个 u，各自计算 `W × u + bias`。

每个头宽 896 ÷ 14 = 64。查询有 14 个头，键和值各有 2 个头，所以 Q 长 896，K 和 V 各长 128。命令打印每个向量的前五项。本机 CPU 输出如下。

```text
Q[896] [0.05879726 0.2664871 -0.0008197576 -0.7656534 -15.8398]
K[128] [-8.833142 -4.094692 -6.173947 0.817478 -0.0280593]
V[128] [-0.00430434 -0.0152649 -0.01125628 -0.01478275 -0.005419825]
```

这里的数字是向量分量。下一步还要拆分注意力头并对 Q 和 K 应用旋转位置编码。这个实验只运行单个 token 的投影，尚未计算词表分数。

## 在 AMD GPU 上逐项核对

沿用上面的环境变量和[第 8 篇](learn_8.md)的 ROCm 环境。

```sh
./scripts/hip-go run ./cmd/perch qkv -model "$PERCH_QWEN_DIR" -token 0 -backend hip
./scripts/hip-go test -count=1 -v ./internal/model/qwen -run '^TestQwenCheckpoint$'
go test ./...
```

[真实权重测试](../internal/model/qwen/hip_test.go)先用 Python 独立解码、双精度累加得到的三个首项作为参考值，再对比全部 1,152 个分量。允许误差为 `2e-5 + 1e-5 × abs(CPU值)`。本机 Radeon 8060S 的 Q、K 最大绝对差均为 7.63 × 10⁻⁶，V 为 5.96 × 10⁻⁸。HIP 路径只把三个矩阵向量乘法交给 GPU，归一化和加偏置仍由 Go 完成。

没有设置 `PERCH_QWEN_DIR` 时真实模型测试会跳过。默认测试使用[构造的小模型](../internal/model/qwen/projection_test.go)验证计算过程，并用[读取器测试](../internal/weights/safetensors/reader_test.go)检查错误形状、越界和重叠等情况。

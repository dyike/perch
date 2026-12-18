# 56. 用 AMD GPU 整数点积检查主干选词

## 要弄懂的问题

[第 55 步](learn_55.md)给输入做了 8 位舍入，随后还原为浮点数再相乘。Gufo 先对整数做点积，再应用缩放系数。这两种顺序在第 4 个词元处会差多少？用相同的量化输入对照，能把输入舍入和乘加顺序分开看。

## 从 Gufo 读到的实现

在同级仓库查看 v0.40.0 的代码。

```bash
dir=src/models/qwen4_35b_a3b/kernels/rocm
git -C ../gufo show v0.40.0:$dir/mmq/mmvq.hip.cpp | less
git -C ../gufo show v0.40.0:$dir/executor.cpp | less
git -C ../gufo show v0.40.0:$dir/kernels.hip.cpp | less
```

- QuantizeQ8_1Lane 每 32 个输入共用一个缩放系数。Perch 的 `internal/compute/hip/kernels/dot.ll` 让浮点对照组和整数实验组共用同一段舍入逻辑。整数实验组存 32 个有符号字节和半精度缩放值，另留两字节对齐。Q8_0 与 Q6_K 两条公式都不需要分组和。
- `kernels/probe.ll` 对照 mul_mat_vec_q8_ahead 和 mul_mat_vec_q6k_dense。AMD 的一个 wave 有 32 条同时执行的通道。Q8_0 每条通道用两条 sudot4 指令算 8 对整数的乘积和，先乘权重缩放，再用输入缩放做一次融合乘加。Q6_K 每条通道拆出相隔 64 列的两组权重，每组 4 个。先减去零点 32，再做带符号的点积，乘各自的子组系数，最后应用整个 256 元素块的缩放值。
- `probe.go`、`packed.go` 和 `prefill.go` 将单行投影和多行验证接到同一条实验路径。shape 组参照 DenseF16Route，在超过 8 行输入时，对至少 2048 行、至多 2560 列的 Q8_0 权重保留原半精度路径，其他适用的 Q8_0 投影改用整数点积。分差实验用单行内核逐行检查数值，未复刻 Gufo 宽批次的矩阵乘法分块。
- `probe_test.go` 固定随机种子构造 512 列的权重，包含全零输入组，分别测试 1、2、7、8 行。相同舍入输入下，整数和浮点路径的最大绝对误差为 Q8_0 的 7.08×10⁻⁸ 和 Q6_K 的 2.86×10⁻⁶。这个对照验证了权重解包和缩放，无法证明和 Gufo 逐位一致。

## 真实模型

同一台 Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL，64 词元的 bridge 提示，生成 16 词元。[29 组分差和文本](learn_56.csv)同时保留固定回放和自由生成。表中的命中只取自由生成，正分差表示 No 领先 You。

| 模式 | No 减 You | 命中/验证 | 第 4 位起 |
|---|---:|---:|---|
| base | −0.100964 | 4/11 | You can't |
| head 仅输出层输入舍入 | −0.067642 | 4/11 | You can't |
| int_head 输出层整数点积 | −0.067644 | 4/11 | You can't |
| int_short 短批次整数实验 | −0.055660 | 4/11 | You can't |
| q4_int_all 宽批次也全部走实验路径 | −0.063894 | 5/10 | You can't |
| shape 仅按形状调整宽批次 | +0.045156 | 7/9 | No, no, no |
| q4_shape_short 加短批次和草稿 Q4_K | +0.029053 | 8/8 | No, no, no |
| q4_shape_decode 再加输出层输入舍入和 Q6_K 点积 | +0.023811 | 8/8 | No, no, no |

只改输出层的累加顺序对这个分差影响很小。保持其他选项一致，从 q4_int_all 到 q4_shape_decode，按形状保留部分半精度投影后，主干改选 No，后续逗号也胜过 one。完整续写为 ` said, "No, no, no, you can't go that way.`，与第 54 步留存的 Gufo 预热文本一致。第 55 步的 Q4_K 草稿在这条路径上可以多猜对一个词。8/8 与历史 8/9 的验证次数仍不同，没有 Gufo 的逐轮日志，不能推断两边验证了完全相同的候选。

## 独立重复测量

`internal/model/qwen4/precision_test.go` 中的 TestPrecisionLive 单独加载模型，完全跳过固定回放。每个配置预热一次，再轮换次序测三轮。参考文本仅在生成后做匹配检查，每轮还要与同精度关闭 MTP 的逐词生成比较。表中首词时间包含预填充和第一次选词，解码速度取剩余 15 个词元除以解码耗时。两列各取中位数。[原始 21 次生成](learn_56_live.csv)不包含模型加载、草稿权重转换和上传时间。

| 配置 | 首词 ms | 解码 token/s | 每轮命中/验证 | 每轮回滚 | 匹配 Gufo 文本 |
|---|---:|---:|---:|---:|---|
| auto 原精度 | 70.52 | 60.43 | 4/4 | 0 | 否 |
| base 原精度，gufo 策略 | 70.52 | 53.06 | 4/11 | 7 | 否 |
| shape 保留原草稿 | 104.84 | 69.06 | 7/9 | 2 | 是 |
| shape_q4_small 前 32768 行 | 104.60 | 79.27 | 8/8 | 0 | 是 |
| shape_q4 前 98304 行 | 105.09 | 79.00 | 8/8 | 0 | 是 |
| shape_q4_decode 另改短批次和输出层 | 104.75 | 73.49 | 8/8 | 0 | 是 |
| four_q4_small 四行共用权重 | **77.70** | **80.48** | **8/8** | **0** | 是 |
| [Gufo 历史记录](learn_22.csv) | 91.40 | 82.86 | 8/9 | 未记录 | 预热文本作为参考 |

单行整数内核对每个输入位置都要重新读取权重。`probe_four` 让四个位置共享同一份 Q8_0 权重，每个位置独立累加。输入行数能被 4 整除时才走这条实验路径。测试要求四行和单行的随机矩阵分数逐项相等，也要求真实模型的贪心 ID 一致。和本轮 shape_q4_small 相比，首词时间减少 26.90 ms，约 25.7%。解码都沿用 Perch 原主干，1.21 token/s 的波动不归因于预填充内核。

与 Gufo 历史值相比，最快实验组的解码速度低约 2.9%。Gufo 当时经服务测量，Perch 本次在进程内计时，首词时间存在接口开销差异。未重跑 Gufo。不同提示可能改变选词和命中，尤其是中文需要考虑额外词表。这里的 Q4_K 草稿仍用第 55 步的测试转换器，专家路径仍只模拟输入舍入。默认 run 和 serve 不启用实验组合。

## 复现

在项目根目录运行，使用与第 55 步相同的 PERCH_QWEN4_DIR。两个脚本调用分别装载一次模型，顺序执行即可。

```bash
./scripts/test-precision
./scripts/test-precision --bench
```

第一条命令生成 precision.csv、cycles.csv，第二条生成 live.csv，各自保存在打印的 build/precision-* 目录。两次都会通过 scripts/build-quant 编译 LLVM IR，然后运行整数内核的 GPU 对照测试。查看 live.csv 中的 match_gufo、verified、accepted、restores 可核对完整文本匹配、验证数、接受数和回滚次数。

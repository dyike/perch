# 12 · 为什么查询头 6 和 7 读取不同的 KV 头？

[第 11 篇](learn_11.md)得到 896 维 Q 和两个 128 维的 K、V。Qwen2.5-0.5B-Instruct 把它们拆成 14 个查询头、2 个键头和 2 个值头，每个头宽 64。这次用三个 token 观察最后一个位置怎样读取前两个位置。

> **先看这几个词。** 一个“头”独立算一组读取比例。Q 是当前位置的查询，K 用来和查询打分，V 是按比例取回的信息。GQA 让多个查询头共用 K 和 V。RoPE 通过旋转 Q 和 K，让打分受相对位置影响。可以先看[两个 0 的例子](learn_13.md)。

## 从 Gufo 找到计算规则

本次阅读同级 Gufo 仓库的 `098f47ae` 版本。下面的命令在 Perch 仓库根目录执行。

```sh
kernels=../gufo/src/families/qwen/kernels
sed -n '/void RoPEKernel(/,/^}/p' "$kernels/rope.hip"
sed -n '/void AttentionKernel(/,/^}/p' "$kernels/attention_decode.hip"
```

| 在 Gufo 里看什么 | 在 [Perch 的 attention.go](../internal/model/qwen/attention.go) 里找什么 |
|---|---|
| `RoPEKernel` 的 `idx0`、`idx1` 和 `half_rot` | `rotate` 在同一头的前后两半取一对分量 |
| `AttentionKernel` 的 `group_size` 和 `kv_h` | `groupedAttention` 用查询头编号整除组大小，定位 K、V 起点 |
| `seq_len = pos + 1`，对位置分数求 softmax | 只传入可见的历史和当前位置，减掉本头最大值再求指数 |
| `WriteKVCacheKernel` 按层、位置和头写入缓存 | 本实验把每个位置旋转后的 K 和原始 V 放在 Go 切片中，仅保留到这次调用结束 |

Gufo 在 HIP 内核里并行计算。Perch 先用 Go 写出可逐项检查的版本。启用 HIP 时，Q、K、V 和输出矩阵的乘法交给 rocBLAS。旋转、注意力和残差相加仍在 CPU 执行。数值参考来自这个 Qwen 检查点的独立计算，本次没有运行 Gufo 做数值或速度对比。

## 从位置 0 走到位置 2

1. [投影代码](../internal/model/qwen/projection.go)在一次调用里只读取和准备一份投影权重。三个位置都需要 K 和 V。因为只观察第 0 层最后位置的输出，只有位置 2 需要 Q。多层推理时，下一层还要用到前面位置的隐藏状态。
2. 在每个 Q、K 头里把第 i 维与第 i+32 维配成一对，i 从 0 到 31。角度为 `位置 × theta^(-i/32)`，本模型的 theta 是 1,000,000。位置 0 不旋转，位置 2 的第一对分量旋转 2 弧度。V 保持原值。
3. 每 7 个查询头共享一组 K、V。编号 0 到 6 读取 KV 头 0，编号 7 到 13 读取 KV 头 1。即使共享同一组 K、V，每个查询头也用自己的 Q 打分。
4. 每个头分别计算三个点积，除以 √64，再做 softmax，把分数变成总和为 1 的读取比例。按三个概率加权求和得到 64 维向量。拼接 14 个头后乘以 `o_proj.weight`，再加回末位置归一化前的嵌入，得到 896 维隐藏状态，也就是留给下一步处理的 896 个数。把原始输入加回去的操作叫残差连接。

## 在真实权重上观察组边界

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
for head in 6 7; do
  go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2 -head "$head"
done
./scripts/hip-go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2 -head 7 -backend hip
```

CPU 结果如下，三列权重分别对应输入位置 0、1、2。

| 查询头 | KV 头 | 位置 0 | 位置 1 | 位置 2 |
|---:|---:|---:|---:|---:|
| 6 | 0 | 0.1881756 | 0.1096386 | 0.7021858 |
| 7 | 1 | 0.5803600 | 0.4180436 | 0.0015963 |

两次 CPU 输出的隐藏向量都以 `[-0.02559707 -0.01327095 0.01450953]` 开头。`-head` 只选择展示哪个头，全部 14 个头都参与输出投影。这里还没有经过前馈网络，不能把隐藏向量当作词表分数。

## 检查计算

```sh
go test -count=1 -v ./internal/model/qwen
./scripts/hip-go test -count=1 -v ./internal/model/qwen
```

[基础测试](../internal/model/qwen/attention_test.go)覆盖位置 0、不同旋转频率、两个分组、单个位置和极大分数。真实模型参考值用 Python 双精度计算，把分量对写成复数乘以 `exp(i × 角度)`，再用共轭乘积的实部求点积。测试核对了两个头的概率和输出向量的四个分量。[HIP 对照测试](../internal/model/qwen/hip_test.go)逐项比较全部 896 个隐藏分量，本机最大绝对差约为 5.96 × 10⁻⁸。未设置模型目录时，真实权重测试会跳过。

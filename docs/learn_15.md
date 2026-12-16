# 15 · 从 24 层隐藏状态到下一个 token

[第 14 篇](learn_14.md)得到了第一层输出的 896 个数。假设模型读完了三个 token，编号为 `0,1,2`。怎样把最后位置的 896 个数变成下一个 token 的编号？再预测一次时，前三个位置要重新计算吗？

## 先看两次预测

在 Perch 根目录运行。下载脚本只在本地没有文件时下载，已有文件会校验 SHA-256。HIP 环境见[第 8 篇](learn_8.md)。

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch predict -model "$PERCH_QWEN_DIR" -ids 0,1,2 -tokens 2
./scripts/hip-go run ./cmd/perch predict -model "$PERCH_QWEN_DIR" -ids 0,1,2 -tokens 2 -backend hip
```

| 步骤 | 模型能看到的 ID | 本次新送入的 ID | 选中 ID | CPU 分数 | HIP 分数 |
|---|---|---|---:|---:|---:|
| 1 | 0,1,2 | 0,1,2 | 16 | 12.423076 | 12.423084 |
| 2 | 0,1,2,16 | 16 | 15 | 13.095737 | 13.095754 |

`-ids` 直接传入编号。这里的 16 和 15 都是词表行号。[第 16 篇](learn_16.md)用分词器把 16 和 15 还原为文本 `10`。

## 先用三行小表手算

**词表投影**给每个候选 token 算一个原始分数，英文叫 **logit**。假设最后位置经过最终归一化后是 `[2, 1]`，模型只有三个候选项。

| ID | 表中的一行 | 两个向量的点积 |
|---|---|---|
| 0 | [1, 0] | 2 × 1 + 1 × 0 = 2 |
| 1 | [0, 1] | 2 × 0 + 1 × 1 = 1 |
| 2 | [1, 1] | 2 × 1 + 1 × 1 = 3 |

**贪心选择**就是每一步都取当前最高分对应的 ID。这里选 2。原始分数可以大于 1 或小于 0。softmax 转成概率后最高项仍然相同，所以只想找出最高项时可以省掉这一步。

模型也能用这张表读取输入。比如 ID 2 对应的输入向量就是第三行 `[1, 1]`。输入查表和输出打分共用同一份参数，叫**权重共享**。它不会让模型只能重复输入，因为中间 24 层已经改变了向量。

## 对照 Gufo 的权重加载

```sh
sed -n '331,348p' ../gufo/src/families/qwen/qwen4exp_model/weights.cpp
```

同级 Gufo 的 `098f47ae` 版本在这里读取 `token_embd.weight`，发现没有独立的 `output.weight` 时就复用输入表。这个参考路径使用 GGUF。Perch 读取 Safetensors，按 Qwen 配置的 `tie_word_embeddings` 判断是否共享。当前检查点设为 true，输入和输出共用 `model.embed_tokens.weight`，形状为 151936 行、896 列。

## 沿着代码走一遍

1. [Load](../internal/model/qwen/decoder.go) 按配置读取 24 层。第 0 层和第 1 层执行相同的计算步骤，各自用 `model.layers.0.` 和 `model.layers.1.` 开头的权重。所有层只加载一次。
2. [Session.Advance](../internal/model/qwen/decoder.go) 按顺序取出输入 ID 对应的行，复制后送进第 0 层。[每一层](../internal/model/qwen/block.go)依次计算注意力和前馈网络，输出作为下一层输入。复制能避免原地归一化改写共享表。
3. 每层各自保存旋转后的 K 和原始 V。首次处理提示词叫 **prefill（预填充）**。读完三个位置后，每层都有三份 K、V。第二步叫 **decode（逐个生成）**，只把 ID 16 送进 24 层。各层仍要读取前文，但每层只新增一份 K、V。计算全部成功后，会话才更新各层的缓存长度。
4. 只取末位置经过第 23 层的输出，用 `model.norm.weight` 再做一次 RMSNorm。随后乘上词表矩阵，得到 151,936 个候选分数。[命令行](../cmd/perch/attention.go)打印最高分和对应 ID，遇到配置中的结束标记或达到指定步数时停止。

## 怎样知道缓存没算错？

```sh
go test -count=1 -v ./internal/model/qwen -run 'TestDecoder|TestGreedy'
./scripts/hip-go test -count=1 -v ./internal/model/qwen -run '^TestDecoderHIP$'
```

[测试](../internal/model/qwen/decoder_test.go)先让一个会话处理 `0,1,2`，接着只处理 `16`。再开一个新会话，从头处理 `0,1,2,16`。CPU 和 [HIP](../internal/model/qwen/hip_test.go) 各自的两种算法得到的 151,936 个分数逐项相等。小模型测试还模拟了输出投影失败，确认重试时不会重复追加历史。

开发时用 NumPy 双精度矩阵运算独立重算了两段完整前缀，按位置屏蔽未来信息。两步共 303,872 个分数，CPU 与参考值的最大绝对差约为 7.04 × 10⁻⁵，HIP 约为 1.38 × 10⁻⁵。常规测试保留每步最高分和词表首尾分数作为参考，未设置模型目录时会跳过真实权重测试。

## 内存与性能边界

这份权重文件约 988 MB。加载时 BF16 转为 FP32，主机上的权重约 1.98 GB。HIP 路径还会为常驻矩阵分配接近同样大小的设备内存。每个会话每新增一个位置，24 层的 K 和 V 共增加 24 × 2 × 128 × 4 = 24,576 字节，即 24 KiB 的数值数据，另有 Go 切片等开销。

目前逐个位置执行矩阵向量乘法。HIP 路径的矩阵计算在 GPU，注意力、归一化、门控和缓存仍在 CPU。一次短命令的时间包含模型加载和权重上传，不能直接用它衡量持续生成速度。

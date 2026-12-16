# Perch · 栖木

Perch 是用 Go 学习文本推理引擎构建的项目，目标硬件是 AMD Strix Halo（gfx1151）。CPU 后端支持两个三字符示例：bigram 只看最后一个字符，单层 Transformer 可以读取前文。

## 运行

在仓库根目录执行：

```sh
go run ./cmd/perch run -model examples/tiny/model.json -prompt a -tokens 5
go test ./...
```

命令输出新增的五个字符 `bcabc`。示例权重的每一列对应一个输入字符，每一行对应一个候选输出字符。修改一列中的最大值位置，再运行命令，就能看到该字符后面的预测发生变化。

## 代码入口

从 `cmd/perch` 开始读。它通过 `internal/weights` 加载权重并创建会话。`internal/engine` 借助 `internal/tokenizer` 将提示词转换成字符 ID，每步调用 `internal/model` 得到 logits，再选择得分最高的字符。`internal/compute/cpu` 实现模型用到的矩阵向量乘法。

Transformer 默认使用每个会话独立的 KV cache，可用 `-kv-cache=false` 对照完整重算。`internal/compute/hip` 目前仅预留包位置。

## 用同一个末尾字符观察注意力

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 1 -scores
go run ./cmd/perch run -model examples/attention/model.json -prompt bc -tokens 1 -scores
```

标准输出分别为 `a` 和 `b`。`-scores` 在标准错误中按词表顺序显示三个候选字符的分数。可以把模型路径换成 `examples/tiny/model.json` 做对照。

手算 `ac` 的最后一步：示例把 a、b、c 分别表示成 [1, 0]、[0, 1]、[0, 0]。末尾 c 的查询向量为零，对两个位置的注意力分数都是零。softmax 因而给两个位置各一半权重，合起来是 [0.5, 0]。加上 c 自身的零向量后，前馈层和残差相加得到 [1, 0]，输出投影给 a、b、c 的分数分别为 1、0、0。把前文换成 b，同样的计算得到 0、1、0。

前向计算在 `internal/model/transformer.go`。这个手工设权重的教学模型只有一个头，为方便手算省略位置编码和归一化，注意力输出投影取恒等映射。因此它能区分上述两段前文，但对末尾字符相同、其余字符仅交换顺序的提示词会给出相同分数。

## 学习笔记

1. [跟一次生成循环，看看新字符怎样变成下一步的输入](docs/learn_1.md)
2. [读懂九个权重，改一个数改变预测](docs/learn_2.md)
3. [比较 ac 和 bc，找到前文影响预测的那一步](docs/learn_3.md)
4. [用 KV cache 复用前缀，逐步核对分数和投影次数](docs/learn_4.md)

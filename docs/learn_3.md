# 3 · 同样以 c 结尾，前文怎样改变预测？

加入单层、单头的 CPU Transformer 后，用 ac 和 bc 做对照。两个提示词长度相同、末尾相同，只有前一个字符不同。

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 1 -scores
go run ./cmd/perch run -model examples/attention/model.json -prompt bc -tokens 1 -scores
```

ac 得到 [1, 0, 0]，选 a；bc 得到 [0, 1, 0]，选 b。这三个数是对候选**输出字符**的打分。中间还有一组注意力权重，它们决定从每个**输入位置**读取多少信息。用 ac 手算一次：

1. a 的向量是 [1, 0]，c 是 [0, 0]。末尾 c 的查询向量为零，与两个位置的键向量做点积都得到零。
2. softmax 将两个相同分数转成相同权重，各占一半。于是两个位置贡献的值加起来是 [0.5, 0]。
3. 加上 c 自身的零向量，经过本例的前馈层和残差相加，得到 [1, 0]。最后映射到三个候选字符，得到 [1, 0, 0]。

把首字符换成 b，它的向量是 [0, 1]。第二步得到的值随之变成 [0, 0.5]，最终 b 得分最高。这些具体数值来自[手工设置的权重](../examples/attention/model.json)。

读 [Transformer.Forward](../internal/model/transformer.go) 时，先找到加权累加 value 的循环。每生成一个新字符，程序都会再次遍历前缀计算 key 和 value。这就是后续学习 KV cache 时要观察的重复工作。对应的回归用例在 [TestAttentionUsesPrefix](../cmd/perch/main_test.go)。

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

在 [Transformer.ForwardCached](../internal/model/transformer.go) 中，先找写入 `scores` 的循环，再找用 `pair.value` 更新 `hidden` 的循环。可以用 [TestAttentionUsesPrefix](../cmd/perch/main_test.go) 核对上面的分数。

这两条命令都只生成一个字符，模型只处理一次提示词。要观察重复计算，试着关掉默认启用的 KV cache，连续生成三个字符。

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 3 -scores -kv-cache=false
```

输出为 `aaa`。这条路径每步都由 `Forward` 创建空缓存，再把完整前缀交给 `ForwardCached`。因此 a 和 c 的 key、value 会被算三遍。[第 4 篇](learn_4.md)用计数测试验证打开缓存后省下了哪些计算。

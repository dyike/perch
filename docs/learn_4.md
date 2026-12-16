# 4 · KV cache 省掉了哪一步？

接着上节的 `ac` 生成三个字符。第一轮处理提示词，这叫 prefill。模型从 a 和 c 各算出一对向量：key 用来与当前查询匹配，value 用来对各位置的信息加权求和。会话把这两对向量按位置保存起来。模型选出 a，打印出来，下一轮才轮到这个新 a 参与计算。

第二轮进入 decode。此时前缀是 `aca`，前两个位置的 K、V 已经在缓存里，只需给第三个位置追加一对。新查询仍要与三个位置的 key 分别打分，也仍要从三个位置的 value 加权取值。

| 要预测第几个新字符 | 模型可见的前缀 | 完整重算 K、V 的位置数 | 使用缓存时新算的位置数 | 注意力读取的位置数 |
|---|---|---:|---:|---:|
| 1 | ac | 2 | 2 | 2 |
| 2 | aca | 3 | 1 | 3 |
| 3 | acaa | 4 | 1 | 4 |

三步合计从 9 对投影降到 4 对，代价是会话要保存历史位置的两个向量。不同会话即使共享同一份权重，也各自持有缓存。

## 动手验证

在项目根目录执行：

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 3 -scores
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 3 -scores -kv-cache=false
go test ./internal/engine -run '^TestKVCache$' -count=1 -v
```

前两条分别走默认缓存路径和完整重算路径，输出都是 `aaa`。三步里 a 的分数依次为 1、3.6044483、3.7176874，两条路径逐步相同。第三条命令统计 CPU 后端实际执行的 K、V 投影次数，并交替运行 ac 和 bc 两个会话，检查每一步的全部候选分数和选中字符。

先读 [Session.Next](../internal/engine/session.go)：走 Transformer 的缓存分支时，首次调用传入整段提示词，以后只传上一步生成的新字符。再读 [Transformer.ForwardCached](../internal/model/transformer.go)：追加 K、V 的循环遍历本轮新增位置，计算注意力的循环遍历全部缓存位置。完整重算模式在每步创建空缓存，再交给同一套数学运算处理整个前缀。[计数测试](../internal/engine/cache_test.go) 测的是投影次数；端到端耗时还需要单独测量。

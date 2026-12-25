# 69. 多会话如何复用 KV 并释放显存？

KV Cache（键值缓存）保存注意力用过的键和值。Qwen4 的循环层还要保存自己的状态，单独切换键和值会串话。

[sequences.go](../internal/compute/hip/sequences.go) 为每个使用中的槽单独分配循环状态，约 62.8 MiB。[context.go](../internal/compute/hip/context.go) 的十层注意力缓存从每层 256 个位置开始，按需翻倍到 16384。键值和索引占用合计从约 11.6 MiB 增至 740 MiB，扩容时只在 GPU 上复制已有历史。这里按数组大小计算，不包含权重、共享工作区和扩容时的临时副本。默认单路仍从 2048 个位置开始。

[调度器](../internal/model/qwen4/batch.go) 根据完整 Token ID 匹配空闲槽。只有新输入包含整个已提交历史且还有新词时才命中，多个匹配选最长。最后一个输出还没送回主干，需要下一轮消费。未命中则选空槽或最久未用的空闲槽，释放原来的显存。正在生成的槽不会被覆盖。取消、计算失败和关闭复用时丢弃状态。使用 `-reuse=false` 可禁止保留完成请求的历史。

这是一组有容量上限的会话缓存。没有分页共享、任意回退或按客户身份隔离。适用于可信本地服务，缓存命中统计可能暴露相同历史是否出现过。

## 复现

- `go test ./internal/model/qwen4 -run TestBatchCache` 检查最长匹配、排除活动槽、淘汰、取消和关闭复用。
- `./scripts/test-batch` 检查不同槽复用、跨 2K 扩容、取消和重新加入。
- `./scripts/test-batch-http` 启动真实双路服务，通过两个 SSE 流分别记住 Orion、Vega，再并发追问。两条回答各自正确，设置 `stream_options.include_usage=true` 后，结束前用量事件中的 `usage.prompt_tokens_details.cached_tokens` 均为 40。测试结束自动停止脚本启动的服务。

`./scripts/test-context` 还会运行 `TestSequenceStorage`。它向 HIP 分配的缓存写入可辨认的数值，模拟已有 255 个位置并扩容至 512，读回逐一检查键、值、原始索引和 63 个完整池化键，再释放一个槽，检查另一个槽的独立状态。

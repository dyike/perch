# 68. 多个会话怎样在同一张卡上解码？

## 一个批次里每一行属于谁

参考同级 Gufo 的 `src/families/qwen/qwen4exp_engine/runner.hpp` 中 1 到 8 路并发的做法。Continuous Batching（连续合批）允许每轮选词后移出已完成的请求，补入等待的请求。服务由 [batch.go](../internal/model/qwen4/batch.go) 中的一个工作线程独占 GPU，各 HTTP 请求独立分词、接收文本和处理断连。每个新请求每轮最多预填充 256 个词元，已有请求继续解码。输入很长或同时涌入时，预填充依然会拉长本轮等待。

[model.go](../internal/model/qwen4/model.go) 把不同会话的最新词排成矩阵。40 层主干共用循环层的输入、输出投影，注意力的查询和输出投影，以及专家计算和最终词表投影。每行各自的旋转位置、卷积历史、循环状态和 KV 必须隔离，否则另一位用户的词会影响当前回答。见 [sequences.go](../internal/compute/hip/sequences.go)、[packed.go](../internal/compute/hip/packed.go) 和 [ple.go](../internal/compute/hip/ple.go)。这版按行执行有状态的部分，PLE（使用相邻词的嵌入层）的九行历史仍经主机映射缓冲区传递。

## 同模型实测

运行 `./scripts/test-batch`。Radeon 8060S，UD-Q4_K_XL，混合精度，关闭推测。每路生成 24 个词元，排除预填充和首词，三轮取中位数。[原始数据](learn_68.csv) 的 decoded_tokens 为所有请求扣除首词后的总数。单路对照也通过相同调度器执行。测试期间系统已有一个空闲 Perch 进程驻留，没有启动 Gufo。

| 并发路数 | 总吞吐 tok/s | 平均每路 tok/s |
|---:|---:|---:|
| 1 | 49.81 | 49.81 |
| 2 | 79.48 | 39.74 |
| 4 | 97.98 | 24.50 |
| 8 | 109.11 | 13.64 |

八路总吞吐为单路的 2.19 倍。个人聊天优先用默认 MTP。多人服务先试 2 或 4 路。此表只计解码，未直接测 GPU 占用率，也没有同机 Gufo 并发数据。八个中英文输入的输出逐个 ID 与独立 GPU 贪心解码一致。另测 2124 词元输入和短请求交错，中途取消一路、补入新请求，剩余结果仍和独立执行一致。

## 启动服务

```bash
./scripts/perch serve qwen4-35b-a3b -batch-size 4
```

默认 1 路保留现有策略。指定 2 至 8 路自动切换到 GPU 贪心解码，不支持同时显式打开 MTP、DFlash2 或整步图。HTTP 允许最多两倍槽数的在途请求，包含排队和发送响应，超出返回 429。暂时没有跨请求合并预填充。

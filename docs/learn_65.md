# 65. 从聊天日志读懂 Perch 和 Gufo 的差距

## 用户看到的吐字速度怎么读

[session.go](../cmd/perch/session.go) 使用英文术语输出日志，模型回答仍写到标准输出，日志单独写到标准错误。[qwen4_hip.go](../cmd/perch/qwen4_hip.go) 和 [server.go](../cmd/perch/server.go) 的启动状态也使用英文。用户可以继续用中文聊天。预热输入和历史基准提示保持不变。

| 终端名称 | 含义 |
| --- | --- |
| Input Tokens / Output Tokens | 包含聊天模板和历史的输入长度、模型生成的词元数。停止词元也可能计数。 |
| TTFT | Time to First Token，引擎从处理输入 ID 到首个词元转为文本的时间，不含网络和界面刷新。 |
| Cached Tokens / Prefill Tokens | 复用的前缀长度、本轮新处理的输入长度。两者相加等于输入长度。 |
| MTP Drafted / Skipped / Verified / Accepted | 提出、跳过、实际验证和接受的候选数。实际验证数为提出数减去跳过数。 |
| Copied | 来自历史匹配的候选数。 |
| Decode | 首个词元之后平均每秒生成的词元数，按输出数减一再除以解码秒数。 |

[聊天脚本](../scripts/test-perch-chat)先让模型记住项目名 Orion，再追问项目名，清空对话后测试算术。HTTP 测试核对普通和流式响应均回答 Beijing。首次试用简短代号提示时，模型虽然复用了前缀却没答对。改为明确要求记住项目名，并为第二轮加了断言。缓存命中只能说明处理过这段历史。

## 同一份 Qwen4-35B-A3B UD-Q4_K_XL 的单请求表现

Radeon 8060S 上取七轮中位数。[单输出 Prefill](learn_65_prefill.csv)关闭 MTP，[16 词元 Decode](learn_65.csv)开启默认 MTP。两份表取 gate=1。Gufo 沿用[第 28 步](learn_28.csv)、[第 36 步](learn_36_gufo.csv)和[第 22 步](learn_22.csv)的历史值。本轮未启动 Gufo。

| 输入词元 | Perch Prefill ms | Gufo 历史 Prefill ms | Perch Decode tok/s | Gufo 历史 Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 68.032 | 83.219 | 87.656 | 82.864 |
| 128 | 98.984 | 109.663 | 75.170 | 无 |
| 256 | 153.308 | 146.730 | 92.461 | 无 |

256 组多花 6.578 ms，约 4.48%。Perch 在进程内计到首次选词，Gufo 使用服务端 prompt_ms。Decode 的文本路径、采样日期和计时边界也不同，不能给出相对 v0.43.0 的胜负。第 64 步的六组较长聊天合计接受 115/199 个候选，短续写的 9/9 不代表普遍命中率。

## 运行能力的差别

第 65 步时，Perch 的 [MaxContext](../internal/model/qwen4/model.go) 是 2048，输入和输出共用。HTTP 接口只支持贪心生成，忙时返回 429。[Gufo 的 Qwen4 驱动](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/drivers.cpp)有使用 4096 默认上下文的路径，不能据此推断模型上限。[runner.hpp](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/runner.hpp) 会根据会话数选择 1 至 8 的解码并发度。此处仅比较源码，未测并发吞吐。

后续进展见[第 66 步的 16K 上下文](learn_66.md)、[第 67 步的 DFlash2](learn_67.md)、[第 68 步的并发解码](learn_68.md)和[第 69 步的多会话缓存](learn_69.md)。

## 复现

```bash
go test ./cmd/perch
./scripts/test-perch-chat
./scripts/test-mixed --gate
git -C ../gufo grep -nE 'kDefaultContext|DecodeConcurrencyForSessions' v0.43.0 -- src/families/qwen/qwen4exp_engine
```

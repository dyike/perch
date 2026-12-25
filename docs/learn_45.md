# 45. 在 AMD GPU 上用 Qwen4 和 Flash-Next 对话及提供流式 API

## 这次要弄懂什么

怎样让同一套推理代码既能做固定长度基准，又能加载一次模型后连续问答？用户应该在首批文字生成时就看到它，且不同 HTTP 请求之间不能串话。

## 从输入到输出

- `scripts/perch` 和 `scripts/hip-go` 共用 `scripts/hip-env` 设置 ROCm 库路径。启动器根据 LLVM 源文件的修改时间决定是否重新编译 GPU 内核。Go 构建开启 hip 标签、关闭 cgo。
- `cmd/perch/qwen4_hip.go` 复用基准的矩阵乘法、专家配对和全量预加载设置。专家是模型按输入选择的子网络。启动时要给全部专家留出约 20 GiB，另需普通权重和计算空间。预加载失败时先退出其他模型进程。
- 对照 GGUF 文件里的 `tokenizer.chat_template`，在 `internal/model/qwen4/chat.go` 实现关闭思考的对话分支。角色边界使用专用词表编号。支持 system、user、assistant 和 tool，以用户消息或匹配的工具结果结束。普通文本不能包含 `<|`。
- `internal/model/qwen4/bench.go` 在生成每个普通 token 时调用回调，结束标记只计数。基准仍调用 RunIDs。`cmd/perch/session.go` 等到 UTF-8 字符完整再输出，避免一个汉字被拆成两段后产生乱码。生成上限截断的不完整字符会丢弃。
- [Flash-Next 对话入口](../internal/model/qwen4/flash_next_chat.go)与 35B 共用 `generator`。Flash-Next 每轮从完整历史重建状态，只将主干确认的词元交给输出回调，遇到结束标记或达到上限时截断验证批。两者的关闭思考模板不同，Flash-Next 沿用单次提问的换行与特殊标记。
- [CLI](../cmd/perch/session.go)保存多轮消息，`/clear` 清空历史。[HTTP 服务](../cmd/perch/server.go)按请求接收历史，两个接口共享同一个 GPU 槽位池。Flash-Next 默认窗口为 32768，单路忙时返回 429。35B 还可启用[连续合批](learn_68.md)。
- [请求解析](../cmd/perch/request.go)将 `messages` 或 `input` 转为消息和[图片](learn_84.md)，`instructions` 作为首条 system 消息。使用贪心解码，temperature 省略或设为 0。HTTP 仅支持 SSE，`stream:false` 返回 400。每次请求都要传入完整历史。
- [流式输出](../cmd/perch/stream.go)逐条刷新事件。Chat Completions 用 `finish_reason` 区分停止和截断，最后发送 `[DONE]`。Responses 的 `sequence_number` 从 0 开始，文本增量为 `response.output_text.delta`，最终事件为 `response.completed`、`response.incomplete` 或 `response.failed`。

## 复现

在项目根目录执行，默认读取 `~/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL` 的两个 GGUF 文件。可通过 `PERCH_QWEN4_DIR` 指定绝对路径。

```bash
./scripts/perch run qwen4-35b-a3b -prompt '只回复：启动成功' -tokens 10
./scripts/perch run qwen4-35b-a3b
```

输入问题后回车，使用 /clear 清空历史，/exit 退出。退出交互进程后再启动服务，避免重复加载模型。

```bash
./scripts/perch serve qwen4-35b-a3b
```

另开终端，分别请求两种流式接口。启动命令与请求中的模型名可同时改为 `flash-next`。

```bash
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","input":"请只回答中国的首都。","stream":true}'

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请只回答中国的首都。"}],"stream":true}'
```

服务默认只监听本机，无鉴权。Ctrl+C 退出后可执行以下检查。

```bash
go test ./cmd/... ./internal/...
./scripts/hip-go test ./cmd/perch ./cmd/qwen4bench ./internal/model/qwen4
./scripts/test-perch-chat
./scripts/test-perch-chat flash-next
```

本机 gfx1151 实测，CLI 第二轮能回答项目名 Orion，清空后计算 2+3 得到 5。Flash-Next 经 OpenAI Python SDK 的两个流式接口均回答“北京”。把 Responses 的输出上限改为 2 并要求生成长故事，可复现 `response.incomplete`。脚本在临时端口检查两个接口输出是否一致，退出后自动停止测试服务。

## 函数调用

把下面的数组保存为 `tools.json`。在 `./scripts/perch run flash-next` 的交互界面逐行输入示例，等模型要求调用函数后，再手动回传模拟温度。

```json
[{"type":"function","name":"get_weather","description":"Return current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]
```

```text
/tools tools.json
Use get_weather to get the current temperature in Paris.
/tool {"temperature":"17 C"}
/tools off
```

CLI 每次只等待一个结果，`/clear` 可取消等待并清空历史。HTTP 客户端每轮应带上完整历史及本轮可用的工具。两种接口都支持 `tool_choice` 设为 `auto`、`none`、`required` 或指定函数，`parallel_tool_calls:false` 限制为最多一次调用。

| 接口 | tools 数组元素 | 读取调用 | 在历史中追加 |
|---|---|---|---|
| Chat Completions | `{"type":"function","function":{...}}`，内层放函数定义 | `choices[0].delta.tool_calls`，结束原因为 `tool_calls` | assistant 的 `tool_calls`，随后为含 `tool_call_id` 和字符串 `content` 的 tool 消息 |
| Responses | 上述文件里的扁平定义 | `response.function_call_arguments.delta` 和 `.done`，最终从 `response.output` 取 `function_call` | 原始输出项，随后为含相同 `call_id` 和字符串 `output` 的 `function_call_output` |

[解析器](../cmd/perch/tools.go)保留可能跨词元的调用标记，普通文本继续流式输出。完整调用通过函数名、必填参数、基本类型和额外属性检查后，[SSE 层](../cmd/perch/stream.go)一次发出 JSON 参数。客户端仍需按完整 schema 校验参数、检查权限并执行工具。Perch 不执行外部命令。并行结果按调用 ID 匹配，再按原始顺序送入模型。

在 gfx1151 上用 OpenAI Python SDK 验证两个模型的两种流式接口，均取得 `get_weather` 和 `{"city":"Paris"}`。回传模拟温度后，两种模型都能回答 17°C。运行 `go test ./cmd/perch -run 'Tool|InlineImages'` 可检查分片、参数错误和乱序回传。

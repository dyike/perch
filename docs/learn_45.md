# 45. 在 AMD GPU 上用 Qwen4 对话和提供本地 API

## 这次要弄懂什么

怎样让同一套推理代码既能做固定长度基准，又能加载一次模型后连续问答？用户应该在首批文字生成时就看到它，且不同 HTTP 请求之间不能串话。

## 从输入到输出

- `scripts/perch` 和 `scripts/hip-go` 共用 `scripts/hip-env` 设置 ROCm 库路径。启动器根据 LLVM 源文件的修改时间决定是否重新编译 GPU 内核。Go 构建开启 hip 标签、关闭 cgo。
- `cmd/perch/qwen4_hip.go` 复用基准的矩阵乘法、专家配对和全量预加载设置。专家是模型按输入选择的子网络。启动时要给全部专家留出约 20 GiB，另需普通权重和计算空间。预加载失败时先退出其他模型进程。
- 对照 GGUF 文件里的 `tokenizer.chat_template`，在 `internal/model/qwen4/chat.go` 实现关闭思考的纯文本分支。角色边界使用专用词表编号。支持 system、user、assistant，最后一条为 user。普通文本不能包含 `<|`。
- `internal/model/qwen4/bench.go` 在生成每个普通 token 时调用回调，结束标记只计数。基准仍调用 RunIDs。`cmd/perch/session.go` 等到 UTF-8 字符完整再输出，避免一个汉字被拆成两段后产生乱码。生成上限截断的不完整字符会丢弃。
- 交互模式保存历史文本，每轮把完整对话重新做预填充（prefill，即处理输入）。解码（decode）逐个生成后续 token。权重常驻，跨轮暂未复用历史计算。输入含模板和输出合计限制为 2048 tokens，默认最多生成 256 个，剩余空间不足时自动缩短。
- `cmd/perch/server.go` 只复用模型，每次请求自行传入历史。GPU 工作区同一时间只处理一个请求，忙时返回 429。使用贪心解码，即每步选择分数最高的 token。仅支持纯文本，temperature 省略或设为 0，不支持工具和多模态。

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

另开终端。SSE 是服务器通过一个 HTTP 响应连续发送事件的方式，最后一条为 [DONE]。将 stream 改为 false 可一次获取整段回答和 token 用量。

```bash
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请只回答中国的首都。"}],"stream":true}'
```

服务默认只监听本机，无鉴权。Ctrl+C 退出后可执行以下检查。

```bash
go test ./...
./scripts/hip-go test ./cmd/perch ./cmd/qwen4bench ./internal/model/qwen4
./scripts/test-perch-chat
```

本机 gfx1151 实测，第二轮回答“你的代号是松树。”，清空后计算 2+3 得到 5。脚本使用临时端口检查模型列表，并确认普通与流式回答一致，均为“北京是中国的首都。”。单次运行的首 token 时间包含首次选词，解码速度也会受输出操作影响。正式性能对比继续用 `scripts/bench-prefill`。

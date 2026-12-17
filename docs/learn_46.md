# 46. 为什么预填充接近了，聊天仍可能慢

第 44 步每轮只生成一个 token，无法据此判断持续出字速度。读了以下路径。

- `internal/model/qwen4/bench.go` 的 Generate 先预填充，随后每次调用 hidden 只送入一个 token。`internal/model/qwen4/model.go` 的 trunk 只在输入超过 8 个位置时启用连续的设备残差路径。解码仍使用 GPU 矩阵运算，但没有用上这一整段优化。
- `cmd/perch/session.go` 每轮重新编码历史，Generate 新建会话，已处理的前文也要重新计算。追问时首字等待可能增长。
- `docs/learn_22.csv` 的 Gufo 开了推测解码，即先猜多个后续 token 再验证。32 和 64 token 的两条故事分别接受 2/10、8/9 个候选，解码为 49.318、82.864 token/s。提示不同，接受率也不同。不能拿第 45 步几个字的聊天样例直接计算差距。

## 复测方法

在 GPU 空闲时运行 `./scripts/bench-decode`。脚本沿用第 22 步的两个英文输入，启用聊天入口的计算选项，预热一次，默认各测五次，每次生成 16 个 token。结果在输出目录的 medians.csv。对照第 22 步同长度 Gufo 行，分别看 ttft_ms（首段等待）、decode_tok_s（后续 15 个 token 每秒生成数）和 total_ms（整段时间）。Gufo 是历史服务数据，Perch 是进程内计时，脚本不计聊天模板、模型加载或终端输出。

本次先尝试 32 token 档，另一份交互进程正在运行。日志显示专家目标 20400 MiB、eager=false，未满足配对专家的全量预载条件，计时前退出。保留原会话，未降低缓存要求，本轮没有新的解码速度数据。

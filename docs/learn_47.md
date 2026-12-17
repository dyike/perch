# 47. 单步 GPU 解码、跨轮复用和 MTP 验证

## 要回答的问题

第 46 步发现，长提示使用的设备残差路径没有覆盖生成时的单个位置。能否把逐层计算留在 GPU，追问时只处理新增输入，再用模型自带的第 41 层一次尝试多生成一个 token？

## 实测

Radeon 8060S、Qwen4-35B-A3B UD-Q4_K_XL，两段英文故事沿用[第 22 步](learn_22.md)。每段预热一次后测五轮，每轮生成 16 个 token。首个 token 之后的 15 个计入解码速度。下表取各列中位数。[逐轮 CSV](learn_47.csv) 里 old 为关闭设备解码的对照，device 为当前默认，mtp 为开启推测的实验组。三组使用同一版程序，依次运行。

|输入|路径|预填充 ms|首 token ms|解码 token/s|总耗时 ms|接受候选|
|---:|---|---:|---:|---:|---:|---:|
|32|old|58.873|58.873|33.642|505.129|—|
|32|device|57.406|57.407|43.651|400.680|—|
|32|mtp|69.325|69.326|40.516|440.516|4/11|
|64|old|80.444|80.447|31.232|560.720|—|
|64|device|72.331|72.335|43.509|418.382|—|
|64|mtp|92.886|92.887|42.774|443.786|4/10|

默认解码分别提高 29.8% 和 39.3%。两组的三条路径都生成相同的 16 个 token。Gufo 在[历史服务数据](learn_22.csv)中为 49.318 和 82.864 token/s，候选接受数为 2/10、8/9。此次没有重跑 Gufo，服务端计时、运行时间和推测策略都有差别。短样本不能推断所有聊天速度。

另做三轮 256 个历史位置加 16 个新增位置的对照，测到首个输出为止。完整重算分别用 216.289、210.821、227.422 ms，命中缓存用 49.579、47.672、51.030 ms。两边均选出 ID 321。首字中位数减少 77.1%。这项对照不含分词、加载和终端开销。

## 实现与排错

1. 在 [model.go](../internal/model/qwen4/model.go)、[prefill.go](../internal/compute/hip/prefill.go) 里让短批沿用 GPU 残差、循环计算和注意力。KV 指注意力的键和值，10 层各预留 2048 个位置，总计 80 MiB。设备直接追加新行。单步和双位置还用 [gates.ll](../internal/compute/hip/kernels/gates.ll) 的 decode_routes 计算八个专家的归一化权重和三张地址表，依赖完整预载和 OCML 数学库。无此内核时走主机路由。主机仍负责提交、嵌入查表、部分系数、输出混合前的归一化及文本处理，尚未做到整步无主机介入。
2. 第一次启用单步 PLE 时出现乱码，重复运行输出也不同。PLE 是利用邻近词信息补充表示的模块。九行卷积历史在短批时覆盖了还没加回残差的专家输出。[ple.go](../internal/compute/hip/ple.go) 将历史移到专家输出末尾之后。测试覆盖 1、2、7、8、9、32 个输入位置，逐个对照每条路径连续生成的 16 个 ID。
3. [bench.go](../internal/model/qwen4/bench.go) 保存最近一次成功请求的状态和已处理 token ID。末尾刚预测的 token 还没有进入主干，不能算入前缀。新输入必须严格扩展完整前缀才会复用，否则从零开始。需要一起保留注意力 KV、DeltaNet 的循环矩阵、卷积历史、PLE 和位置。请求取消时丢弃未完成状态。终端 /clear 使缓存失效。HTTP 仍需发送完整 messages，普通响应的 usage.prompt_tokens_details.cached_tokens 给出命中数。目前只有一个缓存槽，交错会话会相互替换。
4. 对照同级 Gufo 的 qwen4exp_engine/rocm/executor_passes.cpp 和 device_model.cpp，在 [mtp.go](../internal/model/qwen4/mtp.go) 使用 blk.40 的 nextn 投影、注意力、专家和输出混合。MTP 指多 token 预测。草稿层使用前一位置的主干隐藏向量和后一位置的词嵌入，先为历史建立自己的 KV。每次猜一个候选，主干同时处理已确认位置和候选位置。只有主干也选中这个候选才把它发给客户端。
5. 最早的拒绝路径需要重新跑一次主干。现在 [quant.ll](../internal/compute/hip/kernels/quant.ll) 的循环与卷积内核保留进入第二个位置前的状态，拒绝后在设备内恢复，同时修正 PLE 和 KV 写入位置。开发时新内核曾与旧参数表混用导致测试进程崩溃，已为新签名更换符号名并重新构建。两位置 Q8 投影单独编译，去掉多余的两行。草稿层仍逐位置补齐历史，完整预载专家从 20400 增至 20928 MiB。两组接受率不足以抵消额外开销，保留为可选实验。

## 复现

先退出其他占用权重的进程，依次执行。脚本默认使用本机 Gufo 模型目录，无需启动 Gufo 服务。

```bash
DEVICE_DECODE=false ./scripts/bench-decode
./scripts/bench-decode
MTP=true ./scripts/bench-decode
./scripts/test-decode
./scripts/test-perch-chat
go test ./...
PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL" ./scripts/hip-go test -p 1 -count=1 ./...
./scripts/hip-go vet ./...
```

聊天和服务默认启用设备解码与前缀复用。可用 `-reuse=false` 关闭历史复用，`-device-decode=false` 对照原解码，或单独加 `-mtp` 测试推测解码。后者要求设备解码开启。

# 50. MTP 推测解码提速与草稿置信度

## 为什么猜对了也可能变慢

MTP 是多 token 预测。第 41 层先根据前一行主干隐藏向量和当前词猜下一个词，40 层主干同时计算当前词和候选词两个位置。若主干在第一行选出同一候选，就能直接用第二行再选一个词。若猜错，只输出主干第一行选中的词，恢复到第一行结束时的状态。Perch 本轮每次提出一个候选，最多输出两个词。

[改动前的实测](learn_50_before.csv)中，32 token 提示每次花约 3.64 ms 猜词，28.87 ms 做双位置验证和首次选词，拒绝后恢复约 0.04 ms。普通解码只需约 22 ms 生成一个词。若候选经常被拒绝，提前计算的第二行会拖慢推理。旧版 128 token 数据有明显抖动，曾有一轮首 token 等待 4.79 秒，保留原始记录，不用它推算优化收益。

## 参考和改动

读了同级 Gufo 的 `src/families/qwen/qwen4exp_engine/` 下的 `rocm/executor_passes.cpp`（MtpBody 补齐历史）、`rocm/device_model.cpp`（草稿词表）、`engine.cpp` 和 `mtp_policy.hpp`（按置信度决定推测长度）。Gufo 能连续提出多个候选。本次在 Perch 里先解决一次验证一个候选的开销。

1. [mtp.go](../internal/model/qwen4/mtp.go) 将错位的历史行分批准备。每个位置有四条残差流，每批最多 64 个位置，乘起来正好 256 行。跨批时首行使用上一批的最后一个隐藏向量。新会话的第一个词没有前一行，直接跳过。
2. [quant.ll](../internal/compute/hip/kernels/quant.ll) 的 K 分块量化矩阵一次解开一份权重给四行使用。草稿混合层每行 260 项，升维投影只读前 256 项，取下一行时必须跨过末尾四个系数。[prefill.go](../internal/compute/hip/prefill.go) 为草稿另外分配 8 MiB 的设备 KV 缓存，保存注意力的键和值。补历史时只追加键值，跳过查询和专家计算，预测时也在 GPU 上计算注意力。
3. [experts_mv.ll](../internal/compute/hip/kernels/experts_mv.ll) 将第 49 步的专家融合扩展到两个位置。地址表按 Gate、Up、Down 三段排列，每段含 16 个路由地址。输出先放两组各 8 份路由结果，再放两份共享结果。两行各有自己的输入、共享门和路由权重。
4. [packed.go](../internal/compute/hip/packed.go) 在当前输入 ID 小于 32768 时只对词表前 32768 项做草稿投影，其余情况保留全部 248320 项。这个规则是经验选择，编号不能准确判断语言。GPU 用 softmax 算出候选在所选范围内的概率，和候选 ID 一起读回。缩小词表可能漏掉正确候选，也可能高估置信度。主干始终使用完整词表。
5. 双位置比单位置多约 5 ms，猜中一次可以少执行约 20 ms 的后续计算。初始阈值取 0.20，低于它时跳过双位置验证，主干正常走一步。这个值是实验参数。此时草稿 KV 已前进一步，不能再补一次。真正进入验证后，拒绝才需要回滚循环状态和卷积历史。[bench.go](../internal/model/qwen4/bench.go) 区分预测、跳过、接受和计时，并避免跨 MTP 模式复用会话。
6. [命令行](../cmd/perch/qwen4_hip.go) 在预载前开启映射缓冲，使第 49 步的分段上传也能用于聊天。终端分别显示预测、跳过、验证和接受数。CPU 仍负责嵌入准备、部分归一化、调度和接受判断。整步 HIP Graph 与 MTP 仍不能同时开启。

## 复现

Radeon 8060S，Linux，Qwen4-35B-A3B UD-Q4_K_XL。保留已有 Perch 进程，没有启动 Gufo。脚本在 build 下打印本次结果目录。

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/test-mtp
./scripts/test-decode
./scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestArgmax$'
./scripts/perch run qwen4-35b-a3b -mtp -tokens 64 -prompt '请用中文解释大语言模型推理时，为什么需要缓存前文的键和值？请举一个例子。'
```

[英文对照](../internal/model/qwen4/mtp_test.go) 使用同一进程，交替开关 MTP，预热两轮，正式五轮，各列取中位数。每次输出 16 token，Decode 速度只统计首词后的 15 个。首词耗时包含预填充、草稿历史和首次选词。[逐轮 CSV](learn_50.csv) 中 draft_ms 按预测次数平均，verify_ms 按实际双位置验证次数平均，restore_ms 按拒绝次数平均。三项未包含接受后补历史和第二次选词等耗时。

| 输入 | 首词 ms 关 / 开 | Decode tok/s 关 / 开 | 提升 | 预测 / 跳过 / 接受 |
|---:|---:|---:|---:|---:|
| 32 | 59.96 / 62.76 | 44.91 / 49.76 | 10.8% | 11 / 4 / 4 |
| 64 | 76.94 / 82.33 | 45.38 / 48.61 | 7.1% | 10 / 1 / 4 |
| 128 | 112.36 / 128.21 | 44.32 / 50.84 | 14.7% | 9 / 0 / 5 |
| 256 | 180.13 / 210.38 | 43.54 / 56.73 | 30.3% | 8 / 1 / 6 |

32 token 的草稿预测降至 1.59 ms，验证降至 26.79 ms。四档逐个核对输出 ID，均一致。首词延迟增加约 3 到 30 ms，短回答可能无法抵消。

[中文聊天](learn_50_chat.csv) 用上面的提示，输入 46、输出 64 token，一轮预热后三轮中位数。首词从 84.59 增至 90.00 ms，Decode 从 45.57 增至 54.30 tok/s，提升 19.2%，37 次预测接受 25 次。另一次独立启动命令行加载耗时 3.74 秒，就绪后第一次请求首词等待 7.11 秒，Decode 为 48.3 tok/s。冷启动延迟仍需排查，不能用预热成绩预测首次体验。

[回归测试](../internal/model/qwen4/decode_test.go) 还覆盖短输入、中文输出上限、跨草稿批次、流式输出、接受与拒绝、低置信度跳过、前缀复用和取消请求。[选词测试](../internal/compute/hip/argmax_test.go) 检查截断边界、同分以及概率。

[Gufo 历史成绩](learn_22.csv) 在 32、64 token 下分别为 49.32 和 82.86 tok/s。32 已接近，64 仍有明显差距。Gufo 当时的 64 token 样本接受 8/9，Perch 此次实际验证接受 4/9，两边生成路径也有差异。下一步需要分别评估多候选验证成本、连续命中长度和回滚开销。

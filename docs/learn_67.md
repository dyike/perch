# 67. DFlash2 一轮预测七个词，什么场景能加速？

对照同级 Gufo 的 `src/families/qwen/qwen4exp_engine/dflash2.cpp` 和 `rocm/dflash2.hip`。DFlash2 是独立的小草稿模型。主模型把第 20、24、28、32、36 层（从零计）的注意力输入交给它。它用一个已知词和七个遮罩并行猜后续词，选择器根据前一个词重新排列得分最高的 16 个候选。主模型批量检查整串，首次不一致时恢复状态，只发布已确认的词。

`internal/model/qwen4/dflash.go` 接入 GGUF 和验证循环，`internal/compute/hip/dflash.go` 与 `kernels/dflash.ll` 实现特征投影、草稿注意力、候选归并和选择。当前用主模型完整 Q6_K 输出矩阵，没有 Gufo 的低位预筛。草稿上下文窗口为 2048，主干仍可使用更长历史。

在仓库根目录执行，下载脚本固定 Gufo 发布的版本并校验 SHA256。已有文件只校验，默认和主模型目录 UD-Q4_K_XL 同级。

```bash
./scripts/download-dflash
./scripts/test-dflash
./scripts/perch run qwen4-35b-a3b -dflash-model "$HOME/gufo/models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" -prompt 'Count from 1 to 30, separated by commas.' -tokens 40
```

Radeon 8060S，UD-Q4_K_XL，逐例预热，交替三轮取 Decode 中位数，单位 tok/s，排除首词。[原始数据](learn_67.csv)中 dflash=0 为原生 MTP，1 为 DFlash2。前三组生成 16 个词，后三组生成 40 个。六组 ID 和停止状态均与主干贪心解码一致。

| 输入 | 原生 MTP | DFlash2 |
|---|---:|---:|
| 64 | 88.38 | 54.16 |
| 128 | 74.78 | 45.04 |
| 256 | 92.06 | 52.31 |
| 数列 | 76.23 | 102.89 |
| 中文 | 51.21 | 30.75 |
| Python | 68.66 | 54.21 |

数列接受 34 个候选且无回滚。中文提出 168 个，置信度截断跳过 123 个，接受 13 个，回滚 22 次。代码接受数从 23 提高到 29，草稿耗时却从约 40 ms 增至 129 ms。只看命中数会误判提速，默认继续使用原生 MTP。

另用上面的单次命令启动新进程，40 个输出接受了全部 34 个候选，首词耗时 3811 ms，Decode 仅 17.4 tok/s。单次命令跳过预热，系统还有一个空闲 Perch 实例驻留。该数据和表中同一进程反复运行的结果分开看，不能把预热吞吐当作首次启动体验。

[独立复测](learn_67_repeat.csv)中，数列的原生 MTP 和 DFlash2 分别为 73.82 和 102.12 tok/s，中文分别为 56.84 和 39.40，代码分别为 73.90 和 59.10。六组的快慢关系保持一致。追加测试在有拒绝回滚的 64 词元输入后复用 79 个词元，接着生成 12 个，逐个等于关闭推测、完整重算的结果。

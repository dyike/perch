# 72. 消除十次注意力层的主机等待

原先每个注意力层都要交还主机四个残差写回系数，主机还会覆盖同一块归一化和旋转参数。Qwen4 主干有十个注意力层，因此每个预填充块都要额外等待十次。

[gates.ll](../internal/compute/hip/kernels/gates.ll) 的 attention_scale 让每个工作组处理一个位置的四个系数。用双精度算指数和除法，转回单精度。整步图仍只提交一个位置。[packed.go](../internal/compute/hip/packed.go) 和 [prefill.go](../internal/compute/hip/prefill.go) 把每次提交的参数写进映射缓冲区第四段的独立区域，头输出仍用原临时区。[mapped.go](../internal/compute/hip/mapped.go) 在流同步后重置计数。没有可用区域或设备不满足条件时使用原同步路径。

运行 `./scripts/test-prefill` 查看 mapped_syncs 列。它只统计主机等待映射缓冲区的次数，不包括 GPU 流之间的事件。[本阶段数据](learn_72.csv)中 64、128、256 输入均从 15 次降到 5 次，4096 从 210 降到 50。256 输入的时间从 154.012 到 154.550 ms。4K 从 3106.102 降至 2744.039 ms，包含第 71 步的注意力改动。减少等待主要让主机能提前提交工作，GPU 仍要完成矩阵乘法。

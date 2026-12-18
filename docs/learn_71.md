# 71. 两个查询头能共用一次 KV 读取吗？

从同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp` 读到，按共享的历史块组织查询能减少重复读取。Qwen4 的 16 个查询头分成两组，每组八个头共用同一组键和值（KV）。Perch 在 [attention.ll](../internal/compute/hip/kernels/attention.ll) 中让一个波前（一起执行的 32 个线程）负责相邻两个查询头，四个波前正好覆盖八个头。每个头独立维护 softmax 最大值、分母和加权和，依次处理相同位置，不改累加顺序。稀疏历史还可以共用一次选块编号读取。

[调度代码](../internal/compute/hip/prefill.go) 在新输入至少 64 个位置、含历史总长度至少 256 时启用。短提示、逐词解码、推测验证继续走原路径。

## 复现

- `./scripts/profile-attention` 只测十层注意力，不含前后矩阵投影。用相同输入逐项比较结果，再测三次取中位数。[内核数据](learn_71_attention.csv)中已有 3072 个位置时，新输入 256 的耗时从 50.887 降至 31.761 ms。使用规则间隔的选块列表，实际模型由索引层选择。无历史、输入 64 和 128 的两行是同一条路径，用来观察噪声。
- [第一轮模型数据](learn_71.csv)来自 Radeon 8060S、Qwen4-35B-A3B UD-Q4_K_XL，每次清空前缀，关闭推测，交替计时。4096 输入的 Prefill 中位数从 3143.834 降至 2768.029 ms，减少 11.95%。256 输入从 154.362 到 155.066 ms，短输入没有稳定收益。最终整组改动用 `./scripts/test-prefill` 复测，见第 74 步。

## 哪些尝试被淘汰

同一设备上，按 Gufo 的 kernels_gdn.hip.cpp 思路给循环层提前读取一行，256 输入下 30 层循环内核从 7.49 到 8.23 ms。将专家按最多 16 槽和更多槽拆为两次投影，短块寄存器数下降，但两次扫描任务表的版本在真实 40 层 Gate/Up 回放中从约 32 增到 37 ms。W8A8（8 位权重与 8 位激活）每次复用到 64 个位置也让 260 行的窄矩阵变慢。这些试验分支都已撤掉。可用 `./scripts/profile-pair --replay` 和 `PERCH_INT8_PROFILE=1 ./scripts/profile-dense` 测量保留的实现。

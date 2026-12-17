# 49. 合并 Decode 的八个路由专家和共享专家

## 一层里能省掉多少次 GPU 调用

第 48 步的整步图减少了主机提交次数，图内仍有大量小内核。这次看普通单位置 Decode。模型每层按分数从 256 个专家中选 8 个，另有一个共享专家每次都参与。三类矩阵各有分工。Gate 控制哪些分量通过，Up 生成候选值，Down 将中间结果投影回 2048 维。中间的 SwiGLU 激活计算 `Gate × sigmoid(Gate) × Up`。

读了同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp` 中的 GatedDense，以及 `qwen4exp_mmq/qwen4exp_mmq.hip.cpp` 中的向量投影。借鉴同一输入同时做 Gate 和 Up 的思路。Perch 保留原有 FP32 浮点数累加顺序，避免引入新的激活量化误差。

- [投影微基准](../internal/compute/hip/matvec_bench_test.go)用固定数据重复测量矩阵乘向量。将每项耗时乘以每步调用次数后，路由专家的四行合计约 3.89 ms，词表投影约 2.02 ms。见[原始数据](learn_49_projections.csv)。小矩阵可能命中缓存，等效带宽可能超过物理内存带宽。这些估算仅用于选择优化方向。
- [新内核](../internal/compute/hip/kernels/experts_mv.ll)让一组 32 个并行线程负责一行。第一批同时算九份 Gate、Up 和激活，额外一组算共享专家的标量门。第二批完成九份 Down。[调度代码](../internal/compute/hip/experts_mv.go)沿用设备上的专家地址表。原来两套各四次调用再加一次标量门，现合为两次。40 层每个 token 少 280 次内核启动，路由和结果混合仍单独执行。
- [分派条件](../internal/compute/hip/packed.go)要求单位置、设备路由、匹配的矩阵形状与量化格式。Gate 和 Up 使用 Q4_K 或 Q5_K，Down 使用 Q5_K 或 Q6_K，共享矩阵使用 Q8_0。这些名称表示权重的分块量化格式。多位置、通用模式和分项计时仍走原实现。
- [预载代码](../internal/compute/hip/resident.go)在已启用映射缓冲、无待完成工作且无法预留整份文件缓存时，复用 16 MiB 缓冲分段上传权重。仍需容纳完整设备权重和安全余量。对照测试在预载前启用映射，普通命令行的预载顺序未改。

## 复现

在 Radeon 8060S 上使用同一份 Qwen4-35B-A3B UD-Q4_K_XL。脚本会构建内核并打印结果目录。

```bash
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/profile-matvec
./scripts/test-decode-experts
./scripts/perch run qwen4-35b-a3b
```

[对照测试](../internal/model/qwen4/experts_mv_test.go)在同一进程交替切换拆分与融合，检查每层确实进入目标路径。对前缀 ID `[1]` 和 `[1,2,3]` 分别比较全部 248320 个 logits（选词前的分数），两组均逐项相等。四档输入每档预热两轮、正式五轮，每轮生成 16 个 token，两条路径生成的 ID 全部相同。首 token 耗时包含预填充和首次选词，Decode 只计其余 15 个 token。关闭 MTP 推测解码和整步图，本次没有重测整步图。

## 结果

[初版](learn_49_unroll4.csv)将 Gate 和 Up 的循环每次展开 4 组，三档输入约提升 4%～5%，32 token 第一轮两条路径都只有约 20 token/s。最终沿用投影内核的 8 组展开，增加预热并加入 128 token。两轮系统负载有差异，无法将两轮差值全部归因于展开次数。下表为[最终五轮数据](learn_49.csv)各列中位数。测试期间保留了已有的 Perch 进程。

| 输入 token | 拆分首 token ms | 融合首 token ms | 拆分 token/s | 融合 token/s | Decode 增幅 |
|---:|---:|---:|---:|---:|---:|
| 32 | 60.88 | 60.58 | 42.03 | 45.25 | 7.7% |
| 64 | 78.37 | 79.01 | 41.21 | 44.19 | 7.2% |
| 128 | 114.10 | 114.52 | 41.68 | 44.94 | 7.8% |
| 256 | 178.86 | 179.40 | 41.23 | 43.85 | 6.3% |

[Gufo 历史数据](learn_22.csv)在 32、64 token 下分别为 49.32、82.86 token/s。当时启用了 MTP，即先预测后续 token 再批量验证，两档草稿分别接受 2/10 和 8/9。64 token 的生成路径也有差异。要解释剩余差距，还需分别测量每轮验证耗时与实际接受的 token 数。

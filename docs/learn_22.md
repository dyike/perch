# 22. 对照 Gufo 分开测预填充和解码

## 用户等第一段文字，时间花在哪里？

输入 32 个 token、生成 16 个 token 时，两边输出文本完全一致。Gufo 首段文字约等 77 毫秒，Perch 开 4 GiB 专家缓存约等 847 毫秒。首段之后，Gufo 再花 304 毫秒，Perch 再花 519 毫秒。**约 78% 的总耗时差距出现在首段文字之前**。只对比解码速度会漏掉这部分。

## 复现实验

沿用[第 17 篇](learn_17.md)的 Radeon 8060S、Qwen4-35B-A3B UD-Q4_K_XL 和本地 Gufo 服务。在仓库根目录运行。

```sh
./scripts/bench-stages
```

[脚本](../scripts/bench-stages)按顺序测试 1、8、14、32、64 个输入 token。14 个 token 是中文问题，32 和 64 是同一段英文故事的两个长度。每个提示单独启动 Perch 进程，避免不同提示互相占用专家缓存。每组预热一次，正式运行三次，各列分别取中位数。每次都从空上下文开始，Gufo 请求关闭提示复用，并核对服务实际处理的输入数、缓存数和生成数。

脚本打印保存目录。每个 `case-*.csv` 保存逐轮数据和中位数，`medians.csv` 汇总各组中位数，`run.log` 包含提示词、输出、草稿数量、权重缓存命中和上传量。保留的 [CSV](learn_22.csv) 包含 15 组中位数，含关闭专家缓存的 Perch。中位数逐列计算，故相加可能与总耗时列略有出入。

单独测自己的提示时，可传入普通文本。只输出 1 个 token 可以单看首段耗时，此时后续解码速度和每步耗时留空。

```sh
./scripts/test-qwen4 -compare-transfers=false -prompt '请解释预填充。' -tokens 1
./scripts/test-qwen4 -compare-transfers=false -prompt "Hello, I'm trying to use the" -tokens 16 -runs 5
```

## 指标如何计算

设输入有 P 个 token，输出有 N 个 token。计时不含模型加载和预热。

| 指标 | 起止点与意义 |
|---|---|
| Prefill 预填充 | 处理输入、建立历史状态，为第一个预测做准备。吞吐为 P 除以该阶段秒数。 |
| TTFT 首个 token 延迟 | Gufo 从客户端提交到收到首个非空文本片段。Perch 从处理输入 ID 到得到第一段文本。这个时间已包含预填充。 |
| Decode 后续解码 | 从首段到末段。吞吐为 (N − 1) 除以这段秒数。 |
| TPOT 平均每步耗时 | 解码毫秒数除以 N − 1。批量返回时只能表示平均值。 |
| Total 总耗时 | TTFT 加后续解码耗时，计到最后一段文本。整段输出吞吐是 N 除以总秒数。 |

**计时边界有差别。** Gufo 的预填充取自服务端 `timings.prompt_ms`。Perch 的预填充从新建会话到首个 ID，包含最后的输出投影和首次选词。Perch 事先完成分词，进程内测量，Gufo 的 TTFT 还包括 HTTP、调度、分词和流式输出。Gufo 返回的 `predicted_ms` 含首个 token 选择，单独记录为 `server_predicted_ms`。表中的 Decode 统一按首段到末段计算。Gufo 的 MTP 可一次验证多个候选，实际接受数随提示变化。所有数据都适合比较这两条运行路径，无法单独归因于某个 GPU 内核。

## 同机实测

每次生成 16 个 token。Perch 下表采用 4 GiB 专家权重缓存，Gufo 使用现有服务配置。耗时单位是毫秒，吞吐单位是 token/s。

| 输入 | 引擎 | Prefill 耗时 | Prefill 吞吐 | TTFT | Decode 耗时 | Decode 吞吐 | TPOT | Total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Gufo | 40.21 | 24.87 | 47.06 | 249.64 | 60.09 | 16.64 | 296.03 |
| 1 | Perch | 26.32 | 37.99 | 26.32 | 417.14 | 35.96 | 27.81 | 443.46 |
| 8 | Gufo | 54.16 | 147.71 | 62.86 | 321.79 | 46.61 | 21.45 | 384.86 |
| 8 | Perch | 209.37 | 38.21 | 209.37 | 460.43 | 32.58 | 30.70 | 669.78 |
| 14 | Gufo | 67.44 | 207.59 | 76.25 | 195.85 | 76.59 | 13.06 | 272.00 |
| 14 | Perch | 361.17 | 38.76 | 361.18 | 465.35 | 32.23 | 31.02 | 826.53 |
| 32 | Gufo | 69.84 | 458.18 | 77.15 | 304.15 | 49.32 | 20.28 | 381.30 |
| 32 | Perch | 846.64 | 37.80 | 846.64 | 518.85 | 28.91 | 34.59 | 1365.50 |
| 64 | Gufo | 84.40 | 758.31 | 91.40 | 181.02 | 82.86 | 12.07 | 272.99 |
| 64 | Perch | 1852.60 | 34.55 | 1852.60 | 529.30 | 28.34 | 35.29 | 2378.29 |

只有 32 个输入 token 的这组在两边生成的整段文本完全相同。其他组的输入文本和长度相同，后续生成路径有差异。Perch 开关专家缓存的输出 ID 在每组都一致。1 个输入 token 时专家缓存全部命中，64 个时命中 65848/75840，约 86.8%。因此不能把单 token 提示的缓存收益套到长输入上。

## 读哪些代码

- 参考 Gufo `098f47ae` 的 `src/families/qwen/text/tokenizer.cpp`。Perch 从 [GGUF](../internal/model/qwen4/gguf.go) 读取词表和合并表。[Qwen4 分词](../internal/tokenizer/qwen/qwen4.go)不做 Unicode 规范化，优先匹配完整词片，再复用相邻字节对合并逻辑。当前只支持普通文本，拒绝控制标记。
- 对照 Gufo 的 `src/serving/text/text_generation_scheduler.cpp` 和 `generation_metrics.hpp`，查看服务端阶段计时。Perch 的[命令行](../cmd/qwen4bench/main.go)读取流式响应，[指标代码](../cmd/qwen4bench/metrics.go)计算统一口径并写 CSV。
- [RunIDs](../internal/model/qwen4/bench.go)对输入前 P − 1 个位置只运行[模型主干](../internal/model/qwen4/model.go)，更新注意力和循环状态。最后一个输入位置才需要输出投影。生成的第一个 ID 接着成为下一次输入。[真实权重测试](../internal/model/qwen4/gpu_test.go)验证把前七个生成结果移入提示后，预测与连续生成相同。
- Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp` 把一批输入位置交给前向计算。本步的 Perch 仍逐位置执行。[第 23 步](learn_23.md)增加了批处理，当前脚本中带 `-serial` 的行对应这里的逐位置路径。输入从 8 增至 64 时，Gufo 预填充吞吐从 148 升到 758 token/s，Perch 从 38 降到 35 token/s。下一步应先让多个位置共享投影权重读取，同时用当前逐位置路径核对因果注意力和循环状态。

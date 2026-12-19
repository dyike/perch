# 66. 让主干和草稿层跨过 2048 个位置

## 为什么只放大缓存会算错

本地 Qwen4-35B-A3B UD-Q4_K_XL 的 GGUF 头给出四个索引头，每头 128 维，压缩比 4，选择预算 2048。参照同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp` 和 `kernels_attention.hip.cpp`，这里的压缩只用于挑选历史位置。真正参加注意力计算的仍是原有的键和值。

1. [模型](../internal/model/qwen4/model.go)和[草稿](../internal/model/qwen4/mtp.go)把索引投影和归一化参数交给 HIP。每四个原始索引键取平均，归一化后使用该组首位置的旋转角度。键保留半精度舍入，查询保留单精度。
2. [GPU 索引内核](../internal/compute/hip/kernels/index.ll)按位置计算四个头的点积，负值归零后相加。对非负浮点数按位查找第 512 名的分数，并列优先较早的组，最后按时间排序。每行只看已完整写入且因果可见的组。
3. [注意力](../internal/compute/hip/kernels/attention.ll)依次读取选中的 512 组和未成组的尾部。以 2053 个可见词元为例，前 2052 个构成 513 组，选出 512 组，最后一个词元始终可见。MTP 拒绝后从原始键重建跨越回滚边界的组。
4. [缓存](../internal/compute/hip/context.go)为主干十层和草稿一层独立分配，单请求容量从 2048 开始按需加倍。每个位置保存 512 个键、512 个值和平均 32 个池化分量。原始索引键只保留 8256 行，窗口移动时按四行对齐，保留至少 64 行供未完成块和回滚使用。默认 FP32 在 16K 时占 770 MiB，`-kv-f16` 约 418 MiB，不含循环层状态和临时区。单请求完成后保留已分配容量，后续复用。

## 在 Radeon 8060S 上复现

执行 `./scripts/test-context`。脚本通过 `PERCH_QWEN4_DIR` 选模型，默认使用本机 Gufo 模型目录。测试首先用独立稳定排序核对 GPU 选择，覆盖同分、尾行和最大上下文。实际模型推理全部走 HIP。下面是一轮功能测试，包含首次执行成本。

| 输入 | 复用词元 | 新增预填充 ms |
| ---: | ---: | ---: |
| 2048 | 0 | 1410 |
| 4096 | 2048 | 3140 |
| 8192 | 4096 | 5842 |
| 16128 | 8192 | 10899 |
| 16376 | 16128 | 265 |

复用 16128 个词元后开启 MTP 生成 8 个词，和关闭 MTP 从头预填充的结果逐个 ID 相同。前者首词之后耗时 2876 ms，后者 210 ms。这里每条路径只执行一次，重复文本触发的长链和首次执行成本尚需拆分，不能宣称长输入时推测会提速。再把 8 个输出追加到历史，最后一个合法位置可正常写入。独立的 5253 词元问答从开头找回了 ORCHID-729。实际结果由 [context_hip_test.go](../internal/model/qwen4/context_hip_test.go) 检查。

这组整模测试覆盖到 16K。整步图捕获使用固定地址，传统分拆路径仍以 2K 为限，超过范围返回错误。测试没有验证任意长文的召回准确率。

## 原生窗口与验证范围

本地 Qwen4-35B-A3B UD-Q4_K_XL 分片的 `qwen4exp.context_length` 为 1,048,576。[Gufo 0.43.0 的 CLI](https://github.com/gufo-org/gufo/blob/v0.43.0/docs/cli.md)按原生窗口设置默认上下文。[Perch](../cmd/perch/qwen4_hip.go) 普通融合 HIP 路径沿用该值，`-c` 限制整个会话窗口，`-n` 限制单次输出。默认取消 256 词元的输出上限。历史仍占用窗口，达到上限不会静默删除旧消息。

[旋转位置表](../internal/model/qwen4/model.go)和 KV 缓存随实际位置增长。按 11 层实际分配公式计算，128K 的 FP32 和 FP16 缓存分别为 5852 和 3036 MiB，1M 分别为 46508 和 23980 MiB，另有模型权重、临时区和扩容期间的新旧缓存。[稀疏索引](../internal/compute/hip/context.go)分批复用 64 MiB 分数区，避免 4096 行查询在 1M 历史下生成 4 GiB 的分数矩阵。[Flash Attention](../internal/compute/hip/kernels/flash_prefill.ll)用 15 位保存四词元块号，超过 128K 后由 FP32 稀疏内核直接读取选块列表。

[独立 GPU 测试](../internal/compute/hip/context_test.go)覆盖 32K、64K、128K 的注意力输出，相对 FP32 参考的 L2 误差均低于 0.00031。32K 一次处理 4096 行。另在 1M 边界用 65 行查询验证分数区跨批复用、尾块和高位块号。单层 FP16 KV 实际分配 1M 容量，填充最后 2176 行，检查 1、8、65 行稀疏注意力。

整模用重复文本复用 20480 个词元，MTP 续写与关闭 MTP 并从头计算的 8 个输出 ID 相同。与贪心逐词对照的长度为 FP32 131072 个位置、FP16 32768 个位置。另有 5253 词元的口令召回测试。两种缓存分别与各自的贪心基准比较，不能据此推断任意长文的召回精度。

```bash
PERCH_CONTEXT_WINDOW=131072 PERCH_VERIFY_GRAPH=1 ./scripts/test-context --extended
PERCH_KV_F16=1 PERCH_VERIFY_GRAPH=1 ./scripts/test-context --extended
```

### 1M 整模实测

Radeon 8060S 上运行 Qwen4-35B-A3B UD-Q4_K_XL，使用单请求 MTP 和 FP16 KV。模型加载后，把同一段 256 词元文本重复到目标长度。每次追加 65536 个词元，生成一个词检查进度，下一段继续使用原文。每次都核对缓存长度。[整模记录](benchmarks/p0-attention/long-screen-fp16.csv)中 `turn=-1` 是进度点，`turn=0` 是最后一段，`turn=1` 是续写，`turn=2` 检查窗口上限。

| 阶段 | [FP32 全量打分](benchmarks/p0-attention/long-scale-fp16.csv) | [矩阵初筛与 FP32 复核](benchmarks/p0-attention/long-screen-fp16.csv) |
| --- | ---: | ---: |
| 从空缓存分段读入 1,048,512 个词元 | 983.97 秒 | 651.55 秒 |
| 平均输入词元/秒 | 1065.6 | 1609.3 |
| 最后 65472 个输入词元 | 95.38 秒 | 49.58 秒 |
| 完成读入后生成 16 个词元，首词之后的词元/秒 | 48.52 | 48.66 |
| 复用 1,048,528 个词元再追加一个词元，首词等待 | 36.84 毫秒 | 36.98 毫秒 |
| 缓存续写词元/秒 | 49.58 | 49.71 |

首次读入缩短 33.8%。两次都在最后一步命中 1,048,544 个词元，补算 32 个位置并成功选词。每条路径各跑一次。累计时间包含各段末尾选词，未计文本分词和模型加载。缓存后的数字要求同一会话完整命中前缀。重复文本容易触发历史复制，不能据此推断自然对话速度、长文召回率或 FP32 在 1M 下的结果。

### 长上下文首次预填充

[历史块初筛](../internal/compute/hip/kernels/index_prefill.ll)参考 Gufo 0.43.0 的 `SelectScoreWmmaKernel` 和误差上界。约 64K 上下文起，至少 256 行的预填充可以使用 AMD 矩阵指令（WMMA）并行计算多个查询与历史键的近似分数。每层每批打包一次，复用原有 GPU 临时区。解码和短批继续走原有路径。

为了避免半精度改变选块，先根据查询舍入误差、每列键的最大绝对值和浮点累加误差计算单行分数误差上界 E。按近似分数分桶，找到第 512 名所在桶的下界 L。至少 512 个真实分数达到 L−E，近似分数低于 L−2E 的块不可能入选。内核给误差留出余量，其余块用原 FP32 点积重算。按原位置压缩候选，超过 2048 个就回到完整行选块。并列时仍选较早的块。[GPU 对照测试](../internal/compute/hip/index_screen_test.go)核对每行 512 个块和尾块，覆盖同分、溢出、跨批和尾行。

[128K 整模对照](benchmarks/p0-attention/long-screen-128k.csv)只切换初筛。首次等待从 60.02 秒降到 57.53 秒，首轮和续写共 32 个输出词元的 ID 全部一致。1M 测试核对了缓存长度和窗口边界，没有逐词比较两次 1M 运行。

[初筛内核计时](benchmarks/p0-attention/long-screen-index.csv)按 5 轮中位数统计。接近 1M 时，单层 64 行打分与选块合计从 6.342 降到 1.793 毫秒。打包另用 1.542 毫秒，4096 行预填充可供 64 批共用。表中 `pack` 为打包，`screen` 为打分和复核，`total` 为打分至选块完成的合计耗时。

[索引内核](../internal/compute/hip/kernels/index.ll)沿用 Gufo 0.43.0 的分桶筛选思路。每个查询用 256 或 1024 个线程，按非负分数从高字节到低字节统计四轮，确定第 512 名的分数。同分时按历史位置取较早的块。16K 内大批继续使用原有寄存器缓存。打分时每次让多对查询共用 1024 个池化键，保持浮点求和顺序。即使只选 512 个块，仍需给全部可见历史块打分，长文首次读入时间会随历史增长。

[独立内核测试](benchmarks/p0-attention/long-index.csv)交替运行两条路径，取 5 轮中位数。1M 边界单行选块由 27.255 降至 0.224 毫秒，64 行选块由 71.535 降至 2.426 毫秒。64 行打分由 19.370 降至 4.247 毫秒。这里仅统计单层单批的指定内核。

在[上一版测试](benchmarks/p0-attention/long-scale-fp16.csv)中，32K 新旧路径的两轮输出 ID 一致，首次生成由 70.33 提高到 83.43 词元/秒，复用前缀后由 84.26 提高到 96.13 词元/秒。320K 到 384K 这一段，使用相同选块内核，[按查询扫描](benchmarks/p0-attention/long-untiled.csv)用时 113.32 秒，分块读取用时 52.18 秒。两次均从空缓存开始，旧版只测到 384K。

```bash
./scripts/test-context --index
PERCH_CONTEXT_BASELINE=screen PERCH_KV_F16=1 PERCH_CONTEXT_WINDOW=131072 ./scripts/test-context --scale
PERCH_KV_F16=1 PERCH_CONTEXT_WINDOW=1048576 ./scripts/test-context --scale
```

`--scale` 默认对照 32K 并测试 128K。`PERCH_CONTEXT_BASELINE=screen` 单独比较矩阵初筛开关并核对两轮输出 ID。追加环境变量 `PERCH_CONTEXT_UNTILED=1` 可单独关闭分块读取，`PERCH_CONTEXT_BASELINE=1` 会对指定的长窗口额外跑一遍旧打分和选块路径。

# 63. 复用相邻词元的专家权重，加速短批解码

## 两个词元能省多少次权重读取

[上一步](learn_62.md)读到 Gufo v0.43.0 会把相同专家的任务集中起来。MTP（多词元预测）先给出候选，再由主模型同时验证几个位置。每个位置选择 8 个专家。假设两个位置各自选出的前 8 名里有 4 个相同，16 份路由任务就只需要读取 12 份不同的专家权重。两个输入仍要分别乘加，缓存也可能已经命中，所以省下的读取份数不能直接换算成提速比例。

在 Radeon 8060S 上用 Qwen4-35B-A3B UD-Q4_K_XL 生成 16 个词元。取 64、128、256 三档英文输入，分别有 6、5、5 次双行验证以及 1、3、2 次三行验证。双行验证共经过 640 层次，匹配到 1063 + 779 + 758 = 2600 对，平均每对位置共享 4.06 个路由专家。三行时只配前两行，尾行独立计算。

## 代码如何保证结果一致

- [gates.ll](../internal/compute/hip/kernels/gates.ll) 的 paired_routes 在 GPU 生成地址表时直接比较相邻位置的专家编号。每个槽（一个位置选中的一个专家）记录对方槽号，没匹配写入 -1。只读已经完成的路由结果，两个工作组无需互等。生产路径没有把专家编号传回 Go。
- [experts_mv.ll](../internal/compute/hip/kernels/experts_mv.ll) 和 [experts_mv.go](../internal/compute/hip/experts_mv.go) 在 2 至 8 行时两两配对。编号较小的槽负责两份输出，另一个跳过。Gate 和 Up 分别计算门控和升维，Down 把 512 维投回 2048 维。每个权重解量化一次，输入各自保留原有的单精度浮点累加顺序。共享专家每行都用，直接配对。路由分数和最终加权顺序不变。
- [quant.ll](../internal/compute/hip/kernels/quant.ll) 的 short_mm 在编译时固定列数和输入行数。Q6_K 词表有 248320 行，每行 8 个 210 字节的压缩块。Q8 主干覆盖 2048、4096、8192 列。[packed.go](../internal/compute/hip/packed.go) 分派单行，[prefill.go](../internal/compute/hip/prefill.go) 分派双行和三行。行间有填充时保留通用实现。8192 列单行样本从 13 微秒变成 15 微秒，保留旧实现。
- 第一次试验把输入量化成 8 位整数，原有整数路径的双行词表耗时从 2.63 ms 增至 3.64 ms。本轮沿用浮点输入。借鉴 Gufo 的短批分派思路，使用 Go、purego 和项目已有的 LLVM IR 工具链。

## 如何复现

在项目根目录依次运行，默认模型目录为 `$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL`。可用 PERCH_QWEN4_DIR 覆盖。

```bash
./scripts/test-mixed --verify
./scripts/profile-verify
./scripts/test-mixed
```

第一条在 [mixed_test.go](../internal/model/qwen4/mixed_test.go) 中交替切换两条路径，清空前缀缓存，预热后每条测七次。0 表示关闭本轮优化，1 表示开启。每轮都核对贪心输出、草稿数、跳过数、接受数和回滚数。第二条用 [verify_bench_test.go](../internal/compute/hip/verify_bench_test.go) 抓取真实路由和输入后在显卡上重放，采集时的读回不计入耗时。每轮重复四次取均值，共七轮。对照专家中间值、降维输出和投影分数的每一位，另用构造的路由覆盖 2 至 8 行、完全重合、部分重合、无重合和奇数尾行。第三条检查不同长度的生成和中文追问。

## 七轮中位数

[端到端原始记录](learn_63.csv)中，预填充包含首次选词，解码速度按首词之后的 15 个词元计算。接受数的分母只计实际验证的候选。

| 输入长度 | 预填充 ms，旧 → 新 | 解码 token/s，旧 → 新 | 解码提升 | 接受 / 验证 | 回滚 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 69.410 → 69.922 | 80.615 → 87.812 | 8.93% | 8/8 | 0 |
| 128 | 102.470 → 103.327 | 59.906 → 66.045 | 10.25% | 6/11 | 5 |
| 256 | 159.743 → 160.178 | 75.291 → 82.513 | 9.59% | 8/9 | 1 |

[内核原始记录](learn_63_kernels.csv)中的专家时间为 40 层合计，只计 Gate、Up、激活和 Down。Q8 取对应列宽中行数最多的一张矩阵重复执行，可能命中缓存，不能乘以层数推算总耗时。

| 测量对象 | 单行 ms，旧 → 新 | 双行 ms，旧 → 新 | 三行 ms，旧 → 新 |
| --- | ---: | ---: | ---: |
| 专家计算 | 未改 | 6.871 → 6.144 | 9.869 → 8.961 |
| Q6_K 词表 | 1.943 → 1.826 | 2.605 → 1.860 | 4.178 → 2.129 |
| Q8 2048 列 | 0.069 → 0.053 | 0.106 → 0.080 | 0.171 → 0.096 |
| Q8 4096 列 | 0.027 → 0.024 | 0.040 → 0.031 | 0.062 → 0.038 |
| Q8 8192 列 | 未改 | 0.026 → 0.017 | 0.033 → 0.017 |

本轮三组预填充中位数都略升，变化小于 1%。128 组还有 5 次回滚，即候选被拒绝后恢复到已确认的状态。矩阵算得更快，候选命中情况不变。[第 22 步的 Gufo 历史记录](learn_22.csv)中 64 组解码为 82.864 token/s。版本、计时边界和生成文本有差别，本次没有重跑 Gufo，不能据此判定超过 v0.43.0。

## Qwen3.8-27B 稠密前馈层的短批投影

Qwen3.8-27B UD-Q4_K_XL 的前馈层在 5120 和 17408 维之间投影。文件名里的 Q4 不能代替每张矩阵的类型。读取本机 GGUF 头，含辅助层在内共有 195 张 Gate、Up 和 Down 矩阵，其中 91 张 Q5_K、10 张 Q4_K、13 张 Q6_K。另有 72 张 IQ4_XS、8 张 IQ4_NL 和 1 张 Q3_K。下面先单测 K 量化的六张矩阵，再测全部前馈块。

[投影调度](../internal/compute/hip/prefill.go)只对上述三种 K 量化的稠密前馈矩阵放宽下投影宽度限制。对于 2、3 个位置，[内核](../internal/compute/hip/kernels/quant.ll)将有效行数固定为编译期常量，移除四行计算中用不到的累加器。Q6_K 已有双行内核。5 至 7 个位置先算完整四行，再按实际尾行数发起第二次投影。1、4、8 个位置保留原路径。

Radeon 8060S 上取六张真实权重，使用确定性合成输入。每条路径预热一次，交替顺序测九轮，各取中位数。单次投影耗时包含 HIP 提交和批内摊销的同步，不含上传和读回。基线为放宽宽度限制后关闭短批优化的 Perch。表中为优化前后耗时，单位为微秒。

| 矩阵 | 格式 | 2 个位置 | 3 个位置 | 5 个位置 |
| --- | --- | ---: | ---: | ---: |
| blk.3.ffn_gate | Q4_K | 572 → 350 | 597 → 484 | 1198 → 896 |
| blk.6.ffn_down | Q4_K | 579 → 364 | 578 → 471 | 1173 → 865 |
| blk.3.ffn_up | Q5_K | 600 → 385 | 605 → 491 | 1220 → 915 |
| blk.3.ffn_down | Q5_K | 592 → 386 | 610 → 502 | 1186 → 894 |
| blk.59.ffn_up | Q6_K | 沿用原路径 | 624 → 512 | 1279 → 982 |
| blk.59.ffn_down | Q6_K | 沿用原路径 | 645 → 533 | 1239 → 960 |

[测试](../internal/compute/hip/qwen38_test.go)校验 GGUF 头摘要后按偏移读取矩阵。六张矩阵各测 1 至 8 个位置，优化前后所有输出元素都与逐位置通用 HIP 内核相等。该测试只覆盖投影，无法据此推算整模生成速度。

```bash
./scripts/build-quant
PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
    ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestQwen38Dense$'
```

输出 `DENSE38` 后依次为矩阵名和位置数、优化开关、轮次、每次投影微秒数、按单份矩阵字节数计算的等效 GB/s。

### 从单张矩阵到完整前馈块

[OpenDense27](../internal/model/qwen4/dense27.go)检查单文件大小和 GGUF 头摘要，复用张量目录读取 64 个主干块和一个预测块的 Gate、Up、Down。头摘要不验证权重数据区。[稠密量化内核](../internal/compute/hip/kernels/dense_quant.ll)直接读取 Q3_K 的符号掩码、低两位和分组缩放，IQ4_NL 和 IQ4_XS 共用非线性码表。IQ4_XS 还需合并每组缩放的高两位和低四位。[DenseFFN](../internal/compute/hip/dense_ffn.go)在设备上依次计算 Gate、Up、SwiGLU 和 Down，只传入输入、读回最终结果。

[实测](../internal/model/qwen4/dense27_hip_test.go)对 195 张投影矩阵分别抽取四行与 CPU 点积比较。第 0、1、3、59 块另用 [CPU 解包](../internal/model/qwen4/quant.go)和双精度点积核对完整前馈输出，最大相对 L2 误差为 4.96 × 10⁻⁷。四个块的 2 至 9 位置批量结果与逐位置 HIP 计算逐元素一致。

Radeon 8060S 上权重常驻，依次对 64 个主干前馈块送入同一组合成输入，累计每层主机传输和计算耗时。两条路径各预热一次，交替先后顺序取五轮中位数，逐元素核对全部输出。对照使用 `DisableShortMM=true`，Q6_K 原有双行内核始终启用。

| 位置数 | 关闭短批优化 | 开启短批优化 | 耗时降幅 |
| ---: | ---: | ---: | ---: |
| 2 | 122.651 ms | 85.474 ms | 30.3% |
| 5 | 247.254 ms | 187.530 ms | 24.2% |

单位置和八位置走相同路径。这里各层独立运行，未计算残差、注意力、循环层和词表投影，不能换算为整模吞吐。

```bash
./scripts/build-quant
PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
    ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27FFN$'
```

`FFN27` 后为位置数、轮次、是否开启短批优化、64 块合计毫秒数。第 0 轮用于预热。

### 单词解码时合并 IQ4 查表

27B 主干中的 IQ4_XS 和 IQ4_NL 使用同一张 16 项非线性码表。旧路径在每个线程中逐个查表，且两个半波会分别读取同一个字节的低四位和高四位。[dense_iq4_mv](../internal/compute/hip/kernels/dense_quant.ll) 每次处理 256 列，前 16 个线程读偶数组，后 16 个线程读奇数组。每个线程把四个字节组合成一个 32 位整数，再和另一半波的对应线程交换一次。这样每个线程拿到八组数据后，只需保留自己要用的半字节。

`iq4_lookup4` 用每个字节的低三位同时查出四个候选值，分别查询码表的前八项和后八项，再用第 4 位逐字节选择。还原奇偶组顺序后，IQ4_XS 使用一个 FP16 系数和八个 6 位分组系数，IQ4_NL 使用八个独立的 FP16 系数。两者都沿用原 FP32 乘加及归约顺序。[分派代码](../internal/compute/hip/prefill.go)仅在单位置、列数为 256 的倍数、对应内核可用时启用，不增加常驻权重副本。

[微基准](../internal/compute/hip/dense_mv_test.go)遍历 64 个主干块，按格式汇总真实投影，输入为固定合成向量。对照仅切换 `DisableIQ4MV`，预热时逐元素核对输出，随后交替执行七轮。Radeon 8060S 上每种格式的合计耗时中位数如下。

| 格式 | 逐项查表 | 合并查表 | 降幅 |
| --- | ---: | ---: | ---: |
| IQ4_XS | 32.583 ms | 21.812 ms | 33.1% |
| IQ4_NL | 3.106 ms | 2.236 ms | 28.0% |

[整模对照](../internal/model/qwen4/dense27_session_hip_test.go)使用同一进程、同一套常驻权重和 FP16 KV。三条中文提示各 44 个输入词元，每条重置状态并分别生成 128 个词元，交替新旧路径顺序。排除首词后，旧路径分别为 9.21、10.40、10.37 tok/s，新路径为 11.37、11.41、11.57 tok/s，中位数提升 10.0%。三组输出的 384 个词元 ID 全部匹配。这里仅优化单词解码，预填充仍按[原有矩阵指令路径](learn_20.md#预填充的矩阵指令)执行。

```bash
./scripts/build-quant
export PERCH_QWEN38_GGUF="$HOME/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf"
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27DecodeMV$'
PERCH_DENSE_BENCH=1 PERCH_DENSE_AB=1 PERCH_DENSE_TASKS=1 \
    ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Session$'
```

`MV27` 后依次为 GGUF 类型编号、轮次、是否合并查表、合计毫秒数、按单份权重字节数计算的等效 GB/s。第 0 轮用于预热。整模日志中 `iq4mv=true` 表示启用新路径，完整 128 词元测试的吞吐为 127 除以 `span` 秒数。

### 单词解码时直接读取 K 量化矩阵

[单位置分派](../internal/compute/hip/packed.go)对 27B 稠密主干和词表投影使用 [dense_k_mv](../internal/compute/hip/kernels/dense_quant.ll)。每个波前直接定位权重行，每轮同时推进 256 列的输入和一块压缩权重。Q4_K、Q5_K、Q6_K 的块长分别固定为 144、176、210 字节。内层仍调用原来的解包、FP32 乘加和归约函数。间接寻址的专家矩阵以及缺少新内核的模块继续使用原路径。

[微基准](../internal/compute/hip/dense_mv_test.go)按类型汇总 64 个主干块，不含词表投影。使用上面的同一台 8060S 和 27B 权重。七轮交替执行的中位数如下，预热时逐元素核对全部输出。

| 格式 | 原路径 | 直接读取 | 耗时降幅 |
| --- | ---: | ---: | ---: |
| Q4_K | 6.167 ms | 5.323 ms | 13.7% |
| Q5_K | 40.620 ms | 38.758 ms | 4.6% |
| Q6_K | 6.752 ms | 6.648 ms | 1.5% |

整模保持 IQ4 优化和 WMMA 预填充开启，只切换 `DisableDenseK`。三条 44 词元的提示分别生成 128 个词元，排除首词，按相反顺序交替测量。原路径为 11.42、11.42、11.43 tok/s，直接读取为 11.83、11.81、11.83 tok/s。中位数提升 3.6%，384 个输出词元 ID 全部一致。

沿用上一节的权重路径和构建命令。`MV27` 中类型 12、13、14 的开关表示是否开启 K 量化直接读取，整模日志用 `kmv` 标记。

```bash
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestDense27DecodeMV$'
PERCH_DENSE_BENCH=1 PERCH_DENSE_AB=k PERCH_DENSE_TASKS=1 \
    ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestDense27Session$'
```

## Qwen3.8-Flash-Next 预测层的 Q8_0 专家

[预测层加载器](../internal/model/qwen4/flash_next.go)只映射独立的 `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`，检查文件大小和头部摘要。第 48 号块有 512 个路由专家，输入宽度 2560，中间宽度 640。它与 35B 模型的八路调度不同，不能把专家编号限制在 255 以内。

[单词元调度](../internal/compute/hip/flash_next.go)把十个指定专家和一个共享专家的 Gate、Up、Down 地址一次写入设备表。[投影内核](../internal/compute/hip/kernels/experts_mv.ll)把 Gate 和 Up 合成一个网格，每波前处理四个输出行。Down 读取每个槽自己的 SwiGLU 结果，最后按给定顺序累加十路加权输出和共享门控输出。

Radeon 8060S 上使用真实 Q8_0 权重、固定合成输入和预选路由（含 0、256 和 511）。每组预热后交替运行 31 轮，三组中位数再取中位数。共享内存映射开启时，从通用 HIP 投影的 371.57 µs 降到 301.08 µs（降低 19.0%），关闭映射时从 393.39 µs 降到 320.52 µs。两条路径相对 CPU 解量化参考的 L2 误差均约 2.4 × 10⁻⁷。计时覆盖输入、专家计算、合并和读回，排除上传权重、路由选择及其他模型层。

```bash
./scripts/build-quant
PERCH_FLASH_NEXT_MTP="$HOME/gufo/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" \
  ./scripts/hip-go test -count=3 -v ./internal/model/qwen4 -run '^TestFlashNextExperts$'
```

## Flash-Next 主干的混合量化专家与设备路由

[OpenFlashNext](../internal/model/qwen4/flash_next.go) 映射 Unsloth Qwen3.8-Flash-Next UD-Q4_K_XL 的四个 GGUF 分片。第一个分片只有元数据，第二、三个分片包含主干，第四个分片存放 320001536 行、每行 160 个元素的 IQ4_NL 逐层嵌入表。加载器检查文件长度和头部摘要，完整文件的 SHA-256 需在下载后独立校验。本次验证使用的仓库版本为 `d96201194f103c906994f283f504209dc8d2a10c`。

48 层中有 43 层的专家 Down 使用 Q5_1。每 32 项占 24 字节，依次为 FP16 缩放和偏移、32 位高位掩码、16 字节低位数据。每个字节的两个半字节分别对应相距 16 列的两个值。[CPU 解量化](../internal/model/qwen4/quant.go) 与 [HIP 解量化](../internal/compute/hip/kernels/quant.ll) 都按这一顺序读取。

[FlashNextMoE](../internal/compute/hip/flash_next.go) 对一个词元计算 512 个分数。[路由内核](../internal/compute/hip/kernels/router.ll) 每个线程负责连续 16 项，一个波前选出十项，同分时优先选小编号。设备直接计算归一化权重和三组专家地址，避免把分数读回主机。[专家内核](../internal/compute/hip/kernels/experts_mv.ll) 融合 Q4_K 或 Q5_K 的 Gate、Up 和 SwiGLU，在第 11 个槽处理 Q8_0 共享专家。Down 根据层号对应的权重格式选择 Q5_1 或 Q8_0 路径。

在 Radeon 8060S 上逐层上传真实权重，用固定合成输入，开启共享内存映射。各层预热后交替运行 31 轮，先取层内中位数，再取 48 层的中位数。两列使用相同路由方式，比较通用投影和专用专家内核。计时包含输入和输出传输，排除权重上传。

| 单词元测量范围 | 通用投影 | 专用内核 | 耗时降低 |
|---|---:|---:|---:|
| 预选十路专家及共享专家 | 302.03 µs | 225.90 µs | 25.2% |
| 含路由投影、选取与归一化的 MoE | 351.48 µs | 282.17 µs | 19.7% |

固定路由时，48 层相对 CPU 解量化参考的最大 L2 相对误差为 2.60 × 10⁻⁷。设备路由与 CPU 选路后使用同一专用内核的最大相对误差为 2.44 × 10⁻⁷。上述测试只覆盖 MoE 子层，不包含注意力、状态更新及整模生成。

```bash
./scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
export PERCH_FLASH_NEXT_MTP="$HOME/gufo/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
PERCH_FLASH_NEXT_ALL=1 ./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^Test(Q51|FlashNext.*)$'
```

## Flash-Next 单轮文本生成

[FlashNextSession](../internal/model/qwen4/flash_next_session.go) 串起 48 层主干和词表投影。第 1 号块先查 16 行 IQ4_NL 逐层嵌入。36 个 GDN 块复用 [27B 的 48 头卷积和递推](../internal/compute/hip/dense_gdn.go)，输入宽度改为 2560，输出门使用 sigmoid。另 12 个块使用 24 个查询头和 2 个 KV 头，主机保留 FP32 KV。首版按位置串行处理提示，最多支持 2048 个词元，覆盖所有历史位置可见的区间。尚未接入稀疏选块和 MTP 验证。

[HIP 上传与残差混合](../internal/compute/hip/flash_next.go) 使用 32 MiB 固定缓冲区分批上传主干，逐层嵌入表留在文件映射中。每个块分别在注意力和专家计算前混合四条残差流，词表投影前再混合一次。将 320 维瓶颈激活和 10240 维门控留在 GPU 后，每次只读回 2560 维混合结果和可选的四个写回系数。用首层真实权重对照 CPU，连续四个位置的 GDN 输出相对 L2 误差为 3.31 × 10⁻⁷，残差混合为 1.31 × 10⁻⁷。

Radeon 8060S 上用下方命令做单次前后对照，输入 36 个词元，贪心生成 256 个词元。首词后的 255 步从 12.22 提升到 15.19 tok/s，两次输出逐字节一致。首词耗时从 2.78 秒降至 2.31 秒，均不含权重加载。加载耗时明显受可用内存和文件缓存影响。短题回归在同一个会话中重置历史，分别验证乘法和高矮排序。

```bash
./scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
./scripts/hip-go run ./cmd/perch run flash-next -tokens 256 \
  -prompt '请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。'
PERCH_FLASH_NEXT_SESSION=1 ./scripts/hip-go test -v -count=1 \
  ./internal/model/qwen4 -run '^TestFlashNext(Blocks|Session)$'
```

## Flash-Next 在 GPU 上连续执行主干

旧路径按层回传混合结果、子层增量及注意力投影，主机遍历全部可见 KV。在上一节的 256 词元生成题中，前 64 个解码步骤的注意力平均耗时为 9.74 ms，随后两组各 64 步升到 14.05 和 18.40 ms。同期 MoE 约为 15.8 ms。随着历史增长，注意力成为最大的单项开销。

[会话](../internal/model/qwen4/flash_next_session.go)在第 1 号块之前保留主机 PLE，将第 0 号块和后续 47 个块分成两段。[HIP 主干](../internal/compute/hip/flash_next_trunk.go)每段一次提交全部层的专家地址描述，四条残差流在设备上连续更新。[残差内核](../internal/compute/hip/kernels/residual.ll)将上一步输出按注入系数加回各流并做分组 RMSNorm。[注意力内核](../internal/compute/hip/kernels/attention.ll)在 GPU 上保留 FP32 KV，每个 KV 头对应 12 个查询头。已有 64 个历史位置后，每头切成 16 段，按共同最大值合并部分 softmax。

Radeon 8060S，关闭 MTP，输入 36 个词元。先运行主机路径，再在同一进程中用独立状态重放完全相同的输入。解码统计首词后的 255 步，首词时间排除模型加载。

| 路径 | 首词 | 每步映射内存同步 | 解码 |
|---|---:|---:|---:|
| 主机逐层调度 | 2.059 s | 232 | 14.95 tok/s |
| GPU 分段执行 | 1.520 s | 6 | 22.01 tok/s |

解码吞吐提升 47.2%，256 次贪心预测一致。两次独立命令行生成也得到相同文本，分别为 15.19 和 21.40 tok/s。48 层使用固定合成输入逐层验证，GDN 覆盖四个位置，注意力覆盖位置 0 至 66，最后均回到位置 0 验证重置，最大相对 L2 误差为 1.22 × 10⁻⁷。

同题 35B 关闭 MTP 为 47.6 tok/s，打开后为 67.4 tok/s，聊天模板产生 47 个输入词元。估算普通解码的权重用量时，按 GGUF 块大小统计各层的稠密矩阵、共享专家、路由器、归一化和输出头，路由专家只计选中的 8 或 10 个。排除 MTP、未启用的索引器和按行查表的嵌入。35B 约 3.08 GB，Flash-Next 约 6.30 GB，其中路由专家分别约 0.67 和 1.50 GB。这个估算用于解释模型差异，实际显存流量还受到缓存、重复读取和中间状态读写的影响。

沿用上一节的构建命令和目录，复现同进程对照及 35B 基线。

```bash
PERCH_FLASH_NEXT_SESSION=1 PERCH_FLASH_NEXT_AB=1 \
  ./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextSession$'
for mtp in false true; do
  ./scripts/hip-go run ./cmd/perch run qwen4-35b-a3b -mtp="$mtp" -warmup=false \
    -context 2048 -tokens 256 \
    -prompt '请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。'
done
```

### Flash-Next 分批预填充

首版[分批会话](../internal/model/qwen4/flash_next_session.go)每批最多处理 128 个词元，只对提示末行做词表投影。[GPU 主干](../internal/compute/hip/flash_next_trunk.go)跨批保留 GDN 递推状态和因果注意力的 KV。至少 16 行时，[Q4_K 路由专家内核](../internal/compute/hip/kernels/experts_mv.ll)按权重地址排列计算任务，便于不同词元复用同一专家的权重，最终仍按原路由顺序求和。命令行默认对超过 8 行且符合条件的 Q8 投影启用 FP16 WMMA，可能改变预测。加 `-mixed-precision=false` 可保留分批执行并关闭该路径。

Radeon 8060S，UD-Q4_K_XL，关闭 MTP。同一进程每项测一次，每次重置上下文，首词时间不含加载。吞吐按输入词元数除以首词时间计算。

| 输入词元 | 逐词首词 | 分批首词 | 分批加 WMMA 首词 | 分批加 WMMA 吞吐 |
|---:|---:|---:|---:|---:|
| 36 | 1.784 s | 0.521 s | 0.364 s | 98.79 tok/s |
| 512 | 21.850 s | 6.897 s | 4.587 s | 111.63 tok/s |
| 1024 | 未测 | 14.034 s | 9.242 s | 110.80 tok/s |
| 1920 | 未测 | 26.476 s | 17.545 s | 109.43 tok/s |

512 词元首词加速 4.76 倍，映射内存同步从 2050 次降到 18 次。36 词元矩阵分块题的前 16 个预测一致。其余三档使用按词元截取的不同编号记录，保留末尾问题，各路径均正确返回第 17 号记录的编号 1530。此版本输入和输出合计仍限 2048 个词元。

```bash
./scripts/build-quant
PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL" \
  PERCH_FLASH_NEXT_SESSION=1 PERCH_FLASH_NEXT_PREFILL=1 \
  ./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNext(Batch|Session)$'
```

独立命令行复测上一节的矩阵分块题，使用 `./scripts/hip-go run ./cmd/perch run flash-next -tokens 256 -prompt "$prompt"`。逐词、分批关闭 WMMA、分批开启 WMMA 的首词分别为 1.759、0.737、0.718 秒（排除加载），解码分别为 21.40、21.29、21.09 tok/s。关闭 WMMA 的分批结果与逐词基线逐字节一致，默认混合精度在第 5 行开始出现差异。

### Flash-Next 专家配对和稀疏上下文

[专家排序内核](../internal/compute/hip/kernels/experts_mv.ll)统计同一专家在当前槽之前出现的次数，偶数序号与紧随的奇数序号配对。一个波前复用 Gate、Up 和 Q5_1 Down 解量化结果，分别写回两个原始槽。未配对的末槽独立计算。Q5_1 和 Q8_0 Down 的 20 个量化块按格式分别编译。

Radeon 8060S 同权重、同题、同 128 行分批，默认混合精度各测一次，排除加载。512、1024 和 1920 词元首词分别从 4.587、9.242、17.545 秒降到 3.025、6.110、11.616 秒，均返回 1530。复现使用上一节的预填充测试。

[FlashNextSession](../internal/model/qwen4/flash_next_session.go) 的 NewSessionWithContext 按需预留 FP32 KV。命令行按提示加输出预算申请，最大值取本地 GGUF 的 262144。超过稠密区时，12 个注意力层分别保存索引键。[索引投影](../internal/compute/hip/context.go)使用 2560 列输入，每 4 个位置池化一组，选 512 个完整块并保留因果尾部。第 3 层从位置 2045 开始连续对比分批和逐词，最大相对 L2 误差 1.89 × 10⁻⁷ 以内。整模 4096 和 8449 词元编号检索首词分别为 26.123 和 54.156 秒，均返回 1530。8449 还覆盖原始索引键的窗口搬移。声明窗口上限不代表已实测该长度。

```bash
./scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
PERCH_FLASH_NEXT_SESSION=1 PERCH_FLASH_NEXT_LONG=1 \
  ./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNext(Batch|Session)$'
./scripts/hip-go run ./cmd/perch run flash-next -prompt-file prompt.txt -tokens 64
```

### Flash-Next 2048 行预填充与分组矩阵乘法

[分组内核](../internal/compute/hip/kernels/flash_moe.ll)在设备端按专家归并词元。每个专家把自己的输入拆成 16 行一组，最后一组可以不满。每个波前计算 16 × 16 的输出，两半波分别解量化 32 列中的一半，交换数据后执行两次 WMMA。Gate、Up 支持 Q4_K、Q5_K 和共享 Q8_0，Down 支持 Q5_1 和 Q8_0。计算结果按槽号写回，混合顺序不受原子计数器分配任务的顺序影响。

[调度](../internal/compute/hip/flash_next_trunk.go)每批最多 2048 行，混合精度下从 512 行开始使用分组内核。短批沿用专家配对或逐槽计算。[稀疏注意力](../internal/compute/hip/kernels/flash_prefill.ll)每次合并四个查询的块列表，分别处理每个 KV 头下的第 0 至 7 和第 4 至 11 个查询头，第二组只写回第 8 至 11 个头。即使在全可见的前缀也可走同一内核。KV 仍以 FP32 保存，WMMA 使用 FP16 操作数、FP32 累加。使用 `-mixed-precision=false` 可关闭这些 WMMA 路径。

在 [TestFlashNextSparseHeads](../internal/compute/hip/context_test.go) 中，分别以 512、2113、262144 为结束位置，用合成 KV 和指定的选块表逐头对比 FP32，24 个头中最大的相对 L2 误差为 0.000304 以内。高位置用例只填充选块访问的窗口两端，不涉及整模加载或自动选块。

```bash
./scripts/build-quant
PERCH_TEST_CONTEXT=1 ./scripts/hip-go test -v -count=1 ./internal/compute/hip -run '^TestFlashNextSparseHeads$'
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
PERCH_FLASH_NEXT_SESSION=1 PERCH_FLASH_NEXT_LONG=1 PERCH_FLASH_NEXT_32K=1 \
  ./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNext(Batch|Session)$'
```

[Q8 投影](../internal/compute/hip/prefill.go)从 256 行开始临时重排权重，复用 27B 的宽矩阵内核。注意力的 Q、K、V 共用一次输入转换，GDN 的 QKV 和输出门也共用一次转换。权重临时区位于选块列表之前。实权重对比关闭和开启这条路径，在第 0、2、3、4 层的固定输入上得到相同输出。仅比较专家分组时，三种量化组合实测最大的逐行相对 L2 误差为 9.09 × 10⁻⁶ 以内。

同一台 Radeon 8060S 上，用前文截取编号清单的单题各测一次，512、1920、4096、8449 词元首词分别为 1.556、3.816、8.013、17.437 秒，均正确返回 1530。对比 128 行分批且未配对的版本，512 和 1920 词元的首词速度分别提高到 2.95 倍和 4.60 倍。解码仍按单词元执行。

#### 同机三位置检索

[测试代码](../internal/model/qwen4/flash_next_hip_test.go)中的 `checkFlashNextLookup` 生成编号清单，从开头、中间和末尾各取一项，输出上限 64。Radeon 8060S，Flash-Next UD-Q4_K_XL，关闭 MTP 和思考，贪心生成。[Perch](benchmarks/flash-next/perch-off.jsonl) 每次重置会话，计时从提交输入到返回第一个词元。[Gufo 0.43.0 的存档摘录](benchmarks/flash-next/gufo-0.43.0-off.jsonl)使用同一套 GGUF 和题目，单会话、32768 窗口、`--speculative off --cache-ram-bytes off`，三题缓存命中均为零。Gufo 首词时间包含本机 HTTP 流式请求开销。两边均不计模型加载，各测一次。短答案的解码速度只反映本题。

| 输入词元 | Perch 首词 | 输入词元 / 首词时间 | Perch 解码 | Gufo 首词 | Gufo 解码 |
|---:|---:|---:|---:|---:|---:|
| 4421 | 10.812 s | 408.89 tok/s | 22.00 tok/s | 2.551 s | 31.61 tok/s |
| 15443 | 31.161 s | 495.58 tok/s | 22.16 tok/s | 8.807 s | 29.83 tok/s |
| 32694 | 67.096 s | 487.27 tok/s | 21.80 tok/s | 18.256 s | 29.94 tok/s |

三题均命中全部目标，两边返回文本一致。32694 词元时，Perch 的首词时间仍为 Gufo 的 3.68 倍。复现 Gufo 时使用 `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0`，对同一用户消息调用流式聊天接口，设置 `temperature=0`、`max_tokens=64` 和 `chat_template_kwargs.enable_thinking=false`。

### Flash-Next 128K 和 256K 冷启动检索

[设备主干](../internal/compute/hip/flash_next_trunk.go)支持用 `-kv-f16` 将旋转后的 K 和 V 存成半精度，默认仍为 FP32。满足平铺条件的稀疏预填充按 KV 头分组，进入逐词解码前恢复行布局。12 个注意力层在 262144 个位置上的 K、V 合计从 12 GiB 降到 6 GiB，未计索引和工作区。2560 维 PLE 门控、归一化和卷积也可以在 GPU 运行，历史仍跨批保留。真实权重的 `TestFlashNextPLE` 同时检查残差和卷积历史。

沿用上节的清单题和首词计时方式，增加到 8804 和 17070 条记录。[Perch](benchmarks/flash-next/perch-kv-f16-off.jsonl) 开 WMMA 和 FP16 KV，预留 262144 个位置，每题重置状态。[Gufo 0.43.0](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl) 分别以 `--context 131072` 和 `--context 262144` 启动，KV 沿用运行时默认配置。两边均关闭 MTP，前缀缓存命中为零，每项仅测一次。下表的输入速度按输入词元数除以首词时间计算。

| 输入词元 | Perch 首词 | Gufo 首词 | Perch 输入 tok/s | Gufo 输入 tok/s | Perch 解码 tok/s | Gufo 解码 tok/s | 命中数（Perch / Gufo） |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 131004 | 238.881 s | 75.662 s | 548.41 | 1731.43 | 20.55 | 28.51 | 2/3，2/3 |
| 262066 | 492.335 s | 158.506 s | 532.29 | 1653.35 | 20.06 | 26.62 | 3/3，3/3 |

128K 的第 4401 号应为 `2858`，Perch 返回 `6009`，Gufo 返回 `6926`。测试保留完整答案断言，因此这轮 `TestFlashNextLongKV` 失败。256K 的三个目标都答对，首词耗时仍为 Gufo 的 3.11 倍。两道题的中间目标不同，不能据此推断窗口越长检索越准。该模型 GGUF 标注的上下文上限为 262144，未外推到 1M。

```bash
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
./scripts/build-quant
PERCH_TEST_CONTEXT=1 ./scripts/hip-go test -v -count=1 ./internal/compute/hip -run '^TestFlashNextSparseHeads$'
./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextPLE$'
PERCH_FLASH_NEXT_SCALE=1 ./scripts/hip-go test -v -count=1 -timeout=45m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

### 分组专家的 SwiGLU 和半精度打包

[fn_swiglu_pack](../internal/compute/hip/kernels/flash_moe.ll) 直接把乘积按 Down 需要的 0、2、1、3 顺序写回 FP16，省去一遍 FP32 写入和读回。每层 2048 行、11 个槽、640 列，合计减少 110 MiB 中间缓冲区读写。编译器可将最后的乘法与转换合并为 `v_fma_mixlo_f16`，导致结果相差一个半精度末位。空内联汇编约束让乘法先产生 FP32 结果，再按原路径转 FP16。

在 Radeon 8060S 上用 `PERCH_TEST_MTP=1 ./scripts/hip-go test -v -count=1 ./internal/compute/hip -run '^TestFlashNextSwiGLUPack$'` 交替运行，预热后各取 7 次中位数。2048 行的两次调用合计 1.205 ms，融合后 0.690 ms，全部 14417920 个半精度值逐位一致。此为单层激活和打包耗时，上表长测在融合前完成。

### Flash-Next 共享输出头的单步预测

[预测会话](../internal/model/qwen4/flash_next_mtp.go)加载独立第 48 号块，复用主干的嵌入和 Q8_0 词表。每个主干隐藏状态配下一个输入词元，长提示按批补齐预测层的历史。主干一次验证两行，第一行不认可草稿时恢复 36 层 GDN、PLE 的卷积窗口和前两个词元，下一步覆写多出的 KV 行。CLI 用 `-mtp` 显式开启，可用 `-mtp-model` 指定文件。

Radeon 8060S，矩阵分块题输入 36 个词元，生成 256 个词元。Perch 使用默认混合精度和 FP32 KV，解码计时从首词返回开始，包含首次预测所需的历史计算。普通解码 22.53 tok/s，单步预测 33.21 tok/s，提升 47.4%。146 次验证接受 110 次，两种路径的前 256 个词元逐个相同。最后一批可能多得到一个词元，吞吐只计请求范围内的输出。强制接受、拒绝后回滚、会话重置和仅剩一个位置也通过测试。

[Gufo 0.43.0 同题存档](benchmarks/flash-next/gufo-0.43.0-matrix.jsonl)使用相同主干和共享预测层、32768 窗口、零缓存命中，服务端报告关闭预测 32.23 tok/s，开启预测 62.24 tok/s，后者共提出 275 个候选，接受 189 个。两边计时边界和每轮候选数有差异。该题不能代表其他输入的接受率。

跨批测试在题目前重复 320 行背景文字，输入 3556 个词元，启用 FP16 KV 和稀疏注意力。普通解码 21.82 tok/s，预测解码 33.29 tok/s，140 次接受 115 次，前 256 个词元一致。测试只覆盖上述两组输入，128K 和 256K 的实测都关闭预测。

```bash
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
export PERCH_FLASH_NEXT_MTP="$HOME/gufo/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
export PERCH_FLASH_NEXT_PREDICT=1
for long in 0 1; do
    PERCH_FLASH_NEXT_PREDICT_LONG="$long" ./scripts/hip-go test -v -count=1 -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
done
./scripts/hip-go run ./cmd/perch run flash-next -mtp -tokens 256 -prompt '请简述矩阵乘法的分块为何能提高缓存命中率，附上分块的伪代码，详细解释各个变量的含义。'
```

用上面的 CLI 命令和去掉 `-mtp` 的命令分别启动新进程，各运行一次。普通解码首词 518.54 ms、解码 21.79 tok/s，开启预测后首词 786.83 ms、解码 30.71 tok/s，256 词元输出逐字节一致。首词时间排除模型加载。单次冷启动的首词有额外开销，短回答未必受益，默认关闭预测。

### Flash-Next 按置信度连续预测

沿用上节的命令和题目。`-mtp` 默认最多提出三个候选。每轮第一个候选来自已确认的隐藏状态，后续候选使用预测层上一步的残差。预测词元在本次草稿词表内的概率低于 0.90，或遇到结束标记，就停止延长这一轮。已提出的候选仍交给主干确认。以 36 词元题单独测试完整草稿词表，固定猜三个为 32.79 tok/s，按 0.90 阈值提前结束为 35.89 tok/s。减少低命中率的后续预测能省下草稿计算和主干验证工作。

[词表投影](../internal/compute/hip/packed.go)在上一个词元 ID 小于 131072 时仅为草稿计算前 131072 行 Q8_0，越界时回到完整词表。主干始终计算全部 248320 行。[设备主干](../internal/compute/hip/flash_next_trunk.go)将验证批中的 Q4_K 专家按权重地址配对。每个位置仍按原先的路由顺序求和。单候选对照也使用这一配对路径，草稿使用完整词表。

验证时同时计算 2 至 4 个位置，保留第一个不匹配位置上主干给出的正确词元。按保留长度恢复各层 GDN 快照和 PLE 历史。下一轮覆盖主干被拒的 KV 后缀，预测层则从真实主干隐藏状态重算跨步预测占用的 KV。测试强制覆盖每种保留长度，并分别将单候选和多候选的前 256 个词元与普通解码比对。

| 输入词元 | 普通解码 tok/s | 单候选 tok/s | 自适应 tok/s | 主干验证次数（单候选 → 自适应） | 自适应接受 / 提出 |
|---:|---:|---:|---:|---:|---:|
| 36 | 22.06 | 30.33 | 36.48 | 146 → 110 | 146 / 199 |
| 3556 | 22.30 | 33.60 | 36.56 | 140 → 108 | 149 / 209 |

每组在同一进程内重置会话，依次运行普通解码、单候选和自适应策略，各一次。自适应相对单候选分别提升 20.3% 和 8.8%。计时只计首词后所需的 255 个词元，接受数包括末批超出输出上限的候选。36 词元这一题，吞吐为上节 Gufo 开启预测存档的 58.6%。这些测试不衡量长上下文预填充。

`go test -count=1 ./internal/model/qwen4 -run '^TestFlashNextRestorePLE$'` 检查回滚后的卷积窗口和词元历史。`PERCH_TEST_MTP=1 ./scripts/hip-go test -v -count=1 ./internal/compute/hip -run '^TestFlashNextDraftVocabulary$'` 在最后一个词元设置最高分，验证截短草稿词表时主干仍能选回它。

### Flash-Next 短批混合投影与专家下投影

在上一节的 36 词元题上，用 HIP 事件对第 1 至 47 号块分段计时。四行验证中，专家计算约 27.8 ms，GDN 约 14.8 ms，两个混合投影合计约 10.7 ms，注意力约 4.0 ms。下表的整模测试已移除事件计时。

- [flash_mix_down](../internal/compute/hip/kernels/quant.ll) 把读取同一份残差的 4 行 FP32 注入投影和 320 行 Q8_0 降维放在同一次启动内。每个波前完成一行，降维结果直接做激活，注入系数保持原值。每个目标块调用两次，每次省去两次内核启动。最初对 1 至 4 行输入启用，后扩展至 8 行。预测层的 Q8_0 注入和没有注入的词表混合仍走原路径。
- [flash_dot_640 和 flash_two_down](../internal/compute/hip/kernels/experts_mv.ll) 处理单个和成对的专家槽。每个输出行有 640 列，按每块 32 列完整展开 20 次迭代，保持 FP32 累加顺序。

同一台 Radeon 8060S，同一进程驻留 Flash-Next UD-Q4_K_XL，默认混合精度、FP32 KV，自适应 MTP。在测试版中切换内核，按 A、B、C、C、B、A、B、A、C 的顺序重置并生成，比较首词后的 255 个输出词元。九次均通过 256 词元逐项对照，均用 110 次主干验证，接受 199 个候选中的 146 个。

| 配置 | 三次解码 tok/s | 中位数 tok/s |
|---|---|---:|
| A，原版 | 38.09，39.59，39.44 | 39.44 |
| B，融合混合投影 | 40.19，41.44，41.36 | 41.36 |
| C，再展开下投影 | 41.57，42.33，42.32 | 42.32 |

C 较同轮 A 快 7.3%。按上节的命令分别在 `3f44a37` 和本版重新运行 `./scripts/build-quant`，再运行 `TestFlashNextPrediction` 的短输入并比较 `depth=3` 即可复测两端。三版交替调度仅用于本次实验。用 `PERCH_TEST_MTP=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextMixDown$'` 对比 16 组独立权重，1 至 4 行的混合输出和注入系数均逐位一致，四行的单次混合投影中位数由 85.41 µs 降至 58.08 µs。

移除测试变体并重新编译后，3556 词元、FP16 KV 的跨批用例单次实测为普通解码 23.64 tok/s、单候选 33.03 tok/s、自适应预测 38.99 tok/s。自适应预测用 108 次主干验证接受 209 个候选中的 149 个，两个预测路径的前 256 个词元均与普通解码一致。该组未做同进程新旧版本对照。

[混合投影调度](../internal/compute/hip/flash_next.go)现覆盖 1 至 8 行。固定宽度 10240 让每个波前恰好处理 320 组。专用点积 `flash_mix_dot` 将每次展开的组数从 8 增至 16，沿用 `group` 的 FP32 乘加和 `save_row` 的归约顺序。通用投影保持原样。

同机将 `2b4dded` 的旧内核改名后和新版一起编译，用上面的 `TestFlashNextMixDown` 交替切换两版调度，预热后取 13 次中位数。每次轮换 16 组权重，计时包括升维，单位为每组微秒。旧版前四行已融合，五行起分开执行。新版与旧版、未融合参考的全部输出和注入系数均逐位一致。

| 行数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧版 | 57.60 | 45.69 | 48.90 | 60.62 | 97.21 | 99.56 | 102.02 | 106.13 |
| 新版 | 54.57 | 42.79 | 47.59 | 57.44 | 62.49 | 70.63 | 77.52 | 85.37 |

[整模逐轮记录](benchmarks/flash-next/perch-mtp-hc.jsonl)沿用下节两题和 4096 窗口，使用共享 Q8_0 MTP 和 FP32 KV。每题先用旧版深度 7 预热一次，再按记录中的顺序交替切换。每次重新预填充，对照普通解码的 256 个词元全部一致。取首词后 255 个词元的三次吞吐中位数，单位 tok/s。可在 `2b4dded` 和本版分别运行 `TestFlashNextPrediction`，将窗口设为 4096，比较深度 3 和 7。

| 任务 | 深度 | 旧版 | 新版 | 每轮平均验证行数 |
|---|---:|---:|---:|---:|
| 矩阵 | 3 | 44.18 | 44.45 | 2.81 |
| 矩阵 | 7 | 43.06 | 43.12 | 3.29 |
| Python | 3 | 57.74 | 57.56 | 3.74 |
| Python | 7 | 55.92 | 56.90 | 5.92 |

新旧版验证轮数和候选接受数相同。平均验证行数为 1 加上候选总数除以验证轮数。深度 3 最多验证四行，两题吞吐变化都在 1% 内。Python 深度 7 的三次吞吐均高于旧版，中位数提高 1.75%，仍低于深度 3。

#### Flash-Next 短批专家复用与 Gufo 同机对照

对照本地 Gufo 源码 `098f47ae` 的 `qwen4exp_engine/rocm/batch.cpp` 和 `qwen4exp_mmq/qwen4exp_mmq.hip.cpp`。其向量路径支持 Q4_K 和 Q5_K 的 Gate/Up，并按专家给 Down 输入排序。Perch 在[短批调度](../internal/compute/hip/flash_next_trunk.go)中为 Q5_K 增加同专家配对，四行起启用。UD-Q4_K_XL 仅第 2 层（从零计）使用这一格式。双方的激活精度仍有区别，Perch 保留 FP32 输入，未采用 Gufo 的 Q8_1 输入量化。

[专家内核](../internal/compute/hip/kernels/experts_mv.ll)的 `flash_ordered_down_51x2` 覆盖 43 个 Q5_1 Down 层。每个半波处理一个输出行，每个线程分别累加每块中相隔 16 列的两个元素，再相加，保留原先先跨半波、后在半波内归约的顺序。配对槽共用解包权重。将两个槽的输入起点移出循环，按十块展开。原有共享 Q8_0 槽和路由槽都写回原位置。

[同机逐轮数据](benchmarks/flash-next/perch-gufo-short-experts.jsonl)使用 Radeon 8060S、UD-Q4_K_XL、共享 Q8_0 MTP、4096 窗口、单会话、关闭思考、贪心生成 256 词元，矩阵题与 Python 合并区间题沿用本文提示。Perch 采用 FP32 KV、深度 3，临时在同一进程按旧、新、新、旧、旧、新切换，每次重新预填充并逐词对照普通解码，记录首词后的 255 词元。Gufo 使用 0.43.0 容器，`--speculative mtp --sessions 1 --context 4096 --cache-ram-bytes off`，启动日志显示预测上限 7，交替请求两题各三次，缓存命中均为零。取服务端 `predicted_per_second`，分子为 256。两端独立生成，表中为三次中位数，单位 tok/s。

| 任务 | Perch 旧 | Perch 新 | Gufo | 验证轮数 Perch / Gufo |
|---|---:|---:|---:|---:|
| 矩阵 | 43.76 | 44.22 | 62.65 | 110 / 67 |
| Python | 56.73 | 57.51 | 82.11 | 73 / 51 |

另做一次[固定文本回放](benchmarks/flash-next/perch-gufo-short-replay.jsonl)，只用于定位验证成本。Gufo 每题三次文本相同，取第一次的正文，用 Perch 的 `Encode` 重新分词，两题各 256 个词元。未取得 Gufo 内部原始 ID。Perch 自由生成与重新分词文本分别有 30 和 215 个连续相同的开头词元。

测试版在 `verifyPrediction` 中照常运行完整主干与 `GreedyBatch`，再用参考文本的下一个词元决定继续接受还是回退，记录主干最大分数对应的词元与参考不同的次数。仅统计实际进入历史的行，末轮超出参考长度的部分不参与分歧计数。两题分别有 11 处和 1 处分歧。此测试强制改变后续输入，吞吐不能当作自由生成成绩。

深度 7、阈值 0.90 下，矩阵题 69 轮，代码题 53 轮，已接近 Gufo 的 67 和 51 轮。按 Perch 的 255 个计时词元与 Gufo 的 256 个服务计时词元各自折算，矩阵题平均每轮约 73 和 61 ms，代码题约 90 和 61 ms。将 Perch 阈值降到 0.75，代码题轮数进一步降至 49，回放速度从 53.34 降至 52.39 tok/s。仍需减少宽批主干验证与连续预测的合计耗时。

重新执行 `scripts/build-quant`，设置前文的模型路径，运行以下命令。分层测试覆盖 2～8 行，比较独立路由和验证路径的重复及不同输入。整模测试用 `PERCH_FLASH_NEXT_PREDICT_PROMPT` 指定问题；复现上表时把 `TestFlashNextPrediction` 的会话窗口改为 4096，分别在 `ce4e394` 和本版测试深度 3。

```bash
scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextBatch$'
PERCH_FLASH_NEXT_PREDICT=1 scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
```

### Flash-Next 预填充复用专家权重

[专家分组](../internal/compute/hip/kernels/flash_moe.ll)把同一专家的任务从 16 个输入扩到 64 个。一个波前只读入、反量化一次权重，同时更新四组 16×16 WMMA 累加器。尾块中缺少输入的通道复用首个有效槽并跳过写回，最终仍按原路由顺序求和。调度端和设备端使用新入口 `fn_jobs64`，避免旧版内核按 16 行写入缩小后的任务缓冲区。

[投影调度](../internal/compute/hip/prefill.go)对 2560 列的 FP32 路由、GDN 系数和 BF16 注意力索引使用 8×8 分块，对 10240 列的注入矩阵使用 4×4 分块。混合层的两次 Q8_0 投影在 128 至 2048 行时复用已有工作区，逐个重排 6.25 MiB 权重。1 至 4 行时，[双投影](../internal/compute/hip/kernels/quant.ll)把 GDN 的两个系数投影合并启动，路由与共享门同样处理。

Radeon 8060S，Flash-Next UD-Q4_K_XL，32768 窗口，WMMA、FP32 KV，关闭 MTP。一次加载后用测试版切换 `f10b744` 和新内核，每题重置会话，计时从提交词元到返回首词。4421 词元按旧、新、新、旧顺序各测两次，按平均耗时计算降幅。其余各测一次。对照列取自 [Gufo 0.43.0 同题存档](benchmarks/flash-next/gufo-0.43.0-off.jsonl)，包含本机 HTTP 开销。两边均不计加载时间。

| 输入词元 | 原版首词（秒） | 新版首词（秒） | 耗时降幅 | Gufo 首词（秒） |
|---:|---:|---:|---:|---:|
| 4421 | 9.866、8.913 | 6.478、6.461 | 31.1% | 2.551 |
| 15443 | 未测 | 21.006 | — | 8.807 |
| 32694 | 63.729 | 44.258 | 30.6% | 18.256 |

[记录文件](benchmarks/flash-next/perch-prefill-64.jsonl)中的七次 FP32 KV 测试均命中三个编号。32694 词元的输入速度从 513.02 提至 738.72 tok/s，首词耗时仍是 Gufo 的 2.42 倍。上述数据衡量整组变更，无法单独归因到某一个内核。分别在两个版本运行下列整模测试可以复测同题，进程内切换仅用于本次对照。投影对照测试仅在新版提供。

```bash
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
./scripts/build-quant
PERCH_FLASH_NEXT_SESSION=1 PERCH_FLASH_NEXT_LONG=1 PERCH_FLASH_NEXT_32K=1 \
  ./scripts/hip-go test -count=1 -timeout=15m -v ./internal/model/qwen4 -run '^TestFlashNextSession$'
PERCH_TEST_MTP=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextProjections$'
```

用上文的 `TestFlashNextLongKV` 命令单独复测 FP16 KV 和 TiledKV，仍然关闭 MTP。下表的旧值取自历史存档，未做同进程交替对照。新数据列在同一记录文件的最后两行。

| 输入词元 | Perch 历史首词（秒） | 本次首词（秒） | 本次输入 tok/s | Gufo 存档首词（秒） | 命中数（Perch / Gufo） |
|---:|---:|---:|---:|---:|:---|
| 131004 | 238.881 | 174.773 | 749.57 | 75.662 | 2/3，2/3 |
| 262066 | 492.335 | 338.295 | 774.67 | 158.506 | 3/3，3/3 |

128K 仍将第 4401 条的 `2858` 答成第 4404 条的 `6009`，完整答案断言失败。256K 通过，首词耗时是 Gufo 存档的 2.13 倍。该次 256K 从 131072 到 229376 词元的三个连续 32768 词元段分别用时 42.46、42.87、43.07 秒，前 32768 词元用时 40.26 秒。仅优化随上下文增长而增加的耗时，无法消除前段已有的差距。

### Flash-Next 4096 行预填充与混合层融合

[每批上限](../internal/compute/experts.go)由 2048 提到 4096，单个专家任务仍处理最多 64 个输入。更多同路由的词元进入一批，减少尾块浪费。[分组专家](../internal/compute/hip/flash_next_trunk.go)把 Up 和打包后的激活移到现有半精度工作区，两者峰值分别为 110 MiB、55 MiB。原工作区的前 128 MiB 保存 Gate 与路由，后 128 MiB 存放分组表。[PLE](../internal/compute/hip/ple.go)在 2560 维路径中把卷积历史紧接在值投影之后，避免归一化结果超出 512 MiB 缓冲区。

[flash_hc_mix](../internal/compute/hip/kernels/wmma.ll)在 320 → 10240 的 Q8_0 升维时直接应用 sigmoid 并按顺序混合四路残差。在 4096 行时，每次调用省去 160 MiB FP32 门值的写入和再次读取。输入与前馈子层各调用一次。[调度](../internal/compute/hip/flash_next.go)在缺少新内核时保留分离路径。

同一台 Radeon 8060S，Flash-Next UD-Q4_K_XL，FP16 KV、TiledKV、WMMA，关闭 MTP，预留 262144 个位置。测试版在同一驻留进程切换批次上限与融合开关，每题清空会话，按旧、新、新、旧顺序测量。[首词记录](benchmarks/flash-next/perch-prefill-4096.jsonl)不含加载时间。下表按两次平均耗时计算降幅，全部八次检索均命中三个编号。

| 输入词元 | 2048 行、分离（秒） | 4096 行、融合（秒） | 平均耗时降幅 |
|---:|---:|---:|---:|
| 4421 | 7.267、6.267 | 5.993、5.817 | 12.7% |
| 32694 | 40.029、40.369 | 36.349、36.179 | 9.8% |

32694 词元的优化后输入速度为 899.45、903.68 tok/s。用同题 Gufo 0.43.0 存档的 18.256 秒比较，首词时间仍为其 1.99 倍。Gufo 当时使用 32768 窗口，首词计时包含本机 HTTP 开销。上一节 32K 的 44.258 秒使用 FP32 KV，未用作本轮基线。

跨批预测用例随批次增大到 4656 词元。普通解码、单候选和自适应预测分别为 22.29、33.08、39.03 tok/s，两个预测路径的 256 个输出词元都与普通解码一致。该用例与此前 3556 词元的题目长度不同。

独立编译后沿用上节的长上下文设置，分别重置会话，各跑一次。下表是跨次比较。128K 的中间编号仍然答成 `6009`，完整断言失败。256K 通过，首词时间是同题 Gufo 存档的 1.97 倍。

| 输入词元 | 上版首词（秒） | 本次首词（秒） | 本次输入 tok/s | Gufo 存档首词（秒） | 命中数（Perch / Gufo） |
|---:|---:|---:|---:|---:|:---|
| 131004 | 174.773 | 154.838 | 846.07 | 75.662 | 2/3，2/3 |
| 262066 | 338.295 | 312.200 | 839.42 | 158.506 | 3/3，3/3 |

下列命令复测正式路径。短题沿用长题的 KV 配置和容量，进程内交替切换仅用于上面的对照。

```bash
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
export PERCH_FLASH_NEXT_MTP="$HOME/gufo/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
./scripts/build-quant
PERCH_TEST_MTP=1 ./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextProjections$'
PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 ./scripts/hip-go test -v -count=1 -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^(320|2250)$'
PERCH_FLASH_NEXT_SCALE=1 ./scripts/hip-go test -v -count=1 -timeout=35m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
PERCH_FLASH_NEXT_PREDICT=1 PERCH_FLASH_NEXT_PREDICT_LONG=1 ./scripts/hip-go test -v -count=1 -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
```

### Flash-Next 按专家任务重排输入

[fn_pack_jobs](../internal/compute/hip/kernels/flash_moe.ll)在路由后把输入按任务、32 列分组、64 个槽、组内列的顺序连续存储。Gate 和 Up 的不同输出行可以反复使用这份数据。尾块缺少的槽复用该任务首个有效输入，写回仍使用原始槽号并检查有效性。[调度](../internal/compute/hip/flash_next_trunk.go)在 2048 至 4096 行的分组专家路径上使用该布局，借用 Down 写回之前空闲的输出工作区。每批最多预留 1217 个任务，共不到 381 MiB。Down 只消费一次激活，保留原布局。

同上一节的 FP16 KV、TiledKV 和 4096 行设置，固定混合层融合，只切换专家输入布局。在同一进程中按关、开、开、关顺序运行，每次重置会话。[实测记录](benchmarks/flash-next/perch-expert-panel.jsonl)中两道题的八个答案均正确。

| 输入词元 | 关闭重排（秒） | 开启重排（秒） | 平均耗时降幅 |
|---:|---:|---:|---:|
| 4421 | 7.145、6.470 | 5.605、5.516 | 18.3% |
| 32694 | 36.814、36.786 | 34.390、34.422 | 6.5% |

4421 词元的第一轮波动较大。32694 词元的两次输入速度分别为 950.68、949.79 tok/s，首词平均耗时仍是 Gufo 存档的 1.88 倍。复测可沿用上一节命令，在 `TestFlashNextLongKV` 创建会话前设置 `gpu.DisableFlashPanel = true` 作为对照。运行 `./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextBatch$'`，用第 0、2、4 层真实权重分别检查 4096、2049、4096 行，开启与关闭重排的输出逐项相同。

同一进程继续使用新布局，各跑一次长题。下表比较本轮两项优化前后的单次记录，包含增大批次、融合混合层和重排输入的综合影响及跨次波动。128K 仍将 `2858` 返回为 `6009`，导致 `TestFlashNextLongKV` 整体失败。256K 的三个编号全部正确。

| 输入词元 | 29db92e 首词（秒） | 最终首词（秒） | 输入 tok/s | 首词降幅 | 相对 Gufo 存档耗时 |
|---:|---:|---:|---:|---:|---:|
| 131004 | 174.773 | 142.340 | 920.36 | 18.6% | 1.88 倍 |
| 262066 | 338.295 | 290.801 | 901.19 | 14.0% | 1.83 倍 |

用同一条 4656 词元跨批题验证最终路径，普通解码 23.65 tok/s、单候选 33.81 tok/s、自适应预测 38.87 tok/s。两种预测的前 256 个词元均与普通解码一致，强制接受和回滚验证通过。新增路径只在预填充大批次生效。

### Flash-Next 短批次的专家分组门槛

[flashBatchExperts](../internal/compute/hip/flash_next_trunk.go)在 WMMA 开启时从 96 行起按专家分组，原门槛为 512 行。任务仍为每组最多 64 行，输入重排仍从 2048 行开始。4421 词元按 4096 和 325 分批，只有后 325 行改变了执行路径。对 32K、128K、256K 存档中尾批超过 512 行的题目，调度保持不变。

在 Radeon 8060S 上使用 Flash-Next UD-Q4_K_XL，32768 窗口，FP16 KV、TiledKV、WMMA，关闭 MTP。测试版在同一进程内交替切换分组门槛，每次重置会话，不计模型加载。[18 次原始记录](benchmarks/flash-next/perch-tail.jsonl)保留第一轮，均答对开头、中间、末尾三处编号。速度按输入长度除以首词中位时间计算。

| 输入词元 | 每版次数 | 原首词中位数 | 新首词中位数 | 耗时降幅 | 新输入 tok/s |
|---:|---:|---:|---:|---:|---:|
| 428 | 4 | 1919.73 ms | 722.63 ms | 62.4% | 592.28 |
| 4421 | 5 | 5525.99 ms | 4675.63 ms | 15.4% | 945.54 |

4421 词元同题的 Gufo 0.43.0 存档为 2551.49 ms，Perch 首词仍需其 1.83 倍。分组内核将输入转为 FP16，保留 FP32 累加。第 2、4 层的实权重在 96、325、511 行对比分组与原路径，最大逐行相对 L2 误差为 6.32 × 10⁻⁶ 以内。95 行仍与原路径一致。

[实权重测试](../internal/model/qwen4/flash_next_hip_test.go)可用下列命令复测。`tail` 模式使用相同的 32768 窗口。对照版仅需将 `flashBatchExperts` 分组门槛从 96 改回 512，保留其余设置。

```bash
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
./scripts/build-quant
./scripts/hip-go test -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextBatch$'
PERCH_FLASH_NEXT_SCALE=tail ./scripts/hip-go test -v -count=1 -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

另将 `TestFlashNextPrediction` 长题的背景重复次数临时从 420 调至 400，输入 4436 词元，末批 340 行落在新路径内。单候选和自适应预测的前 256 个词元均与同配置普通解码相同，强制接受与回滚检查通过。这项测试比较预测与普通解码，未要求更换预填充精度前后的生成序列逐词相同。

### Flash-Next 合并 Gate、Up 和 SwiGLU，分块计算 Down

[flash_pair.hip](../internal/compute/hip/kernels/flash_pair.hip) 参考 Gufo 0.43.0（b4ffa663）中 `qwen4exp_engine/rocm/kernels_gemm.hip.cpp` 的 `RoutedPairF16Kernel` 和 `RoutedDownF16Kernel`，沿用 Perch 的路由表、激活计算顺序和 Down 的 FP32 输出。授权见 [Gufo MIT](../internal/model/qwen4/GUFO-LICENSE)。

[flashGrouped](../internal/compute/hip/flash_next_trunk.go) 从 2048 行开始为 Q4_K、Q5_K 路由专家和 Q8_0 共享专家合并同一专家相邻的两个 64 行任务。256 个线程通过 LDS 复用最多 128 个词元的输入，一次 WMMA 同时计算 8 行 Gate 和对应的 8 行 Up。累加结果留在寄存器里，完成 SwiGLU 后直接按 Down 需要的列顺序写 FP16，省去两份 FP32 中间矩阵的写回和重读。任务是否成对按专家内偏移判断，2049 行等输入的专家起点并不一定对齐到 64。旧模块缺少新符号时沿用重排路径。

[fn_scatter](../internal/compute/hip/kernels/flash_moe.ll) 将每个词元的第 11 个槽位直接写到共享专家对应的词元位置，由第一个词元写入总数。其余十个路由槽位仍按专家原子分配。8060S 上用 4096 个词元均匀分配路由，清零加分组按旧、新、新、旧测得 20.715、19.837、19.824、20.664 微秒，均值降低 4.15%。这只覆盖分组阶段。运行 `scripts/build-quant` 后用 `PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextScatter$'` 验证全部槽位并测量 15 轮中位数，每轮 200 次。

Q8_0 Down 也按 128 词元分块，每个工作组计算 128 个输出通道，直接写回 FP32。Q5_1 Down 保留原路径。两处 LDS 复用都按 HIP 的工作组屏障执行，先 release，再同步，最后 acquire。仅用编译器屏障和 `s_barrier` 的试验版曾在重复对照时出现不一致。补齐内存屏障后，第 0、2、4 层各 120 次实权重运行均与该层首次结果逐项一致。正式的 `TestFlashNextBatch` 还分别用 4096、2049、4096 行比较直接分组、重排和融合三条路径。

Radeon 8060S、Flash-Next UD-Q4_K_XL、262144 窗口、FP16 KV、WMMA、TiledKV，关闭 MTP，每题重置会话，不计加载。按旧、新、新、旧顺序在同一进程内切换融合路径。[原始记录](benchmarks/flash-next/perch-paired-gate.jsonl)保留全部轮次。以下八次均答对三个编号。

| 输入词元 | 重排版首词（秒） | 融合版首词（秒） | [Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-off.jsonl)（秒） |
|---:|---:|---:|---:|
| 4421 | 6.807、5.273 | 4.738、4.496 | 2.551 |
| 32694 | 36.887、38.862 | 29.680、32.579 | 18.256 |

4421 词元首轮波动较大。32694 词元平均耗时从 37.874 降至 31.129 秒（降 17.8%），按平均耗时折算吞吐从 863 提至 1050 tok/s（增 21.7%）。融合版首词耗时为 Gufo 存档的 1.71 倍。

同一进程再用融合路径测两道长题，各一次。旧版取[此前重排版存档](benchmarks/flash-next/perch-expert-panel.jsonl)，[Gufo 0.43.0](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl) 同样取存档。长题的耗时差包含跨次波动。

| 输入词元 | 旧版首词（秒） | 融合后首词（秒） | 输入 tok/s | Gufo 首词（秒） | Perch 编号命中 |
|---:|---:|---:|---:|---:|---:|
| 131004 | 142.340 | 119.961 | 1092.06 | 75.662 | 2/3 |
| 262066 | 290.801 | 247.632 | 1058.29 | 158.506 | 3/3 |

128K 中间答案仍为 `6009`，预期 `2858`，因此长题测试整体失败。Gufo 存档同一项返回 `6926`。复测用上节的模型目录和构建命令。创建会话前设置 `gpu.DisableFlashPair = true` 可单独退回上一版。要复现交替测试，在 `TestFlashNextLongKV` 中将 records 依次设为 320、320、320、320、2250、2250、2250、2250、8804、17070，只有第 1、4、5、8 次关闭融合。

```bash
PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 ./scripts/hip-go test -v -count=1 -timeout=30m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

用 `PERCH_FLASH_NEXT_PREDICT=1 PERCH_FLASH_NEXT_PREDICT_LONG=1` 和上文的 MTP 权重运行 `TestFlashNextPrediction`。4656 词元跨批题普通解码 23.28 tok/s，单候选 35.58 tok/s，自适应预测 38.82 tok/s。两种预测的前 256 个词元均与普通解码相同，强制接受、回滚和窗口边界检查通过。

### Flash-Next 复用 GDN 输入与混合层归一化结果

[delta27_three](../internal/compute/hip/kernels/gdn27.ll) 让一个波前同时更新第 h、h+16、h+32 个值头的对应状态行，三组只读取一次 Q、K。每组仍调用 `delta_step_row` 做 FP32 更新。[DenseGDN.run](../internal/compute/hip/dense_gdn.go) 在非验证批次达到 256 行时启用，Flash-Next 和 27B 共用。验证批次保留原有状态快照逻辑。

[flash_next_residual_pack](../internal/compute/hip/kernels/residual.ll) 在归一化过程中保留每个线程的 20 组残差向量，写出 FP32 的同时生成混合层 Down 需要的 FP16 输入。每个 4096 行批次每次调用少读一遍 160 MiB 的归一化矩阵。转换前显式保留 FP32 舍入步骤，防止结果与独立打包时相差一个 FP16 末位。[调用处](../internal/compute/hip/flash_next_trunk.go) 只对能整分为 64 行的 WMMA 混合层批次启用，尾批继续由原内核补零。

沿用上一节的设备、模型和长窗口设置。在同一进程按旧、新、新、旧顺序分别运行 4421 和 32694 词元题。只切换上述两项，保留专家融合。八次都答对三个编号。[原始记录](benchmarks/flash-next/perch-mixer-gdn.jsonl)包括加载后的首次请求。

| 输入词元 | 旧版首词（秒） | 新版首词（秒） | [Gufo 存档](benchmarks/flash-next/gufo-0.43.0-off.jsonl)（秒） |
|---:|---:|---:|---:|
| 4421 | 5.204、4.198 | 3.878、3.754 | 2.551 |
| 32694 | 27.734、27.203 | 26.260、26.204 | 18.256 |

32694 词元的平均首词耗时从 27.469 降至 26.232 秒（降 4.5%），吞吐从 1190 提至 1246 tok/s（增 4.7%）。本轮旧版也快于上节存档，不能把跨次耗时差全部归给这两项优化。

同进程再分别测一次长题。131004 词元首词 108.542 秒，1206.94 tok/s。262066 词元首词 222.854 秒，1175.95 tok/s。分别为 [Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl)的 1.43 和 1.41 倍。128K 中间仍把 `2858` 答成 `6009`，长题测试整体失败。256K 命中全部三个编号。

复测沿用上节构建和长题命令。对照版在 `OpenPacked` 加载可选内核后将 `p.gdn27.triple` 和 `p.flashResPack` 置零。下列测试无需加载模型权重，使用上文的 `PERCH_FLASH_NEXT_DIR` 环境变量启用。前者连续处理两批 513 行，对比第二批输出和最终状态。后者逐位比较有无增量时的残差、归一化和 FP16 输入布局。

```bash
./scripts/hip-go test -v -count=1 ./internal/compute/hip -run '^Test(Delta27Three|FlashNextResidualPack)$'
```

另用 27B UD-Q4_K_XL 第 0 层在 `TestDense27GDN` 中开启 WMMA，每次重置状态，交替切换 `p.gdn27.triple`，每版预热一次再测七次 `Forward`。256、513、4096 行的输出和状态逐项相同，4096 行中位耗时从 41.729 降到 40.499 毫秒。Flash-Next 按上节的 4656 词元长题复测，普通解码 23.47 tok/s，单候选 35.75 tok/s，自适应预测 38.85 tok/s。两种预测的前 256 个词元均与普通解码一致。

### Flash-Next 在 QKV 投影内完成卷积

[DenseGDN.run](../internal/compute/hip/dense_gdn.go) 在 Flash-Next 的 Q8_0 投影使用 WMMA、批次至少 512 行时，对其中完整的 128 行块复用 [wmma_qkv_conv27 的分块卷积](../internal/compute/hip/kernels/wmma.ll)。Flash-Next 的 Gate 单独投影，QKV 行宽为 10240，卷积历史也为每行 10240。35B 的投影含 Gate，行宽 12288，历史每行只有 8192。[conv_heads_impl](../internal/compute/hip/kernels/quant.ll) 分别传入投影和历史的步长。每块开头三行需要上一块的原始输入，投影保留各块首尾三行，[边界内核](../internal/compute/hip/kernels/quant.ll)补算块首并保存批末历史。临时数据占用稍后才写入的 DeltaNet 输出区及其后方空间。

[flash_next_head_pack](../internal/compute/hip/kernels/gdn27.ll) 直接写出供 Q8_0 输出投影使用的 FP16 面板。用真实权重、4096 行固定输入，四种路径交替运行，预热后各取七轮中位数。第 0 层整层耗时从 71.981 降到 69.212 毫秒，第 2 层从 71.865 降到 68.978 毫秒。另将 [128 行 Down](../internal/compute/hip/kernels/flash_pair.hip) 扩展到 Q5_1，路由专家按缩放值和最小值还原，仍为共享专家使用 Q8_0。固定上述两项后，单独开关 Q5_1 分块，第 0、1 层耗时分别从 69.341、70.030 降到 66.933、67.492 毫秒。各次整层输出逐项相同。

沿用上一节同机同进程交替设置，测试中仅切换 `p.gdn27.qkvConv`、`p.gdn27.headPack` 和 `p.flashDown7` 三个符号，置零为旧版。下表八次均答对三个编号。[完整记录](benchmarks/flash-next/perch-conv-head-down.jsonl)保留首次请求。

| 输入词元 | 旧版首词（秒） | 新版首词（秒） | [Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-off.jsonl)（秒） |
|---:|---:|---:|---:|
| 4421 | 5.207、3.828 | 3.780、3.608 | 2.551 |
| 32694 | 27.011、26.889 | 25.088、25.168 | 18.256 |

32694 词元的平均首词耗时从 26.950 降至 25.128 秒（降 6.76%），输入吞吐从 1213 提至 1301 tok/s（增 7.25%）。4421 词元首轮偏慢，不据此估算稳定收益。

同一进程再各测一次长题，131004 词元首词 103.592 秒，1264.61 tok/s。262066 词元首词 212.847 秒，1231.24 tok/s。分别为 [Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl)的 1.37 和 1.34 倍。128K 中间编号仍错答为 `6009`（预期 `2858`），完整测试失败。256K 三个编号全部正确。

[状态回归](../internal/compute/hip/flash_mix_test.go)用固定随机权重连续输入不同长度，覆盖仅余 1、2、3 行的尾块、跨批历史、没有联合输入内核的旧模块和切回单词元解码。每批输出、递推矩阵和卷积历史与关闭融合的路径逐位相同。实权重用第 0、2、4 层，连续跑 512、640、513、2048、1 行，输出逐项相同。设置上文的模型目录并重新构建后，可分别复测状态与整层输出。

```bash
./scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextGDNFusion$'
./scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextBatch$'
```

沿用上文的预测测试设置，4656 词元跨批题普通解码 23.25 tok/s，单候选 35.88 tok/s，自适应预测 38.19 tok/s，前 256 个词元均与普通解码一致。强制接受和回滚检查通过。

#### GDN 尾块卷积与输入投影

[`flashQKV`](../internal/compute/hip/dense_gdn.go) 对完整块执行投影和卷积，复用同一份 Q8 权重面板和 FP16 激活面板为尾块单独投影。边界内核先把完整块末尾的三行原始投影写入历史，尾块沿用这份历史做原地卷积。重置只在批首生效。以 4022 行为例，前 3968 行走融合路径，只有 54 行单独做卷积。

[`flash_gdn_input`](../internal/compute/hip/kernels/router.ll) 将每 16 个词元的输入打包和两次 FP32 投影放在同一网格中。80 个波前为 QKV 与 Z 打包激活，Alpha 和 Beta 各用 12 个波前从原始输入计算 48 个系数。投影沿用 `block8x8_at` 的乘加与归约顺序，只有打包内核写末尾补齐行。缺少新入口或系数权重不符合 FP32 布局时，仍可分开投影。

在 Radeon 8060S、UD-Q4_K_XL 上用 `TestFlashNextBatch` 的固定输入与第 0、2、4 层权重，轮转执行 `ae26bcf` 的原路径、仅改尾块、同时改尾块与输入网格三种配置。每轮重置状态，在 `DenseGDN.run` 前后同步 HIP 流。预热时逐位核对输出、递推矩阵和卷积历史，之后每种配置取 15 次中位数并按层相加。

[三层 GDN 耗时与整模原始记录](benchmarks/flash-next/perch-gdn-input.jsonl)中，整分 128 行的批次在前两种配置下执行相同路径。下表为三层耗时之和，降幅以原路径为基准。

| 行数 | 原路径 ms | 仅改尾块 ms | 两项都开 ms | 降幅 |
|---:|---:|---:|---:|---:|
| 512 | 9.410 | 9.452 | 9.386 | 0.26% |
| 513 | 11.488 | 10.706 | 10.542 | 8.23% |
| 1024 | 16.773 | 16.721 | 16.276 | 2.96% |
| 2048 | 30.892 | 30.870 | 30.124 | 2.49% |
| 2049 | 35.980 | 33.073 | 32.378 | 10.01% |
| 3072 | 44.216 | 44.184 | 43.695 | 1.18% |
| 4022 | 63.726 | 58.961 | 57.190 | 10.26% |
| 4096 | 59.512 | 59.607 | 58.402 | 1.87% |

整模用 `TestFlashNextLongKV`，开启 `PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 PERCH_FLASH_NEXT_ROUTER_F16=1`，262144 窗口、FP16 KV、WMMA、TiledKV、FP32 Down，关闭 MTP。先用 4421 词元预热，再对 32694 词元按旧、新、新、旧交替，每次清空前缀。复现旧版时同时置零 `p.gdn27.input` 并给 `fused` 恢复 `n%128 == 0` 条件。四次首词依次为 19.998、19.925、20.173、20.230 秒，均值从 20.114 降到 20.049 秒，仅差 0.32%，小于各自两次的波动。该提示只有最后 4022 行能受益于尾块卷积。新版随后单跑 131004 词元，首词 84.161 秒，1556.59 tok/s。所有请求均找回三个编号。

### Flash-Next 短提示与尾批的融合门槛

[flashBatchExperts](../internal/compute/hip/flash_next_trunk.go) 原来从 96 行分组，到 2048 行才合并 Gate、Up 和 SwiGLU。实权重第 0、2、4 层在 96 至 2047 行的八个规模上对照，启用融合的整层输出逐项相同。现在有融合内核时从 48 行开始分组并融合，缺少内核时仍从 96 行分组。48 至 95 行由原专家路径改为 FP16 输入、FP32 累加，结果可能略变。第 2、4 层在 48、64、95 行对照的最大逐行相对 L2 误差不超过 5.47 × 10⁻⁶。47 行仍与原路径逐项一致。

[Q8 宽分块投影](../internal/compute/hip/prefill.go)的 Flash-Next 门槛从 256 行降至 128 行。第 0、3 层在 255 行时中位耗时分别从 9.55 降至 7.61 毫秒、9.97 降至 8.21 毫秒。两条路径均使用 WMMA，测试输出逐项相同。

Radeon 8060S、Flash-Next UD-Q4_K_XL，32768 窗口、FP16 KV、WMMA、TiledKV，关闭 MTP。模型只加载一次，每题清空会话，计时到首词。按旧、新、新、旧顺序运行，428 词元重复两组。[24 次原始记录](benchmarks/flash-next/perch-short-schedule.jsonl)保留首次请求，全部命中三个编号。

| 输入词元 | 每版次数 | 旧版首词中位数（毫秒） | 新版首词中位数（毫秒） | 降幅 |
|---:|---:|---:|---:|---:|
| 428 | 4 | 705.94 | 476.74 | 32.5% |
| 974 | 2 | 1338.71 | 894.51 | 33.2% |
| 1900 | 2 | 2228.92 | 1485.34 | 33.4% |
| 4421 | 2 | 3706.96 | 3355.26 | 9.5% |
| 15443 | 2 | 11645.17 | 11569.04 | 对照 |

4421 词元只有最后 325 行改变了路径。15443 词元尾批 3155 行，两版调度相同，0.65% 的耗时差作为波动参考。上节 32K、128K、256K 三道长题的尾批也都超过 2048 行。

复测沿用上节构建和模型目录。运行 `TestFlashNextBatch` 检查门槛两侧的误差，在 `TestFlashNextLongKV` 的 `tail` 分支把记录数依次设为 30、30、72、140、320、1100。旧版在 `flashBatchExperts` 中对少于 2048 行的批次将 `pair` 设为零，并把 `flashWide` 门槛改回 256。

```bash
PERCH_FLASH_NEXT_SCALE=tail ./scripts/hip-go test -v -count=1 -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

另用相同的 32768 窗口测试更短的提示。把数字 `1` 重复到合适长度，后接「。请记住编号7305。现在只输出该编号，不要解释。」，以 `UserPrompt` 编码后的词元数为准。每档按旧、新、新、旧、旧、新、新、旧重置会话，从 `Next(true, ids)` 的调用计到返回首词。[48 次记录](benchmarks/flash-next/perch-short-number.jsonl)全部返回 `7305`。该题只验证简单编号复述，无法据此判断其他输入生成序列是否变化。

| 输入词元 | 旧版首词中位数（毫秒） | 新版首词中位数（毫秒） | 降幅 |
|---:|---:|---:|---:|
| 48 | 260.30 | 155.83 | 40.1% |
| 64 | 338.39 | 176.21 | 47.9% |
| 95 | 484.66 | 219.55 | 54.7% |
| 128 | 397.50 | 252.77 | 36.4% |
| 192 | 502.79 | 295.37 | 41.3% |
| 255 | 613.05 | 344.00 | 43.9% |

4656 词元跨批题普通解码 23.65 tok/s，单候选 35.77 tok/s，自适应预测 38.53 tok/s。两种预测的前 256 个词元均与普通解码一致，强制接受和回滚检查通过。

### Flash-Next 稀疏注意力按 32 行排满查询头

[flash_sparse_impl](../internal/compute/hip/kernels/flash_prefill.ll) 原来为每个 KV 头分别计算查询头 0 至 7 和 4 至 11，后一组丢弃 4 至 7 的结果。现在按词元、头号展平，每组处理连续 32 行。起始头号循环为 0、8、4，最多跨四个词元，仍可复用四份稀疏列表。读 Q、softmax 选掩码和写回都按相同的行号映射。[flashNextGroups](../internal/compute/hip/flash_next_trunk.go) 在 4096 行时从 4096 组降到 3072 组。新内核使用独立符号，旧模块沿用原网格。

Radeon 8060S、Flash-Next UD-Q4_K_XL、FP16 KV、WMMA、TiledKV、关闭 MTP，窗口 262144。每题重置会话，计时到首词。[十次请求](benchmarks/flash-next/perch-packed-heads.jsonl)中，4421 和 32694 词元按旧、新、新、旧运行，短题首次加载后的首词耗时偏高，不据此估计收益。32K 两版各两次取均值。128K 和 256K 新版各一次，旧版取[前次存档](benchmarks/flash-next/perch-conv-head-down.jsonl)，属于跨次比较。

| 输入词元 | 旧版首词（秒） | 新版首词（秒） | 耗时降幅 | 新版命中 |
|---:|---:|---:|---:|---:|
| 32694 | 25.055 | 24.287 | 3.07% | 3/3 |
| 131004 | 103.592 | 99.679 | 3.78% | 2/3 |
| 262066 | 212.847 | 205.193 | 3.60% | 3/3 |

128K 中间编号仍返回 `6009`，预期 `2858`，因此该子测试失败。分组变化会改变稀疏块并集与浮点归约顺序。用 [TestFlashNextSparseHeads](../internal/compute/hip/context_test.go) 给相邻词元设置不同选块，对照逐头 FP32 参考，覆盖 512、2113、262144 位置及未满 32 行的尾组。

复测沿用上文模型目录。交替测试时把 `56bc63b` 的旧内核改名后与新版一起编译，同时切换内核和网格。下列命令直接复测新版。

```bash
scripts/build-quant
PERCH_TEST_CONTEXT=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextSparseHeads$'
PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 scripts/hip-go test -count=1 -timeout=30m -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

上述逐头测试最大相对 L2 误差为 0.03047%。沿用前文 4656 词元跨批预测测试，普通解码 23.94 tok/s，单候选 35.29 tok/s，自适应预测 38.90 tok/s。两种预测均与普通解码的 256 个词元一致，强制接受和回滚通过。

### Flash-Next 混合层降维投影复用输入

[flashMixerPrefill](../internal/compute/hip/flash_next.go) 中 10240 → 320 的 Q8_0 降维投影复用 [wmma_group4](../internal/compute/hip/kernels/wmma.ll)。每组四个波前处理相邻的 64 个输出通道，共用同一块 64 词元的输入。320 个通道正好分成五组。缺少该内核时沿用单波前路径。

沿用上一节设备和模型配置。第 0、2、3 层在 128、256、512、1024、2049、4096 行上分别切换两条路径，整层输出逐项一致。[整模交替测试](benchmarks/flash-next/perch-mixer-group4.jsonl)的 32694 词元检索按旧、新、新、旧依次用时 24.829、24.228、24.269、24.383 秒，两版均值从 24.606 降到 24.249 秒，下降 1.45%。四次均命中三个编号。4421 词元短题有启动波动，未用来估计收益。复测时在上节的长题测试中将 records 设为 2250，在降维分支临时关闭 `p.group4` 条件即可得到对照。

### Flash-Next 只合并工作组实际使用的稀疏列表

[flash_sparse_impl](../internal/compute/hip/kernels/flash_prefill.ll) 的 32 行工作组从第 0、8、4 号头开始时分别覆盖 3、4、3 个词元。此前统一合并四份列表，额外的块即使被掩码排除，也会增加 KV 读取，并可能改变其他块的浮点归约顺序。现在从第 0 或 4 号头开始的组把合并上界限制到 `min(queryStart+3, n)`，第 8 号头和每个 KV 头对应 8 个查询头的模型沿用原逻辑。

[TestFlashNextSparseHeads](../internal/compute/hip/context_test.go) 在 262144 位置仅改动第 4 个词元的一项选块。旧内核会改变第 0 个 KV 头第 0 行的结果。新版两个 KV 头各自首组的 32 行均逐项不变，第 4 个词元自身的结果改变。各路径与逐头 FP32 参考的最大相对 L2 误差为 0.03047%。

[同机实测](benchmarks/flash-next/perch-query-span.jsonl)沿用上节配置，固定四波前混合层。4421 词元预热后，32694 词元按旧、新、新、旧依次为 24.115、23.724、23.934、24.250 秒，均值从 24.183 降到 23.829 秒，下降 1.46%。复测用前文的逐头和长题命令。对照内核将 `sparse_merge_lists` 的上界从 `%limit` 换回 `%n`。

新版 131004 和 262066 词元首词分别为 97.974 和 201.375 秒，输入吞吐为 1337.13 和 1301.38 tok/s。两题均命中三个编号，128K 中间编号为 `2858`。这些固定题的命中情况不能推断其他输入的准确率。

重新构建正式模块并独立加载模型后，128K 复测首词 100.227 秒，仍返回 `1530,2858,9620`。两次耗时分布在上版单次结果 99.679 秒两侧，尚不能确定 128K 的提速幅度。4656 词元预测测试中，普通解码 23.80 tok/s，单候选 36.29 tok/s，自适应预测 40.67 tok/s。两种预测均与同版普通解码的前 256 个词元一致，强制接受与回滚检查通过。

### Flash-Next 混合层按需还原 FP32 归一化输入

[flashCompactInject](../internal/compute/hip/flash_next.go) 对至少 2048 行且使用 FP32 注入权重的 WMMA 批次启用，未对齐的尾批先清理面板填充区。每个词元保留四个 FP32 逆均方根，省下整份 10240 列归一化结果的写回。4096 词元时这部分写入从 160 MiB 降至 64 KiB，工作区预留大小不变。[残差内核](../internal/compute/hip/kernels/residual.ll)仍直接写出 Down 的 FP16 面板，[混合投影](../internal/compute/hip/kernels/wmma.ll)和[注入投影](../internal/compute/hip/kernels/router.ll)从 FP32 残差按原顺序乘逆均方根和归一化权重。短批次、Q8 注入权重和缺少紧凑内核的模块保留原路径。

沿用前文的 Radeon 8060S、UD-Q4_K_XL、FP16 KV、WMMA、TiledKV，关闭 MTP。第 0、2、3、4 层实权重对照在 2048、3072、4096 行上逐项一致。4096 行交替预热后各七次，整层中位数分别从 66.141、68.778、80.146、68.149 毫秒降至 64.453、66.862、77.988、66.315 毫秒。

[整模记录](benchmarks/flash-next/perch-compact-mixer.jsonl)中，4421 词元预热后，32694 词元按旧、新、新、旧运行，首词均值从 25.316 降至 24.782 秒，下降 2.11%。131004 和 262066 词元新版各一次，首词为 102.686 和 210.699 秒，均慢于上节存档。各题三个编号全部正确。

另在同一条 131004 词元请求中计时 [31 个完整批次](benchmarks/flash-next/perch-compact-mixer-batches.jsonl)。前 3 批预热，随后按旧、新、新、旧切换七组，六组新版较快。只计第 1 至 47 层，每版各 14 批，均值从 3128.72 降到 3063.52 毫秒，下降 2.08%。相邻批次的词元和历史长度不同，不能把这个比例直接套用到整模首词。

复测沿用前文的长题命令。让 `flashCompactInject` 返回 0 可强制旧路径。分批对照在 `TestFlashNextLongKV` 中仅计 `s.spans[1]` 的调用，在第 3 至 30 批（从 0 编号）执行上述顺序，调用后恢复默认。重新编译后运行以下测试，核对有无残差增量时的混合输出及注入系数。

```bash
scripts/build-quant
PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextProjections$'
```

#### HC 上投影与注入共用网格

[`flash_hc_inject`](../internal/compute/hip/kernels/router.ll) 把读取同一批 FP32 残差的两个投影放在同一个网格内。每 32 个词元安排 168 个单波工作组。前 160 组各处理 16 个通道的上投影和四路混合，后 8 组各计算 4 个词元的注入系数。两者只共享只读输入，输出地址互不重叠，沿用 `hc_body` 和 `block4x4_at` 的计算顺序。这样缩短了同一片残差两次读取的间隔，未测量实际缓存命中率。旧模块没有该入口时仍分两次启动。上面的 `TestFlashNextProjections` 逐位比较两条紧凑路径与完整 FP32 输入路径，并检查未对齐尾批是否越界写入。

[内核和整模计时](benchmarks/flash-next/perch-hc-inject.jsonl)使用 Radeon 8060S、UD-Q4_K_XL。在 `TestFlashNextBatch` 取第 0、2、4、16、24、46 层的输入和 FFN 混合器，复用同一组残差、逆均方根和已打包的激活与权重。交替启动分开与合并版本，各预热一次后测 15 次，计时前后同步 HIP 流。只计上投影、混合和注入，排除打包和下投影。12 次调用的中位数相加得到下表。

| 批次行数 | 分开启动 ms | 共用网格 ms | 耗时降幅 |
|---:|---:|---:|---:|
| 2048 | 15.429 | 10.905 | 29.32% |
| 4022 | 31.016 | 20.827 | 32.85% |
| 4096 | 31.369 | 21.054 | 32.88% |

整模用 `TestFlashNextLongKV`、262144 窗口、FP16 KV、FP32 Down、WMMA、TiledKV、FP16 路由初筛和 FP32 复核，关闭 MTP。加载一次，先以 4421 词元预热，然后对 32694 词元按分开、合并、合并、分开各跑一次，每次清空前缀。分开时临时置零 `p.flashHCInject`，其余设置保持不变。首词依次为 22.425、20.900、20.520、20.994 秒，均值从 21.709 降到 20.710 秒，缩短 4.60%。四次都找回三个编号。每版只有两次，旧版两次相差 1.43 秒，超过均值差，仍需更多样本才能确定稳定幅度。同进程随后单跑新版 131004 词元，首词 84.471 秒，1550.88 tok/s，三个编号全对。该长度没有同进程旧版对照。

设置 `PERCH_FLASH_NEXT_DIR` 指向 UD-Q4_K_XL 权重后，用以下命令复测当前版本的三个长度。默认每种长度只跑一次。

```bash
PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 scripts/hip-go test -timeout=15m -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^(320|2250|8804)$'
```

### Flash-Next 首层与 PLE 共用映射残差

[FlashNextResidual](../internal/compute/hip/mapped.go) 等上次 GPU 操作完成后，把映射工作区中首层残差对应的切片交给 [FlashNextSession.step](../internal/model/qwen4/flash_next_session.go)。启用映射、WMMA 和设备 PLE 时，至少 64 个词元的输入直接写进该切片。[PLE](../internal/compute/hip/ple.go) 和后续 47 层继续使用相同地址。4096 行时每份残差占 160 MiB，省去三段各一次输入和输出复制，保留原有同步。MTP 还需保留目标层输出，在草稿计算复用工作区前另存隐藏行。

从 128 行开始，CPU 在首层 GPU 计算期间并行查 PLE 表。每个工作线程从分界前两个词元恢复哈希历史，遇到 EOS 时按[串行规则](../internal/model/qwen4/model.go)重置。最后一段的历史只在首层成功后提交。竞态测试覆盖跨批次、连续 EOS 和非整分切片，设备测试覆盖 63、64、129 和 4096 行。

[七次整模记录及各批微秒计时](benchmarks/flash-next/perch-mapped-ple.jsonl)沿用上节设备和模型配置。4421 词元预热后，32694 词元按旧、新、新、旧依次为 25.609、24.838、23.675、24.225 秒，均值从 24.917 降到 24.256 秒，下降 2.65%。两版各有 14 个完整批次。从词嵌入开始到首层和 PLE 完成的时间（每批 `embed + firstple`）中位数从 141.51 降到 87.05 毫秒。后续 47 层仍需约 2.8 秒，整模单次结果有重叠。新版 131004、262066 词元各跑一次，首词分别为 98.483、199.846 秒。七次均命中三个编号。

复测使用前文长题命令。旧路径在 `step` 中禁用映射切片和并行查表，并在 `PLE` 中沿用原残差偏移。每批在分配残差前、调用首层前、调用后续 47 层前和返回后取时间差。单独检查历史和设备输出可运行以下命令。

```bash
GOMAXPROCS=8 go test -race -count=1 ./internal/model/qwen4 -run '^TestFlashNextPLEInput$'
PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL" scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextPLE$'
```

将 `TestFlashNextPrediction` 长题的重复次数从 420 调到 820，得到 9056 词元，跨两个完整批次和一个尾批。普通解码 23.65 tok/s，单候选 35.19 tok/s，自适应预测 38.12 tok/s。两种预测均与普通解码的前 256 个词元一致，强制接受和回滚通过。

### Flash-Next 长批次的 GDN 状态更新

[delta27_three_rows8](../internal/compute/hip/kernels/gdn27.ll) 把每个波前负责的状态从每组四行增至八行，继续复用三个值头的 Q、K。每行由四个线程处理。先在线程内分别合并原来两个线程的部分和，再做两次跨线程归约，保留 FP32 加法顺序。[DenseGDN.run](../internal/compute/hip/dense_gdn.go) 在非验证批次达到 3072 词元时启用。2048 及以下实测八行较慢，短批次沿用已有路径。

Radeon 8060S 上每轮交替执行两种布局，各连续运行三次后同步，预热后取九轮单层中位数。4096 词元两次复测分别从 4.760、4.789 毫秒降到 4.254、4.265 毫秒，降低 10.6% 和 10.9%。两种布局续算后的输出和状态均与单头实现逐位一致。融合测试还覆盖从完整批次切回短批次及单词元解码时的卷积历史。

```bash
scripts/build-quant
PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL" scripts/hip-go test -count=2 -v ./internal/compute/hip -run '^Test(Delta27Three|FlashNextGDNFusion)$'
```

沿用上文的 131004 词元检索题、FP16 KV、WMMA、TiledKV，关闭 MTP。在 [31 个完整批次](benchmarks/flash-next/perch-gdn-rows8-batches.jsonl)中预热三批，随后按四行、八行、八行、四行切换七组。仅计 `s.spans[1]`，每种布局各 14 批，均值从 2817.23 降到 2798.80 毫秒，下降 0.65%，七组中六组更快。相邻批次的内容和历史长度不同。复测可在 `TestFlashNextLongKV` 第 3 至 30 批按上述顺序切换，四行组在调度时跳过 `k.tripleRows8`。

单独使用默认调度重跑 `TestFlashNextLongKV/8804`，131004 词元首词 98.018 秒，输入 1336.54 tok/s，解码 22.13 tok/s，命中全部三个编号。[Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl)首词 75.662 秒，命中两个。交替测试所在请求的首词为 92.930 秒，可见跨请求波动超过了这次改动的收益。

#### 八行内核的头调度和写回

在 `delta27_three_rows8` 中把 8 位工作组编号循环右移一位，让相邻波前交错处理相隔 8 的 Q/K 头。两次 XOR 归约后，四个线程都有同一行的点积，前三个线程可分别写回三个值头，合并成一条带掩码的存储。FP32 点积顺序、状态布局和总写入字节数不变。

在 Radeon 8060S 上用 `TestFlashNextBatch` 的固定输入和 UD-Q4_K_XL 第 0、2、4、16、24、46 层权重，关闭主机映射。在 `DenseGDN.run` 中用同一份卷积结果和系数交替启动两个候选内核，每次重置状态，启动前后同步 HIP 流。预热一次后比较全部输出和状态，每层各取 31 轮中位数，重复两次。[各层实测](benchmarks/flash-next/perch-gdn-wave-order.jsonl) 的 `before_ns` 对应 `d50983d` 的八行内核，`after_ns` 对应交错调度与合并写回。4096 行的 12 组中 9 组更快，均值从 4.499 降到 4.479 毫秒，下降 0.45%。该收益仅覆盖递归更新。

同一方法每层取 17 轮中位数，比较四行与新版八行内核（`rows4_ns`、`rows8_ns`）。2048 行时八行全部较慢，2816 行只赢 5 组。3072 行时八行赢 8 组，4096 行赢 12 组，因此保留 3072 行切换点。上面的融合测试在同一段历史中跨越 3072 和 3071 行，检查切换后的输出、状态和卷积历史。

### Flash-Next 路由投影的工作组顺序

Gufo 0.43.0（`b4ffa663`）的 `UnquantizedF16Gemm` 在 1024 词元及以上提供 128×128 的半精度输入分块。Perch 的 [flash_router8](../internal/compute/hip/kernels/router.ll) 保留 2560 → 512 投影的 FP32 输入、权重和求和顺序，只重排 8×8 工作组。在每个完整的 128 词元分组中，让相邻 16 个工作组访问同一组权重。少于 1024 词元的批次和不足 128 词元的尾部保留原顺序。48 行 GDN 系数和 BF16 索引投影不参与重排。

Radeon 8060S 上同一组随机输入和权重，连续执行五次后读回一个标量同步，取七轮单次耗时中位数。1024、1149、2048、4096 词元的路由投影分别从 711、794、1435、2883 微秒降至 586、705、1255、2572 微秒。UD-Q4_K_XL 第 0、2、4 层采用同一输入，交替预热后各测七次，4096 词元整层中位数从 64.068、66.151、65.305 毫秒降至 63.816、65.676、64.744 毫秒，输出逐项一致。

复测可对照 `dadbc52` 的 `flash_router8`，保持工作组大小为 32，网格为 64 × ⌈词元数 / 8⌉。以下测试将路由结果与通用 FP32 投影逐项比较，覆盖短批、切换点、尾部和完整批次。

```bash
scripts/build-quant
PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextProjections$'
```

整模对照使用 32768 窗口、FP16 KV、WMMA、TiledKV，关闭 MTP。4421 词元预热后，`TestFlashNextLongKV` 的 32694 词元题按旧、新、新、旧依次用时 22.843、22.887、22.972、23.257 秒，均答对三个编号。首词均值从 23.050 降到 22.929 秒，降幅 0.52%，两次新版均落在旧版的波动范围内。

### Flash-Next 专家 Down 的可选 FP16 输出

`perch run flash-next -half-output` 需要启用混合精度。默认仍把每条路由的 Down 结果写成 FP32。开启后，[Down 内核](../internal/compute/hip/kernels/flash_pair.hip)在 WMMA 的 FP32 累加完成后转为 FP16，每 16 个通道先写偶数列，再写奇数列。`fn_mix_half` 读回十个路由专家和一个共享专家的结果，按原顺序用 FP32 加权求和，最后一次性恢复通道顺序。4096 词元每层的中间矩阵从 440 MiB 减为 220 MiB，预留工作区不变。[调度](../internal/compute/hip/flash_next_trunk.go)仅在成对计算 Gate 和 Up 且半精度写入和合并内核均可用时切换。验证和逐词解码保持原路径。

在 Radeon 8060S 上，第 0、2、4 层的 UD-Q4_K_XL 权重覆盖 Q5_1 和 Q8_0 两种 Down，255 词元和各层长批次（4096、2049、4096）的最大逐行相对 L2 误差为 2.63×10⁻⁶。FP16 舍入可能改变生成结果。

沿用 262144 窗口、FP16 KV、WMMA、TiledKV，关闭 MTP。同进程预热 4421 词元，再按 FP32、FP16、FP16、FP32 顺序运行 32694 词元检索题。首词分别为 22.716、22.002、22.085、22.683 秒，均值从 22.700 降至 22.044 秒，缩短 2.89%。四次均答对三个编号。

[整模记录](benchmarks/flash-next/perch-half-output.jsonl)还包括两条长题。FP16 输出在 131004 词元时首词 90.568 秒，返回 `1530,6009,9620`，中间编号应为 `2858`，因此长题测试整体失败。262066 词元首词 186.145 秒，三个编号全部正确。另起进程复核 131004 词元，关闭半精度输出时首词 92.500 秒，三个编号全部正确。只把共享专家输出改回 FP32 仍答错中间编号，未采用。对长文本检索优先使用默认的 FP32 输出。

复测时用 `PERCH_FLASH_NEXT_HALF_OUTPUT=1` 开启半精度输出，去掉它可对照默认路径。32K 交替计时在 `TestFlashNextLongKV` 中先运行 320 条记录预热，再对 2250 条记录按上面的顺序切换 `gpu.HalfOutput`，每次调用 `checkFlashNextLookup` 重置会话。

```bash
scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextHalfMix$'
scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextBatch$'
PERCH_FLASH_NEXT_HALF_OUTPUT=1 PERCH_FLASH_NEXT_SCALE=1 scripts/hip-go test -count=1 -timeout 30m -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

### Flash-Next 用 FP16 初筛路由专家，再以 FP32 复核

`perch run flash-next -router-f16` 在混合精度下为至少 512 词元的批次开启[路由初筛](../internal/compute/hip/flash_next_trunk.go)。默认仍用 FP32 计算全部 512 个分数。初筛和 `-half-output` 相互独立，本节测量均保留专家 Down 的 FP32 输出。

[WMMA 投影](../internal/compute/hip/kernels/wmma.ll)复用原来 2048 列路由器的两个 FP32 累加器链，改用 2560 列分块。[候选选择](../internal/compute/hip/kernels/router.ll)保留前 16 名，并把初筛分数全部置为负无穷。[复核内核](../internal/compute/hip/kernels/flash_pair.hip)用原始权重和输入按原 FP32 乘加及归约顺序重算候选分数，随后仍由 `flash_next_route` 取前十并归一化。初筛出现非有限值，或第十名与第十六名的分差不超过最高分绝对值的 1/512 时，该词元改算全部 512 个分数。这个阈值不能保证所有输入都选出原来的专家。

在 Radeon 8060S 上，使用 UD-Q4_K_XL 第 0、2、4 层和 `TestFlashNextBatch` 的固定输入，每层 4096 词元。直接采用 FP16 投影时，分别有 8、6、17 个词元选出的专家集合改变。加入复核后，这三层的专家顺序和权重均与原版一致。每轮交替执行两种投影，各连续执行三次后同步，预热后取七轮单次耗时中位数，含打包和复核，不含最后的归一化。三层分别从 2.403、2.405、2.396 毫秒降到 1.386、1.372、1.373 毫秒。

在 4421 词元检索题的首个完整批次中，对 48 层的 `flashRouterScores` 分别关闭和开启初筛，再执行 `flash_next_route`，逐词元核对路由地址表和权重，196608 次比较全部一致。下面的测试还覆盖 513 词元的尾块、并列分数与 FP16 溢出。

```bash
scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^Test(NarrowProjections|FlashNextProjections|FlashNextRouterRefine)$'
PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 scripts/hip-go test -count=1 -timeout 30m -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^8804$'
```

[整模记录](benchmarks/flash-next/perch-router-refine.jsonl)使用 Radeon 8060S、UD-Q4_K_XL、262144 窗口、WMMA、FP16 KV 和 TiledKV，关闭 MTP。首条 4421 词元包含路由核对，不参与计时比较。32694 词元按关闭、开启、开启、关闭初筛的顺序切换 `gpu.FlashRouterFP16`，首词依次为 23.413、22.543、22.508、22.954 秒。均值从 23.183 降至 22.525 秒，缩短 2.84%。开启初筛跑 131004 和 262066 词元，首词分别为 92.032 和 187.464 秒，后者单独启动进程，复测时把上面的 `8804` 换成 `17070`。所有请求均命中三个编号。只有 32694 词元做了同进程开关对照。

### Flash-Next 的 Gate 和 Up 共用片上内存，直接读取 Q5_K 高位

[flash_pair.hip](../internal/compute/hip/kernels/flash_pair.hip) 的每个工作组只计算一个专家。将 LDS 数组从 `paired<Kind>` 移至 `gate_up::dispatch`，让 Q8_0 共享专家与 Q4_K 或 Q5_K 路由专家使用同一块空间。gfx1151 的 `fn_pair_12` 和 `fn_pair_13` 每个工作组的 LDS 分配从 33792 降至 16896 字节。Q5_K 的 32 个高位字节按列排列，每个线程只取自己处理的 16 列，直接提取第 `2*G+kb` 位作为第五位，省去先合并、跨半波交换、再展开的过程。Q5_K 的向量寄存器数从 180 降至 173。

在 Radeon 8060S 上，用 `TestFlashNextBatch` 的固定输入和 UD-Q4_K_XL 实权重，对照 `b62325e` 与本版的两个 Gate/Up 内核。固定 `flashGrouped` 中的路由任务和打包输入，每轮交换两版启动顺序，在 `kernelGrid(pair, ...)` 前后同步 HIP 流，预热后取九轮中位数。下表单位为毫秒，依次为原版和新版。

| 层及权重 | 512 词元 | 2049 词元 | 4096 词元 |
|---|---:|---:|---:|
| 0 · Q4_K | 2.253 → 2.220 | 5.119 → 5.017 | 9.151 → 9.017 |
| 2 · Q5_K | 3.193 → 3.234 | 6.129 → 5.514 | 10.359 → 9.523 |
| 4 · Q4_K | 2.761 → 2.758 | 5.545 → 5.366 | 9.824 → 9.649 |

4096 词元时 Q5_K 耗时降低 8.1%，两个 Q4_K 层降低 1.5% 和 1.8%。512 词元时 Q5_K 未见加速。三个层在 48、255、512、2049 和 4096 词元上的整层输出与原版逐项一致。以下命令用独立的分组实现复核两种权重格式，Q5_K 覆盖尾批和完整批次。

```bash
scripts/build-quant
PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL" scripts/hip-go test -count=2 -v ./internal/model/qwen4 -run '^TestFlashNextBatch$'
```

在 4421 词元检索题上，对每层实际路由出的任务按同样方法[交替计时](benchmarks/flash-next/perch-gate-up.jsonl)。4096 词元批次的 48 层中有 47 层使用 Q4_K，只有第 2 层使用 Q5_K。全部 48 层的 Gate/Up 都更快，各层中位数之和从 469.191 降至 457.413 毫秒，降低 2.51%。325 词元尾批从 118.322 增至 118.795 毫秒，增加 0.40%。这是独立的内核计时，不包含 Down 和其他阶段。

整模测试使用 262144 窗口、WMMA、TiledKV、FP16 KV、`-router-f16`、FP32 Down，关闭 MTP。4421 词元预热后，32694 词元按旧、新、新、旧运行，首词分别为 22.402、22.047、22.430、22.070 秒，全部命中三个编号。旧版均值 22.236 秒，新版 22.238 秒，未测出整模加速。

在 Down 优化之后，[paired](../internal/compute/hip/kernels/flash_pair.hip) 将 Q4_K 和 Q5_K 的两个 K32 块的缩放值与偏移量放在本线程计算。循环展开后，权重头的移位量为常量，省去一次跨半波交换。两个六位整数分别拼入 FP16 的尾数，减去 1024 后可精确还原，再与块系数成对相乘。共享专家复用 Down 的 Q8_0 解量化，每个线程只读一个 K16 的 16 个编码字节，通过半波交换取得另外 16 个值。这里减少的是线程发出的读取和转换，没有测量显存总线流量。

以 `a85599b` 为基线，沿用上面的 4421 词元检索题，对同一层同一批路由交替执行新旧内核，前后同步，每条路径预热一次后取九轮中位数。[两次逐层记录](benchmarks/flash-next/perch-gate-up-loads.jsonl)中，原型与正式版的 4096 词元主批分别降低 1.42% 和 1.26%。正式版有 40 层更快，48 层用时合计从 504.245 降到 497.896 毫秒，325 词元尾批从 120.416 降到 118.821 毫秒。上面的 `TestFlashNextBatch` 连续三轮通过，FP32 输出与独立投影逐项相等。

整模沿用同一配置，32694 词元按旧、新、新、旧运行，首词为 24.429、24.134、23.606、24.989 秒，解码分别为 22.11、23.23、17.78、24.66 tok/s。四轮均返回三个正确编号。首词均值下降 3.40%，但按 4096 词元的内核差值折算，八批 Gate/Up 仅节省约 51 毫秒，整模均值差 839 毫秒不能全部归因于这次优化。解码没有修改，第二轮新版解码偏慢，现有样本不足以判定原因。

### Flash-Next 按权重格式编译 Down 的内层循环

[down 和 execDown](../internal/compute/hip/kernels/flash_pair.hip) 在每个工作组开始时选择 Q5_1 或 Q8_0，编译时确定权重块宽度为 24 或 34 字节。共享专家始终使用 Q8_0。翻转 Q8_0 的符号位后，字节值为 q + 128，拼上高字节 0x64 得到精确的 FP16 值 q + 1152。减去 1152 再乘缩放系数，同时按输入面板的 0、2、1、3 顺序排列。移除每个 16 词元小块前的编译器屏障，保留每轮片上内存读写前后的工作组同步。

在 8060S 上使用 UD-Q4_K_XL 和 4421 词元检索题，对每层同一组实际路由和 SwiGLU 输出交替调用旧、新 Down，前后同步同一条流，预热一次后各取九次的中位数。[逐层记录](benchmarks/flash-next/perch-down.jsonl)中，4096 词元的 48 层中位数之和在原型和正式版分别下降 4.01% 和 3.73%。正式版从 359.065 降到 345.655 毫秒，44 层更快。325 词元尾批从 93.742 降到 91.389 毫秒，其中五层 Q8_0 合计增加 0.077 毫秒。

沿用上节整模配置，32694 词元旧、新、新、旧首词分别为 25.582、24.230、24.179、24.299 秒，四轮均命中三个编号。旧版两轮相差 1.283 秒，无法据此确定整模提速幅度。运行 `scripts/build-quant` 后，使用上节的 `TestFlashNextBatch` 命令验证两种格式的 FP32 输出与独立投影逐项相等。

FP32 输出的 Q8_0 Down 先读取第一组 64 列激活，在当前组写入 LDS 并同步后发出下一组读取，与当前组的 WMMA 重叠。读写两端都将词元下标与 8 列片段编号异或，使 Q8_0 面板无需补列。Q5_1 路由专家保留原读取顺序，同层的共享专家仍走 Q8_0 预取。权重格式、FP32 写回量和累加顺序不变。

[逐层计时](benchmarks/flash-next/perch-down-prefetch.jsonl)使用上述 4421 词元检索题，开启 FP16 路由初筛，关闭 MTP。用 `TestFlashNextLongKV` 的 320 条记录用例，在 `flashGrouped` 的配对投影之后对相同输入交替调用 `4987f11` 和新版的 `fn_down_7` 或 `fn_down_8`，每次前后同步，预热后各取 12 次的中位数。两次空前缀请求均找回全部编号。4096 行中间批跳过末层专家，47 层 Down 中位数之和分别从 302.50 降至 301.80 ms、302.93 降至 302.23 ms，均缩短 0.23%。其中四个 Q8_0 路由层合计缩短 1.40% 和 1.45%。325 行尾批执行全部 48 层，Down 合计两次均缩短 0.19%。这些计时只覆盖 Down，不能用于推算首词提速。

### Flash-Next 合并 Gate/Up 输入打包与共享门控

[flashGroupInput](../internal/compute/hip/flash_next_trunk.go) 对使用 FP32 共享门控权重的分组批次调用 [fn_input_gate](../internal/compute/hip/kernels/pair.ll)。每个波前处理一个词元，在同一次读取中按原顺序累加 FP32 门控分数，并将输入按 0、2、1、3 排列写成 FP16。2560 列和原有的 2048 列版本共用内核实现，列数在编译时确定。4096 词元时每层省去一次内核启动和 40 MiB 的输入读取。旧模块仍可分别计算门控和打包。

```bash
scripts/build-quant
PERCH_TEST_MTP=1 scripts/hip-go test -v -count=2 ./internal/compute/hip -run '^TestPairKernelInputGate$'
```

在 Radeon 8060S 上，48、96、325、1024、2049、4096 行的打包输入和门控值均与独立计算逐位一致。两条路径交替执行，每轮十次，预热后取十五轮中位数。4096 行的两次测试分别从 500.699、503.212 微秒降至 388.778、388.777 微秒。

在 4421 词元检索题上，对 [48 层实际输入](benchmarks/flash-next/perch-input-gate.jsonl) 分别切换 `disableInputReuse`，在 `flashGroupInput` 前后同步 HIP 流，每轮交替启动顺序，预热后各取九轮中位数。主批和尾批各 48 层全部更快。4096 行输入准备的中位数之和从 23.008 降到 18.143 毫秒，下降 21.14%。325 行尾批从 1.088 降到 0.823 毫秒，下降 24.37%。计时不含后续 Gate/Up 矩阵乘法。

沿用 262144 窗口、WMMA、TiledKV、FP16 KV、FP16 路由初筛、FP32 Down，关闭 MTP。32694 词元按分离、融合、融合、分离运行，首词依次为 22.900、23.919、24.251、24.784 秒，均返回三个正确编号。融合版均值慢 1.02%，运行顺序上的波动大于按八个批次估计的 39 毫秒局部收益，尚未测出整模加速。

### Flash-Next 长尾批的 GDN 与混合层打包

长提示的最后一批经常接近 4096 行，却因不足整块退回独立打包。现在 `flash_next.go` 的 `clearFlashPanelTail` 只清零末尾未填满的 16 行面板及其到图块边界的填充区，再由融合内核覆盖有效行。对未对齐批次，`flash_next_trunk.go` 从 512 行起融合 HC 残差与打包，2048 行起可使用紧凑注入。`dense_gdn.go` 从 2048 行起直接打包 GDN 输出，这组实验时 QKV 卷积仍要求 128 行对齐。`kernels/wmma.ll` 的 `flash_activate_pack` 在写入 FP16 面板前保留原有 FP32 激活舍入。

Radeon 8060S，Flash-Next UD-Q4_K_XL，262144 窗口，WMMA、TiledKV、FP16 KV、FP16 路由初筛与 FP32 复核、FP32 Down，关闭 MTP。先用 4421 词元预热，再对 32694 词元空前缀检索题按旧、新、新、旧交替运行。对照按 `ead78ce` 的条件限制 HC 和 GDN 输出打包分别为 64、128 行对齐，并分开执行激活和打包。

[四轮原始数据](benchmarks/flash-next/perch-gdn-hc-tail.jsonl) 中，`span47_us` 记录每批后 47 层耗时，首词时间覆盖全部 48 层。4022 行尾批两组分别节省 252 和 255 毫秒，均值从 3459 降到 3205 毫秒，下降 7.34%。首词均值从 25.658 降到 25.186 秒，下降 1.84%，四轮三个编号均正确。前七个整批波动较大，尚不能确认整批提速。

以下命令检查打包结果和递归状态，并按相同窗口跑短、长检索题。整模测试默认只记录每题的总耗时与输出，分批计时需在测试中围绕 `span(pos, res)` 单独采样。

```bash
scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
PERCH_TEST_MTP=1 scripts/hip-go test -count=2 -v ./internal/compute/hip -run '^TestFlashNext(ActivatePack|Projections|GDNFusion|ResidualPack)$'
PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 scripts/hip-go test -timeout=30m -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

### Flash-Next 尾批不足四行的 KV 块

262066 词元检索题的末批有 4018 行，最后一个四行块只写入两行。原路径在计算注意力前把整个前缀转回行布局。`flash_next_trunk.go` 的 `flashTileKV` 现在把物理转置范围向上取整到四行，查询长度不变。分块的 V 加载器会读整个块，缺失位置要与行布局一样补零。空间不足时仍用行布局。尾块不完整时在本批结束前恢复行布局，避免把转置开销留给第一步解码。

沿用上节配置，在 [256K 末批的 12 个注意力层](benchmarks/flash-next/perch-partial-kv.jsonl) 上，用相同的 Q、K、V、选块列表和独立的输出缓冲区交替运行两条路径。每次从已分块的 258048 行前缀开始，计入 FP16 存储、布局转换、稀疏注意力与恢复行布局，前后同步 HIP 流。对照实验的分块路径先恢复末块再恢复前缀，正式实现合并为一次恢复。预热一次后各取五轮中位数，逐层相加从 371.634 降到 339.591 毫秒，下降 8.62%，11 层更快。12 层输出逐项相等。该差值只覆盖末批的上述步骤，不能外推到整个 256K 请求。

```bash
PERCH_TEST_CONTEXT=1 PERCH_INDEX_BENCH=1 scripts/hip-go test -count=2 -v ./internal/compute/hip -run '^Test(SparseKVLayout|FlashNextSparseHeads)$'
PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 scripts/hip-go test -timeout=30m -v -count=1 ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^17070$'
```

### Flash-Next 的专家混合与下一层 HC 残差融合

Gufo 0.43.0（`b4ffa663`）在 `qwen4exp_engine/rocm/executor_layers.cpp` 延后专家加权求和，由 `kernels.hip.cpp` 的 `HcCombineMoeF16Kernel` 处理下一层残差。Perch 在 [flash_next_trunk.go](../internal/compute/hip/flash_next_trunk.go) 保留 Down 输出、路由权重和共享门分数，直到下一次 HC 更新。两种实现都在 [flash_pair.hip](../internal/compute/hip/kernels/flash_pair.hip)，沿用 Perch 的 WMMA 面板与归一化乘法顺序。

- 默认路径保留全部 FP32 输出。至少 2048 行且下一层使用紧凑 HC 时，`fn_combine_exact` 用 128 个线程把专家混合结果存入 10 KiB LDS，再由四个波各处理一路残差。保持原有的乘加舍入点和每线程 20 步平方和顺序。`TestFlashNextCombineExact` 逐位核对残差、逆 RMS 和 FP16 面板。
- `perch run flash-next -gufo-prefill` 对至少 96 行且使用配对投影的批次，按 Gufo 的精度分配保存十路 FP16 路由输出和一路 FP32 共享输出。每词元占 61440 字节，原 FP32 为 112640 字节。`fn_combine_moe` 用 256 个线程加权、恢复通道顺序并更新四路残差。没有紧凑 HC 时只更新残差。该选项与 `-half-output` 互斥，后者也会舍入共享专家。单词元解码和 MTP 验证不走这两种融合。

在 Radeon 8060S 上取 UD-Q4_K_XL 的第 0、2、4、16、24、46 层，每层固定 4096 行的路由、权重和 SwiGLU 输出，轮转执行原版、混合精度和 FP32 融合版。同步 HIP 流，预热一次再各取 13 次中位数。Down、专家混合、残差和归一化打包的六层中位数之和从 64.718 ms 降到 50.926 ms（混合精度，缩短 21.31%）和 62.329 ms（FP32，缩短 3.69%）。该计时不包含 Gate/Up。

[整模记录](benchmarks/flash-next/perch-gufo-prefill.jsonl) 使用 262144 窗口、WMMA、TiledKV、FP16 KV、FP16 路由初筛与 FP32 复核，关闭 MTP。每次清空前缀，首词从 `s.Next(true, ids)` 开始计时，不含模型加载。先用 4421 词元预热，再以 32694 词元按原版、混合、混合、原版交替。两次均值从 21.937 秒降到 21.194 秒，缩短 3.38%，全部命中。单独的长度测试中，混合版 131004 词元返回 `1530,7009,9620`，中间应为 `2858`。[Gufo 存档](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl) 同题返回 `6926` 作为中间编号。两者 262066 词元都命中三个编号。长题每档只有一个样本。

第二组同进程对照（`fp32_abba`）保持 FP32 Down，只交替关闭、开启、开启、关闭融合。32694 词元首词分别为 21.410、21.266、21.305、21.493 秒，均值缩短 0.77%，四次答案一致。两组对照各只有两次计时，基线不同，不宜跨组相减。FP32 融合版的 131004 词元首词为 89.475 秒，三个编号全对。复测默认版时去掉下面的 `PERCH_FLASH_NEXT_GUFO=1`。复现原版时在 `flashBatchExperts` 的 FP32 分支把 `deferMix` 设成 `false`，保持 `SetFlashNextGufo(false)`，其余配置不变。

```bash
scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestFlashNextCombine(Exact|Moe)$'
scripts/hip-go test -count=1 ./internal/model/qwen4 -run '^TestFlashNextBatch$'
PERCH_FLASH_NEXT_GUFO=1 PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 scripts/hip-go test -timeout=30m -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
```

### Flash-Next 的 Gate/Up 双缓冲

[gate_up::paired](../internal/compute/hip/kernels/flash_pair.hip) 沿用 256 线程、128 词元、64 对 Gate/Up 行。每个工作组交替使用两个 16 KiB 的 LDS 面板。写入第一个面板时，其他波可以继续读第二个面板。每个阶段提交后同步一次，最后复用 LDS 写入 SwiGLU 前再同步一次。40 个阶段连同输出重排从 81 次工作组同步降到 42 次。将词元下标与 8 个 FP16 元素组成的片段编号做异或，读写两侧用相同映射。输出暂存行宽从 66 改为 72 个 FP16，使各行按 16 字节对齐，每条向量存储写回 8 个 FP16。权重布局、解量化、WMMA 累加顺序和专家精度均保持不变。

Radeon 8060S，UD-Q4_K_XL。[两轮内核对照和整模检索记录](benchmarks/flash-next/perch-gate-double.jsonl) 中的内核测试用 `TestFlashNextBatch` 固定输入和第 0、2、4、16、24、46 层权重，关闭主机映射。在 `flashGrouped` 中复用同一份专家任务、路由和输入，轮转调用 `d89779b` 与候选内核，计时前后同步 HIP 流。先逐位比较整个 FP16 SwiGLU 输出，再各取 13 次中位数。4096 行六层中位数之和在两轮中分别从 55.587 降到 54.508 ms（缩短 1.94%）和从 55.088 降到 54.678 ms（缩短 0.74%）。2048 行分别缩短 2.27% 和 1.23%。

整模用 FP32 Down、FP16 KV、TiledKV 和 FP16 路由初筛加 FP32 复核，关闭 MTP。262144 窗口下先跑 4421 词元预热，再以 32694 词元按旧、新、新、旧交替，每次清空前缀。首词分别为 22.792、21.259、21.638、21.450 秒，全部命中。旧版两次相差 1.342 秒，超过新旧均值差，无法确认整模有稳定的 3% 提升。新版随后单跑 131004 词元，首词 88.524 秒，返回正确的三个编号。

```bash
scripts/build-quant
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
scripts/hip-go test -count=2 -v ./internal/model/qwen4 -run '^TestFlashNextBatch$'
PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 scripts/hip-go test -timeout=30m -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^(320|2250|8804)$'
```

### Flash-Next 的 Q8 宽矩阵投影

[wide_mm](../internal/compute/hip/kernels/wmma.ll) 从 `pack_q8` 取得符号位已翻转、按 a、c、b、d 排列的四个字节。`wide_unpack_q8` 用两条 AMD 字节置换指令把它们与 0x64 交织，直接生成两对 FP16 位模式。每个数恰好等于原始有符号值加 1152，减去 1152 后按原顺序乘以块尺度。Q8 路径允许编译器把下一块的加载和当前块的解码交错调度。LDS 的线程同步和两次 K16 矩阵乘加顺序均保留，FP16 和 K 量化路径保留原调度约束。

在 Radeon 8060S 上用 UD-Q4_K_XL 第 0、2、4 层权重与 `TestFlashNextBatch` 的固定输入，轮转原版和四个候选版本。每种配置预热一次，记录七次中位数，按层相加。[原版与采用版本的计时](benchmarks/flash-next/perch-wide-q8.jsonl) 中，`gdn_sync` 只在 `DenseGDN.run` 前后同步。2048 行从 29.817 降到 29.384 ms，4096 行从 57.764 降到 56.831 ms，分别缩短 1.45% 和 1.62%。在投影和递推阶段之间也同步的 `stage_sync` 测试中，降幅分别为 1.24% 和 0.86%。各版本的单层输出相同。

整模配置沿用上节。32694 词元按旧、新、新、旧交替，原版首词均值 21.205 秒，新版 21.264 秒，慢 0.28%，单次耗时交叠，无法确认整模提速。新版 131004 词元首词 87.848 秒，三个编号全部正确，此长度没有同进程对照。

`TestFlashNextWideQ8Codes` 逐列选择 Q8 权重矩阵中最后 129 列，覆盖全部 256 个字节值、最后一个 K32 块和只剩一个词元的尾块。宽矩阵与直接读取 Q8 的 WMMA 结果必须逐位一致，且与数学整数的绝对误差不超过 2⁻¹⁶。复测整模沿用上节命令，原版对应 `5817eae`。

```bash
scripts/build-quant
PERCH_TEST_MTP=1 PERCH_WIDE_DENSE=1 scripts/hip-go test -count=2 -v ./internal/compute/hip -run '^Test(WideDense|RecurrentPrefill|FlashNextWideQ8Codes|FlashNextGDNFusion|FlashNextProjections)$'
```

### Flash-Next 整模耗时与验证轮数

在 Radeon 8060S、UD-Q4_K_XL、`a4afef9` 上用临时 Go overlay 对 `TestFlashNextLongKV` 采样。开启 `PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1`，窗口 262144，WMMA、FP32 Down、FP16 KV、TiledKV，关闭 MTP。空前缀的 4421、32694、131004、262066 词元用例均通过三处检索。带采样的后两次首词分别为 89.319 和 183.496 秒，仅用于定位开销。

[分段数据](benchmarks/flash-next/perch-stage-profile.jsonl)以毫秒计。在 `flash_next_trunk.go` 两段执行流内按阶段记录 HIP 事件，已有输出同步后读取，累计各层同名阶段。每 16384 个历史词元采一次，另采尾批及部分单词元解码。按 `case=17070, n=4096` 过滤同一次 256K 请求，排除首批，按批次起始位置求算术平均。两组分别为 7 和 8 批。

| 每 4096 词元 | 16K 到 112K | 128K 到 240K |
|---|---:|---:|
| MoE 路由、Gate/Up、Down | 867.6 | 868.4 |
| GDN 全路径 | 708.2 | 705.6 |
| HC、残差和融合的专家归并 | 671.3 | 664.4 |
| 注意力输入和输出投影 | 141.2 | 140.3 |
| 索引投影及选块 | 121.8 | 222.4 |
| 旋转、KV、注意力及布局恢复 | 256.8 | 266.1 |
| 事件区间外 | 34.7 | 34.0 |
| 单批 step | 2801.5 | 2901.2 |

`step` 是会话墙钟时间，差额含嵌入、PLE、提交与同步等。HC 计入 `combine` 和 `final`，避免重复统计。解码还需加上单独计时的 `output`。两段均值相差 99.7 ms，其中索引增加 100.6 ms，其余阶段互有抵消。后续用[同一组查询和池化键回放选块](learn_66.md)，减少确定入选块的 FP32 读写。接近 128K 时，四个采样层的选块耗时中位数之和下降 12.0%。

[整模复测](benchmarks/flash-next/perch-index-masks.jsonl)沿用上述窗口和精度，去掉分段事件。加载一次模型，先用 4421 词元预热，再对 131004 词元的独立冷提示依次使用 `cc807cc` 和新版的四个初筛、复核及收集内核。首词从 86.019 降至 85.641 秒，单次差 0.44%，不足以判断稳定收益。新版 262066 词元首词 176.639 秒，1483.63 tok/s，无同进程旧版对照。三次均答对三个编号。设置 `PERCH_FLASH_NEXT_DIR` 指向 UD-Q4_K_XL 权重后，用 `PERCH_FLASH_NEXT_ROUTER_F16=1 PERCH_FLASH_NEXT_SCALE=1 scripts/hip-go test -timeout=20m -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$'` 可测当前版本的两个长度，默认不包含预热和跨版本切换。

按[无插桩 Perch](benchmarks/flash-next/perch-wide-q8.jsonl) 与 [Gufo 0.43.0 存档](benchmarks/flash-next/gufo-0.43.0-long-off.jsonl) 的 128K 首词 87.848 和 75.662 秒估算，每批需省约 381 ms。两者分别为会话内部和服务客户端计时，窗口不同，Gufo 该次中间编号错误，只作量级参考。前段 Gate/Up 平均 443.8 ms，即使耗时下降一成，整批也只省约 1.6%。可同时考察以下两处。

- `flash_next_trunk.go` 和 `flash_next.go` 的 FP32 Down 与 HC。每层 4096 × 11 × 2560 个 FP32 分项占 440 MiB，48 层写回再读的逻辑数据量为 41.25 GiB，实际显存流量尚未测量。优先评估分块归并及延迟残差与注入融合，保留 FP32 精度。
- `dense_gdn.go` 的 QKV、Z、输出投影及相邻操作，连同注意力投影约 608 ms，已包含在表内。递推本身约 170 ms。应同时评估跨层型共用的宽矩阵路径及投影与打包融合。

[解码轮数](benchmarks/flash-next/perch-mtp-cycles.jsonl)来自同题 Gufo 服务记录和 Perch 的 `TestFlashNextPrediction`。用共享 Q8_0 预测层，36 词元提示，生成 256 个词元。Perch 窗口 293，计首词后的 255 个词元，AR 为 24.60 tok/s。临时将 `flash_next_mtp.go` 中继续预测的置信度阈值依次设为 0.90、0.75、0.50、0、0.75、0.90，深度固定 3。每轮均校验输出与本机 AR 一致，强制各前缀回退和窗口末端测试通过。候选和接受计数包括最后一轮截断前的结果。

| 配置 | 接受 / 提出 | 验证轮数 | 每轮平均耗时 ms | tok/s |
|---|---:|---:|---:|---:|
| Perch 0.90 | 146 / 199 | 110 | 60.34、54.11 | 38.42、42.84 |
| Perch 0.75 | 151 / 220 | 105 | 59.41、56.78 | 40.88、42.77 |
| Perch 0.50 | 159 / 248 | 97 | 62.38 | 42.14 |
| Perch 0 | 159 / 291 | 97 | 67.01 | 39.23 |
| Gufo 0.43.0 | 189 / 275 | 67 | 61.39 | 62.24 |

`by_rows` 按验证宽度汇总预测、主干、目标头与回退的主机计时，单位微秒，回退含异步提交。默认两次主干约占 84% 和 83%。Gufo 窗口 32768，按服务端 decode_ms 和 draft_rounds 计算，未验证跨引擎输出一致。Gufo 每轮平均提出 4.10 个候选，超过 Perch 上限 3。默认 Perch 接受比例更高，却平均只接受 1.33 个，Gufo 为 2.82 个。阈值降到零又比 0.50 多提 43 个，接受数不变。单题测速有波动，不能直接选定阈值。

### Flash-Next 八行验证和按命中情况调整预测深度

[预测器](../internal/model/qwen4/flash_next_mtp.go)支持 `-mtp -mtp-depth 1` 到 `7`，数字限制每轮候选数，置信度阈值仍为 0.90。默认上限为 3。传入 `-mtp-depth 0` 时从 3 开始，连续两轮达到上限且全部接受才增加 2，最多 7。置信度提前结束且全部接受时打断连胜，遇到拒绝或新请求恢复到 3。该策略只用接受历史，尚未实现 Gufo 的分深度成本估算。

[主干](../internal/compute/hip/flash_next_trunk.go)验证一行已确认输入和最多七个候选。[卷积内核](../internal/compute/hip/kernels/gdn27.ll)原先与递推共享检查点布局，主状态保存最后一行。旧版首次超过四行时，每个 GDN 从三个槽扩到七个，36 层增加约 449 MiB。下文的重放方案已移除这次扩容。拒绝时恢复对应前缀的递推和卷积状态、PLE 历史及前两枚词元，重写被拒绝位置的 KV。输出端把全部验证行的 `output_hc` 合并到一次 [FlashNextMix](../internal/compute/hip/flash_next.go)，主干始终用完整词表确认。

同一矩阵题的 Perch 普通解码和 Gufo 存档从第 57 个字符开始分歧，不能把两者轮数差距全归因于预测策略。临时在同一进程中复测 Gufo 单会话使用的 0.75 阈值和 7 候选上限，验证 95 轮，两次 39.33、40.54 tok/s。前后两次默认配置验证 110 轮，41.34、43.03 tok/s。减少验证次数仍需抵消更宽批次和额外预测的成本。

[三题对照](benchmarks/flash-next/perch-mtp-depth.jsonl)在同一进程内每题重新预填充，逐词校验 256 个词元。临时测试依次使用原逐行混合的深度 3、批量混合的深度 3、自适应、深度 7，再逆序返回。固定 7 只测一次，其余 MTP 配置列出两次均值。计时不含首词，测试前已强制覆盖全部接受前缀，故不含首次扩容开销。最后一轮候选计数包括截断部分。单位为 tok/s。

| 任务 | 普通解码 | 逐行 3 | 批量 3 | 自适应 | 批量 7 |
|---|---:|---:|---:|---:|---:|
| 矩阵题 | 24.59 | 42.40 | 43.00 | 42.84 | 41.62 |
| 数字序列 | 25.21 | 59.75 | 59.89 | 69.35 | 70.12 |
| 小说 | 24.99 | 37.59 | 38.33 | 37.94 | 36.65 |

数字序列自适应两次为 69.32、69.37 tok/s，验证从 64 轮降到 34 轮，比批量深度 3 提速 15.8%。矩阵题和小说分别仍需 110 和 127 轮，不足以支持全局更改默认深度。输出混合在两次独立微基准中均逐位一致，4 行从 283～288 µs 降至 78～81 µs，8 行从约 582 µs 降至 106～108 µs。每次交替执行两个路径，预热后取九组中位数，每组 16 次。整模收益小于单项收益。

可用 `PERCH_FLASH_NEXT_PREDICT_PROMPT` 替换默认矩阵题，另两题原文如下。

- 从 1 开始依次列出到 300 的所有整数，每行一个数字，不要解释。
- 写一篇关于江南雨夜的短篇小说，约一千字，要求有明确的故事转折。

复测前执行 `scripts/build-quant` 并沿用前文的模型路径。以下测试覆盖从 2 到 8 行的每种接受前缀、拒绝后继续生成、窗口末端，以及相对普通解码的逐词一致性。将 `PERCH_FLASH_NEXT_PREDICT_LONG=1` 加到整模命令可测试跨批的 FP16 KV。

```bash
PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextVerifyMixer$'
PERCH_FLASH_NEXT_PREDICT=1 scripts/hip-go test -count=1 -v -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
```

#### Flash-Next 在验证前复用已确认文本

[预测器](../internal/model/qwen4/flash_next_mtp.go)在本轮能容纳至少三个候选时，先用[数字序列](../internal/model/qwen4/sequence.go)检查当前回答里的等差字段，再用 [Gufo 0.43 匹配策略](../internal/model/qwen4/gufo.go)从提示或已确认回答中找续文。命中时只为已确认输入补齐预测层 KV，省去逐个生成候选和预测层输出投影。主干照常用完整词表验证，只把确认结果写入历史。新请求清空匹配索引。固定深度 3 和自适应深度均可使用，默认值保持 3。

[逐轮数据](benchmarks/flash-next/perch-mtp-lookup.jsonl)使用 Radeon 8060S、UD-Q4_K_XL、共享 Q8_0 MTP、FP32 KV、4096 词元窗口和自适应深度。沿用上面的整模测试，临时在 `continuation` 入口返回 nil 作为对照。每题每种配置都重新预填充，比较普通解码的前 256 个词元，计时仅含首词之后的 255 个词元。最后一轮计数含超出截断位置的候选。日志题用以下 Python 表达式构造，再交给 `UserPrompt`。

```python
"请原样抄写下面的日志，不要增加解释。\n" + "2026-06-21 13:05:30 [INFO] worker-3 request finished successfully in 12ms.\n" * 16
```

首组四题按关、开、开、关交替。矩阵题和小说均未命中，验证轮数仍为 110 和 127。数字序列对照两次为 52.56 和 63.74 tok/s，波动较大。另起进程对两道命中题按关、开、关、开、开、关复测，下表取复测各三次的中位数。

| 任务 | 关闭 tok/s | 开启 tok/s | 提升 | 主干验证轮数 | 匹配候选接受数 |
|---|---:|---:|---:|---:|---:|
| 数字序列 | 68.46 | 81.77 | 19.4% | 34 → 34 | 220 / 220 |
| 日志复写 | 65.42 | 79.73 | 21.9% | 37 → 34 | 215 / 215 |

两题每次都有 32 轮省去逐词草稿计算。数字序列主干工作量基本不变，日志复写还少了三轮验证。四题都通过逐词比对。[真机测试](../internal/model/qwen4/flash_next_hip_test.go)另向匹配历史注入错误续文，检查拒绝、切回神经预测和新请求重置。

对照 Gufo 的 `qwen4exp_engine/engine.cpp`，`AppendDraft` 后还会尝试 `AppendLookup`。Perch 的 `extendDraft` 现把刚预测的词元也用于匹配，但索引只包含已确认的历史。命中后省去余下的神经预测，即使最后一次预测的置信度低于 0.90 也可续写。主干验证后，仅用复制段中实际接受的词元数更新匹配位置。手动深度限制整条候选链，自适应模式允许复制和数字续写直接用满七个候选，神经预测仍从上限三开始。

[同机逐轮结果](benchmarks/flash-next/perch-mtp-extend.jsonl)沿用上面的硬件、权重、窗口和计时方法。对照为 `fb5f4f6`，每题先用旧版深度 7 预热，再在同一进程按记录顺序切换，每种配置取三次中位数。复测时用 `TestFlashNextPrediction`，窗口设为 4096，比较深度 3 和 0。每次均验证普通解码的前 256 个词元。神经调用只计 `forecast(false)`，不含补齐 KV。代码改写题用以下 Python 表达式生成。

```python
"Replace every call to fetch_record with load_record. Return the updated Python code only.\n\n" + "".join(
    f'def get_{x}(key, timeout=10):\n    return fetch_record(key, timeout=timeout, table="{x}", retry=True)\n\n'
    for x in "users orders items invoices products payments addresses customers accounts events tasks jobs".split()
)
```

| 任务 | 深度 | 旧版 → 新版 tok/s | 主干轮数 | 神经调用 |
|---|---|---:|---:|---:|
| 代码改写 | 3 | 60.57 → 61.80 | 70 → 70 | 66 → 31 |
| 代码改写 | 自适应 | 59.93 → 61.60 | 59 → 45 | 75 → 42 |
| 日志复写 | 3 | 70.78 → 70.48 | 64 → 65 | 9 → 5 |
| 日志复写 | 自适应 | 85.29 → 85.82 | 34 → 34 | 10 → 4 |
| 合并区间 | 3 | 57.59 → 57.42 | 73 → 73 | 200 → 200 |
| 合并区间 | 自适应 | 55.40 → 55.73 | 68 → 68 | 225 → 225 |

代码改写的自适应吞吐提高 2.8%。按 255 个计时词元折算，平均每轮由 72.1 ms 增到 92.0 ms，抵消了减少 14 轮验证的大部分收益。日志复写在深度 3 下多验证一轮，吞吐下降 0.4%。合并区间题没有命中，验证轮数与神经调用数都不变。

#### Flash-Next 草稿词表覆盖与主干验证成本

同一张 Radeon 8060S，UD-Q4_K_XL、共享 Q8_0 MTP、FP32 KV，窗口 4096，深度 3，阈值 0.90。每题重新预填充，逐词对照普通解码的前 256 个词元，计时不含首词。两组测试分别在同一进程中交替运行，保留全部轮次。补充的英文题和代码题如下。

- Explain how a CPU cache works, with a detailed example of cache locality in an array.
- Write a Python function to merge overlapping intervals and explain its time complexity. Include unit tests.

对照沿用 [DraftToken](../internal/compute/hip/packed.go) 的 131072 行前缀。实验在锚点位于 `[0,32768)` 或 `[94208,131072)` 时只投影这两段，连续写入同一分数缓冲区，联合计算最大值和置信度，按段映射回原 ID。其余锚点沿用对照。每次命中少读 61440 行 Q8_0，按每行 2720 字节计共 159.375 MiB。第二组另从提示及已确认输出的最后 256 个词元中取出两段之间的 ID，去重后通过指针表补算。主干一直使用完整词表。

| 任务 | [静态分段](benchmarks/flash-next/perch-mtp-bands.jsonl) 对照 → 实验 tok/s | [补近期词](benchmarks/flash-next/perch-mtp-recent.jsonl) 对照 → 实验 tok/s | 验证轮数（对照 / 分段 / 补近期词） |
|---|---:|---:|---:|
| 矩阵题 | 42.34 → 42.04 | 42.56 → 41.91 | 110 / 114 / 112 |
| 英文题 | 41.70 → 42.36 | 43.84 → 44.04 | 102 / 104 / 104 |
| Python 代码 | 54.29 → 50.41 | 55.21 → 52.20 | 73 / 82 / 79 |
| 小说 | 37.95 → 38.76 | 38.04 → 38.08 | 127 / 127 / 127 |

第一组按对照、实验、对照、实验、实验、对照执行，取三次中位数。第二组按实验、对照、对照、实验执行，取两次均值。代码题每轮少读的草稿权重不足以抵消额外主干验证，补近期词后仍慢 5.4%。保留原词表策略。后续比较草稿压缩时应同时检查代码题的验证轮数和完整解码耗时。

[原草稿前缀的代码题深度对照](benchmarks/flash-next/perch-mtp-code-depth.jsonl)按 3、0、7、0、3、7、7、3、0 交替执行。三次中位数依次为 55.36、52.58、52.83 tok/s。深度 7 把 73 轮降为 52 轮，单轮均耗时从 63.1 ms 增至 92.8 ms。按 52 轮计，若要超过深度 3，每轮需低于 88.6 ms。这里用 255 除以解码速度再除以轮数，末轮多出的输出不计入吞吐。可把代码题赋给上文的 `PERCH_FLASH_NEXT_PREDICT_PROMPT`，在 `TestFlashNextPrediction` 中将窗口设为 4096 并按上述顺序替换深度列表复测。

#### Flash-Next 验证时保留起点，拒绝后重放递推

[主干](../internal/compute/hip/flash_next_trunk.go)对每个 GDN 保留验证前的 FP32 矩阵。[flash_delta_to](../internal/compute/hip/kernels/gdn27.ll)沿用 [delta_body](../internal/compute/hip/kernels/delta.ll) 的运算顺序，把最后一行的状态写到另一块矩阵。全部接受时直接沿用结果。发生拒绝时，[GDN](../internal/compute/hip/dense_gdn.go) 已经保留卷积归一化后的 QKV 和门控系数，重放保留行的递推即可，无需重做投影、路由和专家计算。卷积窗口直接与相应的历史槽交换地址。两块矩阵和各个窗口可以独立轮换，释放仍按原始分配地址处理。

下表为 36 层验证额外分配量，按 FP32 元素数计算，不含主状态、KV 或分配器开销。旧版每个槽有 786432 个矩阵元素和 30720 个卷积历史元素。新版每层有一块备用矩阵、七份卷积窗口和八行各 10336 个元素的重放输入。首次验证后不再随深度扩容。

| 最大验证宽度 | 原快照 | 重放 | 节省 |
|---|---:|---:|---:|
| 2～4 行 | 336.66 MiB | 148.89 MiB | 187.77 MiB |
| 5～8 行 | 785.53 MiB | 148.89 MiB | 636.64 MiB |

每次八行验证省去 36 × 7 份矩阵快照写入，共 756 MiB 逻辑写入。拒绝时要重新读取起点矩阵并更新状态。实际带宽收益取决于拒绝频率和保留长度。

[同进程对照](benchmarks/flash-next/perch-gdn-replay.jsonl)使用 Radeon 8060S、UD-Q4_K_XL、共享 Q8_0 MTP、4096 窗口和 FP32 KV。矩阵题和 Python 代码题各自重置并预填充，逐词校验 256 个输出。计时为首词之后的 255 个词元。测试版在重置时切换旧快照与重放，顺序为旧 3、新 3、旧 7、新 7，再反向执行，重放产生的废弃输出临时写入 `p.y`，提交版改用 `p.scratch`。

| 任务和深度 | 快照两轮 tok/s | 重放两轮 tok/s | 主干验证次数 |
|---|---:|---:|---:|
| 矩阵 3 | 41.44 / 42.64 | 41.60 / 43.69 | 110 |
| 矩阵 7 | 28.20 / 41.31 | 38.32 / 42.32 | 102 |
| 代码 3 | 54.21 / 55.19 | 56.62 / 56.70 | 73 |
| 代码 7 | 52.12 / 52.20 | 54.75 / 54.40 | 52 |

矩阵题深度 7 的旧版第一轮包含首次扩容，单次低值不能用于估算稳态收益。代码题两次均值在深度 3 和 7 分别提升 3.6% 和 4.6%。这两题仍以深度 3 较快。

重新执行 `scripts/build-quant`。运行上文整模预测测试，另用下列命令检查连续批次在全部 35 种宽度及保留长度组合下的输出、矩阵和卷积窗口。参考路径保存每个前缀，矩阵和窗口按 FP32 位模式逐项比较。

```bash
PERCH_TEST_MTP=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestFlashNextGDNReplay$'
```

#### Flash-Next 短批 Q8 投影固定输入宽度

[调度](../internal/compute/hip/prefill.go)对 2～8 行、输入连续的 2560 和 6144 列 Q8_0 投影选择[专用入口](../internal/compute/hip/kernels/quant.ll)。每个波前仍处理四个输出行，权重行分别为 2720 和 6528 字节。编译时固定输入步长和循环次数，沿用通用内核的加载、FP32 累加与归约顺序。无需重排权重。带填充的输入或缺少专用入口的旧模块继续使用原内核。

在 `TestFlashNextBatch` 中用不同输入，单块验证路径交替切换通用与专用入口，预热后各取 15 次中位数。下表包括混合投影、GDN 或注意力和专家层，单位为微秒。2～8 行整块输出与原版逐项相同。

| 块号 | 4 行原版 → 新版 | 8 行原版 → 新版 |
|---|---:|---:|
| 1 | 1180 → 1148 | 1991 → 1780 |
| 3 | 1117 → 1098 | 1908 → 1733 |
| 5 | 1179 → 1142 | 2008 → 1802 |
| 16 | 1109 → 1077 | 1956 → 1739 |

[整模逐轮记录](benchmarks/flash-next/perch-mtp-q8-width.jsonl)沿用上节的 Radeon 8060S、UD-Q4_K_XL、共享 Q8_0 MTP、FP32 KV 和 4096 窗口。每题在同一进程用深度 7 分别预热两版，随后按记录的顺序交替运行。每次重置并预填充，核对全部 256 个词元，取首词后 255 个词元的三次吞吐中位数。

| 任务 | 深度 | 原版 tok/s | 新版 tok/s | 变化 | 主干验证轮数 |
|---|---:|---:|---:|---:|---:|
| 矩阵 | 3 | 44.69 | 45.02 | +0.74% | 110 |
| 矩阵 | 7 | 43.41 | 44.85 | +3.32% | 102 |
| Python | 3 | 57.84 | 59.32 | +2.56% | 73 |
| Python | 7 | 56.73 | 61.72 | +8.80% | 52 |

相同任务与深度的验证轮数、候选数、接受数均未变化。Python 深度 7 每轮平均验证 5.92 行，按吞吐折算每轮由 86.4 ms 降至 79.5 ms，已快于深度 3 的整段解码。矩阵深度 7 平均只有 3.29 行，深度 3 仍略快。

复测时在 `dfafe1c` 和本版分别执行 `scripts/build-quant`，沿用前文的 `TestFlashNextPrediction` 两题，将窗口设为 4096，比较深度 3 和 7。下列测试直接对照原向量内核，覆盖连续和带填充的输入。

```bash
PERCH_VERIFY_Q8=1 scripts/hip-go test -count=1 -v ./internal/compute/hip -run '^TestVerifyQ8$'
```

### Flash-Next 长提示中间批次只更新末层历史

[FlashNextSession.Next](../internal/model/qwen4/flash_next_session.go) 逐批消耗提示，最后一批的最后一行才送入输出头。关闭 MTP 时，中间批次第 47 层的注意力输出和专家输出都不会被后续批次读取。开启 MTP 时，预测层的移位输入需要每一行主干隐藏状态，因此主干照常计算，只在[预测层](../internal/model/qwen4/flash_next_mtp.go)不产生候选的中间批次启用相同处理。单批提示、最后一批和候选验证保留完整路径。

[HIP 主干](../internal/compute/hip/flash_next_trunk.go) 只在执行段以注意力层结束且请求仅写历史时提前返回。输入混合仍会消费上一层待归并的专家输出。索引器保留键投影、池化及解码布局，省掉查询和选块。注意力保留 K、V 投影，[flash_next_keys](../internal/compute/hip/kernels/attention.ll) 复用两头的归一化和旋转，按原精度写入 KV。下一次正常注意力按需转换 KV 布局。缺少新内核时继续执行完整路径。

[实测数据](benchmarks/flash-next/perch-history-only.jsonl)来自 Radeon 8060S 上的 UD-Q4_K_XL。第 47 层用两份独立缓存各写入两个 4096 行批次，随后比较 129 行尾批和单词元解码，输出全部相等。预热后五次交替计时，第二批的中位数在 FP32 KV 下从 84.25 ms 降到 6.49 ms，在 FP16 KV 下从 70.79 ms 降到 6.54 ms。这个收益每个中间批次只发生一次。另用 4656 词元跨批提示测试 MTP，深度 1、3、5、7 和自适应均与普通解码的 256 词元一致。

复测使用前文的主干及 MTP 权重路径。整模测试使用 262144 窗口，空前缀，FP16 KV，FP16 路由初筛及 FP32 复核，FP32 Down，关闭 MTP。4421 词元预热后按完整、仅写历史、仅写历史、完整的顺序执行 32694 词元检索，最后测试 131004 词元。

```bash
scripts/build-quant
scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashNextHistoryOnly$'
PERCH_FLASH_NEXT_SCALE=history PERCH_FLASH_NEXT_ROUTER_F16=1 scripts/hip-go test -count=1 -v -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextLongKV$'
PERCH_FLASH_NEXT_PREDICT=1 PERCH_FLASH_NEXT_PREDICT_LONG=1 scripts/hip-go test -count=1 -v -timeout=15m ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
```

两次独立启动的 32K 首词均值分别从 21.755 降到 21.553 秒、从 22.498 降到 21.503 秒。合计每种路径各四个样本，均值从 22.127 降到 21.528 秒，缩短 2.71%，中位数缩短 2.37%。两组降幅分别为 0.93% 和 4.42%，存在明显波动。第一组用临时测试切换同一个执行段，第二组使用上述 `history` 入口，测试名过滤为 `^TestFlashNextLongKV$/^(320|2250)$`。第一组的优化版 128K 单次首词 86.941 秒，1506.81 tok/s，没有同进程旧版对照。所有请求均找回三个编号。

### Flash-Next 直读 Q8_0 预填充与单次 HIP Graph 解码

本轮在 Radeon 8060S（gfx1151、UD-Q4_K_XL 主干 + 共享 Q8_0 MTP）上同时优化了长上下文预填充、单词元 AR 解码与 MTP 预测验证。

#### 预填充：直读 Q8_0 FP16 WMMA、融合 GDN 递归与 FP16 残差流

- **直读 Q8_0 投影与融合卷积**（[flash_w8a8.hip](../internal/compute/hip/kernels/flash_w8a8.hip)、[flash_w8a8.go](../internal/compute/hip/flash_w8a8.go)、[dense_gdn.go](../internal/compute/hip/dense_gdn.go)）：`fn_f16_q8_256x128` / `fn_f16_q8_128x128` 与 `fn_f16_q8_qkv_conv` 直接消费原始 GGML Q8_0 权重和平铺带步长填充（`+64` halves 避免 4096B 缓存组冲突）的 FP16 激活，省去 `packQ8` 与面板打包。`fn_conv_boundary32` 仅完成各 32 词元块的 3 行边界卷积，末 3 行原始 QKV 历史延迟到下一个启动 `fn_gdn_prefill_f16` 中保存，消除批边界并发读写竞态。
- **三窗预取 GDN 融合递归**（`fn_gdn_prefill_f16`）：将 GDN 门控、Q/K 归一化、3 窗前瞻递推、Head RMSNorm 与 `sigmoid(z)` 融为单核，直接输出供 `w.Out` 使用的填充 FP16 激活（4096 行 36 层从 177.4 ms 降至 116.2 ms）。
- **FP16 残差流与 256×128 HC Down**（`fn_res_bf16_q8t`、`fn_combine_moe_bf16_q8t`、`fn_f16_q8_hc_down`、`fn_hc_up_bf16`、[flash_next_trunk.go](../internal/compute/hip/flash_next_trunk.go)）：在 `makeFlashSpan` 内将 4 路残差以截断 FP16 维护（每 4096 行批次 96 次 HC 残差流量减半），并融合 MoE 归并、RMSNorm 与 4 路注入点积；`fn_f16_q8_hc_down` 采用 `256×128` 寄存器权重分块（仅 2 趟读取 `normF16`）。配套 `fn_jobs128` 生成 128 行专家任务以匹配 `flash_pair.hip` 的配对分块。`TestFlashNextBatch` 全层全尺寸通过（`relL2 = 2.8e-5 .. 7.0e-5 < 1e-4`）。

长上下文冷启动检索（262144 窗口，FP16 KV + TiledKV + FP16 路由初筛，关闭 MTP；Gufo 0.43.0 参考同前文存档）：

| 长度（词元） | 配置 | Perch 旧版 | Perch 新版 | Gufo 0.43.0 | 吞吐（tok/s） | 检索结果 |
|---:|---|---:|---:|---:|---:|---|
| 32694（32K） | `GUFO=1` | 21.194 s | **18.235 s** | 18.256 s | **1792.96** vs 1790.86 | 3/3 |
| 131004（128K） | `GUFO=1` | 88.524 s | **75.360 s** | 75.662 s | **1738.37** vs 1731.43 | 2/3（`7009` vs `6926`） |
| 131004（128K） | `GUFO=0` | 86.941 s | **78.430 s** | 75.662 s | 1670.33 | 2/3（`6009`） |

#### 解码与 MTP：Q8_1 `dp4a` 内核套件、单次 HIP Graph 与 2-bit 草稿草图

- **逐位一致的 Q8_1 `dp4a` 解码/验证内核**（[flash_decode.hip](../internal/compute/hip/kernels/flash_decode.hip)、[flash_decode.go](../internal/compute/hip/flash_decode.go)）：
  - `allocFlashBlocks` 一次性将路由权重（512×2560×48 层）和 GDN `alpha`/`beta`（48×2560×36 层）收窄为 FP16，每词元减少 144 MB 权重读取。
  - `fn_hc_fused_1`（80 块合作单核融合 MoE 归并 + 残差 + RMSNorm + 注入 + Down + Up + Mix）、`fn_route_fused_1`（37 VGPR，4 波寄存器 top-10 并按专家编号升序排序）、`fn_gdn_banked_1`（融合 `alpha`/`beta`、卷积、秩-1 状态链更新与 Head Norm+Q8）、`fn_rot_store_kv_ind` 与 `fn_merge_attn_q8`、`fn_ple_gate_2560`（640 线程 FP32，208 us → 8 us）。
  - `K=2560` 的 `fn_q8_dual_vec_1` / `fn_q8_triple_vec_1` 使用 1 行/波 5 步突发（2 次内存突发完成 80 块，36 VGPR）；`Out` 与融合 `fn_lm_head_argmax`（16 行/工作组、`uint64` 保序 `atomicMax`，跳过 993 KiB logits 往返与独立 argmax，62 VGPR）在 `n=1..8` 之间严格逐位一致。
- **单次启动 HIP Graph 与 GPU 草稿路径**（[flash_graph.go](../internal/compute/hip/flash_graph.go)、[flash_draft.go](../internal/compute/hip/flash_draft.go)）：`n=1` 稳态解码通过单次 `hipGraphLaunch` 回放全部 48 层 + PLE + `output_hc` + `fn_lm_head_argmax`；MTP 验证使用秩-1 GDN 状态链实现零重算回滚，草稿头采用 2-bit 草图初筛 + 精确 Q8_0 复核（仅用于草稿，主干保留完整精确 `lm_head`）。

实测汇总（Radeon 8060S，UD-Q4_K_XL + 共享 Q8_0 MTP，注：测试期间后台常驻服务占用约 15 GiB 统一内存）：

| 场景 | Perch 旧版 | Perch 新版 | Gufo 0.43.0 | 校验 |
|---|---:|---:|---:|---|
| 稳态 AR（`TestFlashGraphBench` steady64） | 29.69 tok/s（33.69 ms） | **32.05 tok/s（31.20 ms）** | 32.23 tok/s（31.03 ms） | 逐词一致 |
| 矩阵中文 MTP `→256`（depth=7 / 自适应） | 44.85 tok/s | **54.41 / 52.56 tok/s（+21.3%）** | — | 强制回滚 + 256 词一致 |
| Python 区间合并 MTP `→256`（depth=7） | 61.72 tok/s | **81.12 tok/s（+31.4%）** | 82.11 tok/s | 强制回滚 + 256 词一致 |

复现命令：

```bash
./scripts/build-quant
export LD_LIBRARY_PATH="$HOME/.cache/perch/hip/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export PERCH_FLASH_NEXT_DIR="$HOME/gufo/models/flash-next/UD-Q4_K_XL"
export PERCH_FLASH_NEXT_MTP="$HOME/gufo/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"

# 单元与精度回归
go test -tags hip -count=1 -v ./internal/compute/hip -run '^(TestFlashW8A8Unit|TestFlashW8A8Bench4096)$'
go test -tags hip -count=1 -v ./internal/model/qwen4 -run '^(TestFlashDecodeQ8|TestFlashDecodeVerifyDiff|TestFlashNextBatch|TestFlashSketchUnit)$'

# AR 稳态与 MTP 预测（矩阵中文 & Python 区间合并）
go test -tags hip -count=1 -v ./internal/model/qwen4 -run '^TestFlashGraphBench$'
PERCH_FLASH_NEXT_PREDICT=1 go test -tags hip -count=1 -timeout 15m -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
PERCH_FLASH_NEXT_PREDICT=1 PERCH_FLASH_NEXT_PREDICT_PROMPT="Write a Python function to merge overlapping intervals and explain its time complexity. Include unit tests." \
  go test -tags hip -count=1 -timeout 15m -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'

# 长上下文 4K / 32K / 128K 预填充
PERCH_FLASH_NEXT_SCALE=1 PERCH_FLASH_NEXT_32K=1 PERCH_FLASH_NEXT_GUFO=1 PERCH_FLASH_NEXT_ROUTER_F16=1 \
  go test -tags hip -count=1 -timeout 15m -v ./internal/model/qwen4 -run '^TestFlashNextLongKV$/^(320|2250|8804)$'
```

#### Flash-Next 长短请求交替时的回滚与验证成本

长请求超过 2048 个位置后，大窗口会话会切换到分段验证。[分段回滚](../internal/compute/hip/flash_next_trunk.go)交换 GDN 卷积历史与快照的地址，完整接受也可能交换递归状态地址。下一次短请求仍会使用首次捕获的内核参数和首次验证时上传的回滚目标表。若地址已经交换，拒绝候选时就可能把历史写入错误的槽。

[resetGDN](../internal/compute/hip/flash_graph.go) 在新提示开始时恢复原始地址，并将换出的缓冲区放回对应的空位。另将[草稿嵌入](../internal/compute/hip/flash_draft.go)与主干输入分开，避免只更新草稿 KV 时异步读取被后续验证覆盖。下面两个生成题均未触发历史复制。32K 窗口中交替输入矩阵题、4421 词元的编号检索和 Go 题，修复后 7 组的输出文本均与独立逐词解码相同。

[逐轮计时](benchmarks/flash-next/perch-mtp-verify.jsonl)使用上述 8060S 和同一组权重，预热后每档三轮取中位数。固定生成 256 词元，计时从首词之后开始。在 [StepMTP](../internal/model/qwen4/flash_next_mtp.go) 入口、调用 verifyPrediction 前后读取主机时钟，分别累计候选构造和主干验证（含回滚）。最后一次调用返回的额外词元计入接受数，吞吐只算实际使用的 255 个词元。

| 提示 | 深度上限 | 接受 / 提议 | 验证轮数 | 草稿 ms | 验证 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 矩阵分块 | 3 | 146 / 235 | 110 | 296 | 4595 | 52.13 |
| 矩阵分块 | 7 | 163 / 294 | 95 | 365 | 4295 | 54.70 |
| Go LRU | 3 | 177 / 206 | 78 | 244 | 3450 | 68.95 |
| Go LRU | 7 | 204 / 260 | 51 | 308 | 2699 | 84.77 |

Go 题加深草稿后，接受率从 85.9% 降至 78.5%，但每轮平均确认的词元更多，少跑了 27 轮主干。主干验证仍占两组解码用时的约九成。这两道题上深度 7 都更快。[Flash-Next 命令行](../cmd/perch/flash_next_hip.go) 默认开启 MTP，深度上限为 7。其他文本可用 `-mtp-depth 3` 或 `-mtp-depth 0` 对照固定深度和自适应深度。

沿用上面的权重环境变量。[预测测试](../internal/model/qwen4/flash_next_hip_test.go) 在图验证之后强制走一次分段拒绝，再重置并逐词核对不同深度。第一条命令无需权重，后两条复测回滚、接受数和吞吐。

```bash
scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestFlashResetGDN$'
export PERCH_FLASH_NEXT_PREDICT=1
scripts/hip-go test -count=1 -timeout 15m -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
PERCH_FLASH_NEXT_PREDICT_PROMPT='请用 Go 实现一个支持并发读写、有容量限制的 LRU 缓存，给出完整代码和单元测试。' \
  scripts/hip-go test -count=1 -timeout 15m -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'
```

#### 用最近的输出选择 Flash-Next 草稿词表

中文段落中生成空格或标点后，如果只看当前词元，草稿就可能切回 98304 行，漏掉下一个汉字对应的候选。[预测器](../internal/model/qwen4/flash_next_mtp.go)把本次请求已确认的输出传给两条草稿路径。[flashSketchWidth](../internal/compute/hip/flash_draft.go) 在原有选表规则上增加一个条件。最近 16 个已确认输出中出现过 ID 在 `[98304, 131072)` 的词元，就继续用 131072 行。提示词和未确认的候选不计入这 16 个位置。主干仍用完整词表验证。

[原始数据](benchmarks/flash-next/perch-mtp-recent-width.jsonl)使用 Radeon 8060S、相同 UD-Q4_K_XL 与 Q8_0 共享预测层，窗口 32768，深度 7，置信度阈值 0.75。单会话先用矩阵题热身一次，每轮按表中顺序清空前缀并各生成 256 词元。旧、新、新、旧、旧、新交替执行，旧版在 `flashSketchWidth` 入口令 `recent = nil`。计时为首词后 255 个词元的吞吐中位数。每道题六轮的 256 个输出 ID 完全一致。

| 提示 | 旧 tok/s | 新 tok/s | 变化 | 旧验证轮数 | 新验证轮数 |
|---|---:|---:|---:|---:|---:|
| 矩阵分块 | 54.82 | 56.18 | +2.5% | 95 | 92 |
| Go LRU | 85.46 | 84.02 | −1.7% | 51 | 51 |
| 数据库 | 46.15 | 47.75 | +3.5% | 118 | 113 |
| 童话 | 41.35 | 46.02 | +11.3% | 143 | 128 |

Go 题的已确认输出没有触发扩表，提议数、接受数和验证轮数相同。三轮计时不足以判断这项差异是否稳定。矩阵题和 Go 题沿用上节提示，另两题使用以下原文。沿用上节的 `PERCH_FLASH_NEXT_PREDICT_PROMPT` 和 `TestFlashNextPrediction` 可检查深度 7 的输出及接受情况，测试窗口按输入长度设置，末轮候选数会受窗口边界影响。

- 数据库：请用通俗的中文解释数据库中索引、事务和锁的关系，用一个网上购物的例子说明，并给出具体的 SQL 语句。
- 童话：写一篇关于一只小狐狸在秋天寻找失落地图的童话故事，至少一千字，包含对话和细节描写。

#### Flash-Next 验证批量与继续预测的门槛

第一轮实验中，[StepMTP](../internal/model/qwen4/flash_next_mtp.go) 在固定深度 7 且最近 16 个已确认的输出中出现扩展词表 ID 时，将继续预测的最低置信度从 0.75 提到 0.85。当前候选仍交给完整主干验证，只停止向后追加神经预测。历史复制、其他深度和自适应策略保持原样。

[同机逐轮计时](benchmarks/flash-next/perch-verify-width.jsonl) 沿用上节四道题、权重、32768 窗口和 256 词元输出。四题各热身一次，原、新、新、原、原、新交替执行。原版逐步比较 0.75。在 `StepMTP` 调用 `verifyPrediction` 前后计时，`batches` 按验证宽度记录调用次数和累计微秒。每轮验证行数为提议数加调用次数，包含末轮被输出上限截去的行。表中取三轮中位数，四题各六次的输出 ID 一致。

| 提示 | 验证行数（原 → 新） | 验证耗时 ms（原 → 新） | 原 tok/s | 新 tok/s |
|---|---:|---:|---:|---:|
| 矩阵分块 | 367 → 340 | 4167.8 → 4122.7 | 56.17 | 57.24 |
| Go LRU | 311 → 311 | 2739.5 → 2733.4 | 83.45 | 83.66 |
| 数据库 | 383 → 356 | 4889.3 → 4869.9 | 48.43 | 48.96 |
| 童话 | 376 → 363 | 5164.3 → 5168.3 | 46.24 | 46.38 |

矩阵题少验证 27 行，但主干调用从 92 轮增至 94 轮。短批仍需读取整层权重，验证耗时降幅小于行数降幅。Go 题没有触发新门槛。用 `go test ./internal/model/qwen4 -run '^TestFlashNext(ContinuationThreshold|DraftConfidence)$'` 验证请求边界与深度选择。沿用上文权重环境变量，运行 `scripts/hip-go test -count=1 -v ./internal/model/qwen4 -run '^TestFlashDecode(Q8|VerifyDiff)$'` 检查宽度 1 到 8 的逐词一致性和回滚。

**当前默认策略**保留相同的深度和词表触发条件，在每次 `StepMTP` 内将神经草稿的置信度逐项相乘。乘积低于 0.65 时停止追加，已生成的候选仍由主干验证。例如连续两次 0.8，第一步允许继续，第二步乘积 0.64 时停止。其他路径仍逐步比较 0.75。这样可以放宽第一步，同时限制后续草稿的累计风险。

[逐轮数据](benchmarks/flash-next/mtp-chain.jsonl)沿用上节配置和前四题，另加两题。Perch 在同一会话中每题调用 `Next(true, prompt)` 重置，六题各热身一次，按旧、新、新、旧、旧、新运行，取首词后 255 个词元的三轮中位数。复现旧策略时把 `continueFlashDraft` 的累计分支改为 `return prob >= 0.85`。Gufo 0.43.0 开启 MTP、单会话、32768 窗口，关闭思考和提示缓存，温度为零。四题各热身一次，三轮取中位数，以 255 除以客户端收到首末内容片段的时间差。Perch 使用进程内计时，两端输出有差异，小幅差距不宜据此排名。

| 提示 | Perch 验证次数（旧 → 新） | 旧 tok/s | 新 tok/s | Gufo tok/s |
|---|---:|---:|---:|---:|
| 矩阵分块 | 94 → 86 | 57.36 | 58.77 | 61.23 |
| Go LRU | 51 → 51 | 83.68 | 83.67 | 83.44 |
| 数据库 | 116 → 102 | 49.02 | 51.31 | 39.04 |
| 童话 | 130 → 126 | 46.52 | 46.70 | 37.73 |
| 交通调研 | 105 → 101 | 53.45 | 52.10 | — |
| 数学推导 | 70 → 66 | 68.86 | 69.97 | — |

数据库题少验证 14 次，吞吐提高 4.7%。交通调研只少验证 4 次，提议数从 245 增至 291，吞吐下降 2.5%。六题和另两道单次检查题的 Perch 输出都与各自逐位置验证记录的 256 个 ID 一致。单次检查只核对输出，不用于判断提速。

新增两道计时题的提示如下。

- 写一份关于城市公共交通发展的详细调研提纲，说明每一部分的研究目标和数据来源。
- 请用三种方法推导等差数列求和公式，并展示对应的数学证明和具体计算例子。

#### 在验证内核中写回 GDN 状态

[planGDN 和 finishGDN](../internal/compute/hip/flash_graph.go) 为每层分配两个各有 12 个槽的缓冲区。每个槽保存 8240 个 FP32 数，36 层共增加 13.58 MiB。验证批放不下时，[gdnFused](../internal/compute/hip/kernels/flash_decode.hip) 重放旧更新后立即写回已确认的状态，随后把当前批的更新放进另一个缓冲区。多个值头共享同一份键，分区可防止先完成的线程块覆盖其他块仍在读取的键。拒绝候选只需缩短新链，切换到分段执行前仍须单独写回。

[逐轮数据](benchmarks/flash-next/perch-gdn-banked.jsonl)沿用上节模型、默认深度 7、32768 窗口和 256 词元输出。三题各预热一次，同一会话按旧、新、新、旧、旧、新切换内核，每题重置前缀。旧路径在链长加验证行数超过 12 时提前调用 `flushGDNChains`，再用旧内核验证。新路径每次溢出省去 36 次独立内核启动。所有轮次的输出 ID 与上节记录逐项相同。表中均取三轮中位数，`overflow_us` 统计触发溢出的整批 `verifyPrediction` 时间，包含主干计算。

| 提示 | 溢出批次 / 总批次 | 溢出批次合计 ms（旧 → 新） | 全部验证 ms（旧 → 新） | tok/s（旧 → 新） |
|---|---:|---:|---:|---:|
| 矩阵分块 | 26 / 86 | 1318.7 → 1299.8 | 3938.6 → 3922.2 | 59.246 → 59.465 |
| Go LRU | 30 / 51 | 1801.6 → 1768.0 | 2737.3 → 2688.0 | 83.654 → 85.048 |
| 数据库 | 27 / 102 | 1377.9 → 1357.4 | 4549.8 → 4528.9 | 51.613 → 51.845 |

Go 题超过一半的批次触发溢出，吞吐提高 1.67%。两道中文题的提升都低于 0.5%。重新运行 `scripts/build-quant` 后，用 `scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestFlash(GDNCommit|ResetGDN)$'` 检查恰好写满、两次换区、回滚和重置。沿用上节权重环境变量，运行 `PERCH_FLASH_NEXT_PREDICT=1 scripts/hip-go test -count=1 -timeout 10m -v ./internal/model/qwen4 -run '^TestFlashNextPrediction$'`，核对不同深度和逐词解码的输出。该回归测试按实际长度分配窗口，最后一批的宽度可能受限。

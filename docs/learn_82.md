# 82. 对照 Gufo 优化 Prefill 专家矩阵内核

在 Radeon 8060S 上用 Qwen4-35B-A3B UD-Q4_K_XL 对照 Gufo 0.43.0。对齐参数后，Perch 又通过共享输入和预取权重，将 4K 专家投影从 505.156 ms 降至 372.704 ms，整段 Prefill 耗时缩短 6.49%。主要差距仍在门控和升维。

## 参数如何对应

[命令行](../cmd/perch/qwen4_hip.go)的普通单请求 GPU 路径默认选择 `-profile gufo`。用 `-profile mixed` 对照原来的分块与精度，用 `-profile mixed -half-output` 单独切换降维输出精度。整步图与主机解码仍使用旧路径。两边测试都关闭 MTP，聊天默认开启。

| 参数 | Gufo 0.43.0 对照 | Perch gufo 配置 |
|---|---|---|
| 上下文、会话、测试采样 | 16384，单会话，贪心 | 相同 |
| 本次 4096 Token 输入 | 一批 | 一批，旧配置最多 1024 |
| 每个位置选出的专家 | 8 | 8 |
| 同一专家每块最多处理的槽 | 128 | 128，旧路径 64 |
| 门控和升维的工作组 | 256 线程，64 行输出 | 相同 |
| 专家降维输出 | FP16 | 宽批 FP16，末层只取最后位置时仍用原内核 |
| 残差与混合 | 支持 BF16 残差、FP16 归一化向量和 INT8 投影输入 | 对齐的宽批上按层切换，保留 FP32 回退 |
| 单请求贪心 MTP | 最多 7 个候选，低于 0.75 停止扩展，第二个起低于 0.30 舍弃末候选 | 相同，历史复制另行判断 |

Gufo 的 [投影实现](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp)以 128 个槽为一块。Perch 旧入口 gate128 中的 128 指输出行数。[新内核](../internal/compute/hip/kernels/pair.ll)把一份任务表扩到 128 个槽，供门控、升维和降维共用。每个槽对应一个输入位置选中的一个专家。降维时分开写偶数列和奇数列，[合并内核](../internal/compute/hip/kernels/quant.ll)用 FP32 对八个专家加权求和，再恢复列顺序。

[残差更新](../internal/compute/hip/kernels/residual.ll)在合适的专家输出之后写 BF16，下一次更新读回，舍入中点取偶数。当前行归一化仍使用尚未截短的值。[混合内核](../internal/compute/hip/kernels/wmma.ll)读取 FP16 归一化向量。该路径要求输入至少 96 行、行数为 32 的倍数、映射区和对应的投影权重可用。短批、首层 PLE 与末层有独立处理。FP16 和 BF16 都占两个字节，前者保留更多有效数字，后者能表示更大的数值范围。

[草稿策略](../internal/model/qwen4/gufo.go)参照 Gufo 的 [单请求阈值](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/mtp_policy.hpp)、[模型配置](https://github.com/gufo-org/gufo/blob/v0.43.0/src/models/qwen4_35b_a3b/traits.cpp)和[历史匹配](https://github.com/gufo-org/gufo/blob/v0.43.0/src/runtime/speculative/prompt_lookup.hpp)。匹配 3 个词元的键，最多检查最近 16 个候选，通常匹配 12 至 64 个词元，恢复复制时最少 5 个。已接受至少一半复制词元时，下一次可在上次结束位置向前 8、向后 512 的窗口内恢复。这里只对照单请求贪心模式，未实现 Gufo 的结构化字段拼接、采样和多会话推测策略。

## 对齐参数后，瓶颈在哪里

在提交 `64c13d3` 上，Perch 的专家投影比 Gufo 多用 210.377 ms，注意力主体多用 54.124 ms。优先处理门控、升维和降维。下表对照共享输入内核启用前后，两边均采用 gufo 配置，尚未合并共享门计算。

[本次 HIP 事件](learn_82_experts.csv)按每轮主队列求和再取中位数，包括末层单行回退。旧版和 Gufo 使用[此前同口径的记录](learn_82_kernels.csv)，没有重跑 Gufo。下表每项独立取中位数，合计可能与分项相加略有差别。

| 40 层投影 | 旧版 ms | 新版 ms | Gufo 0.43.0 ms |
|---|---:|---:|---:|
| 门控和升维 | 339.569 | 250.589 | 178.435 |
| 降维 | 165.587 | 121.904 | 116.344 |
| 合计 | 505.156 | 372.704 | 294.779 |

专家投影缩短 26.22%，与 Gufo 的差距从 210.377 ms 缩到 77.925 ms。门控和升维仍多用 72.154 ms。Gufo 在 256 列量化块开始时一次取出四组编码，当前实现按 64 列预取，仍会重复取块头。

[Gufo 探针](../scripts/testdata/gufo_profile.ll)仅加载在临时 Linux x86-64 测试容器里，记录普通 hipLaunchKernel 调用，在已有的流同步点读取时间，跳过图捕获。[统计脚本](../scripts/testdata/gufo_profile.py)筛选包含 40 层专家投影的同步区间。其他库内部的提交、图回放和区间外的操作可能没有计入。主队列和并行队列的耗时不能直接相加。Gufo 带探针的三轮请求为 1299.438、1270.166、1279.073 ms，首个输出均为 When。

## 八个波前如何共用输入

一个槽代表一个词元选中的一个专家。同一专家的多个槽共用权重。反过来，组内八个波前负责不同的权重行，却需要相同的输入。波前是这张卡上一起执行指令的 32 个线程。之前每个波前都单独向全局内存取输入，缓存可以减少实际内存流量，但仍要执行这些加载指令。

参考 [Gufo 0.43.0 的专家投影](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp)，[pair.ll](../internal/compute/hip/kernels/pair.ll) 在一个描述符有 65 到 128 个有效槽时改用 LDS，即同一工作组共享的片上内存。64 槽以内仍直接读取。矩阵乘法沿输入维度 K 累加，K64 表示一次搬入 64 列，按原来的两个 K32 顺序计算。

- 每线程搬四个 16 字节向量。八条各有 128 个向量的条带分别多留一个向量，让相邻条带的起点错开。每组共用 16512 字节。
- 写入前等所有波前读完上一块，写入后等数据可见。只让线程在屏障处会合时，合成测试发现部分输出错误。加入工作组范围的内存栅栏后，生成的机器码在屏障前等待 LDS 写入完成。
- 计算当前块时预取下一块输入。Q4_K 和 Q5_K 还提前读入量化块头与权重编码，到计算时再调用 [mmq.ll](../internal/compute/hip/kernels/mmq.ll) 的公用解包逻辑。Q6_K 保留独立解码。最后一次预取绕回首块，避免读过行尾。
- 将循环展开次数从八改为四。gfx1151 编译产物中，四个宽批入口的每线程向量寄存器数由 256 降到 219 至 242，私有段由 56 至 208 字节降到零。展开参数也作用于共用循环的窄批入口。
- 后续又将四个宽批入口 `wide_gate_12/13`、`wide_down_13/14` 独立成专门的八波前双缓冲流水线：所有 1 至 128 槽的描述符统一经过两块各 16 KiB 的异或混洗共享内存平面，按编译期特化的 1、2、4、6、8 块活跃度跳过空槽；Q4_K/Q5_K 与 Q6_K 每 256 列只取一次量化块头与缩放表，并用 32 位移位直接提取各子块缩放字节以消除 `<16 x i8>` 动态索引分支瀑布；片上同步改用 `s_waitcnt lgkmcnt(0)` 加屏障，避免栅栏指令在每步冲刷 L0 缓存；写回经共享内存转置后按每有效槽 128 或 256 字节连续写出。四个内核的向量寄存器数压至 175 至 190（无溢出，每组处理单元满驻留 32 个波前），`./scripts/test-prefill --gufo-profile` 的 40 层专家投影中位数进一步降至 315.941 ms，[128K 末批 4K 剖析](benchmarks/p0-attention/long-128k-kernels.csv)中从 347.36 ms 降至 318.01 ms。

## 单独切换专家矩阵内核的 Prefill 耗时

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL。两边都使用 gufo 配置，关闭 MTP。以 64c13d3 为基线，在同一进程仅交换四个宽批投影入口，每次清空前缀缓存。热身比较八个输出词元，计时轮比较首词元。下表为[七轮交替测量](learn_82_prefill.csv)的中位数。

| 输入词元 | 旧版 ms | 新版 ms | 耗时减少 |
|---:|---:|---:|---:|
| 128 | 92.990 | 93.042 | −0.06% |
| 256 | 141.528 | 139.685 | 1.30% |
| 512 | 237.637 | 232.352 | 2.22% |
| 1024 | 439.208 | 420.517 | 4.26% |
| 4096 | 1913.377 | 1789.256 | 6.49% |

4K 有两轮新版更慢，最慢一次为 2980.417 ms，保留全部样本。128 词元时每个专家平均只分到 4 个槽，能走共享路径的机会有限。

## 共享专家会影响路由内核的计时

共享专家处理每个词元，路由专家只处理分配给自己的槽。两条队列同时运行时，HIP 事件记录的区间也包含争用 GPU 的时间。下面是复用输入后各三轮的中位数，单位为毫秒。整段请求也开启了事件计时。

| 4K 调度方式 | 路由门控和升维 | 路由降维 | 路由投影合计 | 整段请求 |
|---|---:|---:|---:|---:|
| 默认双队列 | 235.363 | 121.506 | 356.869 | 1673.375 |
| 共享专家也在主队列 | 190.312 | 121.940 | 312.237 | 1698.961 |

串行时路由投影少计了约 45 ms，整段请求反而多用约 26 ms。因此保留双队列。比较两个引擎时，要检查并发工作，不能将全部差距归因于矩阵乘法。

[输入打包](../internal/compute/hip/prefill.go)现在允许同一输入的连续投影复用 W8A8 数据。W8A8 表示权重和输入均用 8 位整数参与矩阵计算。Gate 和 Up 共用一次打包，注意力中的 Key 和 Value 也共用一次。切换到 Down 前清除标记，它的输入已经变成激活结果。[pair_input_gate](../internal/compute/hip/kernels/pair.ll) 在准备路由专家的 FP16 输入时，用原始 FP32 数据按四步循环展开保持 `mm_f32` 逐位一致的共享门标量累加顺序，并通过 256 字节波前本地共享内存将原先乱序的 2 字节存储合并成 256 字节连续 `<4 x half>` 写回，[128K 末批剖析](benchmarks/p0-attention/aligned-128k-kernels.csv)中 40 次调用从 19.53 ms 降至 14.34 ms，40 层宽批专家矩阵投影降至 304.61 ms（测试过在 `wide_dispatch` 中继续拆出 3、5、7 块特化，但八份内联副本超出 WGP 32 KiB 指令缓存导致回退，因此保留 1、2、4、6、8 五档分发）。

4K 请求减少了 40 次共享门提交和 50 次重复打包，总提交数从 1653 降至 1563。单独切换这两项时，七轮 Prefill 中位数为 1791.267 和 1781.427 ms，差 0.55%，小于轮间波动。

## 专家路由与 BF16 投影

[路由内核](../internal/compute/hip/kernels/router.ll)计算每个词元对 256 个专家的分数。[调度代码](../internal/compute/hip/prefill.go)在至少 32 个词元、2048 列、输出行数能被 8 整除时，让一个波前同时算 8 行权重和 8 个词元。每份输入和权重都能用 8 次。合并部分和时，线程按编号高三位分工，每次只交换对方需要的一行，保留原有 FP32 求和顺序。旧模块仍可使用 4×4 内核。

同一进程交替执行 4K 输入，各取五轮 HIP 事件中位数。路由是选择专家之前的计算，和上面的门控、升维、降维分别计时。

| 每次请求 | 4×4 ms | 8×8 ms | 耗时下降 |
|---|---:|---:|---:|
| FP32 路由，40 次 | 54.375 | 41.535 | 23.61% |
| BF16 投影，22 次 | 88.913 | 53.702 | 39.60% |
| 逐轮合计后取中位数 | 143.288 | 95.889 | 33.08% |

用 `--router` 只切换这两个内核，关闭计时探针，每档交替七轮。预填充耗时中位数在 128、256、512、1024、4096 词元上分别缩短 1.63%、2.77%、3.57%、2.66%、4.16%。4K 从 1715.233 ms 降至 1643.937 ms，约 2492 词元/秒。系统有内存压力，整段耗时包含其他算子的波动。用 `--router-profile` 复查上表的分项，用 `TestRouterBlock` 对照通用内核逐项检查完整块和尾块。

<details>
<summary>优化前的 mixed 和 gufo 参数对照</summary>

在同一进程交替运行两套配置，清空前缀，使用相同的英文输入。每档预热生成 8 个词元，正式测七轮，每轮只生成一个，取中位数。[逐轮数据](learn_82.csv)中 optimized=0 是 mixed，1 是 gufo。两条路径的预热输出在五档上都一致，仍可能因舍入在其他输入上产生不同文本。

| 输入 | mixed ms | gufo ms | gufo 耗时增幅 |
|---:|---:|---:|---:|
| 128 | 93.050 | 94.807 | 1.89% |
| 256 | 138.074 | 141.506 | 2.49% |
| 512 | 225.800 | 232.957 | 3.17% |
| 1024 | 430.296 | 433.876 | 0.83% |
| 4096 | 1789.974 | 1856.002 | 3.69% |

4K 的映射区同步从 14 次降到 5 次。连续运行时机器存在内存压力，[主干](../internal/model/qwen4/model.go)跨请求复用了部分临时向量，保留给 MTP 和多会话的输出独立分配。复测仍有一轮 2380.392 ms。4096 上限会扩大 GPU 和映射工作区，切回 mixed 会缩小实际分块，但不会缩小已按上限分配的工作区。

</details>

### 可选的 FP16 路由与 BF16 投影

查阅 Gufo 0.43.0 的 [DeviceTensor Stack](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/device_model.cpp) 和 [DenseF16GEMMKernel](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp)，发现路由权重在加载时会转成 FP16。稀疏注意力索引及 PLE（根据最近几个词元补充输入信息）的 BF16 投影还会把输入转为 BF16。这样可以使用 AMD 的矩阵乘加指令 WMMA。

[Perch 的调度](../internal/compute/hip/prefill.go)保留原始常驻权重，只在主计算流上用已有临时区转换数据。输入至少 96 个词元，列数和输入行跨度均为 2048 时，[投影内核](../internal/compute/hip/kernels/wmma.ll)的每个波前计算 16 行和 64 个位置。路由分两路累加，每路独立处理每组 32 列的前半或后半，最后相加。BF16 投影则按列顺序累加。累加器均为 FP32。

`-profile gufo` 默认开启，加载时预排布路由和 BF16 投影权重，复用[设备端矩阵面板](../internal/compute/hip/tiles.go)。低精度舍入可能影响相近分数的排序，改变专家或注意力块的选择，可用 `-narrow-projections=false` 关闭。解码和 MTP 验证的小批次仍用原路径。

`./scripts/test-prefill --narrow` 先用 5 种矩阵形状和 4 种批次检查舍入、补零及输出位置。对照旧路径计算小整数点积，绝对误差上限为 0.001。给输入加入舍入后会消失的扰动，两次 WMMA 结果必须逐元素相同。随后运行[整模对照](benchmarks/qkv/narrow.csv)，沿用[循环层融合](learn_74.md)且只切换上述投影，关闭 MTP，交替三轮取预填充毫秒中位数。Gufo 列取自[同机历史数据](benchmarks/gufo-0.43.0/comparison.csv)。

| 输入词元 | 关闭低精度投影 | 开启低精度投影 | 耗时减少 | Gufo 0.43.0 |
|---:|---:|---:|---:|---:|
| 512 | 209.097 | 203.551 | 2.65% | 216.289 |
| 1024 | 372.382 | 359.885 | 3.36% | 364.861 |
| 4096 | 1494.598 | 1439.509 | 3.69% | 1343.227 |
| 8192 | 3037.242 | 2925.952 | 3.66% | 3759.807 |
| 16376 | 6282.779 | 6073.779 | 3.33% | 5803.810 |

两种配置在这五档提示上生成的词元一致。16376 档检查了 8 个生成词元，其他档各检查 1 个，不能据此推断任意提示都得到相同回答。

运行 `./scripts/test-prefill --narrow-check`，用 300 个输入词元做英文问答，生成 48 个词元。两种精度下的回答措辞确实不同。分别在每种精度内比较，开启 MTP 和关闭 MTP 的输出逐字节相同。[输出摘要](benchmarks/qkv/narrow-check.csv)记录四次运行的 SHA-256 值，便于识别文本是否一致。

## Gufo 0.43.0 同机基线

[逐场景结果](benchmarks/gufo-0.43.0/comparison.csv)覆盖单请求预填充、解码、MTP、DFlash2、长文检索、缓存追问和并发请求。[批量结果](benchmarks/gufo-0.43.0/batch.csv)用同一批所有请求的输出词元数除以整批耗时。它包含排队与预填充，不能当成单路解码速度。

此次记录在尾块优化前采集，共 92 组、872 条请求，74 组的每轮文本都一致。使用同一台 Radeon 8060S、同一组 GGUF 分片，先运行 Gufo，再运行 Perch。温度为零，上下文为 16384。单请求使用一个会话，并发组预留八个会话，依次测试 1、2、4、8 个请求。第 0 轮预热，其他轮取中位数。递增上下文单独跑一条链，首词换成 Once，防止命中此前长文留下的缓存。测试期间系统有内存压力，原始数据保留慢样本。

- Gufo 记录服务报告的 prompt_ms。Perch 从输入 ID 计到选出首个词元。首字时间分别从本机 HTTP 请求和 Go 调用开始计时。
- Decode 按首个到末个可见输出之间的时间计算，每秒词元数为输出数量减一再除以秒数。只生成一个词元时留空。Gufo 可能在一个流式片段内返回多个词元。
- same_text 按同一轮对比输出。输出不同的行只能反映两边实际生成的速度，尤其会影响 MTP 命中率。缓存长度不同的行不计算预填充相对差距。

| 输入词元 | Gufo 预填充 ms | Perch 预填充 ms | Perch 多耗时 |
|---:|---:|---:|---:|
| 32 | 71.228 | 52.192 | -26.73% |
| 64 | 83.76 | 69.032 | -17.58% |
| 128 | 105.997 | 93.322 | -11.96% |
| 256 | 143.886 | 151.095 | 5.01% |
| 512 | 216.289 | 229.823 | 6.26% |
| 1023 | 373.415 | 552.708 | 48.01% |
| 1024 | 364.861 | 417.753 | 14.5% |
| 1025 | 383.492 | 553.326 | 44.29% |
| 2048 | 700.823 | 800.886 | 14.28% |
| 4096 | 1343.227 | 1692.348 | 25.99% |
| 8192 | 3759.807 | 4375.155 | 16.37% |
| 16376 | 5803.81 | 9770.975 | 68.35% |

上表 16376 词元场景生成 8 个词元，其他各档生成 1 个。

4K 续写 16 个词元时，两边生成相同文本。关闭推测时 Gufo 和 Perch 分别达到 51.7、35.2 词元/秒。开启 MTP 后分别达到 105.7、65.4 词元/秒。英文复读时，Gufo 接受 55/55，Perch 接受 52/56，速度分别为 206.9、107.7 词元/秒。两边在 Orion 追问中都复用了 42 个词元。

[Gufo](benchmarks/gufo-0.43.0/gufo-kernels.csv)和 [Perch](benchmarks/gufo-0.43.0/perch-kernels.csv)的 4K 内核计时另跑，未掺入上表。本次 Gufo 和 Perch 的注意力主内核分别为 68.624、123.514 ms。Perch 的 39 层宽批专家降维为 123.864 ms，Gufo 的 40 层合计为 124.976 ms。两者覆盖层数不同。对照 Gufo 的 [矩阵计算](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp)和[递归计算](https://github.com/gufo-org/gufo/blob/v0.43.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp)，卷积的一部分在投影写回时完成，不能直接用单个内核名称配对。存档基线中 Perch 的 [causalRows](../internal/compute/hip/prefill.go) 在历史超过 4096 时回到 FP32 注意力，属于长上下文需要单独测量的路径。

[可复跑脚本](../scripts/bench-reference)默认刷新两端。使用 `./scripts/bench-reference --reuse-gufo` 校验模型和请求后，只跑 Perch。结果在输出目录的 results 中。[请求集](benchmarks/gufo-0.43.0/cases.json.gz)、[逐轮输出和时间戳](benchmarks/gufo-0.43.0/requests.jsonl.gz)与[版本和校验值](benchmarks/gufo-0.43.0/manifest.txt)一起保存。

### 不足 32 个词元的尾块

1023、1025 的耗时都明显高于 1024。原先只要最后一块不满，整批就会退出残差归一化与量化融合。现在对至少 512 个词元的非整块请求，在 [W8A8 投影](../internal/compute/hip/kernels/w8a8.ll)中让无效列读取块内第一行并禁止写回。保留原来的 FP32 残差和求和顺序。

运行 `./scripts/test-prefill --tails` 在同一进程交替切换。[七轮中位数](benchmarks/gufo-0.43.0/perch-tails.csv)在 1023 词元时从 525.113 降至 509.710 ms，1025 词元时从 532.854 降至 510.458 ms。1024 走同一路径，两组差 0.33%。这组数据单独采集，不能拿上表时间计算优化幅度。非整块长度仍会触发其他回退，例如奇数词元不能直接使用当前的双位置注意力内核。

## 专家矩阵与稀疏 Flash Attention 的联合对照

在 Radeon 8060S 上运行 Qwen4-35B-A3B UD-Q4_K_XL，启用 MTP、FP16 KV 和低精度投影。用当前编译器重建 `18adb23` 的两个内核文件，其余代码和权重一致。8192 词元分两批处理，清空前缀缓存，按旧、新、新、旧的顺序计时。[四轮原始记录](benchmarks/p0-attention/expert-attention.csv)中的专家矩阵覆盖两批，稀疏注意力只在第二批运行。

| 8K 平均耗时 | 旧版 | 新版 | 降幅 |
|---|---:|---:|---:|
| 路由专家 Gate、Up 和 Down | 617.40 ms | 601.85 ms | 2.52% |
| 稀疏 Flash Attention | 103.65 ms | 94.65 ms | 8.68% |
| 整段 Prefill，含计时事件 | 2463.75 ms | 2433.76 ms | 1.22% |

[pair.ll](../internal/compute/hip/kernels/pair.ll) 中的宽矩阵内核将归约循环展开四次，末轮跳过原本会绕回首块的输入和权重预取。[flash_prefill.ll](../internal/compute/hip/kernels/flash_prefill.ll) 中的 `sparse_load_v` 和 `sparse_stage_v` 共用相同的线程映射。一个波前的 32 个线程分为四组，每组连续读取 128 字节的 FP16 值向量片段，再写入片上共享内存。计算顺序和选块策略不变。真实输入下，历史越长，这项访存调整的收益越小，不能用 8K 的比例估计 128K 收益。

[空缓存整模对照](benchmarks/p0-attention/expert-attention-scale.csv)使用同一个测试程序，先旧后新各一次。32K 首词延迟从 10.316 秒变为 10.311 秒，128K 从 43.826 秒变为 43.627 秒。差值都不到 0.5%，不足以认定长上下文有稳定提升。两种专家组合的 FP16 输出和 128K 合成稀疏注意力的 FP32 输出均逐位一致，8K 四轮生成的 8 个词元一致。

运行 `./scripts/test-prefill --expert-attention` 检查输出并生成 `compare.csv`。运行 `./scripts/test-prefill --expert-attention-scale` 对照 32K 和 128K 空缓存首词延迟，查看 `scale.csv` 中 `index_optimized=true`、`turn=0`、`cached=0` 的行。两条命令均需要本地 Git 历史包含 `18adb23`。

用 `./scripts/test-prefill --expert-attention-stages` 可以定位收益随历史长度的变化。[128K 逐批记录](benchmarks/p0-attention/expert-attention-stages.csv)取两次独立的 131072 词元请求，每批 4096 词元，两轮在相同位置交换新旧内核。每批统计 40 次 Gate + Up 和 40 次 Down，首批使用稠密注意力，之后每批统计 10 次稀疏注意力。两轮首词元一致。

| 历史长度（批末） | 专家矩阵旧 → 新 | 稀疏注意力旧 → 新 |
|---|---:|---:|
| 4K–16K | 1222.83 → 1202.11 ms | 332.52 → 305.87 ms |
| 20K–64K | 3639.91 → 3586.51 ms | 1836.18 → 1796.90 ms |
| 68K–128K | 4906.31 → 4823.28 ms | 2994.41 → 2983.07 ms |

专家矩阵在 32 批中有 31 批更快。稀疏注意力在最后 16 批累计仅省 11.34 ms（0.38%），长历史下的主要问题仍在。表内是主流 GPU 事件累计时间，不能直接当成整段首词延迟。

## 对照基线后的优化清单

按 [92 组实测](benchmarks/gufo-0.43.0/comparison.csv)安排工作。每项先隔离变量，交替测量开关前后的耗时，再用 `./scripts/bench-reference --reuse-gufo` 复核整模。保留原始基线，分别报告预填充、首字和解码。目标是在相同输入和精度要求下追平或超过 Gufo。

| 优先级 | 要做的工作 | 验证场景 |
|---|---|---|
| P0 | 在 [注意力调度](../internal/compute/hip/prefill.go) 中扩展 4096 之后的稀疏注意力。核对历史块掩码、尾部、临时区和 KV 缓存边界 | 4K、8K、16376 词元，递增前缀和长文检索。比较 FP32 参考误差、生成结果和延迟 |
| P0 | 在 [MTP 策略](../internal/model/qwen4/gufo.go) 中拆分草稿、验证、回滚及复制。对照 Gufo 每轮验证宽度与提交次数，减少重复计算 | 英文复读、数字、代码、4K 续写。对照贪心输出，报告接受数、验证耗时和实际吐字速度 |
| P1 | 对照 Gufo 的 Gated DeltaNet，减少 [卷积和归一化](../internal/compute/hip/kernels/quant.ll) 与 [递归状态更新](../internal/compute/hip/kernels/delta.ll) 之间的读写 | 检查分块衔接、状态回滚和逐层误差，合计关联内核耗时 |
| P1 | 尾块量化已融合，继续处理奇数位置和不足 16 行的注意力块 | 511、513、1023、1024、1025 交替测量，检查末行输出 |
| P2 | 调整 [专家 Gate 与 Up](../internal/compute/hip/kernels/pair.ll) 的权重读取和共享专家并行，保留 Down 回归对照 | 按有效槽数统计，核对 40 层与整段请求耗时 |

跨阶段回归覆盖缓存追问、DFlash2 和 1、2、4、8 路并发。记录输出差异和内存压力。单项收益需要在整模复现后再启用。

两项 P0 的变更、交替测速与完整回归见[长上下文注意力与 MTP 验证](learn_83.md)。

## 复现

在 gfx1151 机器上使用同一份模型，依次运行以下命令。脚本默认查找本地 Gufo 模型目录，测试基线需要保留 64c13d3 提交。

```bash
export PERCH_TEST_MTP=1
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/test-prefill --experts
./scripts/test-prefill --gufo-profile
./scripts/test-prefill --serial-profile
./scripts/test-prefill --slots
./scripts/test-prefill --reuse
./scripts/test-prefill --router-profile
./scripts/test-prefill --router
./scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestRouterBlock$'
./scripts/compare-prefill-scores 64c13d3 --gufo
./scripts/hip-go test -count=3 ./internal/compute/hip -run '^TestPairKernel(InputGate)?$'
```

`--serial-profile` 关闭共享专家与路由专家的并行。`--slots` 对 39 个宽批层按有效槽数分档，五轮轮换起始档，输出 slots.csv。分档需要额外提交与过滤，仅用于定位热点。`--reuse` 在同一进程内切换输入复用和共享门融合。

[交替对照](../internal/compute/hip/prefill_compare_test.go)生成 compare.csv，事件分析生成 experts.csv。[合成测试](../internal/compute/hip/pair_test.go)覆盖 63、64、65、129 个槽，检查直接读取、共享读取与单槽尾块的边界。[完整词表对照](../scripts/compare-prefill-scores)在 512、1023、1024、1025、4096 词元上分别比较预填充和下一步的输出，包含默认与 gufo 两条路径。本次 20 个完整词表向量的 SHA-256 均与基线一致，每个向量包含 248320 个 FP32 分数。

如需刷新 Gufo 参照，使用 `./scripts/test-gufo-prefill --profile`，需要 clang 和 Podman。`./scripts/test-prefill --gufo` 对比 mixed 和 gufo 配置。`./scripts/test-mixed --gufo` 与 `./scripts/test-context --gufo` 验证 MTP、前缀复用和长上下文。

### 专家中间布局与选块复核

[专家内核](../internal/compute/hip/kernels/pair.ll)在同一波前的两半之间交换相邻通道，把门控激活直接写成 Down 读取的 16 行面板。只有 Down 完成后才恢复路由槽顺序。每个专家可能留下不足 128 行的尾块，[共享专家缓冲区](../internal/compute/hip/packed.go)按描述符数量上界避开这些尾块。32 个词元分散到 256 个专家时，每块只用一行，测试覆盖了这种情况。

[两轮 128K 交替测试](benchmarks/p0-attention/packed-band-stages.csv)用改动前保存的 GPU 模块作基线。32 批专家 Gate + Up 与 Down 累计从 9276.11 降至 9181.29 毫秒。[双侧筛选](learn_66.md#长上下文首次预填充)把选块复核从 694.09 降至 576.60 毫秒，有复核的 31 批均更快。两项合计节省约 212 毫秒 GPU 时间。同期循环层 QKV、卷积及状态更新累计约 8.75 秒，稀疏注意力约 5.12 秒。两轮首词一致。这里的 GPU 事件只计指定阶段，不能代替空缓存首词实测。

同一内核用 `./scripts/test-context --128k` 的配置分别启动两个进程，输入 131,008 词元，缓存命中为零，MTP 和 FP16 KV 均开启。首词延迟为 42.24 和 42.07 秒，均值 42.15 秒，仍比 Gufo 0.43.0 存档的 40.62 秒慢约 3.8%。

用 `PERCH_STAGE_BASE=ff14ad2 ./scripts/test-prefill --expert-attention-stages` 从仓库版本重建专家、稀疏注意力和索引基线。也可把 `PERCH_STAGE_BASE` 设为改动前保存的同接口 `.hsaco` 路径。默认对照 32 批，`PERCH_STAGE_BATCHES=2` 可快速检查计时和首词一致性。

[预取实验补丁](benchmarks/p0-attention/overlapped-loads.patch)未启用。补丁中，[专家矩阵](../internal/compute/hip/kernels/pair.ll)将下一块输入和权重的预取移到工作组同步之前，Down 限制编译器同时调度的激活分块，Q6_K 寄存器溢出从 2 降到 0。[稀疏注意力](../internal/compute/hip/kernels/flash_prefill.ll)复用读取 K 时拿到的块号，提前请求后续 K、V，再计算当前分块的 Softmax。[两轮 128K 交替实测](benchmarks/p0-attention/overlapped-loads-stages.csv)中，Gate + Up 累计从 6382.81 降至 6247.52 毫秒，Down 从 3181.01 变为 3190.32 毫秒。稀疏注意力从 5325.65 变为 5302.83 毫秒，31 批中仅 16 批更快，未能确认稳定提速。三项合计减少 148.80 毫秒。以上为 GPU 事件时间。

[128K 空缓存整模对照](benchmarks/p0-attention/overlapped-loads-cold.csv)按旧、新、新、旧的顺序分别耗时 43.29、44.75、43.14、43.76 秒。旧版均值 43.52 秒，新版 43.95 秒，两组快慢顺序相反，尚未验证整模提速。四次首轮和追问各 16 个词元的 ID 完全一致。36K 复测均值也从 11.59 秒增加到 11.83 秒，因此保留原内核。以下命令在临时目录应用补丁，核对词元 ID，输出每轮的 `cold.csv` 和分阶段的 `stages.csv`。

```bash
(
  set -e
  tmp=$(mktemp -d)
  git ls-files -co --exclude-standard -z | tar --null -T - -cf - | tar -xf - -C "$tmp"
  cd "$tmp"
  ./scripts/build-quant
  cp build/quant.hsaco build/base.hsaco
  export PERCH_STAGE_BASE="$tmp/build/base.hsaco"
  git apply docs/benchmarks/p0-attention/overlapped-loads.patch
  echo "$tmp"
  ./scripts/test-prefill --expert-attention-stages
  PERCH_CONTEXT_SINGLE=1 PERCH_SCALE_ABBA=1 ./scripts/test-prefill --expert-attention-scale
)
```

**权重预排布和 KV 物理布局**　[两轮分批对照](benchmarks/p0-attention/layout-stages.csv)使用相同路由和选块，逐批交换布局。下表是 128K 各批 GPU 事件之和，未计入建表和 KV 重排时间。

| 计算部分 | 原布局 | 新布局 | 更快批次 |
|---|---:|---:|---:|
| Q4_K / Q5_K Gate + Up | 6691.12 ms | 6620.56 ms | 19/32 |
| 稀疏 Flash Attention | 5568.25 ms | 5389.89 ms | 29/31 |

[专家预排布](../internal/compute/hip/kernels/pair.ll)把 8 行 × 256 列按每步 64 列存放。每个量化块提前算好 8 对 FP16 缩放和偏移，4/5 位编码仍在寄存器里展开并直接送入 WMMA 矩阵乘法。Decode 仍需原权重。40 层副本占 13.5 GiB，构建耗时 289 ms，单次 128K 的 Gate + Up 节省 71 ms，无法抵消构建成本。

[稀疏注意力](../internal/compute/hip/kernels/flash_prefill.ll)把两个平面从按 K、V 分开改为按两个 KV 头分开，每头连续四个词元的 K 和转置 V 共占 4 KiB。[原地重排](../internal/compute/hip/context.go)只追加完整四行块，无需第二份 KV。回退、非整块追加、SSD 前缀保存和 Decode 均使用原行序。末批恢复和输出投影并行，避免把转换延迟转嫁到首次 Decode。

[整模对照](benchmarks/p0-attention/layout-cold.csv)使用 Radeon 8060S、131,008 输入词元、MTP 和 FP16 KV，逐词核对首轮与追问。初版同时启用两项改动，首次 Prefill 均值从 45.29 秒到 44.82 秒，但延迟恢复让首轮 15 个 Decode 步骤从 148 ms 增至 177 ms。改为并行恢复后，单独启用 KV 重排的两组均值为 44.84 秒和 45.24 秒，Decode 均约 147 ms。最终合并版单次对照为 45.43 秒和 44.85 秒，另计 319 ms 权重准备后为 45.17 秒，差值小于前面四轮对照中的波动。两项实验均未默认启用。

```bash
# 逐批对照专家和注意力。GATE_PANELS 输出额外字节数和构建毫秒数。
PERCH_STAGE_BASE=rows PERCH_TEST_GATE_PANELS=1 ./scripts/test-prefill --expert-attention-stages
# 同一个 GPU 模块按原、新、新、原的顺序比较空缓存和追问。
PERCH_STAGE_BASE=rows PERCH_CONTEXT_SINGLE=1 PERCH_SCALE_ABBA=1 ./scripts/test-prefill --expert-attention-scale
# 同时测试两项时增加 PERCH_TEST_GATE_PANELS=1。只测专家时再加 PERCH_TEST_TILED_KV=0。
```

### Z 投影与 GDN 并发的代价

用 `./scripts/test-prefill --z-profile` 在 Radeon 8060S 上复现。[原始结果](benchmarks/p0-attention/z-profile.csv)每种长度和调度预热一次（run 0），轮换顺序测五次取中位数。每次清空前缀缓存，同长度的首个输出词元一致。[测试代码](../internal/compute/hip/z_profile_test.go)只在测试进程拦截内核提交。时间为 30 个循环层从开始投影到 GDN 更新完成并等齐 Z 的累计毫秒数。`pre_delta_ms` 包含投影结束到循环更新开始之间的全部时间，`z_ms` 是单独观测的区间，不能再加进 `total_ms`。

4096 词元下，融合投影耗时 272.74 ms。拆出 Z 后串行执行为 277.64 ms，在此基础上增加空侧流同步为 276.50 ms，把 Z 移到侧流但先等它完成再执行卷积边界为 277.72 ms。允许 Z 与循环更新并发后升至 353.12 ms。后两组中，GDN 事件区间从 105.22 增至 239.30 ms，Z 从 57.42 增至 203.98 ms，最后等待 Z 仅 0.15 ms。只并发 Z 的 1/8、1/2 仍需 320.94、331.19 ms。

保留融合路径。Gufo 本地版本 `098f47ae` 的 `kernels_gdn.hip.cpp` 从 2048 词元开始把循环更新和输出门控拆开，每个头用一个 8 波前工作组。这轮测试使用的 `delta8_fma2` 启动 512 个单波前工作组，后续的[四波前内核](learn_74.md#四个波前共享-gdn-输入)改变了工作组布局。事件能定位到并发期间的相互干扰，无法单独判定寄存器、缓存或工作组调度各占多少。

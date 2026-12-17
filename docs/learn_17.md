# 17. 在 Radeon 8060S 上对比同一份 Qwen4-35B-A3B

> 本篇记录提交 `c65b5d0`。从第 18 步起，请用 `./scripts/test-qwen4 -compare-split -compare-transfers=false` 复测，日志中带 `split` 的行对应本篇的逐投影实现。
## 每生成一个 token，要搬多少专家权重？

先读结论。本机用 `Hello` 生成 16 个 token，Perch 开启 4 GiB 专家缓存后，解码从 10.49 提升到 12.30 token/s，约快 17%。同机 Gufo 服务达到 59.79 token/s。缓存已经覆盖这次重复请求的所有专家矩阵，剩余差距值得从算子之间的数据往返和 GPU 内核效率查起。

**这次只测 GPU 推理路径。** Perch 通过 purego 调用原生 HIP。没有 HIP 设备、没有编译好的 GPU 内核或加载失败时会报错。当前仍是混合执行，主机负责嵌入查表、卷积、归一化、位置旋转、普通注意力的打分与加权、门控和选出最高分的 token。GPU 执行所有权重矩阵投影，包括专家、路由器、248320 个候选词的输出投影，以及 DeltaNet 的循环状态更新。

## 怎样复现

本机是 Linux amd64，GPU 架构为 gfx1151。使用现有的 ROCm LLVM、HIP 和 rocBLAS。构建脚本从 `ROCM_PATH`、`/opt/rocm` 或项目的本地 ROCm 缓存寻找工具。Gufo 的服务配置在 `~/gufo/compose.yaml`，镜像标记为 0.40.0，模型目录只读挂载。基准不启动或修改服务。

```sh
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
./scripts/build-quant
./scripts/hip-go test -count=1 -v ./internal/model/qwen4
./scripts/hip-go run ./cmd/qwen4bench -dir "$PERCH_QWEN4_DIR"
./scripts/hip-go run ./cmd/qwen4bench -tokens 7
./scripts/hip-go run ./cmd/qwen4bench -cache-mib 1024
```

目录下需要 `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` 和对应的第二片。GGUF 是把词表、模型参数说明和权重打包的文件格式。这里用 mmap 只读映射文件，访问到哪一页才需要把那一页读入内存。读取前校验两片的文件大小和头部 SHA-256，锁定本次实验的布局。摘要不覆盖权重数据。换量化版本需要重新核对布局。换目录时也应确认 Gufo 仍指向同一份权重。

若只运行 Perch，加 `-gufo=false`。可用 `-cache-mib 0` 跳过缓存组。`-prompt` 目前只接收词表中的单个 ASCII 单词，最长生成 2048 个 token。没有套聊天模板，也没有接入通用分词器。

## 读懂三组数字

[基准程序](../cmd/qwen4bench/main.go)依次运行三组，每组预热一次，再测三次，各列分别取中位数。输入为 `Hello`，ID 为 9419，使用贪心选择，即每次都选分数最高的词。每次从空历史开始。Gufo 使用本机 `/v1/completions`，请求中关闭提示词复用，并核对返回的输入、缓存和生成数量。Perch 每次建新会话并重置 GPU 循环状态。权重可以跨请求复用。

| 生成长度 | 实现 | 首个 token 耗时 ms | 到末个 token 耗时 ms | 解码 token/s |
|---:|---|---:|---:|---:|
| 16 | Perch 无专家缓存 | 100.83 | 1528.31 | 10.49 |
| 16 | Perch 4 GiB | 85.84 | 1306.35 | 12.30 |
| 16 | Gufo | 48.53 | 299.43 | 59.79 |
| 7 | Perch 无专家缓存 | 96.27 | 653.42 | 10.77 |
| 7 | Perch 4 GiB | 87.80 | 579.33 | 12.17 |
| 7 | Gufo | 50.03 | 146.07 | 62.74 |

解码速度的算法是 `(生成数量 - 1) / 从首个到末个 token 的秒数`。模型加载和预热均不计入。Perch 计到进程内选出 ID，Gufo 计到客户端接收非空文本，包含本机 HTTP 开销。Gufo 开启了 MTP，即先提出多个候选 token，再一起验证。16 个 token 这组服务报告了 12 个草稿 token。流式响应可能成批到达。Perch 只跑 40 层主干，每步生成一个 token。这些是两条实际运行路径的比较，不能把倍数差距归因到某一个 GPU 内核。

7 个 token 的两边文本都是 `, I'm trying to use the`。保留更长的对照能发现第 8 个 token 开始的分歧。

```text
Perch  , I'm trying to use the "Add to Cart" button on a product
Gufo   , I'm trying to use the new "Add to Calendar" feature in the
```

Perch 缓存开关前后的 16 个 ID 逐个相同。跨引擎只核对了文本，分歧原因尚未确定。要定位它，可以固定前 7 个生成结果，对照下一步两个候选的分数，再逐层对照中间结果。16 个 token 的后半段可能选择不同专家。

## 跟着一个 token 读代码

1. [gguf.go](../internal/model/qwen4/gguf.go) 读取固定布局。[model.go](../internal/model/qwen4/model.go) 的 `step` 从词向量开始维护四条残差流，也就是四份传到下一层的特征。第 2 层通过 PLE 把最近两个、三个 token 组合后散列查表，补充局部信息。表在第二片文件里。
2. 每四层有三层 DeltaNet 和一层分组注意力。DeltaNet 把历史压缩为状态矩阵。30 层共用 `30 × 32 × 128 × 128 × 4 = 60 MiB` GPU 空间。读 [quant.ll](../internal/compute/hip/kernels/quant.ll) 的 `delta`，每行先衰减，再用预测误差修正，最后用查询向量读取。一个 wave 是一起执行指令的一组线程，这里 32 个线程各处理 4 个数。
3. MoE 指混合专家。每层路由器从 256 个专家里选 8 个，另有一个共享专家。每个选中的专家有 gate、up、down 三块矩阵，分别用于控制通道、展开特征和投回原维度。每个 token 共访问 `40 × 8 × 3 = 960` 块专家矩阵。一次提交同一投影的 8 个专家。
4. [packed.go](../internal/compute/hip/packed.go) 通过 HIP 加载 GPU 机器码。构建脚本把 LLVM 中间表示编译成 `.hsaco`。内核 `packed_mv` 读取 Q8_0、Q4_K、Q5_K、Q6_K 等压缩权重，在参与乘法时恢复数值，用 32 位浮点累加。稠密投影常驻。专家地址表让同一批任务能混用常驻矩阵和临时上传的矩阵。
5. 专家缓存按首次访问顺序保存能放下的矩阵，空间不足就用临时区，不做淘汰。缓存键对应只读权重的起始地址，设备对象和模型配对使用，先释放设备资源再解除文件映射。当前只支持串行会话。

未缓存时，每 token 的专家上传为 637.5 MiB。4 GiB 组预热后的重复输入命中 15360/15360，专家上传为零。这里统计的是 HIP 提交的专家权重字节数，未计激活向量和地址表。8060S 共享系统内存，这个计数也不能当成 PCIe 流量。

再把预算降到 1 GiB。同轮无缓存为 10.54 token/s，开启后为 10.97 token/s。命中 5626/15360，仍要上传 408.8 MiB/token。重复同一句输入容易反复选中相同专家，4 GiB 的收益不能直接外推到长对话或不同请求。

## 如何验证

[GPU 测试](../internal/model/qwen4/gpu_test.go)用 [quant.go](../internal/model/qwen4/quant.go) 逐行展开少量真实权重核对 GPU 点积，要求绝对误差小于 0.0001。另用可以手算的输入检查状态从 1 到 1.25、不同层互不覆盖、重置后回到 1。最后用 8 MiB 小缓存同时触发命中和临时上传，核对连续生成的 ID。没有设置模型目录时这些集成测试跳过。

本次参照同级 Gufo 源码版本 `098f47ae` 下的 `src/families/qwen/qwen4exp_model/{reference,config,ngram,weights}.cpp` 和 `src/runtime/quant/ggml_dequant.cpp`，相关实现保留了 [Gufo 的 MIT 许可](../internal/model/qwen4/GUFO-LICENSE)。模型层通过 `Accelerator` 接口调用设备，当前这个基准只有 HIP 实现。

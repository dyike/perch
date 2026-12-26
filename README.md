# Perch · 栖木

Perch 是用 Go（关闭 cgo，通过 purego 直接调用 HIP / rocBLAS 与自研 AMD LLVM IR / HIP 内核）从零构建的本地多模态推理引擎，在 AMD Strix Halo（Radeon 8060S / `gfx1151`）上开发和验证。项目同时保留了从最小三字符教学模型、Qwen2.5-0.5B 到 35B MoE、Flash-Next、27B 稠密模型及原生语音识别/合成的完整演进路径与 85 篇学习笔记。

学习 AMD GPU 推理内核设计时，参考了同级目录 `../gufo` 中的 Gufo 源码，并在同机环境下与 Gufo 0.43.0 做了系统性精度核对和性能对照。第一次接触 Q、K、V 或 RoPE，可以先读[用一次真实输出看懂推理术语](docs/learn_13.md)。

## 核心特性

- **零 cgo Go + 原生 AMD GPU 内核**：通过 [purego](go.mod) 调用 ROCm HIP 与 rocBLAS，结合手写 LLVM IR 与 HIP 内核实现量化矩阵乘（WMMA / `dp4a`）、稀疏 Flash Attention、DeltaNet / GDN 融合递归、MoE 专家分组及单次 HIP Graph 解码。
- **多模态与工具调用**：Qwen4-35B-A3B 与 Qwen3.8-Flash-Next 均支持文本、图片（`mmproj-BF16.gguf` + 视觉 MTP）、语音（调用原生 Qwen3-ASR）、视频（FFmpeg 抽帧 + 音轨转写），以及客户端函数调用与[本地工具自动执行](docs/learn_45.md#本地工具自动执行)。
- **OpenAI 兼容流式 API**：支持 `POST /v1/chat/completions`、`POST /v1/responses`（SSE 贪心流式），以及独立语音服务的 `POST /v1/audio/transcriptions` 和 `POST /v1/audio/speech`（MP3 / WAV / 24 kHz 实时 PCM / SSE）。
- **长上下文与推理加速**：支持原生 1M 上下文（按需扩容 KV + 稀疏索引初筛）、多会话 SSD 前缀缓存、原生 MTP 推测解码（含历史复制与数列草稿）、可选 DFlash2 草稿模型、以及 2–8 路连续合批（Continuous Batching）。

## 支持的模型

| 模型 | CLI / API 名称 | 权重格式 | 支持形态 | 核心能力 |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4-35b-a3b` | UD-Q4_K_XL GGUF（双分片）+ `mmproj-BF16.gguf` | CLI / HTTP 流式服务 | 1M 上下文、MTP / DFlash2、SSD 前缀缓存、2–8 路连续合批、图文音视、函数调用 |
| **Qwen3.8-Flash-Next** | `flash-next` | UD-Q4_K_XL GGUF（四分片）+ 共享 Q8_0 MTP + `mmproj-BF16.gguf` | CLI / HTTP 流式服务 | 256K 上下文、HIP Graph AR 解码、7 候选 MTP、图文音视、函数调用 |
| **Qwen3-ASR 1.7B** | `qwen3-asr` | Safetensors BF16 | CLI / HTTP 语音服务 | 原生 HIP 语音转写、WAV 快速路径 / FFmpeg、长音频切分、SSE 流式输出 |
| **Qwen3-TTS 1.7B CustomVoice** | `qwen3-tts` | Safetensors BF16 + `speech_tokenizer` | CLI / HTTP 语音服务 | 原生 HIP 语音合成、9 种内置音色、风格指令、低延迟 PCM/SSE 流、长文本按句分段 |
| **Qwen3.8-27B（稠密）** | — | UD-Q4_K_XL GGUF（单文件） | HIP 引擎与基准测试 | 128K 整模（单层 256K）、单 KV 头 Flash Attention、内置第 64 层 3 候选 MTP |
| **Qwen2.5-0.5B-Instruct** | `chat` / `predict` 等 | Safetensors BF16 | CPU / HIP 教学命令 | 纯 Go BPE 分词、24 层完整前向、逐层 QKV/GQA/Block 核对与中文问答 |
| **三字符教学模型** | `run -model ...` | JSON | CPU / HIP 教学命令 | Bigram 与单层 Transformer 手算对照、KV Cache 演示 |

## 性能测试报告（AMD Radeon 8060S / gfx1151）

> **测试环境**：AMD Strix Halo（Radeon 8060S，`gfx1151`，Linux amd64，统一内存，ROCm HIP + rocBLAS；SSD 缓存使用 Samsung 990 PRO）。
> **口径说明**：所有模型均为贪心解码；吞吐单位 `tok/s` 为首词之后的输出词元数除以解码阶段耗时；实时倍率 `RTF` 为生成音频时长除以合成耗时（越高越快）。同机基线对照为 `Gufo 0.43.0`。各测试的原始数据与复现命令见对应学习笔记和 `docs/benchmarks/`。

### 1. Qwen4-35B-A3B（UD-Q4_K_XL）

#### 预填充与长上下文（单请求，空前缀冷启动）

| 场景 / 输入长度 | 配置 | Perch | Gufo 0.43.0 | 备注 / 数据来源 |
|---|---|---:|---:|---|
| 4K（4,096 tok） | 关闭 MTP，128 槽默认精度 / 低精度投影 | 1454.2 ms / **1367.6 ms**（~2995 tok/s） | 1343.2 ms（3049 tok/s） | 7 轮中位数，差距 +1.82%，[learn_83](docs/learn_83.md#4k-首批的注意力调度与门控融合) |
| 16K（16,376 tok） | 关闭 MTP，低精度投影 | **5949.7 ms**（~2752 tok/s） | 5803.8 ms（2822 tok/s） | 3 轮中位数，差距 +2.51%，[learn_83](docs/learn_83.md#复用相邻查询和缓存稀疏注意力分数) |
| 128K（131,008 tok） | FP16 KV + TiledKV + MTP | **41.08 s**（3189 tok/s） | 45.55 s（2876 tok/s） | 冷启动单次，首轮 Decode 136.11 vs 109.30 tok/s，[learn_66](docs/learn_66.md#长历史短批打分与首批验证) |
| 256K（262,080 tok） | FP16 KV + TiledKV + MTP | **86.62 s**（3026 tok/s） | 95.99 s（2730 tok/s） | 冷启动单次，首轮 Decode 129.63 vs 95.65 tok/s，[learn_66](docs/learn_66.md#长历史短批打分与首批验证) |
| 1M（1,048,512 tok） | FP16 KV + TiledKV + MTP | **413.19 s**（2538 tok/s） | 538.25 s（1948 tok/s） | 冷启动单次，首轮 Decode 106.27 vs 84.15 tok/s，[learn_66](docs/learn_66.md#长历史短批打分与首批验证) |

- **SSD 前缀缓存恢复**（FP16 KV + MTP，Samsung 990 PRO，冷进程从磁盘恢复后追加 16 词元，[ssd-prefix.csv](docs/benchmarks/p0-attention/ssd-prefix.csv)）：
  - **128K**：恢复首词 **0.91 s**（较首次计算 43.25 s 加速 **47.5×**），内存命中续写 **54 ms**
  - **256K**：恢复首词 **1.73 s**（**52.5×**），内存命中续写 **57 ms**
  - **512K**：恢复首词 **3.36 s**（**58.1×**），内存命中续写 **64 ms**
  - **1M**：恢复首词 **6.80 s**（较首次计算 438.76 s 加速 **64.5×**，目录占用 27.69 GiB），内存命中续写 **70 ms**

#### 解码速度（单请求 MTP 与多路连续合批）

23 个单请求 MTP 场景中，Perch 与 Gufo 0.43.0 吐字速度比值中位数为 **93.4%**；17 个逐字输出完全一致的场景比值中位数为 **94.6%**（Perch 合计接受率 89.0%，Gufo 80.4%，[mtp-projections.csv](docs/benchmarks/p0-attention/mtp-projections.csv)）。

| 任务 | 模式 | Perch 接受/草稿 | Perch（tok/s） | Gufo 0.43.0（tok/s） |
|---|---|---:|---:|---:|
| 短输入基准（关闭 MTP） | 单路 AR | — | 50.3–51.5 | 53.6–54.1 |
| 英文复读（`copy`） | 单路 MTP | 57 / 58 | **152.14** | 206.94 |
| 连续报数（`math`） | 单路 MTP | 33 / 35 | **134.11** | 124.96 |
| 4096 词元复读 | 单路 MTP | 13 / 13 | **113.29** | 105.66 |
| 16K 上下文续写 | 单路 MTP | 6 / 6 | **85.80** | 82.07 |
| 代码生成（`code`） | 单路 MTP | 24 / 30 | **84.13** | 97.20 |
| 中文问答（`zh`，输出有差异） | 单路 MTP | 20 / 25 | **70.26** | 89.53 |

- **连续合批**（`-batch-size`，关闭 MTP，每路生成 24 词元，3 轮中位数，[learn_68](docs/learn_68.md)）：
  - 1 路：**49.81 tok/s**｜2 路：**79.48 tok/s**（每路 39.74）｜4 路：**97.98 tok/s**（每路 24.50）｜8 路：**109.11 tok/s**（每路 13.64，总吞吐 **2.19×**）。

---

### 2. Qwen3.8-Flash-Next（UD-Q4_K_XL + 共享 Q8_0 MTP）

#### 长上下文冷启动预填充（256K 窗口，FP16 KV + TiledKV + FP16 路由初筛，关闭 MTP）

| 输入长度 | 配置 | Perch 首词耗时 | Perch 吞吐（tok/s） | Gufo 0.43.0 | 检索校验 |
|---:|---|---:|---:|---:|---|
| 32K（32,694 tok） | `GUFO=1` | **18.235 s** | **1792.96** | 18.256 s（1790.86 tok/s） | 3 / 3 |
| 128K（131,004 tok） | `GUFO=1` | **75.360 s** | **1738.37** | 75.662 s（1731.43 tok/s） | 2 / 3 |
| 128K（131,004 tok） | `GUFO=0`（FP32 Down） | **78.430 s** | **1670.33** | 75.662 s（1731.43 tok/s） | 2 / 3 |
| 256K（262,066 tok） | FP32 Down（早期基线） | 176.639 s | 1483.63 | — | 3 / 3 |

#### 稳态 AR 解码与 MTP 生成（生成 256 词元，默认深度 7，3 轮中位数）

数据来自 [learn_63](docs/learn_63.md#flash-next-直读-q8_0-预填充与单次-hip-graph-解码) 及 [perch-gdn-banked.jsonl](docs/benchmarks/flash-next/perch-gdn-banked.jsonl) / [mtp-chain.jsonl](docs/benchmarks/flash-next/mtp-chain.jsonl)（每题输出 ID 均与逐词贪心解码逐词一致；Gufo 对比含客户端流式间隔，仅作参考）。

| 场景 | 模式 | Perch（tok/s） | Gufo 0.43.0（tok/s） | 备注 |
|---|---|---:|---:|---|
| 稳态 AR（`steady64`） | 单次 HIP Graph | **32.05**（31.20 ms/tok） | 32.23（31.03 ms/tok） | 逐词一致 |
| Go LRU 缓存实现 | MTP depth=7 | **85.05** | 83.44 | 51 轮验证 |
| Python 区间合并 | MTP depth=7 | **81.12** | 82.11 | 强制回滚 + 256 词一致 |
| 数学推导（等差数列） | MTP depth=7 | **69.97** | — | 66 轮验证 |
| 矩阵分块（中文） | MTP depth=7 | **59.47** | 61.23 | 86 轮验证 |
| 数据库原理（中文） | MTP depth=7 | **51.85** | 39.04 | 102 轮验证 |
| 童话故事（中文） | MTP depth=7 | **46.70** | 37.73 | 126 轮验证 |

---

### 3. Qwen3.8-27B（UD-Q4_K_XL 稠密模型，引擎与基准验证）

FP16 KV + WMMA 128 词元分块 + 单 KV 头 Flash Attention + 内置第 64 层 MTP（深度 3，四位置 Q6_K 输出投影 + 256 列展开），生成 64 词元，数据来自 [learn_20](docs/learn_20.md#27b-长提示的-mtp-历史构建)。

| 输入长度 | 预填充首词耗时 | 预填充吞吐（tok/s） | MTP 深度 3 生成（tok/s） | 备注 |
|---:|---:|---:|---:|---|
| 4K（4,096 tok） | **6.62 s**（重复提示）/ 6.97 s | **619** / 588 | **20.76** | 3 轮中位数；无 MTP 44 tok 贪心为 11.84 tok/s |
| 8K（8,192 tok） | 14.46 s | 566 | 15.82* | *为展开优化前数据 |
| 16K（16,384 tok） | 30.95 s | 529 | 14.56* | *为展开优化前数据 |
| 32K（32,768 tok） | **66.08 s** | **496** | **17.08** | 检索 15K/66K 均完整找回三处编号 |
| 64K（65,536 tok） | — | — | **14.22** | — |
| 128K（131,072 tok） | **371.89 s** | **352** | **11.19** | 单层验证已覆盖至 256K |

---

### 4. Qwen3-ASR 1.7B & Qwen3-TTS 1.7B CustomVoice（Safetensors BF16）

原生 HIP + gfx1151 WMMA + 无损 13-bit 权重压缩（相比未压缩常驻权重，TTS 节省 **391.6 MiB**，ASR 节省 **87.3 MiB**）。本机 HTTP 预热后串行 3 次均值（排除加载时间），详见 [learn_85](docs/learn_85.md#与-gufo-0430-对照)。

| 模型与任务 | 指标 | Perch | Gufo 0.43.0 | 说明 |
|---|---|---:|---:|---|
| **Qwen3-ASR 1.7B**（10 秒英文 WAV） | 转写耗时 | **0.516 s**（~19.4× 实时） | 0.587 s（~17.0× 实时） | HTTP `verbose_json`，快约 12% |
| **Qwen3-TTS 1.7B**（单句中文，4.88 s） | 首字节延迟 / 总耗时 / 实时倍率 | **39 ms** / **1.649 s** / **2.96×** | 51 ms / 1.905 s / 2.73× | Vivian，PCM 流 |
| **Qwen3-TTS 1.7B**（两句中文，10.88 s） | 首包延迟 / 总耗时 / 实时倍率 | **40 ms** / **3.619 s** / **2.96×** | 51 ms / 4.028 s / 2.72× | 按句分段，回转写原文一致 |
| **Qwen3-TTS 1.7B**（五句长段，27.44 s） | 首包延迟 / 总耗时 / 实时倍率 | **41 ms** / **9.054 s** / **2.96×** | — | 扣除句间 160 ms 停顿计算倍率 |

---

## 快速开始

### 环境与模型目录

- **系统要求**：Linux amd64、ROCm（HIP / rocBLAS 运行库与头文件、`clang++`）、Go 1.27+（见 [go.mod](go.mod)）；处理音视频与 MP3 需本机安装 `ffmpeg` / `ffprobe`。
- **全局命令（可选）**：在仓库根目录执行 `ln -s "$PWD/scripts/perch" ~/.local/bin/perch`，即可在任意目录运行 `perch`。启动器会在源码变动时自动增量编译 GPU 内核和二进制，无需启动 Gufo 或 Python。

| 模型 | 默认目录 | 覆盖环境变量 |
|---|---|---|
| `qwen4-35b-a3b` | `~/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL` | `PERCH_QWEN4_DIR` |
| `flash-next` | `~/gufo/models/flash-next/UD-Q4_K_XL` | `PERCH_FLASH_NEXT_DIR`（MTP：`PERCH_FLASH_NEXT_MTP`） |
| `qwen3-asr` | `~/gufo/models/qwen3-asr-1.7b` | `PERCH_ASR_DIR` |
| `qwen3-tts` | `~/gufo/models/qwen3-tts-customvoice` | `PERCH_TTS_DIR` |
| Qwen3.8-27B（基准） | `~/gufo/models/qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf` | `PERCH_QWEN38_GGUF` |
| Qwen2.5-0.5B（教学） | `~/.cache/perch/Qwen2.5-0.5B-Instruct` | `PERCH_QWEN_DIR`（`./scripts/fetch-qwen` 下载） |

> 图片与视频理解需将对应模型的 `mmproj-BF16.gguf` 放在模型 `UD-Q4_K_XL` 同级目录，或通过 `-mmproj` 指定。每个进程常驻加载一个模型，切换前先退出当前进程。

### 对话与多模态（Flash-Next / Qwen4-35B-A3B）

以下示例中的 `flash-next` 均可替换为 `qwen4-35b-a3b`（HTTP 请求中的 `model` 需与启动参数一致）。

#### CLI 多轮对话

```bash
./scripts/perch run flash-next
./scripts/perch run flash-next -prompt '用 Go 实现一个 LRU 缓存' -tokens 256
```

交互指令：
- `/image photo.jpg 图中有什么？`、`/audio speech.mp3 总结这段话`、`/video clip.mp4 描述画面和对白`
- `/tools tools.json` 加载函数定义、`/tool {"temperature":"17 C"}` 回传工具结果、`/tools off` 关闭
- `/clear` 清空对话与媒体历史，`/exit` 或 `/quit` 退出
- Flash-Next 另支持 `-prompt-file` 读取单次长提示；设置 `PERCH_TOOL_DIR` 可启用本地工具自动执行。

#### HTTP 流式服务

```bash
./scripts/perch serve flash-next -addr 127.0.0.1:8080
```

服务默认只监听本机、无鉴权，使用贪心解码且仅支持流式（`stream:false` 返回 400）。支持客户端携带完整历史、图文音视内嵌媒体、函数调用及 `PERCH_HTTP_TOOL_DIR` 本地工具自动执行（详见[第 45 篇](docs/learn_45.md)与[第 84 篇](docs/learn_84.md)）。

```bash
# Chat Completions（SSE，以 [DONE] 结束，支持 stream_options.include_usage=true）
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"介绍一下杭州"}],"stream":true,"max_completion_tokens":256}'

# Responses API（SSE，读取 response.output_text.delta）
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","instructions":"用简体中文回答","input":"介绍一下杭州","stream":true,"max_output_tokens":256}'
```

### 独立语音服务（Qwen3-ASR / Qwen3-TTS）

两个语音模型各常驻独立进程，同时运行时请指定不同端口（请求示例与参数说明见[第 85 篇](docs/learn_85.md)）。

```bash
# 启动 HTTP 服务
./scripts/perch serve qwen3-asr -addr 127.0.0.1:8081
./scripts/perch serve qwen3-tts -addr 127.0.0.1:8082

# CLI 单次调用（省略 -audio / -text 进入常驻交互模式）
./scripts/perch run qwen3-tts -text '你好，欢迎使用语音服务。' -voice vivian -language zh -output hello.wav
./scripts/perch run qwen3-asr -audio hello.wav
```

| 接口 | 输入 | 输出 |
|---|---|---|
| `POST /v1/audio/transcriptions` | multipart：`file`、`model=qwen3-asr`、可选 `language` / `prompt` / `stream=true` | `json` / `verbose_json` / `text` 或 SSE 增量 |
| `POST /v1/audio/speech` | JSON：`model=qwen3-tts`、`input`、`voice`（9 种内置音色）、可选 `language` / `instructions` | MP3（默认）、WAV、24 kHz 实时 `pcm` 流或 SSE |

## 配置与进阶用法

### 使用 `perch.toml` 管理 Qwen4 启动参数

执行 `cp -n perch.example.toml perch.toml` 后编辑根目录下的 `perch.toml`（已被 Git 忽略，全部字段及中文说明见 [perch.example.toml](perch.example.toml)）。优先级：命令行参数 > 环境变量 > `[run]` / `[serve]` > `[common]` > 默认值。

```bash
./scripts/perch run qwen4-35b-a3b -print-config   # 查看生效参数，不加载权重
./scripts/perch serve qwen4-35b-a3b -config server.toml
./scripts/perch run qwen4-35b-a3b -config=none    # 忽略配置文件
```

### 常用运行选项

- **窗口与长度**：`-c` / `--context` 设置上下文窗口（Qwen4 原生上限 1,048,576，按需扩容；Flash-Next 交互与服务默认 32,768，上限 262,144），`-n` / `-tokens` 限制单次输出。
- **内存与前缀缓存**：`-kv-f16` 减半 KV 缓存显存占用；Qwen4 可用 `-ssd-cache ~/.cache/perch/qwen4 -ssd-cache-size 100GB` 启用多会话 SSD 前缀缓存，重启或切换文档自动复用最长前缀。
- **推测解码**：Qwen4 默认 128 槽混合精度 + 原生贪心 MTP（最多 7 候选，可用 `-mtp=false`、`-mtp-depth 1..3`、`-verify-graph` 或 `-dflash-model` 调整）；Flash-Next 默认加载同级 `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`（`-mtp-depth 7`，`0` 为自适应，`-mtp=false` 关闭）。
- **并发服务**：Qwen4 支持 `./scripts/perch serve qwen4-35b-a3b -batch-size 4` 开启 2–8 路连续合批（贪心解码，自动关闭 MTP）。
- **精度与预热**：`-warmup=false` 跳过启动预热；Qwen4 128 槽默认开启低精度路由/索引投影与 GDN 融合乘加，可用 `-narrow-projections=false -gdn-fma=false` 或 `-profile legacy` 恢复保守精度。

## 教学模型与代码结构

如果想从最简代码理解推理引擎的工作原理，可以从 `cmd/perch` 入手：`internal/weights` 加载权重，`internal/device` 与 `internal/compute/{cpu,hip}` 抽象 CPU / HIP 计算后端，`internal/model` 与 `internal/model/qwen4` 实现各模型前向，`internal/speech` 实现原生 ASR / TTS。

```bash
# 1. 三字符教学模型（Bigram 与单层 Transformer，支持 -backend hip 对照）
go run ./cmd/perch run -model examples/tiny/model.json -prompt a -tokens 5
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 1 -scores

# 2. Qwen2.5-0.5B-Instruct（下载约 995 MB，支持 CPU 与 ./scripts/hip-go -backend hip）
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch tokenize -model "$PERCH_QWEN_DIR" -prompt '你好，世界！'
go run ./cmd/perch qkv -model "$PERCH_QWEN_DIR" -token 0
go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2 -head 6
go run ./cmd/perch block -model "$PERCH_QWEN_DIR" -ids 0,1,2
go run ./cmd/perch predict -model "$PERCH_QWEN_DIR" -ids 0,1,2 -tokens 2
go run ./cmd/perch chat -model "$PERCH_QWEN_DIR" -prompt '中国的首都是哪里？只回答城市名。' -tokens 16
```

## 基准测试与回归

请串行运行涉及真实大模型的测试脚本，避免 GPU 显存竞争。

```bash
# Go 单元测试（CPU 与 HIP）
go test ./...
./scripts/hip-go test -count=1 ./cmd/perch ./internal/compute/hip ./internal/model/qwen4

# 端到端功能回归（对话 / API / 多模态 / 语音）
./scripts/test-perch-chat                       # Qwen4 CLI & HTTP（加 flash-next 测 Flash-Next）
./scripts/test-perch-vision flash-next          # 需先启动对应 serve，校验图文与函数调用
./scripts/test-perch-speech --gufo              # ASR + TTS 回归及 Gufo 0.43.0 对照

# Qwen4-35B-A3B 性能基准（Gufo 对照 / 长上下文 / SSD 缓存 / 连续合批）
./scripts/bench-reference --mtp-alignment       # 复用 Gufo 存档复测单请求 MTP
./scripts/bench-reference --single              # 同机串行对照单请求 Prefill + MTP
./scripts/test-context --extended               # 32K 整模、前缀复用与 MTP
./scripts/test-context --ssd-cache              # SSD 前缀缓存切换与淘汰
./scripts/test-batch                            # 1/2/4/8 路连续合批吞吐

# Qwen3.8-27B 稠密模型回归与长上下文基准
./scripts/test-dense27
```

## 学习笔记

<details>
<summary>展开查看全部 85 篇学习笔记（从三字符模型到 1M 上下文、多模态与原生语音）</summary>

1. [跟一次生成循环，看看新字符怎样变成下一步的输入](docs/learn_1.md)
2. [读懂九个权重，改一个数改变预测](docs/learn_2.md)
3. [比较 ac 和 bc，找到前文影响预测的那一步](docs/learn_3.md)
4. [用 KV cache 复用前缀，逐步核对分数和投影次数](docs/learn_4.md)
5. [从 Perch 的 MatVec 读到 Gufo 的 GPU 内核](docs/learn_5.md)
6. [在 Radeon 8060S 上逐步对照 CPU 和 GPU 分数](docs/learn_6.md)
7. [关闭 cgo 后，Go 怎样找到 AMD 的库函数？](docs/learn_7.md)
8. [用 purego 直接调用 HIP 和 rocBLAS](docs/learn_8.md)
9. [用 go list 区分编译进程序的后端和实际运行的后端](docs/learn_9.md)
10. [让权重常驻显存，用 Qwen 小模型的投影尺寸测量开销](docs/learn_10.md)
11. [按需读取 BF16 权重，核对 Qwen 第 0 层的 Q、K、V](docs/learn_11.md)
12. [对照 Gufo，拆解 Qwen 的 RoPE 和分组查询注意力](docs/learn_12.md)
13. [用两个相同的 token 读懂注意力、RoPE 和常用推理术语](docs/learn_13.md)
14. [用手算理解 SwiGLU，跑通 Qwen 的第一个完整 Transformer 层](docs/learn_14.md)
15. [从 24 层隐藏状态到下一个 token，核对缓存续算与完整重算](docs/learn_15.md)
16. [从中文字节到模型回答，手算 BPE 并读懂对话模板](docs/learn_16.md)
17. [同一份 Qwen4 权重，在 8060S 上测专家缓存和 Gufo 的差距](docs/learn_17.md)
18. [让专家中间值留在 GPU 上，用一个脚本核对精度和速度](docs/learn_18.md)
19. [从每个 token 的耗时找到瓶颈，优化量化投影与残差混合](docs/learn_19.md)
20. [在 8060S 上共享输入输出缓冲区，把 DeltaNet 卷积和归一化留在 GPU](docs/learn_20.md)
21. [跟 Gufo 学 GPU 选词与 HIP 图重放，核对第 8 个 token 的分数](docs/learn_21.md)
22. [对照 Gufo 分开测预填充、首个 token 延迟、解码和总耗时](docs/learn_22.md)
23. [跟 Gufo 学批量预填充，核对每个分量并测量加速](docs/learn_23.md)
24. [拆分预填充和解码的算子耗时，实测专家权重搬运](docs/learn_24.md)
25. [把 DeltaNet 的时间循环移到 GPU，减少状态读写](docs/learn_25.md)
26. [按需注册专家权重，合并路由读回并对照相同内存预算](docs/learn_26.md)
27. [把预填充扩到 64 个位置，复用同一专家的权重](docs/learn_27.md)
28. [对齐 Gufo 的专家容量，区分预载、按需分配和热跑](docs/learn_28.md)
29. [单独运行 Perch，验证全部 40 层专家预载](docs/learn_29.md)
30. [用整数点积计算专家投影，测量剩下的差距](docs/learn_30.md)
31. [按 16 行重排 Q8 权重，复用预填充输入](docs/learn_31.md)
32. [把 PLE 门控和卷积移到 GPU，按专家复用 Down 权重](docs/learn_32.md)
33. [跨层复用 GPU 输入，一次计算多行专家投影](docs/learn_33.md)
34. [GPU 选专家与 Q8 权重快速还原](docs/learn_34.md)
35. [让同一个波前同时写回多个专家结果](docs/learn_35.md)
36. [把 256 个位置放进一批，减少专家和循环层的中间读写](docs/learn_36.md)
37. [高频专家的八槽分组与点积循环展开](docs/learn_37.md)
38. [用 AMD 整数矩阵指令计算高频专家](docs/learn_38.md)
39. [让预填充跨层留在 GPU，并行执行两类专家](docs/learn_39.md)
40. [沿 Gufo 的预填充调用链找专家内核](docs/learn_40.md)
41. [用半精度矩阵指令融合专家 Gate、Up 和激活](docs/learn_41.md)
42. [让 Down 直接读半精度激活，缩小循环层的线程分组](docs/learn_42.md)
43. [融合残差升维与混合，将专家块扩至 64 槽并常驻归一化权重](docs/learn_43.md)
44. [独立复测第 43 步的预填充优化与跨版本词表分数](docs/learn_44.md)
45. [用 Qwen4 和 Flash-Next 进行多轮对话与本地 HTTP 流式推理](docs/learn_45.md)
46. [区分首字等待与持续出字速度](docs/learn_46.md)
47. [单步 GPU 解码、跨轮复用和 MTP 验证](docs/learn_47.md)
48. [让一次普通 Decode 只提交一张 HIP Graph](docs/learn_48.md)
49. [合并 Decode 的八个路由专家和共享专家](docs/learn_49.md)
50. [MTP 推测解码提速与草稿置信度](docs/learn_50.md)
51. [自动选择 MTP 候选数和部分回滚](docs/learn_51.md)
52. [减少草稿重复计算，按语言缩小词表并控制验证成本](docs/learn_52.md)
53. [固定序列回放、双行验证和免复制回滚](docs/learn_53.md)
54. [Gufo 八次命中分析、历史文本回放与七候选验证](docs/learn_54.md)
55. [分离草稿词表、权重量化与主干舍入对 MTP 命中的影响](docs/learn_55.md)
56. [用 AMD GPU 整数点积检查主干选词](docs/learn_56.md)
57. [把混合精度预填充和 Q4_K 草稿接入默认聊天与服务](docs/learn_57.md)
58. [预填充同时复用输入和权重，保持整数点积与累加顺序](docs/learn_58.md)
59. [跟着 Gufo 用 AMD 整数矩阵指令加速长输入预填充](docs/learn_59.md)
60. [把预填充的专家分组移到 AMD GPU，减少每层的主机等待](docs/learn_60.md)
61. [回放 40 层真实专家权重，优化门控和升维矩阵的工作组大小](docs/learn_61.md)
62. [对照 Gufo v0.43.0，梳理单卡专家复用和 Q6_K 词表投影](docs/learn_62.md)
63. [复用相邻词元的专家权重，加速 Q8 主干与 Q6_K 词表投影](docs/learn_63.md)
64. [根据近期命中情况调整 MTP 草稿长度和验证门槛](docs/learn_64.md)
65. [读懂英文聊天指标，核对 Perch 与 Gufo 的性能和服务能力](docs/learn_65.md)
66. [长上下文、GPU 稀疏注意力和逐层 KV 扩容](docs/learn_66.md)
67. [DFlash2 并行草稿和六组逐词对照](docs/learn_67.md)
68. [连续合批，比较 1、2、4、8 路 GPU 解码](docs/learn_68.md)
69. [多会话 KV 缓存、动态扩容和淘汰](docs/learn_69.md)
70. [16K 下的 MTP 首次验证、预热吞吐和总耗时](docs/learn_70.md)
71. [两个查询头共享一次 KV 读取](docs/learn_71.md)
72. [消除十次注意力层的主机等待](docs/learn_72.md)
73. [让矩阵结果连续写回显存](docs/learn_73.md)
74. [QKV 投影、循环层卷积和 W8A8 输入复用](docs/learn_74.md)
75. [按需计算末层路由专家与 Prefill 复测](docs/learn_75.md)
76. [同机复测 Gufo 0.43.0 的短输入与 4K Prefill](docs/learn_76.md)
77. [预填充分块扩到 512，修复专家槽号上限](docs/learn_77.md)
78. [用 AMD 矩阵指令加速长输入 Prefill](docs/learn_78.md)
79. [4K 输入下的专家权重复用与分块上限](docs/learn_79.md)
80. [4K Prefill 的 GPU 时间花在哪里](docs/learn_80.md)
81. [让四路混合按需重建归一化向量](docs/learn_81.md)
82. [对照 Gufo 优化 Prefill 专家矩阵、路由与 BF16 投影](docs/learn_82.md)
83. [长上下文注意力与 MTP 验证](docs/learn_83.md)
84. [把图片接入 Qwen4 和 Flash-Next](docs/learn_84.md)
85. [原生语音识别和语音合成服务](docs/learn_85.md)

</details>

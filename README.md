# Perch · 栖木

Perch 是用 Go 学习多模态推理引擎构建的项目，目前在 AMD Strix Halo（gfx1151）上开发和验证。CPU 和 HIP 后端都支持两个三字符示例：bigram 只看最后一个字符，单层 Transformer 可以读取前文。

学习 AMD GPU 推理时，参考同级目录 `../gufo` 中的 Gufo 源码，用 Perch 的 Go 实现核对计算过程。

第一次接触 Q、K、V 或 RoPE，可以先读[用一次真实输出看懂推理术语](docs/learn_13.md)。

## 启动推理引擎（Linux AMD gfx1151）

准备好 ROCm 和本地权重后，选择一种方式启动。两个命令都常驻加载一次模型，切换方式前先退出当前进程。下文的 `flash-next` 也可换成 `qwen4-35b-a3b`，请求里的模型名应与启动参数一致。

### CLI 多轮对话

```bash
./scripts/perch run flash-next
```

逐行输入问题，回答会边生成边显示。`/clear` 清空历史，`/exit` 或 `/quit` 退出。用 `/image photo.jpg 图中有什么？`、`/audio speech.mp3 总结这段话`、`/video clip.mp4 描述画面和对白` 提问，`/tools tools.json` 加载函数定义，`/tool 结果` 回传结果。脚本仍可用 `-prompt` 传入单次提问，Flash-Next 另支持 `-prompt-file`。

### HTTP 流式服务

```bash
./scripts/perch serve flash-next -addr 127.0.0.1:8080
```

只提供下面两个 POST 接口。服务默认监听本机，无鉴权。另开终端，用 `curl -N` 实时查看 SSE 事件。

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"介绍一下杭州"}],"stream":true,"max_completion_tokens":256}'

curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","instructions":"用简体中文回答","input":"介绍一下杭州","stream":true,"max_output_tokens":256}'
```

- Chat Completions 从 `choices[0].delta.content` 读取文本，以 `[DONE]` 结束。设置 `stream_options.include_usage=true` 可以在结束前获取用量。
- Responses 从 `response.output_text.delta` 读取文本。正常完成时发送 `response.completed`，达到长度上限时发送 `response.incomplete`。支持字符串或消息数组作为 `input`。
- 两个接口均使用贪心解码，省略 `temperature` 或设为 0。默认流式，显式 `stream:false` 返回 400。使用 SDK 时请显式启用流式读取。多轮请求需自行提交完整历史，以用户消息或工具结果结束。暂不支持 `previous_response_id` 或模型列表。
- 两个接口均支持[函数调用](docs/learn_45.md#函数调用)和[图片、语音、视频](docs/learn_84.md)。可以由客户端回传结果，也可以[启用本地工具自动执行](docs/learn_45.md#本地工具自动执行)。
- 图片和视频帧沿用模型的 MTP 设置，按需加载对应的 `mmproj-BF16.gguf`。音视频解码依赖 FFmpeg，语音转写使用 Perch 原生 Qwen3-ASR。

### 独立语音服务

Perch 直接加载本地 Qwen3-ASR 1.7B 和 Qwen3-TTS 1.7B CustomVoice 的 Safetensors 权重。每个进程常驻一个模型。两个服务同时运行时请分配不同端口。

```bash
./scripts/perch serve qwen3-asr -addr 127.0.0.1:8081
./scripts/perch serve qwen3-tts -addr 127.0.0.1:8082
```

| 接口 | 请求 | 输出 |
|---|---|---|
| `POST /v1/audio/transcriptions` | multipart 的 `file` 和 `model=qwen3-asr` | JSON、文本或 SSE 增量 |
| `POST /v1/audio/speech` | JSON 的 `input`、`voice` 和 `model=qwen3-tts` | MP3、WAV、PCM 流或 SSE |

CLI 省略 `-audio` 或 `-text` 即可交互。详见[语音服务、请求示例和实测](docs/learn_85.md)。

```bash
./scripts/perch run qwen3-asr -audio speech.wav
./scripts/perch run qwen3-tts -text '你好，欢迎使用语音服务。' -voice vivian -language zh -output hello.wav
```

## 快速体验 Qwen4-35B-A3B（Linux AMD gfx1151）

准备好 [第 45 步](docs/learn_45.md) 所用的 ROCm 环境与 GGUF 分片后，任选一种启动方式。启动器自动构建，无需运行 Gufo 服务。

```bash
./scripts/perch run qwen4-35b-a3b
./scripts/perch run qwen4-35b-a3b -prompt '用一句话介绍杭州' -tokens 64
./scripts/perch serve qwen4-35b-a3b
```

### 用一个文件管理启动参数

首次使用执行 `cp -n perch.example.toml perch.toml`，编辑项目根目录的 `perch.toml` 后重启。这个文件已被 Git 忽略。[带中文注释的模板](perch.example.toml)列出了可用选项。比如在 `[common]` 里把 `ssd-cache` 改为 `"~/.cache/perch/qwen4"` 就能启用磁盘缓存，`ssd-cache-size` 控制总容量。只想给聊天启用时，把这两项移到 `[run]`。

命令行参数优先，其次是模型目录环境变量 `PERCH_QWEN4_DIR`、当前命令的 `[run]` 或 `[serve]`、`[common]`、程序默认值。文件中使用完整参数名，路径相对配置文件解析，支持 `~/`。可用 `-config 文件路径` 或环境变量 `PERCH_CONFIG` 指定另一份文件，前者优先。未指定且没有本地文件时沿用内置默认值。

```bash
./scripts/perch run qwen4-35b-a3b -print-config     # 查看生效参数，不加载模型
./scripts/perch serve qwen4-35b-a3b -config server.toml
./scripts/perch run qwen4-35b-a3b -config=none      # 本次忽略配置文件
```

### 常用选项

`run` 和 `serve` 默认生成到模型给出结束标记或上下文用完。用 `-c 32768`（`--context`）指定输入、历史和输出共享的窗口，用 `-n 1024`（`--max-tokens` 或 `-tokens`）单独限制每次回答。HTTP 请求可以用 `max_completion_tokens` 或 `max_tokens` 覆盖服务的默认输出长度。

单请求可以加 `-kv-f16` 压缩键值缓存，可能改变输出。加 `-verify-graph` 可试用 MTP 验证子图，默认关闭。用 `./scripts/test-verify --graph` 对比两条路径的输出、接受数和吐字速度。

交互模式用 `/clear` 清空历史、`/exit` 退出。要在任意目录使用 `perch`，可在项目根目录执行 `ln -s "$PWD/scripts/perch" ~/.local/bin/perch`，确保该目录已在 PATH 中。

普通 HIP 融合路径按本地模型的原生窗口设置上限（1,048,576 个词元），缓存按需扩容，实际可用长度取决于内存。默认 FP32 KV 整模验证到 128K。用 `-kv-f16` 已跑通 1M 整模，重复输入分段读入累计约 10 分 52 秒，缓存后追加一个词元的首词等待约 37 毫秒。DFlash2 模式仍限 16K，整步 HIP Graph 和主机解码仍限 2K。运行 `./scripts/test-context --extended` 检查 32K 整模推理、缓存复用和 MTP。见[长上下文验证范围](docs/learn_66.md#原生窗口与验证范围)。

用 `./scripts/perch run qwen4-35b-a3b -kv-f16 -ssd-cache "$HOME/.cache/perch/qwen4" -ssd-cache-size 100GB` 启用[多会话 SSD 前缀缓存](docs/learn_66.md#ssd-前缀缓存)。切换文档或重启后自动匹配最长可用前缀，分支共享已有 KV 块。容量不足时先淘汰最久未用的恢复点。运行 `./scripts/test-context --ssd-cache` 验证切换和淘汰，`./scripts/test-context --ssd` 复测 128K 到 1M。

多人服务可用 `./scripts/perch serve qwen4-35b-a3b -batch-size 4` 开启[连续合批](docs/learn_68.md)和[多会话缓存](docs/learn_69.md)。2 到 8 路使用贪心解码。个人聊天默认仍使用原生 MTP。可选 [DFlash2 草稿模型](docs/learn_67.md)用 `./scripts/download-dflash` 下载，运行时通过 `-dflash-model` 指定 GGUF 文件。

交互和服务启动时会先预热，再显示就绪，时间计入启动总耗时。用 `-warmup=false` 跳过。单次 `-prompt` 直接处理你的问题。

普通 `run` 和 `serve` 默认开启混合精度计算（`mixed-precision = true`），每批预填充最多 4096 个词元（`prefill-batch`）。`expert-slots = 128` 表示同一专家每组最多处理 128 个路由条目，宽批使用 FP16 专家输出和 BF16 残差。单请求贪心 MTP 的继续预测阈值为 0.75。运行 `./scripts/test-prefill --gufo` 对照两套参数，使用 `./scripts/test-prefill --experts` 单独对比专家内核改动，4K Prefill 实测耗时缩短 6.49%，见[第 82 步](docs/learn_82.md)。

128 槽模式在大批预填充时默认启用 [FP16 专家路由和 BF16 索引、PLE 投影](docs/learn_82.md#可选的-fp16-路由与-bf16-投影)和 GDN 融合乘加。舍入可能改变生成内容。可用 `-narrow-projections=false -gdn-fma=false` 恢复原有精度设置。运行 `./scripts/test-prefill --narrow` 对比开关前后的耗时与生成结果。

用 `./scripts/bench-reference --single` 同机串行测 Gufo 0.43.0 和 Perch 的单请求 MTP。Perch 使用 FP16 KV、4096 分块和混合精度，关闭验证图。输入包含 1023、1024、1025、2047、4095、4096，另测中文、代码和复读等任务。每题预热一次，正式测三次。查看输出目录的 `results/comparison.csv`，结合 `same_text` 和 `same_cache` 判断差距。该命令不修改 `perch.toml`。

[Gufo 0.43.0 性能对照](docs/benchmarks/gufo-0.43.0/comparison.csv)覆盖预填充、解码、MTP、DFlash2、上下文复用和并发。用 `./scripts/bench-reference --mtp-alignment` 单独复测[单请求 MTP](docs/learn_83.md#单请求-mtp-与-gufo-0430-对照)，核对输出、命中率和验证吞吐量。用 `./scripts/bench-reference --reuse-gufo` 读取已保存的 Gufo 结果，只重测 Perch。用 `./scripts/bench-reference` 重新采集两端。

用 `-profile mixed` 切回 1024 分块和原有精度，启用 GPU 解码、前缀复用和 Gufo 风格的 MTP 推测解码，每轮最多提出 7 个候选。预填充按矩阵形状选择 FP16 或 INT8，整数投影在 96 个位置起对适配的矩阵使用 AMD 整数矩阵指令，每块覆盖 32 个位置和 16 行权重。短输入继续使用原有点积路径。草稿使用 Q4_K 常用词表并补查汉字，主干验证仍使用完整词表。混合精度可能改变输出。用 `-profile legacy` 恢复上一版精度和自动策略。运行 `./scripts/test-mixed` 可验证 mixed 路径，追加 `--gufo` 验证默认路径，使用 `--compare` 可复现[第 58 步](docs/learn_58.md)的新旧分块对照。使用 `--wide` 可复现[第 59 步](docs/learn_59.md)的长输入对照。完整预载专家后，默认混合精度路径支持在 GPU 上完成预填充的专家分组。用 `./scripts/test-mixed --moe` 对照耗时和主机同步次数。

`-profile mixed` 的 Gufo 风格策略会结合近期命中记录调整草稿长度。用 `./scripts/test-mtp-policy` 对照固定门槛与当前策略，查看接受数、验证数、跳过数、回滚数和解码速度，详见[第 64 步](docs/learn_64.md)。

对照测试可加 `-mtp=false` 关闭推测，或用 `-mtp-depth 1`、`-mtp-depth 2`、`-mtp-depth 3` 限制候选数。加 `-reuse=false` 可对照完整重算。`./scripts/test-mtp-depth` 一次对比关闭、自动和三档手动设置，`./scripts/test-decode` 检查中文聊天、取消请求和前缀复用。见[第 51 步](docs/learn_51.md)。运行 `./scripts/test-draft` 可对比[第 52 步](docs/learn_52.md)优化前后的首词时间、草稿和主干验证耗时。

用 `./scripts/test-verify` 可固定相同的 token 序列，对照单行和双行计算成本，查看每个候选的置信度及回滚次数。详见[第 53 步](docs/learn_53.md)。

`-mtp-policy default` 随配置选择策略。可用 `-mtp-policy auto` 单独切换至最多 3 个候选的自动策略，指定手动深度也会自动选择它。显式指定 `-mtp-policy gufo` 需要开启 MTP 并保持 `-mtp-depth 0`。运行 `./scripts/test-trajectory` 可对照固定文本回放和真实生成，见[第 54 步](docs/learn_54.md)。

运行 `./scripts/test-precision --bench` 可在 AMD GPU 上对照预填充精度、Q4_K 草稿和四行共用权重的真实生成结果，见[第 56 步](docs/learn_56.md)。

实验性整步 HIP Graph 可通过 `./scripts/perch run qwen4-35b-a3b -decode-graph` 启用，服务入口也支持这个参数。需要额外约 11 GiB 的统一内存，不能与 `-mtp` 同开。对照测试见[第 48 步](docs/learn_48.md)。

## Qwen3.8-Flash-Next 参数

交互和 HTTP 默认使用 32768 词元窗口，生成到结束标记或剩余窗口用完。用 `-c` 或 `-context` 指定窗口，用 `-n`、`-tokens` 或 `-max-tokens` 限制每次输出。单次提问默认最多生成 128 个词元。

```bash
./scripts/perch run flash-next -prompt '用 Go 实现一个 LRU 缓存' -tokens 256
```

默认从 `~/gufo/models/flash-next/UD-Q4_K_XL` 读取主模型，开启 MTP，[草稿深度上限为 7](docs/learn_63.md)。用 `-mtp=false` 关闭，或用 `-mtp-depth 0` 启用自适应深度。

启动器在主模型目录的同级目录中查找 `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`。默认文件缺失时会提示并切回逐词解码。显式开启 MTP、指定深度或通过 `-mtp-model`、`PERCH_FLASH_NEXT_MTP` 指定路径时，文件缺失会报错。

## 推理引擎目标

首个小模型目标选用 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)。Perch 已能读取真实 BF16 权重，运行全部 24 层并连续预测 token ID。已接入纯 Go 分词器，支持中文单轮问答。

模型通过 [compute.Backend 和 compute.Device](internal/compute/backend.go) 使用计算与权重准备接口。[device.Open](internal/device/open.go) 选择设备，调用方通过 `Prepare` 和 `Close` 管理只读权重和设备资源。当前可选 CPU 和 AMD HIP。计划为 Mac 和 NVIDIA 分别接入 Metal 和 CUDA，复用同一组[结果对照测试](internal/device/open_test.go)。

## 在 Radeon 8060S 上对比 Qwen4-35B-A3B

专用基准直接读取本地 Gufo 的两片 UD-Q4_K_XL 权重。需要 Linux amd64、ROCm LLVM、HIP 和 rocBLAS。默认访问本机 8732 端口。脚本会构建 GPU 内核、运行真实权重测试，串行测 Gufo 和 Perch 的不同执行路径，并保存日志到 `build/bench/`。只测 Perch 可加 `-gufo=false`。

```sh
./scripts/test-qwen4
PERCH_PROFILE=1 ./scripts/test-qwen4 -tokens 7
./scripts/test-qwen4 -probe-prefix
./scripts/bench-stages
./scripts/profile-stages
./scripts/bench-experts
./scripts/bench-prefill
```

已支持中英文多 token 纯文本输入。矩阵投影和循环状态更新在 AMD GPU 上运行，仍有部分算子在主机上执行。模型和术语见[第 17 篇](docs/learn_17.md)，专家优化见[第 18 篇](docs/learn_18.md)。加上 `PERCH_PROFILE=1` 会记录分项耗时，并对比通用内核、专用内核和 GPU 残差混合，见[第 19 篇](docs/learn_19.md)。默认基准对照共享内存映射和 GPU 循环层优化，见[第 20 篇](docs/learn_20.md)。第 21 步将选词放到 GPU 上，增加了 HIP 图重放和[固定前缀分数对照](docs/learn_21.md)。

使用 `./scripts/bench-stages` 比较 5 种输入长度下的预填充、首个 token 延迟、解码和总耗时。逐轮 CSV 与 `medians.csv` 保存在 `build/bench/stages-*/`。默认同时测逐位置和最多 4096 个 token 一批的预填充，传入 `-compare-prefill=false` 可跳过逐位置对照。查看[计时口径](docs/learn_22.md)、[批处理实测](docs/learn_23.md)和[中位数数据](docs/learn_23.csv)。

使用 `./scripts/profile-stages` 查看[专家搬运与同步等待](docs/learn_24.md)等分项耗时。使用 `./scripts/bench-stages -compare-prefill=false -compare-state` 单独对照[循环层批处理](docs/learn_25.md)。

使用 `./scripts/bench-experts` 对照 4 GiB 设备缓存、6 GiB 设备缓存、按需注册 GGUF 文件和混合方案。默认推理合并路由打分与残差混合的读回，额外注册文件页须显式指定 `-register-mib`。见[第 26 步](docs/learn_26.md)。

使用 `./scripts/test-prefill` 在同一份常驻权重上交替测试 e19cb83 和当前 HIP 内核，自动校验生成结果并汇总 64、128、256、4096 输入的耗时中位数。使用 `./scripts/test-prefill --batch` 固定内核，对照 512 与 1024 分块。使用 `./scripts/test-prefill --wmma` 固定分块，对比矩阵注意力和 BF16 分块投影启用前后的性能。请串行运行模型测试，避免显存竞争。见[第 75 步](docs/learn_75.md)。

使用 `./scripts/test-prefill --profile` 查看 4K 输入的 GPU 内核耗时。使用 `./scripts/compare-prefill-scores febbe70 --long` 对照长输入的完整词表分数。见[第 80 步](docs/learn_80.md)。

使用 `./scripts/bench-prefill` 单独比较 32、64、128、256 个输入 token 的首个预测。默认只测 Perch 混合精度路径，不访问 Gufo。加 `REQUIRE_EAGER=true` 可检查是否完成了[全部专家预载](docs/learn_29.md)。使用 `GUFO=true ./scripts/bench-prefill` 可重测 Gufo 和三种 Perch 路径。默认每批最多 512 个位置，使用整数点积计算路由专家。混合精度可能改变选词。指定 `DOT_EXPERTS=false` 可单独关闭整数点积，`PROFILE_DOT=true` 会额外测量两条路径的分项耗时。见[第 30 步](docs/learn_30.md)。

Qwen4 基准默认按全部主干路由专家的大小设置设备缓存目标（20400 MiB）。可用内存充足时预载，否则按需分块增长，保留 4 GiB 余量。查看日志中的 `eager`、`device_experts_mib` 和 `allocated_mib`，区分预载、有效权重和实际分配。用 `GUFO=true CACHE_MIB=4096 REGISTER_MIB=2048 ./scripts/bench-prefill` 复现旧预算。见[第 28 步](docs/learn_28.md)。

使用 `./scripts/profile-dense` 按实际矩阵形状测量 GPU 稠密投影。Qwen4 混合精度预填充默认重排 Q8 权重，额外占用约 1.74 GiB。用 `Q8_TILES=false ./scripts/bench-prefill` 关闭。用 `MODES="untiled mixed" PROFILE_TILES=true ./scripts/bench-prefill` 对照两种布局的整段耗时和分项数据。见[第 31 步](docs/learn_31.md)。

使用 `PERCH_MMQ=1 ./scripts/bench-prefill` 试用高频专家的整数矩阵投影。默认关闭，分组和求和顺序可能影响选词。见[第 38 步](docs/learn_38.md)。

使用 `PERCH_PAIR=1 PERCH_MMQ=1 ./scripts/bench-prefill` 试用 Gate、Up 与激活融合。需要完整预载专家，默认关闭。见[第 41 步](docs/learn_41.md)。

使用 `PERCH_HALF_DOWN=1 ./scripts/bench-prefill` 让专家 Down 直接读取半精度激活。该实验选项同时开启 Gate 和 Up 融合，需要完整预载专家。循环层的八线程分组默认启用。见[第 42 步](docs/learn_42.md)。

## 用 Qwen 进行中文单轮问答

在仓库根目录执行。首次下载约 995 MB，后续只校验已有文件。每次运行 `chat` 都会新建会话。分词器和对话模板见[第 16 篇](docs/learn_16.md)。

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch tokenize -model "$PERCH_QWEN_DIR" -prompt '你好，世界！'
go run ./cmd/perch chat -model "$PERCH_QWEN_DIR" -prompt '中国的首都是哪里？只回答城市名。' -tokens 16
```

在已配置 HIP 和 rocBLAS 的 AMD 机器上也可以运行以下命令。两种方式在本机都输出 `北京`。

```sh
./scripts/hip-go run ./cmd/perch chat -model "$PERCH_QWEN_DIR" -backend hip -prompt '中国的首都是哪里？只回答城市名。' -tokens 16
```

## 运行教学模型

在仓库根目录执行：

```sh
go run ./cmd/perch run -model examples/tiny/model.json -prompt a -tokens 5
go test ./...
```

命令输出新增的五个字符 `bcabc`。示例权重的每一列对应一个输入字符，每一行对应一个候选输出字符。修改一列中的最大值位置，再运行命令，就能看到该字符后面的预测发生变化。

## 读取真实 Qwen 权重

模型和分词器保存在用户缓存中。命令接收 token ID，打印第 0 层旋转位置编码之前 Q、K、V 的长度和前五个值。详见[第 11 篇](docs/learn_11.md)。

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch qkv -model "$PERCH_QWEN_DIR" -token 0
./scripts/hip-go run ./cmd/perch qkv -model "$PERCH_QWEN_DIR" -token 0 -backend hip
```

## 用 24 层 Qwen 连续预测两个 token

沿用上面的模型目录。下面两条命令都应依次选中 ID 16 和 15。每个进程加载一次整套权重，后续生成复用各层的 KV 缓存。完整计算过程和内存开销见[第 15 篇](docs/learn_15.md)。

```sh
go run ./cmd/perch predict -model "$PERCH_QWEN_DIR" -ids 0,1,2 -tokens 2
./scripts/hip-go run ./cmd/perch predict -model "$PERCH_QWEN_DIR" -ids 0,1,2 -tokens 2 -backend hip
```

## 观察第 0 层分组查询注意力

沿用上面的模型目录。以下命令观察相邻的两个查询头如何读取不同的 KV 头。程序会计算所有头，`-head` 只选择打印哪一组注意力权重。与 Gufo 的源码对照见[第 12 篇](docs/learn_12.md)。

```sh
go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2 -head 6
./scripts/hip-go run ./cmd/perch attention -model "$PERCH_QWEN_DIR" -ids 0,1,2 -head 7 -backend hip
```

## 跑通 Qwen 的第一层

`block` 先让每个位置读取它能看见的前文和自身，再用前馈网络单独处理每个位置。每行显示这个位置的 896 个输出值中的前五个。见[第 14 篇](docs/learn_14.md)。

```sh
go run ./cmd/perch block -model "$PERCH_QWEN_DIR" -ids 0,1,2
./scripts/hip-go run ./cmd/perch block -model "$PERCH_QWEN_DIR" -ids 0,1,2 -backend hip
```

## 教学模型的代码入口

从 `cmd/perch` 开始读。它通过 `internal/weights` 加载权重，选好模型和后端，再调用 `engine.NewSession` 创建会话。`internal/engine` 借助 `internal/tokenizer` 将提示词转换成字符 ID，每步调用 `internal/model` 得到 logits，再选择得分最高的字符。`internal/compute/cpu` 实现模型用到的矩阵向量乘法。

Transformer 默认使用每个会话独立的 KV cache，可用 `-kv-cache=false` 对照完整重算。

## 用 AMD GPU 计算矩阵向量乘法

默认使用 CPU。GPU 路径在 Linux amd64 的 gfx1151 上验证过，需要 HIP 和 rocBLAS 运行库。环境配置见[第 8 篇](docs/learn_8.md)。

```sh
./scripts/hip-go run ./cmd/perch run -backend hip -model examples/attention/model.json -prompt ac -tokens 3 -scores
./scripts/hip-go test -count=1 ./...
```

`internal/compute/hip` 在 GPU 上计算各层的 MatVec。注意力打分、softmax、KV cache 和字符选择仍由 CPU 处理。

脚本设置 `CGO_ENABLED=0` 和 `-tags hip`。Go 通过 purego 直接调用 AMD 提供的 HIP 和 rocBLAS，项目无需编译 C/C++。

## 用同一个末尾字符观察注意力

```sh
go run ./cmd/perch run -model examples/attention/model.json -prompt ac -tokens 1 -scores
go run ./cmd/perch run -model examples/attention/model.json -prompt bc -tokens 1 -scores
```

标准输出分别为 `a` 和 `b`。`-scores` 在标准错误中按词表顺序显示三个候选字符的分数。可以把模型路径换成 `examples/tiny/model.json` 做对照。

手算 `ac` 的最后一步：示例把 a、b、c 分别表示成 [1, 0]、[0, 1]、[0, 0]。末尾 c 的查询向量为零，对两个位置的注意力分数都是零。softmax 因而给两个位置各一半权重，合起来是 [0.5, 0]。加上 c 自身的零向量后，前馈层和残差相加得到 [1, 0]，输出投影给 a、b、c 的分数分别为 1、0、0。把前文换成 b，同样的计算得到 0、1、0。

前向计算在 `internal/model/transformer.go`。这个手工设权重的教学模型只有一个头，为方便手算省略位置编码和归一化，注意力输出投影取恒等映射。因此它能区分上述两段前文，但对末尾字符相同、其余字符仅交换顺序的提示词会给出相同分数。

## 学习笔记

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

# 85. 原生语音识别和语音合成服务

## 启动与验证

在 Linux AMD gfx1151 上，启动器用 ROCm 的 clang++ 编译 [HIP 运算](../internal/speech/ops.hip)，Go 通过 purego 调用 `build/speech.so` 和 rocBLAS。需要 HIP 与 rocBLAS 开发头文件、设备端 bitcode 和运行库。[WAV 快速路径](../cmd/perch/pcm.go)直接读取标准 16 kHz 单声道 PCM16 WAV。其他输入的解码、重采样和 MP3 输出由 FFmpeg 负责。推理直接读取本地权重，无需启动 Gufo 或 Python。

| 模型 | 默认目录 | 环境变量 |
|---|---|---|
| Qwen3-ASR 1.7B | `~/gufo/models/qwen3-asr-1.7b` | `PERCH_ASR_DIR` |
| Qwen3-TTS 1.7B CustomVoice | `~/gufo/models/qwen3-tts-customvoice` | `PERCH_TTS_DIR` |

保留模型配置、分词文件、Safetensors 和 TTS 的 `speech_tokenizer` 子目录。两个命令也接受 `-dir`。每个进程常驻一个模型，一次处理一个请求，忙时返回 429。服务默认只监听本机，无鉴权。在两个终端分别运行下列命令。

```bash
./scripts/perch serve qwen3-asr -addr 127.0.0.1:8081
./scripts/perch serve qwen3-tts -addr 127.0.0.1:8082
```

先合成语音，再把结果送回 ASR。

```bash
curl -fS http://127.0.0.1:8082/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","voice":"vivian","language":"zh","input":"你好，今天是星期五，欢迎使用语音服务。","response_format":"wav"}' \
  -o hello.wav
curl -N http://127.0.0.1:8081/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@hello.wav -F stream=true
```

- ASR 接受 multipart 的 `file`、`model`、`language`、`prompt` 和 `response_format`。整个请求最多 32 MiB。普通响应可选 `json`、`verbose_json` 或 `text`。设置 `stream=true` 后上传完整文件，再依次读取 `transcript.text.delta` 和 `transcript.text.done`。
- TTS 默认返回 MP3。WAV 和 MP3 在合成结束后返回。实时播放用 `response_format:"pcm"`，输出单声道 24 kHz 有符号 16 位小端样本。可再加 `stream_format:"sse"` 读取 `speech.audio.delta` 中的 Base64 音频和 `speech.audio.done`。首帧生成后立即发送 80 毫秒音频，随后逐步增大批次，每批最多 12 帧。
- CustomVoice 支持 vivian、serena、uncle_fu、ryan、aiden、ono_anna、sohee、eric 和 dylan。可通过 `instructions` 控制朗读风格。当前使用贪心解码，主声码重复惩罚为 1.05。整个请求的文本与风格指令含特殊标记最多 768 个词元。每句最多生成 1023 帧，约 82 秒。
- [CLI](../cmd/perch/speech.go) 省略 `-audio` 或 `-text` 后常驻读取多行，输入 `/exit` 退出。ASR 每行给一个文件路径。TTS 每行合成一个文件，第二个起追加编号，`-output -` 将 PCM 直接写入标准输出。

```bash
./scripts/perch run qwen3-tts -voice ryan -language en -text 'Hello from Perch.' -output hello.wav
./scripts/perch run qwen3-asr -audio hello.wav
```

## 两个模型如何共用计算后端

[权重加载器](../internal/speech/gpu.go)校验 Safetensors 张量边界，把大矩阵保留为 BF16。一两行输入时，[HIP 内核](../internal/speech/ops.hip)对常用宽度展开循环，用一次线程块同步完成矩阵向量乘法的归约。声码预测器每帧的第一步有两行输入，同一线程用一份 BF16 权重分别累加两个结果。权重读取使用非临时加载提示，减少对反复使用的激活值的缓存干扰。批量前向将激活值转为 BF16，使用 FP32 累加，省去整块权重的 FP32 展开。对解码器和 ASR 编码器的部分投影矩阵，加载时在每行末尾补 128 字节，让相邻行的读取地址错开。逻辑宽度保持不变。批量投影使用 gfx1151 WMMA，每个波前计算 32 个位置和 32 个输出通道，末批只写入有效位置。其余矩阵依形状使用原有的短输入内核或 rocBLAS。每次请求重置临时空间和 KV 位置，保留模型权重。

在 aef7095 中，按本机两个模型的权重形状计算，行填充为 ASR 增加约 97.4 MiB 设备内存，为 TTS 增加约 71.6 MiB。

声码预测器和 ASR 输出层每次只处理一两行输入，速度受权重读取带宽影响。加载器用 `loadVectors` 检查权重。若整个分片中每个 BF16 值的第 12 至 14 位都为 `011`（最低位编号为 0），则 `compactTiles` 只存其余 13 位，`readCompact` 在乘加前还原全部 16 位。任一值不满足条件时保留该分片的完整 BF16。ASR 词表按每 8192 行分片，按原顺序拼接分数再统一选词。

TTS 主模型的 2048 列投影也使用此布局。预填充时，`expandTiles` 在临时空间中只展开当前投影，补齐行间距后交给 WMMA。逐帧解码时直接从压缩权重读取。6144 列的下投影仍保留带行填充的 BF16。

本机 TTS 声码预测器的 51 个候选矩阵中有 47 个可压缩，主模型的 168 个候选矩阵中有 146 个可压缩，ASR 的 19 个词表分片中有 15 个可压缩。相对 aef7095，按常驻权重分配大小计算，TTS 节省约 391.6 MiB，ASR 节省约 87.3 MiB。实际节省量取决于检查点。

[单词元解码](../internal/speech/transformer.go)将 Q、K、V 投影合成一次内核启动，将门控与上投影合成另一次。V 直接写入缓存，K 在归一化和旋转位置编码后写入缓存。在无偏置且不需要额外缩放的单词元路径中，注意力输出投影和 MLP 下投影直接累加到残差，省去中间结果的写回和单独的加法内核。注意力内核按 64 和 128 两种头维度展开，每次读取 4 个浮点数。

[ASR](../internal/speech/asr.go)在 16 kHz 波形上使用 25 ms Hann 窗、10 ms 步长和 128 个 Mel 频带。每 100 帧经过三次步长为 2 的卷积后得到 13 个向量，尾块仅保留有效位置。24 层双向编码器输出投影到 2048 维，替换语音占位符。28 层文本解码器识别语言和转写边界，按完整 UTF-8 输出增量。GPU 分两级选出最高分词元，每步只回传一个编号。超过 30 秒的录音在段末附近找低能量点切分。

[TTS](../internal/speech/tts.go)将文本、语言和发音人组合成前缀。28 层主模型为每帧预测首个声码，5 层预测器补齐其余 15 个声码。预测器在 GPU 上选码并查表，每帧只回传一次这 15 个编号。两者与 ASR 复用[因果注意力和 KV 缓存](../internal/speech/transformer.go)。[波形解码器](../internal/speech/wave.go)在 GPU 上只对每帧选中的 16 个码本条目做归一化，省去首次请求时将 32 MiB 码本复制到 CPU 的开销。合并语义和声学向量后，经过 8 层滑动窗口注意力和多级上采样，每帧还原 1920 个样本。各层卷积的左侧输入常驻显存。两层逐通道卷积各保留前 6 行，防止分包时丢失上下文。下列测试对照 CPU 计算检查码本查表，对照逐行投影检查批量计算的尾批、分组投影和 KV 写入，也检查同一序列整批解码与首帧单独解码的 PCM 差异，以及 ASR 最高分并列时的选择。

```bash
./scripts/build-speech
PERCH_TTS_DIR="$HOME/gufo/models/qwen3-tts-customvoice" ./scripts/hip-go test -count=1 -run TestSpeechGPU ./internal/speech
```

## 与 Gufo 0.43.0 对照

在项目根目录执行 `./scripts/test-perch-speech`。增加 `--gufo` 会使用本机 Podman 中已有的 `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0`。ASR 默认读取相邻仓库的 `../gufo/tests/functional/fixtures/audio/clear-english-voice.wav` 和对应的参考文本，可用 `--fixture` 替换。文件缺失时仅做合成与回转写。

本机 gfx1151 上每项预热一次、串行测三次，取本机 HTTP 平均耗时，排除加载时间。ASR 以 10 秒英文录音请求 verbose JSON。TTS 使用上面的中文句子、Vivian、贪心解码和 PCM 输出。首字节从发请求计到客户端实际读到第一字节音频。

| 指标 | Perch d1ce56d | Perch 42e7000 | Perch aef7095 | Perch 仅压缩预测器和 ASR 输出层 | Gufo |
|---|---:|---:|---:|---:|---:|
| 转写 10 秒录音 | 1.004 秒 | 0.528 秒 | 0.519 秒 | 0.516 秒 | 0.587 秒 |
| 首字节音频 | 270 毫秒 | 38 毫秒 | 37 毫秒 | 36 毫秒 | 51 毫秒 |
| 合成总耗时 | 3.005 秒 | 1.870 秒 | 1.781 秒 | 1.709 秒 | 1.905 秒 |
| 生成音频时长 | 5.28 秒 | 4.88 秒 | 4.88 秒 | 4.88 秒 | 5.20 秒 |
| 生成音频时长 / 合成耗时 | 1.76 倍 | 2.61 倍 | 2.74 倍 | 2.86 倍 | 2.73 倍 |

相对 1de0d11，42e7000 的行填充与批量投影优化使转写耗时下降约 17%，首包延迟下降约 42%。双行投影与残差融合又让同一句中文的合成耗时降低约 4.8%。无损压缩后，相对 aef7095，短句合成耗时再下降约 4%，中英文合成样本的 PCM 逐字节一致。转写耗时仅相差 3 毫秒，ASR 的明确收益是节省权重内存。进一步压缩主模型后，同一句短句的首包为 39 毫秒，合成耗时 1.649 秒，达到 2.96 倍实时。

## 长段落的句间静音与耗时

五句中文整段贪心解码时，模型在第一句后持续生成近乎静音的音频，达到 1023 帧上限时返回错误。PCM 客户端表现为流中断，SSE 则收到错误事件。[合成循环](../internal/speech/tts.go)现在通过 `speechParts` 在明确的句末和换行处分段，按句重置 KV 缓存、重复惩罚和波形解码器，复用原有权重、音色、语言和风格指令。句间保留 160 毫秒静音，SSE 只发送一次结束事件。句内的逗号、版本号和域名不触发分段。单句没有可用边界时仍可能触发帧上限。

用 `./scripts/test-perch-speech --gufo --long` 复测两句中文。实时倍率按输出音频时长减去程序插入的停顿，再除以总耗时。整段完成时间包含所有开销。

| 实现 | 首包 | 整段耗时 | 输出时长 | 实时倍率 |
|---|---:|---:|---:|---:|
| Perch 优化前 | 39 毫秒 | 4.058 秒 | 11.68 秒 | 2.88 倍 |
| Perch 按句合成 | 40 毫秒 | 3.619 秒 | 10.88 秒 | 2.96 倍 |
| Gufo 0.43.0 | 51 毫秒 | 4.028 秒 | 10.96 秒 | 2.72 倍 |

在上一轮压缩基础上，只增加主模型权重压缩时，同一段 11.68 秒的 PCM 逐字节一致，热合成耗时约 3.90 秒。按句合成会改变停顿与朗读节奏，进一步缩短的耗时也受生成帧数影响。两端的中文回转写均与原文一致。

用 `./scripts/test-perch-speech --paragraph` 复测上述五句中文。Perch 首包为 41 毫秒，耗时 9.054 秒生成 27.44 秒音频，扣除四段停顿后为 2.96 倍实时。回转写将第一处句号写为逗号，其他文字完整。此项回归只忽略中文句号和逗号的差异。单独验证 SSE 时，63 个音频块拼接后与逐句独立合成并加入四次停顿的 PCM 逐字节一致。

用 `./scripts/test-perch-speech --mixed` 检查“我把代码提交到 GitHub 上了。”的回转写，包括 GitHub 的拼写和大小写。这些样本尚未覆盖真人口音、噪声环境、多语言错误率、音色或自然度。

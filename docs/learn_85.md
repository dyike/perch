# 85. 原生语音识别和语音合成服务

## 启动与验证

在 Linux AMD gfx1151 上，启动器用 ROCm 的 clang++ 编译 [HIP 运算](../internal/speech/ops.hip)，Go 通过 purego 调用 `build/speech.so` 和 rocBLAS。需要 HIP 与 rocBLAS 开发头文件、设备端 bitcode 和运行库。FFmpeg 负责输入解码、重采样和 MP3 输出。推理直接读取本地权重，无需启动 Gufo 或 Python。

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
- TTS 默认返回 MP3。WAV 和 MP3 在合成结束后返回。实时播放用 `response_format:"pcm"`，输出单声道 24 kHz 有符号 16 位小端样本。可再加 `stream_format:"sse"` 读取 `speech.audio.delta` 中的 Base64 音频和 `speech.audio.done`。首批为 4 帧，后续每批最多 12 帧。
- CustomVoice 支持 vivian、serena、uncle_fu、ryan、aiden、ono_anna、sohee、eric 和 dylan。可通过 `instructions` 控制朗读风格。当前使用贪心解码，主声码重复惩罚为 1.05。文本与风格指令含特殊标记最多 768 个词元，单次最多生成 1023 帧，约 82 秒。
- [CLI](../cmd/perch/speech.go) 省略 `-audio` 或 `-text` 后常驻读取多行，输入 `/exit` 退出。ASR 每行给一个文件路径。TTS 每行合成一个文件，第二个起追加编号，`-output -` 将 PCM 直接写入标准输出。

```bash
./scripts/perch run qwen3-tts -voice ryan -language en -text 'Hello from Perch.' -output hello.wav
./scripts/perch run qwen3-asr -audio hello.wav
```

## 两个模型如何共用计算后端

[权重加载器](../internal/speech/gpu.go)校验 Safetensors 张量边界，把大矩阵保留为 BF16。单词元解码时直接读取 BF16 做矩阵向量乘法。批量前向展开当前矩阵，调用 rocBLAS。每次请求重置临时空间和 KV 位置，保留模型权重。

[ASR](../internal/speech/asr.go)在 16 kHz 波形上使用 25 ms Hann 窗、10 ms 步长和 128 个 Mel 频带。每 100 帧经过三次步长为 2 的卷积后得到 13 个向量，尾块仅保留有效位置。24 层双向编码器输出投影到 2048 维，替换语音占位符。28 层文本解码器识别语言和转写边界，按完整 UTF-8 输出增量。超过 30 秒的录音在段末附近找低能量点切分。

[TTS](../internal/speech/tts.go)将文本、语言和发音人组合成前缀。28 层主模型为每帧预测首个声码，5 层预测器补齐其余 15 个声码。两者与 ASR 复用[因果注意力和 KV 缓存](../internal/speech/transformer.go)。[波形解码器](../internal/speech/wave.go)合并语义和声学码本，经过 8 层滑动窗口注意力和多级上采样，每帧还原 1920 个样本。跨批保留各层卷积的左侧输入，避免每个音频块重新从静音起步。

## 与 Gufo 0.43.0 对照

在项目根目录执行 `./scripts/test-perch-speech`。增加 `--gufo` 会使用本机 Podman 中已有的 `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0`。ASR 默认读取相邻仓库的 `../gufo/tests/functional/fixtures/audio/clear-english-voice.wav` 和对应的参考文本，可用 `--fixture` 替换。文件缺失时仅做合成与回转写。

本机 gfx1151 上每项预热一次、串行测三次，取本机 HTTP 平均耗时，排除加载时间。ASR 以 10 秒英文录音请求 verbose JSON。TTS 使用上面的中文句子、Vivian、贪心解码和 PCM 输出。首字节从发请求计到客户端实际读到第一字节音频。

| 指标 | Perch | Gufo |
|---|---:|---:|
| 转写 10 秒录音 | 1.009 秒 | 0.587 秒 |
| 首字节音频 | 0.269 秒 | 0.051 秒 |
| 合成总耗时 | 3.005 秒 | 1.908 秒 |
| 生成音频时长 | 5.28 秒 | 5.20 秒 |
| 合成耗时 / 音频时长 | 0.57 | 0.37 |

两端英文转写均与参考文本一致。用 Perch ASR 回转写两端合成的中文语音，均得到原句。这只验证了测试句的内容，尚未覆盖多语言错误率、音色或自然度。Perch 的端到端耗时仍高于 Gufo，尤其是 TTS 首包。

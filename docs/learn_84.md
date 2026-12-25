# 84. 把图片接入 Qwen4 和 Flash-Next

## 先跑一张图片

将对应的 [Qwen4-35B-A3B 投影文件](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf)或 [Flash-Next 投影文件](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/mmproj-BF16.gguf)放在模型的 `UD-Q4_K_XL` 目录旁。也可用 `-mmproj` 指定文件。首次处理图片时才需要它。加载时核对文件大小及 GGUF 头部摘要，两个模型的视觉输出宽度分别为 2048 和 2560。

运行 `./scripts/perch run flash-next` 后，输入 `/image photo.jpg 图里有什么？`。可以继续追问，`/clear` 清除图片及历史。换用 HTTP 时先退出 CLI，再启动 `./scripts/perch serve flash-next`，在另一终端运行以下示例。

```python
import base64, json, pathlib, urllib.request

url = "data:image/jpeg;base64," + base64.b64encode(pathlib.Path("photo.jpg").read_bytes()).decode()
parts = [{"type": "input_image", "image_url": url}, {"type": "input_text", "text": "图里有什么？"}]
body = {"model": "flash-next", "stream": True, "input": [{"role": "user", "content": parts}]}
req = urllib.request.Request("http://127.0.0.1:8080/v1/responses", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as response:
    for line in response:
        if line.startswith(b"data: "):
            event = json.loads(line[6:])
            if event["type"] == "response.output_text.delta":
                print(event["delta"], end="", flush=True)
```

用 Chat Completions 时，在 `messages` 中将 user 的 `content` 设为 `[{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"图里有什么？"}]`。HTTP 只接受内嵌媒体，不读取客户端指定的本地路径或远程链接。请求体上限为 32 MiB，CLI 单文件上限为 32 MiB。PNG 和 JPEG 直接解码，每张最多 1200 万像素。WebP 等格式可经 FFmpeg 转换。图片和视频帧含历史共用八个位置。

## 图片怎样影响解码

1. [视觉编码器](../internal/model/qwen4/vision.go)将长边限制在 320 像素以内，宽高对齐到 32。每块 16×16 像素，相邻四块按 2×2 分组。27 层视觉 Transformer 处理后，每组投影为一个语言模型向量。矩阵乘使用 [rocBLAS](../internal/compute/hip/vision.go)，注意力由 CPU 计算。缩小图片会丢失细节，尤其影响小字。
2. [输入层](../internal/model/qwen4/vision_input.go)先按网格展开占位符，再检查上下文长度。预填充时按位置换入视觉向量。多模态旋转位置编码让同一张图共享时间坐标，行列坐标随网格改变。后续文字从网格长边之后继续计数。
3. 相同尺寸的红图和蓝图拥有相同的占位符序列。只按词元编号查找前缀会混淆它们。图片请求使用单会话解码，绕开文本前缀复用，结束时恢复文本路径。35B 需使用标准设备解码，关闭连续合批和整步图。
4. 图片和视频沿用当前 MTP 配置。[35B 草稿层](../internal/model/qwen4/mtp.go)和 [Flash-Next 草稿层](../internal/model/qwen4/flash_next_mtp.go)把第 i 行隐藏状态与第 i+1 行视觉向量配对。主干、草稿和长上下文索引都切换到多模态位置。下一轮纯文本请求恢复普通位置表。

## 语音和视频

[媒体处理](../cmd/perch/media.go)通过本地 FFmpeg 和 ffprobe 解码。语音转换为单声道 16 kHz FP32 样本，交给 [Perch 原生 Qwen3-ASR](learn_85.md) 转写后把文本放回原消息位置。默认模型目录为 `~/gufo/models/qwen3-asr-1.7b`，可通过 `PERCH_ASR_DIR` 修改。对话入口按次加载语音模型，转写完成就释放其显存。独立 ASR 服务常驻加载。

视频按时长均匀抽帧，未知时长时每秒抽一帧。画面按先后顺序送进视觉编码器，有音轨时附上转写。快速动作可能落在两帧之间，转写也无法保留音色或环境声。Flash-Next 与 ASR 同时驻留时，本机 109 GiB 可用物理内存一度耗尽并使用交换空间。CLI 单列 `Media` 耗时，`TTFT` 只计语言模型阶段。

在 CLI 中分别测试语音和视频，两轮之间清空历史。

```text
/audio speech.mp3 说话人提到了什么？
/clear
/video clip.mp4 画面里有什么？说话人说了什么？
```

HTTP 的两种接口均在 user 的 `content` 数组中插入媒体，再追加文本问题。以下用 Python 构造各自的内容项。视频字段是 Perch 的扩展。

```python
import base64, pathlib

def encode(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode()

audio = {"type": "input_audio", "input_audio": {"format": "wav", "data": encode("speech.wav")}}
video = "data:video/mp4;base64," + encode("clip.mp4")
chat_video = {"type": "video_url", "video_url": {"url": video}}
responses_video = {"type": "input_video", "video_url": video}
```

## 复现与检查

服务运行期间执行 `./scripts/test-perch-vision flash-next`。测试用 Python 标准库生成同尺寸红蓝两张 PNG，分别通过 Chat 识别颜色，通过 Responses 调用 `report_color`，最后检查纯文本计算。切换服务和脚本参数至 `qwen4-35b-a3b` 可检查另一组权重。

本机 gfx1151 上两个模型都按图片返回红、蓝，函数参数也对应改变，随后 2+3 得到 5。Flash-Next 同时接收两张图时也能按顺序回答。该测试覆盖图文输入、[函数调用](learn_45.md#函数调用)和请求隔离，未评估文档识别或复杂场景准确率。

语音回归使用相邻 Gufo 仓库的 `tests/functional/fixtures/audio/clear-english-voice.mp3`。将同一段语音与红色画面封装为 MP4，询问画面的颜色和语音中的建筑材料。两个模型都答出红色和石头，CLI 的 `MTP Drafted` 和 `Accepted` 均大于零。HTTP 复测分别用 Chat 发送 WAV、用 Responses 发送 MP4，Flash-Next 的 HTTP 测试使用 `-c 4096`。运行 `go test ./cmd/perch ./internal/model/qwen4 -run 'MediaParts|InlineImages|DraftVisualShift'` 可单独检查媒体解析和草稿行偏移。

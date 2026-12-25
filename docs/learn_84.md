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

用 Chat Completions 时，在 `messages` 中将 user 的 `content` 设为 `[{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"图里有什么？"}]`。HTTP 只接受内嵌 PNG 和 JPEG，不读取客户端指定的本地路径或远程链接。请求体上限为 32 MiB，每张图最多 1200 万像素，含历史最多四张。

## 图片怎样影响解码

1. [视觉编码器](../internal/model/qwen4/vision.go)将长边限制在 320 像素以内，宽高对齐到 32。每块 16×16 像素，相邻四块按 2×2 分组。27 层视觉 Transformer 处理后，每组投影为一个语言模型向量。矩阵乘使用 [rocBLAS](../internal/compute/hip/vision.go)，注意力由 CPU 计算。缩小图片会丢失细节，尤其影响小字。
2. [输入层](../internal/model/qwen4/vision_input.go)先按网格展开占位符，再检查上下文长度。预填充时按位置换入视觉向量。多模态旋转位置编码让同一张图共享时间坐标，行列坐标随网格改变。后续文字从网格长边之后继续计数。
3. 相同尺寸的红图和蓝图拥有相同的占位符序列。只按词元编号查找前缀会混淆它们。图片请求使用单会话逐词解码，绕开 MTP 和文本前缀复用，结束时恢复文本路径。35B 需使用标准设备解码，关闭连续合批和整步图。

## 复现与检查

服务运行期间执行 `./scripts/test-perch-vision flash-next`。测试用 Python 标准库生成同尺寸红蓝两张 PNG，分别通过 Chat 识别颜色，通过 Responses 调用 `report_color`，最后检查纯文本计算。切换服务和脚本参数至 `qwen4-35b-a3b` 可检查另一组权重。

本机 gfx1151 上两个模型都按图片返回红、蓝，函数参数也对应改变，随后 2+3 得到 5。Flash-Next 同时接收两张图时也能按顺序回答。该测试覆盖图文输入、[函数调用](learn_45.md#函数调用)和请求隔离，未评估文档识别或复杂场景准确率。

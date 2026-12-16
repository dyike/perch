# 16 · 从中文字节到模型回答

[上一步](learn_15.md)把 `0,1,2` 送进模型，得到了 `16,15`。如果输入的是一句中文，谁来把字变成编号？模型看到的内容和我们在终端里打的字完全一样吗？

## 先把文字变成编号，再还原

在 Perch 根目录执行。已经下载过模型时，[脚本](../scripts/fetch-qwen)会校验已有文件，并补齐固定版本的 `tokenizer.json` 和 `tokenizer_config.json`。

```sh
export PERCH_QWEN_DIR="$HOME/.cache/perch/Qwen2.5-0.5B-Instruct"
./scripts/fetch-qwen
go run ./cmd/perch tokenize -model "$PERCH_QWEN_DIR" -prompt '你好，世界！'
```

```text
ids=[108386 3837 99489 6313]
text="你好，世界！"
```

**分词器（Tokenizer）**负责文字和编号之间的转换。编码得到 ID 序列，解码把 ID 还原成文字。这里的“你好”和“世界”各占一个 token，两个标点也各占一个。一个 token 可以覆盖多个字，也可能只包含一个字的部分字节。

## 手算一次 BPE

**BPE（字节对编码）**从单个字节开始，按照训练时得到的合并表，反复把相邻的两项替换成一项。这里的“对”指相邻的两个片段，片段可以是上一轮刚合并出来的。

假设输入是 `abc`，合并表依次是 `b + c → bc`、`a + b → ab`、`a + bc → abc`。第一轮有两对都能合并，表里排在前面的 `b + c` 先执行。此时序列只剩 `a, bc`，第二条规则已不能用，第三条规则把它们合成 `abc`。这就是[优先级测试](../internal/tokenizer/qwen/tokenizer_test.go)的例子。

用真实词表再看第 15 篇的结果。

```sh
go run ./cmd/perch tokenize -model "$PERCH_QWEN_DIR" -prompt '!"#10'
```

编号 `0,1,2,16,15` 依次解码成感叹号、双引号、井号、数字 1 和数字 0。把这段文本重新编码得到 `[8958 2 16 15]`。前两个标点合并成了一个 token。文字一样，编号序列可以不同。

## 对照 Gufo 的实现

在同级 Gufo 的 `098f47ae` 版本中，按下面的顺序读源码。

```sh
src=../gufo/src/families/qwen/text/tokenizer.cpp
sed -n '51,97p;876,914p;978,1016p' "$src"
```

| Gufo 入口 | Perch 里的做法 |
|---|---|
| `ByteToGpt2Utf8`、`UnescapeGpt2Bytes` | [alphabet](../internal/tokenizer/qwen/tokenizer.go) 建立可打印符号和 256 种字节之间的映射。词表里的 `Ġ` 代表空格。 |
| `BpeEncodeText` | `encodeText` 先做 NFC 规范化，例如把字母 e 和组合重音合成 é。接着按 Qwen2.5 的规则划分片段，数字逐个切开，BPE 只在片段内合并。 |
| `BpeMergeChunk` | [piece](../internal/tokenizer/qwen/bpe.go) 用优先队列取出排在最前的合并规则，同一规则先合并左边。合并后只更新左右相邻的候选。 |

Gufo 提供算法参考。具体词表、合并顺序和切分规则以这份 Qwen2.5 模型为准。运行时用 Go 读取 `tokenizer.json`，无需 Python 或 cgo。

## 为什么还要加对话模板？

`tokenize` 只编码原文。`chat` 会先标明说话者和消息边界。下面是 [ChatPrompt](../internal/tokenizer/qwen/tokenizer.go) 给“你好”加上默认系统消息后的结构。

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
```

`<|im_start|>` 和 `<|im_end|>` 各占一个特殊编号。末尾的 assistant 和换行告诉模型接下来轮到它回答。当前代码按固定版本 `tokenizer_config.json` 的普通单轮模板组装，不执行通用模板语言。用户正文中的控制标记按普通文字处理。暂不支持工具调用和多轮历史。

```sh
go run ./cmd/perch chat -model "$PERCH_QWEN_DIR" -prompt '中国的首都是哪里？只回答城市名。' -tokens 16
./scripts/hip-go run ./cmd/perch chat -model "$PERCH_QWEN_DIR" -backend hip -prompt '中国的首都是哪里？只回答城市名。' -tokens 16
```

CPU 和 Radeon 8060S 两次实测都输出 `北京`。这里的 16 是最多生成的 token 数。遇到消息结束编号就停止。[输出代码](../cmd/perch/chat.go)等一个 UTF-8 字符的所有字节都到齐再显示。若达到上限时只收到了半个字符，末尾不完整的字节会被丢弃。

## 怎样验证

```sh
go test -count=1 -v ./internal/tokenizer/qwen
go test -count=1 -v ./cmd/perch -run 'TestWritePiece|TestChat'
```

开发时用 Hugging Face 的 `tokenizers==0.21.4` 加载相同的词表，对照了 2,000 组混合文本，全部 ID 序列一致。常规测试保留了中文、英文、表情、换行、重音和特殊标记等样例，还检查了聊天模板与跨 token 的 UTF-8 输出。没有设置 `PERCH_QWEN_DIR` 时依赖模型文件的测试会跳过。

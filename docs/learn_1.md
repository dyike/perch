# 1 · 跟一次生成循环

搭建 Perch 时，先用 Go 串起了命令行、权重读取、字符编码、CPU 前向计算和输出。第一个模型的词表只有 a、b、c，每个字符就是一个 token。用它可以追踪一个问题：程序打印一个字符后，怎么知道接下来该打印什么？

从项目根目录运行：

```sh
go run ./cmd/perch run -model examples/tiny/model.json -prompt abc -tokens 1
go run ./cmd/perch run -model examples/tiny/model.json -prompt abc -tokens 3
```

第一条输出 `a`，第二条输出 `abc`。两条命令都只打印新增字符。bigram 根据提示词末尾的 c 选出 a，会话再把 a 加到前缀末尾。第二轮看到的最后一个字符就是 a，于是选出 b；第三轮根据 b 选出 c。

读 [Session.Next](../internal/engine/session.go) 时找三个动作：调用 Forward 得到候选分数，选出最高分对应的 ID，把这个 ID 加入前缀。外层循环每调用一次 Next，就把返回的字符写到终端。见 [CLI 入口](../cmd/perch/main.go)。

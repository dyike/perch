# 2 · 改一个权重，让 a 后面生成 c

打开[示例权重](../examples/tiny/model.json)。matrix 在文件里是一维数组。词表有三个字符，计算时每三个数对应一个候选输出。给定输入 a，读每行的第一个数：

| 候选输出 | 本行三个权重 | 输入 a 时得到的分数 |
|---|---|---:|
| a | 0, 0, 1 | 0 |
| b | 1, 0, 0 | 1 |
| c | 0, 1, 0 | 0 |

原模型选 b。要让 c 胜出，只需把最后一行的第一个数从 0 改成 2。下面用临时副本试一次：

```sh
experiment=$(mktemp)
sed 's/0, 1, 0/2, 1, 0/' examples/tiny/model.json > "$experiment"
go run ./cmd/perch run -model examples/tiny/model.json -prompt a -tokens 1 -scores
go run ./cmd/perch run -model "$experiment" -prompt a -tokens 1 -scores
rm -f "$experiment"
```

原版显示 `[0 1 0] -> b`，修改后显示 `[0 1 2] -> c`。这些数字是用来比较大小的分数，可以超过 1。

[Bigram.Forward](../internal/model/forward.go) 把 a 编成 [1, 0, 0]。[CPU 的 MatVec](../internal/compute/cpu/cpu.go) 把每行的三个权重分别乘以 1、0、0，再相加，所以只有第一个权重对结果有贡献。

# 9 · 编译了 HIP 后端，运行时就一定用 GPU 吗？

复查前八篇时，第 3 篇把完整重算当作默认行为，第 5 篇沿用了 HIP 包还未实现时的说明，第 6、7 篇的命令也曾依赖自写的 C++ 内核。修订后，可以从构建和运行两个角度核对一条实验命令到底走了哪条路径。

## 第一步，检查编译了哪些文件

在仓库根目录执行以下命令。

```sh
go list -f '{{.GoFiles}}' ./internal/compute/hip
./scripts/hip-go list -f '{{.GoFiles}}' ./internal/compute/hip
```

本机第一条输出 `[doc.go stub.go]`。打开 [stub.go](../internal/compute/hip/stub.go) 可以看到默认构建请求 HIP 时会返回错误。第二条输出 `[doc.go hip.go purego.go]`。[脚本](../scripts/hip-go)加上了 `-tags hip`，在 Linux amd64 上满足了 GPU 实现的构建条件。

## 第二步，用同一个程序选两种后端

下面的命令沿用脚本设置的库路径，在同一次测试中跑两种后端。

```sh
./scripts/hip-go test -count=1 -v -run '^TestHIPGeneration$' ./cmd/perch
```

打开 [TestHIPGeneration](../cmd/perch/hip_test.go)，可以看到它把 `cpu` 和 `hip` 依次传给同一个 [generate](../cmd/perch/main.go)，再比较两份输出和分数。本机显示 `PASS`。命令行的 `-backend` 参数控制同一个选择，省略时仍用 CPU。

回到[第 6 篇](learn_6.md)，现在就能解释为什么 GPU 命令既使用 `./scripts/hip-go`，又显式传入 `-backend hip`。前者让程序具备调用 GPU 的能力，后者在这次生成中选择它。

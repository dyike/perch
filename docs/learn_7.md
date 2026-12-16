# 7 · 关闭 cgo 后，Go 怎样找到 AMD 的库函数？

最初的实验分两步，把 C++ 内核封装成共享库，再用 purego 调用它。现在 Perch 直接使用 AMD 提供的矩阵运算。下面用当前实现区分两件事，Go 编译时包含什么，以及运行时加载什么。

## 看构建信息

在项目根目录执行以下命令。

```sh
./scripts/hip-go build -o build/perch ./cmd/perch
go version -m build/perch | grep -E 'purego|CGO_ENABLED|tags'
```

本机输出包含 `github.com/ebitengine/purego v0.11.3`、`-tags=hip` 和 `CGO_ENABLED=0`。[脚本](../scripts/hip-go)调用 Go 工具链生成可执行文件。构建这一步不需要编译 GPU 内核，程序选择 HIP 后端时才会尝试打开 AMD 的共享库。

## 从函数名找到函数地址

从[命令行的 generate](../cmd/perch/main.go) 经过 [device.Open](../internal/device/open.go) 跟到 [hip.New](../internal/compute/hip/hip.go)，再看 [purego.go](../internal/compute/hip/purego.go) 中的 `load` 和 `bind`。

1. `Dlopen` 打开 `libamdhip64.so` 和 `librocblas.so`。前者负责设备内存操作，后者提供矩阵计算。
2. `Dlsym` 用名称查询函数地址。例如 `rocblas_sgemv` 在第二个库中。
3. `RegisterFunc` 把地址绑定到 Go 函数字段 `a.sgemv`。字段的参数顺序和宽度必须与原生接口匹配。可在[第 8 篇](learn_8.md)核对行列参数。

`sync.OnceValues` 在进程内保留第一次加载的结果，包括错误。若库路径有误，修正路径后重新启动程序。

## 验证运行时调用

```sh
./scripts/hip-go run ./cmd/perch run -backend hip -model examples/tiny/model.json -prompt a -tokens 5
```

输出应为 `bcabc`。脚本给子进程设置了 `LD_LIBRARY_PATH`。如果在另一个终端直接运行 `build/perch`，也要让动态加载器找到 AMD 的库和它们的依赖。旧实验中的 `PERCH_HIP_LIB` 和 `libperch_hip.so` 已退出当前调用流程。

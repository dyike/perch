# 8 · 用 purego 直接调用 HIP 和 rocBLAS

第 7 篇关掉了 cgo，仍要编译自己的共享库。能否把矩阵向量乘法也交给 AMD？在 Radeon 8060S 上，我们用 Go 调用 HIP 管理显存，再调用 rocBLAS 的 FP32 矩阵向量乘法 `rocblas_sgemv`。移走旧的 `libperch_hip.so` 后，两个示例都能运行。

## 谁负责哪一步

[绑定代码](../internal/compute/hip/purego.go)用 purego 打开 `libamdhip64.so` 和 `librocblas.so`，按名称查找函数地址。对照本机的 `rocblas/internal/rocblas-functions.h` 和 `rocblas-types.h` 核对参数顺序、整数宽度和枚举值。设备地址用 `uintptr`，主机切片元素地址用 `*float32`。

[HIP 后端](../internal/compute/hip/hip.go)用 `hipMalloc` 申请设备内存，用 `hipMemcpy` 上传矩阵和向量，调用 `rocblas_sgemv` 后同步复制结果到 Go 切片。最初每次计算都重新创建句柄、申请内存、上传权重并释放资源。[第 10 篇](learn_10.md)把句柄和固定权重的生命周期延长到整次生成，输入向量仍逐次上传。

## 行列怎么填

拿两行三列的矩阵举例。Perch 按行保存为 `[1, 2, 3, 4, 5, 6]`。rocBLAS 按列读取同一块内存，把它看成三行两列的 B。

```text
A = [1 2 3]     B = [1 4]
    [4 5 6]         [2 5]
                    [3 6]
```

按 [AMD 的 GEMV 定义](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/reference/level-2.html)，取转置操作、alpha 为 1、beta 为 0，得到 y = Bᵀx = Ax。传入 m = 3、n = 2、lda = 3，两向量步长都为 1。若 x = [1, 0, 1]，结果应为 [4, 10]。这里无需额外复制一份转置矩阵。

## 在项目根目录复现

需要 Linux amd64 和支持本机显卡的 HIP、rocBLAS 运行库。本机沿用第 6 篇的用户缓存，另外用 pacman 软件包索引的 SHA-256 校验 rocblas 和 roctracer 包，解压了 rocBLAS 库、gfx1151 数据文件和 roctracer 依赖。系统安装未改动。[脚本](../scripts/hip-go)优先使用 ROCM_PATH 或 /opt/rocm，默认位置缺少 librocblas.so 时使用 ~/.cache/perch/hip/opt/rocm。

```sh
./scripts/hip-go build -o build/perch ./cmd/perch
go version -m build/perch | grep CGO_ENABLED
./scripts/hip-go run ./cmd/perch run -backend hip -model examples/attention/model.json -prompt ac -tokens 3 -scores
./scripts/hip-go test -count=1 ./...
go test ./...
```

构建信息显示 `CGO_ENABLED=0`。生成结果为 `aaa`，a 的三步分数依次为 1、3.6044483、3.7176874。[矩阵测试](../internal/compute/hip/hip_test.go)覆盖七种列数，[生成测试](../cmd/perch/hip_test.go)逐步对照两个模型的 CPU 分数和输出，均通过。默认 CPU 测试也通过。

# 10 · 一份权重需要上传多少次？

[第 6 篇](learn_6.md)的三步生成调用了 20 次 MatVec，实际只用到 Q、K、V、Up、Down、Output 六个矩阵。每步变化的是输入向量，模型权重在生成期间保持不变。能否把 20 次权重上传减到 6 次？节省的时间来自哪里？

## 先把资源的生命周期分开

参考同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/device_model.hpp`，其中 `DeviceTensor` 描述了留在设备上的一份权重。Perch 当前只处理 FP32，先把权重的生命周期和一次计算分开。

1. [device.Open](../internal/device/open.go) 返回一个 [compute.Device](../internal/compute/backend.go)。CPU 直接读主机内存。HIP 创建一个 rocBLAS 句柄，供这次生成复用。
2. [命令行](../cmd/perch/main.go)在首次生成前调用 `Prepare`。[HIP 实现](../internal/compute/hip/hip.go)按切片首地址和长度识别同一块权重。登记过的切片在设备关闭前必须保持只读。未登记的矩阵在每次调用时重新上传，因而可以修改。
3. `MatVec` 复用输入和输出缓冲区，容量不足才扩容。每次仍然上传输入、运行 SGEMV 并下载结果。同一个设备上的调用串行执行，避免共享缓冲区被覆盖。
4. 生成结束或中途报错时，`Close` 释放权重、临时缓冲区和句柄。设备资源可以跨多次计算复用。第 4 篇的 KV cache 则记录各会话自己的历史，两个会话不能共用一份可变历史。

## 先验算，再计时

在仓库根目录运行以下命令。GPU 环境见[第 8 篇](learn_8.md)。

```sh
go test ./...
./scripts/hip-go test -count=1 ./...
./scripts/hip-go test ./internal/compute/hip -run '^$' -bench MatVec -benchtime=300ms -count=3
```

[生命周期测试](../internal/compute/hip/hip_test.go)重复登记同一矩阵并计算三次。监测到 4 次上传，其中权重一次、向量三次。设备内存共申请两次，释放两次。[共用测试](../internal/device/open_test.go)还检查了非方阵、首地址相同但长度不同的矩阵，以及未登记矩阵修改后的结果。

[基准代码](../internal/compute/hip/bench_test.go)取 [Qwen2.5-0.5B-Instruct 配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)中的隐藏宽度 896 和前馈层宽度 4864。输入是合成的小整数，使用 FP32。每组先和 CPU 结果核对，再计时。下表是本机 Radeon 8060S 上三轮测量的中位数，单位为微秒/次，包含输入上传和输出下载。

| 矩阵形状 | fresh 每次重建资源 | reuse 复用句柄和缓冲区 | resident 同时常驻权重 |
|---|---:|---:|---:|
| 896 × 896 | 638.0 | 79.3 | 25.7 |
| 4864 × 896 | 1052.2 | 315.5 | 84.2 |

第一列用当前代码反复关闭和打开设备来模拟旧路径。第二列每次仍传矩阵，第三列在计时前上传一次。以 4864 × 896 为例，每次少上传 17,432,576 字节的权重。对比后两列可以单独观察省下这次复制的收益。这里反复使用同一矩阵，未覆盖多层模型的内存访问、分词、注意力或采样，不能据此推算每秒生成的 token 数。

## 新后端从哪里接入？

模型只调用 `MatVec`。未来的 Metal 或 CUDA 实现可以分别管理自己的内存和命令提交，在 `device.Open` 添加选择分支，再运行相同的 `testProjections`。下面的命令检查默认 CPU 构建是否依赖 AMD 环境。

```sh
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o /dev/null ./cmd/perch
CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -o /dev/null ./cmd/perch
```

两种 Mac 架构均交叉编译通过。目前还没有 Metal 和 CUDA 实现。[第 11 篇](learn_11.md)和[第 15 篇](learn_15.md)分别接入真实 BF16 权重和多层结构。若要把中间结果也留在 GPU，当前只传 Go 切片的接口还需要扩展。

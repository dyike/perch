# 27 · 把预填充扩到 64 个位置，复用同一专家的权重

预填充（prefill）要读完输入，才能预测第一个 token。输入已经确定，可以在一层里一起处理几十个位置。解码（decode）要先拿到新 token 才能继续。这次只测第一个预测，避免把解码收益算进去。

## 从 Gufo 读到什么

对照同级 Gufo 的 `src/families/qwen/qwen4exp_engine/rocm/`，从 `executor_layers.cpp` 追到 `kernels_gemm.hip.cpp`、`kernels_moe.hip.cpp` 和 `kernels_attention.hip.cpp`。重点看矩阵怎样分块、不同位置怎样共用专家、注意力怎样累计。Gufo 有多条精度路径，不能从源码推定服务每次都用了哪一条。Perch 保留 purego 调 HIP，用 LLVM IR 实现 GPU 内核。

1. [模型](../internal/model/qwen4/model.go)每批最多 64 个位置，长输入分批传递循环状态和历史键值。残差是每层保留并加回的输入。[残差内核](../internal/compute/hip/kernels/residual.ll)在设备上累加并按均方根归一化，少把中间结果搬回 Go。
2. 每个位置选 8 个专家，最多产生 512 个路由槽。[routeTiles](../internal/compute/hip/prefill.go)把选择同一专家的位置每四个打成一组，GPU 读一份量化权重算多个位置，按原槽写回，保持加权顺序。不同专家最多 256 个。
3. [WMMA](../internal/compute/hip/kernels/wmma.ll) 是一组 GPU 线程协作执行矩阵乘加的指令。超过 8 个位置时，符合条件的 Q8_0 投影按 16×16×16 分块，输入用半精度，累加用单精度。最后不足一块时屏蔽无效输出。
4. [在线注意力](../internal/compute/hip/kernels/attention.ll)逐步更新历史最高分、归一化分母和加权和，避免完整保存注意力分数。每个位置只能看到历史和自己。旋转位置编码与历史键值管理仍有主机参与。

## 固定内存预算做消融

每行是同一段英文、相同模型、独立 Perch 进程，设备缓存 4096 MiB 加注册文件页 2048 MiB。预热一次后取五次中位数，单位为毫秒。[完整数据](learn_27.csv)中 batch8 和 wide 使用单精度路径，mixed 同时打开 WMMA 和在线注意力。倍数是同版代码两条路径的比值。

|输入 token|8 个一批|64 个一批|64 混合精度|相对 8 个一批加速|Gufo|
|---:|---:|---:|---:|---:|---:|
|32|353.704|250.627|157.318|2.25×|69.534|
|64|741.242|506.584|261.799|2.83×|85.386|
|128|2057.894|1213.412|572.345|3.60×|108.383|

三组首词分别为 `.`、` said`、` told`，与 Gufo 一致。Gufo 用服务报告的 prompt_ms，禁用提示缓存并检查缓存命中为零。Perch 在进程内计到首个预测，包含词表投影。两者计时边界有差别，详见[第 22 步](learn_22.md)。

128 个位置时每个位置仍上传约 14.8 MiB 专家权重。改成[仅注册 8192 MiB](learn_27_registered.csv)后，三组热跑上传量归零，分别用 152.577、257.886、537.461 毫秒。32 个位置的分项测量中，专家阶段约占 154.6 毫秒里的 92.7 毫秒。缓存命中后仍要解量化、做乘加和汇总专家输出。

## 正确性和复现

[内核测试](../internal/compute/hip/prefill_test.go)覆盖尾块、历史前缀、重复路由与半精度误差。[真实权重测试](../internal/model/qwen4/gpu_test.go)对单精度路径检查最后位置和下一步的隐藏向量逐项相同，覆盖 3、8、9、17、65 个位置。混合精度另测 5 条中英文输入，比较全部 248320 个词表分数。余弦相似度衡量两组分数方向的一致程度，越接近 1 越相近。实测 0.9931477 到 0.9999999，最高分 ID 全部一致。舍入仍可能改变后续选词，使用 `-wmma=false` 可关闭这条路径。

```sh
export PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"
GUFO=true CACHE_MIB=4096 REGISTER_MIB=2048 ./scripts/bench-prefill
MODES=mixed CACHE_MIB=0 REGISTER_MIB=8192 ./scripts/bench-prefill
PERCH_WMMA=1 PERCH_PROFILE_EXPERTS=router ./scripts/profile-stages
./scripts/hip-go test -p 1 -count=1 -v ./internal/compute/hip ./internal/model/qwen4
```

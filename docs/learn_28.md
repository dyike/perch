# 28 · 对齐 Gufo 的专家容量，区分预载、按需分配和热跑

## Gufo 的设备缓存到底有多大

本机 Gufo 版本 `098f47ae` 的 `src/families/qwen/qwen4exp_engine/rocm/device_model.cpp` 在加载每层时准备 gate、up、down 三组路由专家投影。它按模型准备全部权重，没有给路由专家单设 4 或 6 GiB 上限。`src/runtime/hip/heap_placement.hpp` 为驱动提交命令预留 4 GiB，设备堆不够时可选托管内存，见同目录 `managed_alloc.hpp`。

[Perch 的模型读取代码](../internal/model/qwen4/gguf.go)汇总同一份 UD-Q4_K_XL 主干 40 层 × 3 组矩阵的原始字节，每组含 256 个专家。合计 **20400 MiB，也就是 19.921875 GiB**。共享专家已在稠密权重准备阶段加载。这里排除第 41 块的多 token 辅助预测和保存历史键值的 KV 缓存。Gufo 进程在驱动 fdinfo 里约有 32.5 GiB GTT（GPU 可访问的系统内存），这个总量包含其他用途，不能直接当专家容量。Gufo 内部也可能重排权重。

## 怎么放进设备

[基准入口](../cmd/qwen4bench/main.go)默认用 `-cache-mib=-1`。在准备稠密权重后，[HIP 后端](../internal/compute/hip/resident.go)比较 hipMemGetInfo 和 Linux MemAvailable，取较小值再留 4 GiB。本机 8060S 的设备分配会占系统内存，探测时 HIP 报约 47 GiB 空闲，而系统可用约 22 GiB。

- 余量充足时，一次分配并逐矩阵上传，按每个专家的字节偏移建立地址表。日志 `eager=true`，准备时间单列为 `prepare_ms`。
- 本次 Gufo 服务一直运行，余量不足，走 `eager=false`。每次最多分配 256 份同尺寸的槽，第一次选中才上传，之后直接查地址。接近预留线时停止扩容，未命中项使用临时区。显式设置正数仍走固定大小设备池，0 关闭设备缓存。
- 这次对齐了主干专家容量目标。内存紧张时 Perch 按需增长，Gufo 可选择托管内存。整层预载由 TestPackedRows 在第一层真实权重上检查数值和零重复上传。本机双引擎同时运行时没有验证全部 40 层一次装入。

## 实测

运行 `GUFO=true ./scripts/bench-prefill`。三个长度各用独立进程，预热一次后取五次中位数，[完整 CSV](learn_28.csv)也保留两条单精度对照。下表取混合精度，单位为 MiB 和毫秒。首次包含填充设备缓存，不包含进程启动、模型打开和稠密权重准备。每个进程的文件页可能已经被系统缓存。

|输入 token|实际专家权重|设备池分配|首次|热跑|Gufo 热跑|
|---:|---:|---:|---:|---:|---:|
|32|4591.6|4924|804.336|145.737|72.148|
|64|5867.0|6094|1109.915|273.152|83.219|
|128|8034.3|8356|2740.051|532.477|109.663|

三组热跑均不再上传专家。128 个位置的每轮访问次数为 128 × 40 层 × 8 个专家 × 3 组矩阵，共 122880 次，全部命中。相同预算下，8 个位置一批用 1633.242 毫秒，64 个位置加混合精度快 3.07 倍。和[第 27 步](learn_27.md)旧预算下的 572.345 毫秒相比，仅扩大缓存的收益有限，64 个位置这轮甚至略慢。接下来值得优先分析已命中专家的计算耗时。

分块实验中，32 份一块曾测到 128 个位置首次 18843.597 毫秒。改为 256 份后，单跑 `MODES=mixed ./scripts/bench-prefill` 得到 1820.545 毫秒，完整对照中为 2740.051 毫秒。分块变大减少了分配次数，但没有控制文件页状态，不能把全部差异归因于块大小。

```sh
GUFO=true ./scripts/bench-prefill
# 对照旧预算
CACHE_MIB=4096 REGISTER_MIB=2048 MODES=mixed ./scripts/bench-prefill
# 同时验证预载、内存预留和后续解码
PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL" \
  ./scripts/hip-go test -p 1 -count=1 -v ./...
```

脚本将引擎参数、实际占用、首次耗时和逐轮命中数写到 `build/bench/prefill-*/run.log`。复测时先核对 `expert_target_mib`、`eager` 和 `upload`，再比较相同输入长度的中位数。

# 80. 4K Prefill 的 GPU 时间花在哪里

[第 79 步](learn_79.md)的 4K Prefill 为 1851.147 ms，与[同机 Gufo 0.43.0](learn_76.md)相差约 616 ms。只优化路由专家能填补这段时间吗？

## 按内核测量

[测试代码](../internal/compute/hip/prefill_profile_test.go)在每次内核提交前后各放一个 HIP 事件。事件是插入 GPU 队列的计时标记。预热时统计调用次数，提前分配事件，整次请求结束后统一取时间，避免每个内核都让 CPU 等待。测试时主队列与共享专家队列仍可并行。

Radeon 8060S，Qwen4-35B-A3B UD-Q4_K_XL，1024 分块。将同一段英文重复到 4096 Token，每轮清空前缀，关闭 MTP，只生成一个 Token。三次都提交 6471 个内核，输出 ID 都为 4350。带计时事件的耗时分别为 1840.518、1824.612、1837.595 ms。事件会引入开销，比较整机速度时应另跑不插事件的基准。

| 主队列中的计算 | 对应内核 | 三轮中位数 ms |
|---|---|---:|
| 路由专家的门控、升维和降维 | gate128_12、gate128_13、device_down_13、device_down_14 | 476.836 |
| 两类 Q8 稠密投影 | wmma_group4、w8a8 | 400.196 |
| 残差归一化及量化、四路混合 | residual_w8a8、wmma_hc_mix | 313.628 |
| 循环状态更新 | delta8 | 116.718 |
| 分块注意力主体 | flash_prefill | 75.824 |

[逐轮数据](learn_80.csv)按队列和内核记录。表中先对每一轮的同组内核求和，再取中位数。共享专家队列的耗时与主队列有重叠，不能直接加到请求耗时上。

即使将四个路由专家内核提速一倍，在其他开销不变时也只能节约约 238 ms。要继续缩短 4K 用时，还需要同时降低稠密投影、归一化与混合的开销。此处只测了 Perch，无法据此判断 Gufo 在每项上快多少。

## 复现与精度检查

```bash
./scripts/test-prefill --profile
./scripts/compare-prefill-scores febbe70 --long
```

第一条命令将请求耗时、逐轮内核耗时和中位数保存到 build/prefill-*/ 下的 requests.csv、kernels.csv、medians.csv。第二条使用[长输入探针](../scripts/testdata/long_scores_test.go)，覆盖 512、1023、1024、1025 和 4096 Token。两种专家配置各取首个预测和下一次续写，把每次 248320 个词表分数按 FP32 原始字节计算 SHA-256，与指定版本对照。这样能发现首个输出 ID 相同但其余分数已经变化的情况。

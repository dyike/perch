# 76. 同机复测 Gufo 0.43.0 的 Prefill

第 75 步使用旧版 Gufo 历史值。换成 0.43.0 后，256 Token 还能接近持平吗？此前缺测的 4096 Token 相差多少？

## 复现

在 Radeon 8060S（gfx1151）上使用同一目录的 Qwen4-35B-A3B UD-Q4_K_XL 两个分片。准备好非特权 Podman、HIP 和空闲的本地 8732 端口。分别执行，避免两个推理进程同时预载模型。

```bash
./scripts/test-gufo-prefill
./scripts/test-prefill
```

[Gufo 脚本](../scripts/test-gufo-prefill)只读挂载模型，使用 ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0（本机镜像 ID 前缀 cabf878485ba），上下文 16384，单会话，显式指定 `--speculative off`。HTTP 服务不接受 none。测试后自动移除临时容器，日志和逐轮数据保存在 build/gufo-prefill-*/。原有 Docker 服务与配置保持不变。

[Gufo 测试](../cmd/qwen4bench/gufo_prefill_test.go)和 [Perch 测试](../internal/compute/hip/prefill_compare_test.go)使用相同的 256 Token 英文提示，短输入截取前缀，长输入重复 16 次。发送文本前用 Perch 分词器检查 ID 往返一致。[流式请求](../cmd/qwen4bench/main.go)使用 temperature=0、cache_prompt=false，检查服务返回的输入、缓存及生成数量。每档预热一次生成 8 个 Token，正式每轮仅生成 1 个，前三档各七轮，4096 三轮。服务日志中 28 次请求全部 cache=miss，四档首个输出两边依次都是 ` said`、` told`、` told`、`When`。

## 本机中位数

| 输入 | Perch ms | Gufo ms | Perch 相对耗时 | Perch Token/s | Gufo Token/s | Gufo 首字 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 69.257 | 78.110 | -11.33% | 924.1 | 819.4 | 80.383 |
| 128 | 96.237 | 97.323 | -1.12% | 1330.0 | 1315.2 | 99.569 |
| 256 | 148.229 | 133.506 | +11.03% | 1727.1 | 1917.5 | 136.183 |
| 4096 | 2707.933 | 1235.595 | +119.16% | 1512.6 | 3315.0 | 1243.356 |

[Gufo 首轮](learn_76_gufo_first.csv)默认关闭推测，256 和 4096 分别为 133.188 和 1230.205 ms。表中使用[明确关闭推测的复测](learn_76_gufo.csv)及其结束后[串行运行的 Perch](learn_76_perch.csv)中 optimized=1 的行。相对耗时为 Perch 除以 Gufo 再减一。128 的差距只有约 1 ms，不能判断稳定领先。

Gufo v0.43.0 的 src/serving/text/text_generation_scheduler.cpp 累加 Prefill 调用时间，服务端 prompt_ms 与包含请求和传输的首字延迟分列。Perch 从输入 ID 计到选出首个 Token，包含输出投影。两者边界仍有差异。256 的 Gufo 实测已低于历史 146.730 ms，原先约 1% 的差距不再成立。

Gufo v0.43.0 的 src/families/qwen/qwen4exp_engine/engine.cpp 说明 GGUF 常规分块为 4096 行。[Perch 上限](../internal/compute/experts.go)为 256 行，4K 需分 16 块。下一步应测量扩大分块对专家权重复用、注意力和临时显存的影响，单凭本次总耗时无法把 2.19 倍差距全部归因于分块。

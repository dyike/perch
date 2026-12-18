# 73. 让矩阵结果连续写回显存

WMMA 是 AMD 波前协作执行矩阵乘加的指令。一个波前有 32 个线程，同一个位置的 16 个输出通道分散在相隔 16 的两个线程中。以前一个线程写偶数通道，另一个写奇数通道，产生多条间隔写指令。

[wmma.ll](../internal/compute/hip/kernels/wmma.ll) 的 exchange4 通过异或 16 找到波前内的配对线程，双方各交换四个单精度数。save_tile 把完整块改为每线程连续写八个数。260 行等不足 16 通道的末块仍逐项检查边界。hc_mix_accum 读取时执行逆变换，恢复原来的运算顺序。这个改动同时覆盖了整数投影和专家 Down（将专家中间向量投影回模型宽度）。

运行 `./scripts/test-mixed` 验证 Q4_K、Q5_K 专家槽位和 8 位矩阵计算。用 `PERCH_QWEN4_DIR="$HOME/gufo/models/qwen4-35b-a3b/UD-Q4_K_XL" ./scripts/hip-go test -count=1 ./internal/compute/hip -run '^TestFusedHCMix$'` 检查融合残差计算。

[阶段记录](learn_73.csv)里 256 个位置的优化组中位数为 151.126 ms。两组都已使用连续写回，只切换前两步的注意力优化，不能据此单独量化连续写回的收益。第 74 步改用 Git 中的旧内核做对照。

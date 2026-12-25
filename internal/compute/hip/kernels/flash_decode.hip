// Wave32 Q8_1 + dp4a (v_dot4_i32_i8) decode and verification kernels for
// Qwen3.8-Flash-Next on AMD gfx1151 (RDNA 3.5).
// Compiled with -ffp-contract=off so per-block dp4a + fma order stays
// bit-identical across N = 1..8 without blocking instruction scheduling.
#define DEVICE __attribute__((device, always_inline)) inline

using int2 = int __attribute__((ext_vector_type(2)));
using int4 = int __attribute__((ext_vector_type(4)));
using float4 = float __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));

DEVICE float4 unpackHalf4(uint2 u) {
  Half4 h = __builtin_bit_cast(Half4, u);
  return float4{static_cast<float>(h.x), static_cast<float>(h.y),
                static_cast<float>(h.z), static_cast<float>(h.w)};
}

// 40-byte Q8_1 activation block: full FP32 scale & sum, 8-byte aligned qs[32].
struct Q8Block {
  float d;
  float s;
  signed char qs[32];
};
static_assert(sizeof(Q8Block) == 40, "Q8Block must be 40 bytes");

DEVICE void syncBlock() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  asm volatile("" ::: "memory");
}

DEVICE void agentSignal(unsigned *counter, int tid) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  syncBlock();
  if (tid == 0) {
    __hip_atomic_fetch_add(counter, 1U, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

DEVICE void agentWait(unsigned *counter, unsigned target, int tid) {
  if (tid == 0) {
    while (static_cast<int>(__hip_atomic_load(counter, __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT) -
                            target) < 0) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  syncBlock();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

DEVICE int dp4a(int a, int b, int c) {
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

DEVICE int xorLane(int v, int offset) {
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    default:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
}

DEVICE float xorLaneF(float v, int offset) {
  return __builtin_bit_cast(float, xorLane(__builtin_bit_cast(int, v), offset));
}

DEVICE float waveSum(float v) {
  v += xorLaneF(v, 16);
  v += xorLaneF(v, 8);
  v += xorLaneF(v, 4);
  v += xorLaneF(v, 2);
  v += xorLaneF(v, 1);
  return v;
}

DEVICE float waveMax(float v) {
  float o = xorLaneF(v, 16);
  v = v > o ? v : o;
  o = xorLaneF(v, 8);
  v = v > o ? v : o;
  o = xorLaneF(v, 4);
  v = v > o ? v : o;
  o = xorLaneF(v, 2);
  v = v > o ? v : o;
  o = xorLaneF(v, 1);
  v = v > o ? v : o;
  return v;
}

DEVICE float sigmoidF(float x) {
  return 1.0f / (1.0f + __builtin_elementwise_exp2(-1.4426950408889634f * x));
}

DEVICE float siluF(float x) { return x * sigmoidF(x); }

DEVICE unsigned spreadHighBits(unsigned bits) {
  return ((bits * 0x00204081U) & 0x01010101U) << 4U;
}

// Quantize 32 floats held across the 32 lanes of a wave into one Q8Block.
DEVICE void quantizeWave32(float v, Q8Block *dst, int lane) {
  float amax = __builtin_fabsf(v);
  amax = waveMax(amax);
  float d = amax * (1.0f / 127.0f);
  int q = 0;
  if (amax > 0.0f) {
    q = static_cast<int>(__builtin_rintf(v * (127.0f / amax)));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
  }
  int sumq = q;
  sumq += xorLane(sumq, 16);
  sumq += xorLane(sumq, 8);
  sumq += xorLane(sumq, 4);
  sumq += xorLane(sumq, 2);
  sumq += xorLane(sumq, 1);
  dst->qs[lane] = static_cast<signed char>(q);
  if (lane == 0) {
    dst->d = d;
    dst->s = d * static_cast<float>(sumq);
  }
}

// Quantize 8 lanes x 4 floats (32 contiguous floats) into one Q8Block.
DEVICE void quantizeSub8(float4 n, Q8Block *dst, int sub) {
  float m0 = __builtin_fabsf(n.x), m1 = __builtin_fabsf(n.y);
  float m2 = __builtin_fabsf(n.z), m3 = __builtin_fabsf(n.w);
  float amax = (m0 > m1 ? m0 : m1);
  float amax2 = (m2 > m3 ? m2 : m3);
  amax = amax > amax2 ? amax : amax2;
  float o = xorLaneF(amax, 4);
  amax = amax > o ? amax : o;
  o = xorLaneF(amax, 2);
  amax = amax > o ? amax : o;
  o = xorLaneF(amax, 1);
  amax = amax > o ? amax : o;
  float d = amax * (1.0f / 127.0f);
  float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
  auto qv = [&](float f) -> int {
    int q = static_cast<int>(__builtin_rintf(f * inv));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
  };
  int q0 = qv(n.x), q1 = qv(n.y), q2 = qv(n.z), q3 = qv(n.w);
  int sumq = (q0 + q1) + (q2 + q3);
  sumq += xorLane(sumq, 4);
  sumq += xorLane(sumq, 2);
  sumq += xorLane(sumq, 1);
  unsigned packed = (static_cast<unsigned>(q0) & 0xFFU) |
                    ((static_cast<unsigned>(q1) & 0xFFU) << 8) |
                    ((static_cast<unsigned>(q2) & 0xFFU) << 16) |
                    ((static_cast<unsigned>(q3) & 0xFFU) << 24);
  reinterpret_cast<unsigned *>(dst->qs)[sub] = packed;
  if (sub == 0) {
    dst->d = d;
    dst->s = d * static_cast<float>(sumq);
  }
}

// Fast 640-thread (20 waves, 1 float4/thread, 0 loops, FP32) PLE gate for 2560-wide residual.
// Grid = (4 * n, 1, 1), threads = 640.
extern "C" __attribute__((global, launch_bounds(640))) void
fn_ple_gate_2560(float4 *keys, const float4 *values, const float4 *res,
                 const float4 *weights, float4 *norm) {
  const unsigned r = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned token = r >> 2;
  const unsigned stream = r & 3;

  float4 *kPtr = keys + r * 640;
  const float4 *qPtr = res + r * 640;
  const float4 *wPtr = weights + stream * 640;
  const float4 *valPtr = values + token * 640;
  float4 *dstPtr = norm + r * 640;

  __attribute__((shared)) float pSum[20];
  auto blockSum = [&](float v) -> float {
    float ws = waveSum(v);
    if (lane == 0) pSum[wave] = ws;
    syncBlock();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 20; ++w) tot += pSum[w];
    syncBlock();
    return tot;
  };

  const float4 kv = kPtr[tid];
  const float4 qv = qPtr[tid];
  const float4 wk = wPtr[tid];
  const float4 wq = wPtr[2560 + tid];

  float4 ksq = kv * kv;
  float ks = 1.0f / __builtin_sqrtf(blockSum((ksq.x + ksq.y) + (ksq.z + ksq.w)) * (1.0f / 2560.0f) + 1e-6f);
  float4 qsq = qv * qv;
  float qs = 1.0f / __builtin_sqrtf(blockSum((qsq.x + qsq.y) + (qsq.z + qsq.w)) * (1.0f / 2560.0f) + 1e-6f);

  float4 kn = (kv * ks) * wk;
  float4 qn = (qv * qs) * wq;
  float4 prod = kn * qn;
  float dot = blockSum((prod.x + prod.y) + (prod.z + prod.w));

  const float a = dot * (1.0f / 50.59644256269407f);  // 1 / sqrt(2560)
  const float mag = __builtin_fabsf(a);
  const float root = __builtin_sqrtf(mag > 1e-6f ? mag : 1e-6f);
  const float arg = (a == 0.0f) ? 0.0f : (a < 0.0f ? -root : root);
  const float g = sigmoidF(arg);

  const float4 gv = valPtr[tid] * g;
  kPtr[tid] = gv;
  float4 gsq = gv * gv;
  float gs = 1.0f / __builtin_sqrtf(blockSum((gsq.x + gsq.y) + (gsq.z + gsq.w)) * (1.0f / 2560.0f) + 1e-6f);
  dstPtr[tid] = (gv * gs) * wPtr[5120 + tid];
}

DEVICE int2 loadQ8Pair(const unsigned char *p) {
  int2 v;
  __builtin_memcpy(&v, p, 8);
  return v;
}

DEVICE int2 loadActPair(const Q8Block *b, int kqs) {
  return reinterpret_cast<const int2 *>(b->qs)[kqs >> 1];
}

// 2-rows-per-wave Q8_0 N=1 dot helper (32 lanes/row = 8 blocks/iter):
// Loads xQ8 (u[], xd[]) ONCE per burst and reuses across 2 weight rows (wp0, wp1)!
// For K=2560 (blocks == 80): ONLY 2 bursts of 5 blocks.
// For K=6144 (blocks == 192): ONLY 6 bursts of 4 blocks.
// 100% bit-identical to 1-row/wave N=2..8!
DEVICE void q8DotPairN1(const unsigned char *wp0, const unsigned char *wp1,
                        const Q8Block *x, unsigned blocks, int kb0, int kqs,
                        int qsOff, float &sum0, float &sum1) {
  sum0 = 0.0f;
  sum1 = 0.0f;
  if (blocks == 80U) {
#pragma clang loop unroll(disable)
    for (unsigned burst = 0; burst < 2U; ++burst) {
      const unsigned kbBase = kb0 + burst * 40U;
      int2 u[5], v[5];
      float xd[5];
      _Float16 d[5];
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        const Q8Block *xb = x + (kbBase + s * 8U);
        u[s] = loadActPair(xb, kqs);
        xd[s] = xb->d;
        const unsigned char *b0 = wp0 + (kbBase + s * 8U) * 34U;
        d[s] = *reinterpret_cast<const _Float16 *>(b0);
        v[s] = loadQ8Pair(b0 + qsOff);
      }
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
        sum0 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                              xd[s], sum0);
      }
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        const unsigned char *b1 = wp1 + (kbBase + s * 8U) * 34U;
        d[s] = *reinterpret_cast<const _Float16 *>(b1);
        v[s] = loadQ8Pair(b1 + qsOff);
      }
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
        sum1 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                              xd[s], sum1);
      }
    }
    return;
  }
  unsigned kb = kb0;
#pragma clang loop unroll(disable)
  for (; kb + 24U < blocks; kb += 32U) {
    int2 u[4], v[4];
    float xd[4];
    _Float16 d[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const Q8Block *xb = x + (kb + s * 8U);
      u[s] = loadActPair(xb, kqs);
      xd[s] = xb->d;
      const unsigned char *b0 = wp0 + (kb + s * 8U) * 34U;
      d[s] = *reinterpret_cast<const _Float16 *>(b0);
      v[s] = loadQ8Pair(b0 + qsOff);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
      sum0 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                            xd[s], sum0);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const unsigned char *b1 = wp1 + (kb + s * 8U) * 34U;
      d[s] = *reinterpret_cast<const _Float16 *>(b1);
      v[s] = loadQ8Pair(b1 + qsOff);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
      sum1 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                            xd[s], sum1);
    }
  }
  for (; kb < blocks; kb += 8U) {
    const Q8Block *x0 = x + kb;
    int2 u0 = loadActPair(x0, kqs);
    float xd0 = x0->d;
    const unsigned char *b0 = wp0 + kb * 34U;
    float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
    int2 v0 = loadQ8Pair(b0 + qsOff);
    int s0 = dp4a(v0.y, u0.y, dp4a(v0.x, u0.x, 0));
    sum0 = __builtin_fmaf(d0 * static_cast<float>(s0), xd0, sum0);
    const unsigned char *b1 = wp1 + kb * 34U;
    float d1 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b1));
    int2 v1 = loadQ8Pair(b1 + qsOff);
    int s1 = dp4a(v1.y, u0.y, dp4a(v1.x, u0.x, 0));
    sum1 = __builtin_fmaf(d1 * static_cast<float>(s1), xd0, sum1);
  }
}

// 1-row-per-wave Q8_0 N=1 dot helper (kept for single-row callers).
DEVICE float q8Dot1RowN1(const unsigned char *wp, const Q8Block *x,
                         unsigned blocks, int kb0, int kqs, int qsOff) {
  float sum = 0.0f;
  if (blocks == 80U) {
#pragma clang loop unroll(disable)
    for (unsigned burst = 0; burst < 2U; ++burst) {
      const unsigned kbBase = kb0 + burst * 40U;
      _Float16 d[5];
      int2 v[5], u[5];
      float xd[5];
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        const unsigned char *b = wp + (kbBase + s * 8U) * 34U;
        d[s] = *reinterpret_cast<const _Float16 *>(b);
        v[s] = loadQ8Pair(b + qsOff);
        const Q8Block *xb = x + (kbBase + s * 8U);
        u[s] = loadActPair(xb, kqs);
        xd[s] = xb->d;
      }
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
        sum = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si), xd[s], sum);
      }
    }
    return sum;
  }
  unsigned kb = kb0;
  for (; kb + 24U < blocks; kb += 32U) {
    _Float16 d[4];
    int2 v[4], u[4];
    float xd[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const unsigned char *b = wp + (kb + s * 8U) * 34U;
      d[s] = *reinterpret_cast<const _Float16 *>(b);
      v[s] = loadQ8Pair(b + qsOff);
      const Q8Block *xb = x + (kb + s * 8U);
      u[s] = loadActPair(xb, kqs);
      xd[s] = xb->d;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
      sum = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si), xd[s], sum);
    }
  }
  for (; kb < blocks; kb += 8U) {
    const unsigned char *b0 = wp + kb * 34U;
    float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
    int2 v0 = loadQ8Pair(b0 + qsOff);
    const Q8Block *x0 = x + kb;
    int2 u0 = loadActPair(x0, kqs);
    float xd0 = x0->d;
    int s0 = dp4a(v0.y, u0.y, dp4a(v0.x, u0.x, 0));
    sum = __builtin_fmaf(d0 * static_cast<float>(s0), xd0, sum);
  }
  return sum;
}

// 1-row-per-wave Q8_0 dense projection (32 lanes/row = 8 blocks/iter).
// For K=2560 (80 blocks): only 2 bursts of 5 blocks for N=1, bit-identical across N=1..8!
template <int N>
DEVICE void q8Dense1Row(const unsigned char *w, const Q8Block *x, float *out,
                        unsigned cols, unsigned rows) {
  const unsigned row = __builtin_amdgcn_workgroup_id_x();
  if (row >= rows) return;
  const int lane = __builtin_amdgcn_workitem_id_x();
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned rowBytes = blocks * 34;
  const unsigned char *wp = w + static_cast<unsigned long>(row) * rowBytes;
  float sum[N] = {};

  if constexpr (N == 1) {
    sum[0] = q8Dot1RowN1(wp, x, blocks, kb0, kqs, qsOff);
  } else {
    for (unsigned kb = kb0; kb < blocks; kb += 8) {
      const unsigned char *bw = wp + kb * 34;
      float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      int2 vw = loadQ8Pair(bw + qsOff);
      int2 u[N];
      float xd[N];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const Q8Block *xt = x + t * blocks + kb;
        u[t] = loadActPair(xt, kqs);
        xd[t] = xt->d;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int si = dp4a(vw.y, u[t].y, dp4a(vw.x, u[t].x, 0));
        sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xd[t], sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float v = waveSum(sum[t]);
    if (lane == 0) out[t * rows + row] = v;
  }
}

// Standalone Q8_1 quantization: grid = (blocks_total, 1, 1), threads = 32.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_quant_q8(const float *x, Q8Block *out) {
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  quantizeWave32(x[blk * 32 + lane], out + blk, lane);
}

// High-occupancy Residual update + RMSNorm + emit FP32 & Q8_1 normalized.
// Optionally fuses MoE weighted sum (10 routed + 1 shared) when moeParts != nullptr!
// Grid = (4, n, 1), threads = 640 (20 waves per stream = 1 float4 per thread, 0 loop!).
extern "C" __attribute__((global, launch_bounds(640))) void
fn_res_q8(float4 *resBase, const float4 *delta, const float *coeffBase,
          const float4 *weight, float4 *outF32, Q8Block *outQ8,
          const float4 *moeParts, const float *moeWeights,
          const float *moeGate) {
  const unsigned t = __builtin_amdgcn_workgroup_id_y();
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 7;

  float4 *res = resBase + t * 2560 + h * 640;
  float gain = 0.0f;
  const bool hasDelta = (delta != nullptr) || (moeParts != nullptr);
  if (hasDelta) {
    gain = 2.0f * sigmoidF(coeffBase[t * 4 + h] * 0.25f);
  }
  float4 r = res[tid];
  if (moeParts != nullptr) {
    const float sg = sigmoidF(moeGate[t]);
    const float4 *mParts = moeParts + t * 11 * 640;
    const float *mW = moeWeights + t * 32;
    float4 d = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      d = __builtin_elementwise_fma(mParts[k * 640 + tid],
                                    float4{mW[k], mW[k], mW[k], mW[k]}, d);
    }
    d = __builtin_elementwise_fma(mParts[10 * 640 + tid],
                                  float4{sg, sg, sg, sg}, d);
    r = __builtin_elementwise_fma(d, float4{gain, gain, gain, gain}, r);
    res[tid] = r;
  } else if (delta != nullptr) {
    r = __builtin_elementwise_fma(delta[t * 640 + tid],
                                  float4{gain, gain, gain, gain}, r);
    res[tid] = r;
  }
  if (weight == nullptr) return;

  float4 sq = r * r;
  float sumSq = (sq.x + sq.y) + (sq.z + sq.w);
  __attribute__((shared)) float partial[20];
  float wsum = waveSum(sumSq);
  if (lane == 0) partial[wave] = wsum;
  syncBlock();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 20; ++w) total += partial[w];
  float scale = 1.0f / __builtin_sqrtf(total * (1.0f / 2560.0f) + 1e-6f);

  float4 *dstF32 = outF32 + t * 2560 + h * 640;
  const float4 *wgt = weight + h * 640;
  Q8Block *dstQ8 = outQ8 + t * 320 + h * 80;
  float4 n = (r * scale) * wgt[tid];
  dstF32[tid] = n;
  quantizeSub8(n, dstQ8 + (tid >> 3), sub);
}

// Fused Q8_0 Gate + Up + SwiGLU for Shared Expert (640 x 2560):
// 64 threads (2 waves): Wave 0 = Gate, Wave 1 = Up, 1 row per block -> 640 blocks
// (1280 waves = 16 waves/SIMD!). Halves VGPRs per wave vs single-wave Gate+Up!
// Also writes Q8Block directly when outQ8 != nullptr? Wait: outF32 is 640*N floats,
// or if we do 2 rows/block -> still tiny. Let's emit outF32 AND let shared_down
// or quantize consume it. Even better: 32 rows per workgroup? No, 640/32=20 blocks
// is too few workgroups. 640 blocks x 64 threads = 1280 waves is optimal!
template <int N>
DEVICE void q8GatedSplit(const unsigned char *wUp, const unsigned char *wGate,
                         const Q8Block *x, float *out, unsigned cols,
                         unsigned rows) {
  const unsigned row = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const int isUp = tid >> 5;
  const unsigned blocks = cols >> 5;
  const unsigned rowBytes = blocks * 34;
  const unsigned char *wp =
      (isUp ? wUp : wGate) + static_cast<unsigned long>(row) * rowBytes;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  float sum[N] = {};

  if constexpr (N == 1) {
    for (unsigned kb = kb0; kb < blocks; kb += 16) {
      const unsigned char *b0 = wp + kb * 34;
      const unsigned char *b1 = wp + (kb + 8) * 34;
      float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
      int2 v0 = loadQ8Pair(b0 + qsOff);
      float d1 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b1));
      int2 v1 = loadQ8Pair(b1 + qsOff);
      const Q8Block *x0 = x + kb;
      const Q8Block *x1 = x + kb + 8;
      int2 u0 = loadActPair(x0, kqs);
      float xd0 = x0->d;
      int2 u1 = loadActPair(x1, kqs);
      float xd1 = x1->d;
      int s0 = dp4a(v0.y, u0.y, dp4a(v0.x, u0.x, 0));
      sum[0] = __builtin_fmaf(d0 * static_cast<float>(s0), xd0, sum[0]);
      int s1 = dp4a(v1.y, u1.y, dp4a(v1.x, u1.x, 0));
      sum[0] = __builtin_fmaf(d1 * static_cast<float>(s1), xd1, sum[0]);
    }
  } else {
    for (unsigned kb = kb0; kb < blocks; kb += 8) {
      const unsigned char *bw = wp + kb * 34;
      float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      int2 vw = loadQ8Pair(bw + qsOff);
      int2 u[N];
      float xd[N];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const Q8Block *xt = x + t * blocks + kb;
        u[t] = loadActPair(xt, kqs);
        xd[t] = xt->d;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int si = dp4a(vw.y, u[t].y, dp4a(vw.x, u[t].x, 0));
        sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xd[t], sum[t]);
      }
    }
  }
  __attribute__((shared)) float upVal[N];
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float v = waveSum(sum[t]);
    if (isUp && lane == 0) upVal[t] = v;
    sum[t] = v;
  }
  syncBlock();
  if (!isUp && lane == 0) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      out[t * rows + row] = siluF(sum[t]) * upVal[t];
    }
  }
}

// Overlapped (4*N + 120)-block Cooperative 1-launch Fused HC Mixer (80 blocks for N==1):
//   N==1: blk 0..3 run Stage 0 then Stage 2 unit 0..3; blk 4..43 run Stage 1 then Stage 2 unit 40..79;
//         blk 44..79 run Stage 2 unit 4..39 (prefetching upW concurrently with Stage 1).
//   N>1:  blk 0..4*N-1 Stage 0; blk 4*N..4*N+39 Stage 1; blk 4*N+40..4*N+119 Stage 2.
// Pure DAG -> 100% deadlock-free on any GPU!
template <int N>
DEVICE void hcFused(float4 *resBase, const float4 *delta, float *coeffBase,
                    const float4 *normW, const unsigned char *downW,
                    const unsigned char *upW, const float *injectW,
                    float4 *normF32, Q8Block *normQ8, float *lowBuf,
                    float *injectPartials, float *mixedF32, Q8Block *mixedQ8,
                    const float4 *moeParts, const float *moeWeights,
                    const float *moeGate, float4 *saveResDst,
                    unsigned *syncBuf, unsigned target0, unsigned target1) {
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  constexpr unsigned kStage0 = static_cast<unsigned>(4 * N);

  // ---- Blocks 0 .. 4*N-1: Stage 0 ONLY (Res + MoE + Norm + Q8 + Inject) ----
  if (blk < kStage0) {
    __attribute__((shared)) float partial[8][4];
    const unsigned t = blk >> 2;
    const unsigned h = blk & 3;
    const int sub = lane & 7;
    float4 *res = resBase + t * 2560 + h * 640;
    const bool hasDelta = (delta != nullptr) || (moeParts != nullptr);
    const float gain =
        hasDelta ? 2.0f * sigmoidF(coeffBase[t * 4 + h] * 0.25f) : 0.0f;

    float4 rCache[3];
    float sumSq = 0.0f;
#pragma unroll
    for (int idx = 0; idx < 3; ++idx) {
      const int i = idx * 256 + tid;
      if (i < 640) {
        float4 r = res[i];
        if (moeParts != nullptr) {
          const float sg = sigmoidF(moeGate[t]);
          const float4 *mParts = moeParts + t * 11 * 640;
          const float *mW = moeWeights + t * 32;
          float4 d = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(disable)
          for (int k = 0; k < 10; ++k) {
            float wk = mW[k];
            float4 mv = mParts[k * 640 + i];
            d.x = __builtin_fmaf(mv.x, wk, d.x);
            d.y = __builtin_fmaf(mv.y, wk, d.y);
            d.z = __builtin_fmaf(mv.z, wk, d.z);
            d.w = __builtin_fmaf(mv.w, wk, d.w);
          }
          float4 sv = mParts[10 * 640 + i];
          d.x = __builtin_fmaf(sv.x, sg, d.x);
          d.y = __builtin_fmaf(sv.y, sg, d.y);
          d.z = __builtin_fmaf(sv.z, sg, d.z);
          d.w = __builtin_fmaf(sv.w, sg, d.w);
          r.x = __builtin_fmaf(d.x, gain, r.x);
          r.y = __builtin_fmaf(d.y, gain, r.y);
          r.z = __builtin_fmaf(d.z, gain, r.z);
          r.w = __builtin_fmaf(d.w, gain, r.w);
          res[i] = r;
        } else if (delta != nullptr) {
          float4 dv = delta[t * 640 + i];
          r.x = __builtin_fmaf(dv.x, gain, r.x);
          r.y = __builtin_fmaf(dv.y, gain, r.y);
          r.z = __builtin_fmaf(dv.z, gain, r.z);
          r.w = __builtin_fmaf(dv.w, gain, r.w);
          res[i] = r;
        }
        if (saveResDst != nullptr) {
          saveResDst[t * 2560 + h * 640 + i] = r;
        }
        rCache[idx] = r;
        float4 sq = r * r;
        sumSq += (sq.x + sq.y) + (sq.z + sq.w);
      }
    }
    float wsum = waveSum(sumSq);
    if (lane == 0) partial[wave][0] = wsum;
    syncBlock();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += partial[w][0];
    const float scale =
        1.0f / __builtin_sqrtf(total * (1.0f / 2560.0f) + 1e-6f);

    float4 *dstF32 = normF32 + t * 2560 + h * 640;
    const float4 *wgt = normW + h * 640;
    Q8Block *dstQ8 = normQ8 + t * 320 + h * 80;
    float4 nvCache[3];
#pragma unroll
    for (int idx = 0; idx < 3; ++idx) {
      const int i = idx * 256 + tid;
      if (i < 640) {
        float4 nv = (rCache[idx] * scale) * wgt[i];
        nvCache[idx] = nv;
        dstF32[i] = nv;
        quantizeSub8(nv, dstQ8 + (i >> 3), sub);
      }
    }
    if (injectW != nullptr) {
      float4 acc[4] = {
          {0.0f, 0.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, 0.0f, 0.0f},
      };
#pragma unroll
      for (int idx = 0; idx < 3; ++idx) {
        const int i = idx * 256 + tid;
        if (i < 640) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 *iw4 =
                reinterpret_cast<const float4 *>(injectW) + r * 2560 + h * 640;
            acc[r] = __builtin_elementwise_fma(nvCache[idx], iw4[i], acc[r]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float s = waveSum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
        if (lane == 0) partial[wave][r] = s;
      }
      syncBlock();
      if (tid < 4) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += partial[w][tid];
        injectPartials[(t * 4 + tid) * 4 + h] = tot;
      }
    }
    agentSignal(&syncBuf[0], tid);
    if constexpr (N > 1) return;
  }

  // ---- Stage 1 HC Down (40 blocks): N==1 uses blk 4..43 (then falls through to Stage 2 unit 40..79!), N>1 uses 4*N..4*N+39 ----
  if (blk >= kStage0 && blk < kStage0 + 40U) {
    const unsigned tile = blk - kStage0;
    constexpr int kPref = (N == 1) ? 4 : 2;
    const unsigned row = tile * 8 + wave;
    const unsigned char *wp =
        downW + static_cast<unsigned long>(row) * (320 * 34);
    const int kb0 = lane >> 2;
    const int kqs = (lane & 3) * 2;
    const int qsOff = 2 + kqs * 4;

    _Float16 dw[kPref];
    int2 vw[kPref];
    auto loadW = [&](int first) {
#pragma unroll
      for (int j = 0; j < kPref; ++j) {
        const unsigned char *b = wp + (first + 8 * j) * 34;
        dw[j] = *reinterpret_cast<const _Float16 *>(b);
        vw[j] = loadQ8Pair(b + qsOff);
      }
    };
    loadW(kb0);
    agentWait(&syncBuf[0], target0, tid);

    float sum[N] = {};
#pragma clang loop unroll(disable)
    for (int first = kb0; first < 320; first += 8 * kPref) {
      if (first != kb0) loadW(first);
      int2 u[kPref][N];
      float xd[kPref][N];
#pragma unroll
      for (int j = 0; j < kPref; ++j) {
        const int kb = first + 8 * j;
#pragma unroll
        for (int t = 0; t < N; ++t) {
          const Q8Block *xt = normQ8 + t * 320 + kb;
          u[j][t] = loadActPair(xt, kqs);
          xd[j][t] = xt->d;
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPref; ++j) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
          int si = dp4a(vw[j].y, u[j][t].y, dp4a(vw[j].x, u[j][t].x, 0));
          sum[t] = __builtin_fmaf(static_cast<float>(dw[j]) * static_cast<float>(si), xd[j][t],
                                  sum[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float s = waveSum(sum[t]);
      if (lane == 0) lowBuf[t * 320 + row] = siluF(s * 0.25f);
    }
    agentSignal(&syncBuf[1], tid);
    if constexpr (N > 1) return;
  }

  // ---- Stage 2 Coalesced HC Up + Mix (80 units) ----
  const unsigned unit =
      (N == 1) ? ((blk < 4U) ? blk : ((blk < 44U) ? (blk + 36U) : (blk - 40U)))
               : (blk - (kStage0 + 40U));
  const int sStream = wave >> 1;
  const int e0 = (wave & 1) * 16;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const bool hasSecond = lane < 8;
  const int kb1 = hasSecond ? (kb0 + 8) : 0;
  constexpr int kAhead = (N == 1) ? 16 : 2;
  constexpr unsigned upRowBytes = 10 * 34;
  const unsigned char *wRows =
      upW + static_cast<unsigned long>(sStream * 2560 + unit * 32 + e0) * upRowBytes;

  __attribute__((shared, aligned(16))) Q8Block lowQ8[N][10];
  __attribute__((shared, aligned(16))) float gateS[N][4][32];

  _Float16 dw0[kAhead], dw1[kAhead];
  int2 vw0[kAhead], vw1[kAhead];
  auto loadUpBurst = [&](int r0) {
#pragma unroll
    for (int r = 0; r < kAhead; ++r) {
      const unsigned char *wr = wRows + (r0 + r) * upRowBytes;
      const unsigned char *b0 = wr + kb0 * 34;
      dw0[r] = *reinterpret_cast<const _Float16 *>(b0);
      vw0[r] = loadQ8Pair(b0 + qsOff);
      if (hasSecond) {
        const unsigned char *b1 = wr + kb1 * 34;
        dw1[r] = *reinterpret_cast<const _Float16 *>(b1);
        vw1[r] = loadQ8Pair(b1 + qsOff);
      }
    }
  };
  loadUpBurst(0);

  // Wait for Stage 1 (lowBuf ready; transitively guarantees Stage 0 normF32 & injectPartials ready).
  agentWait(&syncBuf[1], target1, tid);

  if (unit == 0 && injectW != nullptr && tid < N * 4) {
    const float *p = injectPartials + tid * 4;
    coeffBase[tid] = (p[0] + p[1]) + (p[2] + p[3]);
  }

  const int totalBlocks = N * 10;
  for (int b = wave; b < totalBlocks; b += 8) {
    const int t = b / 10;
    const int k = b % 10;
    quantizeWave32(lowBuf[t * 320 + k * 32 + lane], &lowQ8[t][k], lane);
  }
  syncBlock();

  int2 u0[N], u1[N];
  float d0[N], d1[N];
#pragma unroll
  for (int t = 0; t < N; ++t) {
    const Q8Block *x0 = &lowQ8[t][kb0];
    u0[t] = loadActPair(x0, kqs);
    d0[t] = x0->d;
    const Q8Block *x1 = &lowQ8[t][kb1];
    u1[t] = loadActPair(x1, kqs);
    d1[t] = x1->d;
  }

#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < 16; r0 += kAhead) {
    if (r0 != 0) loadUpBurst(r0);
#pragma unroll
    for (int r = 0; r < kAhead; ++r) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int s0 = dp4a(vw0[r].y, u0[t].y, dp4a(vw0[r].x, u0[t].x, 0));
        float acc = (static_cast<float>(dw0[r]) * static_cast<float>(s0)) * d0[t];
        if (hasSecond) {
          int s1 = dp4a(vw1[r].y, u1[t].y, dp4a(vw1[r].x, u1[t].x, 0));
          acc = __builtin_fmaf(static_cast<float>(dw1[r]) * static_cast<float>(s1), d1[t], acc);
        }
        float g = waveSum(acc);
        if (lane == 0) gateS[t][sStream][e0 + r0 + r] = g;
      }
    }
  }
  syncBlock();

  if (wave < N) {
    const int t = wave;
    const unsigned c = unit * 32 + lane;
    const float *normF = reinterpret_cast<const float *>(normF32) + t * 10240;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float g = gateS[t][s][lane];
      acc = __builtin_fmaf(normF[s * 2560 + c], sigmoidF(g) * 0.25f, acc);
    }
    mixedF32[t * 2560 + c] = acc;
    if (mixedQ8 != nullptr) {
      quantizeWave32(acc, mixedQ8 + t * 80 + unit, lane);
    }
  }
}

// High-occupancy Split-K HC Down (320 x 10240 Q8_0 -> silu(v*0.25)) +
// Split-K Inject (4 x 10240 F32 split across 16 blocks/row = 64 blocks).
// Processes 2 Down rows per workgroup (160 + 64 = 224 blocks x 128 threads)
// so normQ8 is loaded ONCE per 2 rows and 2x weight loads overlap in flight!
template <int N>
DEVICE void hcDownInject4W(const unsigned char *downW, const float *injectW,
                           const float *normF32, const Q8Block *normQ8,
                           float *lowOut, float *injectPartials) {
  const unsigned id = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __attribute__((shared)) float partial[4][N][2];

  if (id < 64) {
    if (injectW == nullptr) return;
    const unsigned r = id >> 4;    // 0..3
    const unsigned seg = id & 15;  // 0..15 (160 float4s = 640 floats each)
    const float4 *w4 =
        reinterpret_cast<const float4 *>(injectW + r * 10240);
    const float4 *x4 = reinterpret_cast<const float4 *>(normF32);
    float4 acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int base = seg * 160;
    {
      const int idx = base + tid;
      float4 wv = w4[idx];
#pragma unroll
      for (int t = 0; t < N; ++t)
        acc[t] = __builtin_elementwise_fma(x4[t * 2560 + idx], wv, acc[t]);
    }
    if (tid < 32) {
      const int idx = base + 128 + tid;
      float4 wv = w4[idx];
#pragma unroll
      for (int t = 0; t < N; ++t)
        acc[t] = __builtin_elementwise_fma(x4[t * 2560 + idx], wv, acc[t]);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float s = waveSum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
      if (lane == 0) partial[wave][t][0] = s;
    }
    syncBlock();
    if (tid == 0) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        float tot = (partial[0][t][0] + partial[1][t][0]) +
                    (partial[2][t][0] + partial[3][t][0]);
        injectPartials[(t * 4 + r) * 16 + seg] = tot;
      }
    }
    return;
  }

  const unsigned row0 = (id - 64) * 2;
  const unsigned char *wp0 = downW + static_cast<unsigned long>(row0) * (320 * 34);
  const unsigned char *wp1 = wp0 + (320 * 34);
  const int kbStart = wave * 80 + (lane >> 2);
  const int kbEnd = (wave + 1) * 80;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  float sum0[N] = {};
  float sum1[N] = {};

  if constexpr (N == 1) {
    // 80 blocks / 8 = 10 iterations, 2 rows in flight simultaneously!
    for (int kb = kbStart; kb < kbEnd; kb += 8) {
      const unsigned char *b0 = wp0 + kb * 34;
      const unsigned char *b1 = wp1 + kb * 34;
      float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
      int2 v0 = loadQ8Pair(b0 + qsOff);
      float d1 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b1));
      int2 v1 = loadQ8Pair(b1 + qsOff);
      const Q8Block *xb = normQ8 + kb;
      int2 u = loadActPair(xb, kqs);
      float xd = xb->d;
      int s0 = dp4a(v0.y, u.y, dp4a(v0.x, u.x, 0));
      sum0[0] = __builtin_fmaf(d0 * static_cast<float>(s0), xd, sum0[0]);
      int s1 = dp4a(v1.y, u.y, dp4a(v1.x, u.x, 0));
      sum1[0] = __builtin_fmaf(d1 * static_cast<float>(s1), xd, sum1[0]);
    }
  } else {
    for (int kb = kbStart; kb < kbEnd; kb += 8) {
      const unsigned char *b0 = wp0 + kb * 34;
      const unsigned char *b1 = wp1 + kb * 34;
      float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
      int2 v0 = loadQ8Pair(b0 + qsOff);
      float d1 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b1));
      int2 v1 = loadQ8Pair(b1 + qsOff);
      int2 u[N];
      float xd[N];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const Q8Block *xt = normQ8 + t * 320 + kb;
        u[t] = loadActPair(xt, kqs);
        xd[t] = xt->d;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int s0 = dp4a(v0.y, u[t].y, dp4a(v0.x, u[t].x, 0));
        sum0[t] = __builtin_fmaf(d0 * static_cast<float>(s0), xd[t], sum0[t]);
        int s1 = dp4a(v1.y, u[t].y, dp4a(v1.x, u[t].x, 0));
        sum1[t] = __builtin_fmaf(d1 * static_cast<float>(s1), xd[t], sum1[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float s0 = waveSum(sum0[t]);
    float s1 = waveSum(sum1[t]);
    if (lane == 0) {
      partial[wave][t][0] = s0;
      partial[wave][t][1] = s1;
    }
  }
  syncBlock();
  if (tid == 0) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float tot0 = (partial[0][t][0] + partial[1][t][0]) +
                   (partial[2][t][0] + partial[3][t][0]);
      float tot1 = (partial[0][t][1] + partial[1][t][1]) +
                   (partial[2][t][1] + partial[3][t][1]);
      lowOut[t * 320 + row0] = siluF(tot0 * 0.25f);
      lowOut[t * 320 + row0 + 1] = siluF(tot1 * 0.25f);
    }
  }
}

// High-occupancy Fused HC Up (10240x320 Q8_0) + 4-stream HC Mix -> mixedF32 + mixedQ8!
// Also finishes deterministic 16-way reduction of injectPartials -> coeffOut in block 0!
// Grid = (80, 1, 1), threads = 256 (8 waves = 640 total waves, zero branch divergence:
// 8 lanes/channel x 5 exact iters of 2 blocks, 4 streams loaded in parallel for N=1!).
template <int N>
DEVICE void hcUpMixQ8(const unsigned char *upW, const float *lowF32,
                      const float *normF32, float *mixedF32, Q8Block *mixedQ8,
                      const float *injectPartials, float *coeffOut) {
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;

  if (blk == 0 && injectPartials != nullptr && tid < N * 4) {
    const float *p = injectPartials + tid * 16;
    float s0 = (p[0] + p[1]) + (p[2] + p[3]);
    float s1 = (p[4] + p[5]) + (p[6] + p[7]);
    float s2 = (p[8] + p[9]) + (p[10] + p[11]);
    float s3 = (p[12] + p[13]) + (p[14] + p[15]);
    coeffOut[tid] = (s0 + s1) + (s2 + s3);
  }

  __attribute__((shared, aligned(16))) Q8Block lowQ8[N][10];
  __attribute__((shared, aligned(16))) float stage[N][32];

  const int totalBlocks = N * 10;
  for (int b = wave; b < totalBlocks; b += 8) {
    const int t = b / 10;
    const int k = b % 10;
    quantizeWave32(lowF32[t * 320 + k * 32 + lane], &lowQ8[t][k], lane);
  }
  syncBlock();

  // 256 threads = 32 subgroups of 8 lanes -> 1 subgroup per channel c0..c0+31.
  const int cLocal = tid >> 3;  // 0..31
  const int sub8 = tid & 7;     // 0..7 -> kb0 = sub8>>2 (0,1), kqs = (sub8&3)*2
  const int kb0 = sub8 >> 2;
  const int kqs = (sub8 & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned c = blk * 32 + cLocal;

  float accMix[N] = {};
  if constexpr (N == 1) {
    float gsum[4] = {};
    const unsigned char *wp[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      wp[s] = upW + static_cast<unsigned long>(s * 2560 + c) * (10 * 34);
    }
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int kb = kb0 + it * 2;
      const Q8Block *xt = &lowQ8[0][kb];
      int2 u = loadActPair(xt, kqs);
      float xd = xt->d;
      float dw[4];
      int2 vw[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const unsigned char *bw = wp[s] + kb * 34;
        dw[s] = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
        vw[s] = loadQ8Pair(bw + qsOff);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        int si = dp4a(vw[s].y, u.y, dp4a(vw[s].x, u.x, 0));
        gsum[s] = __builtin_fmaf(dw[s] * static_cast<float>(si), xd, gsum[s]);
      }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float g = gsum[s];
      g += xorLaneF(g, 4);
      g += xorLaneF(g, 2);
      g += xorLaneF(g, 1);
      if (sub8 == 0) {
        float nv = normF32[s * 2560 + c];
        accMix[0] = __builtin_fmaf(nv, sigmoidF(g) * 0.25f, accMix[0]);
      }
    }
  } else {
    for (int s = 0; s < 4; ++s) {
      const unsigned row = s * 2560 + c;
      const unsigned char *wp = upW + static_cast<unsigned long>(row) * (10 * 34);
      float gsum[N] = {};
#pragma clang loop unroll(disable)
      for (int it = 0; it < 5; ++it) {
        const int kb = kb0 + it * 2;
        const unsigned char *bw = wp + kb * 34;
        float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
        int2 vw = loadQ8Pair(bw + qsOff);
#pragma unroll
        for (int t = 0; t < N; ++t) {
          const Q8Block *xt = &lowQ8[t][kb];
          int2 ut = loadActPair(xt, kqs);
          int si = dp4a(vw.y, ut.y, dp4a(vw.x, ut.x, 0));
          gsum[t] = __builtin_fmaf(dw * static_cast<float>(si), xt->d, gsum[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        float g = gsum[t];
        g += xorLaneF(g, 4);
        g += xorLaneF(g, 2);
        g += xorLaneF(g, 1);
        if (sub8 == 0) {
          float nv = normF32[t * 10240 + row];
          accMix[t] = __builtin_fmaf(nv, sigmoidF(g) * 0.25f, accMix[t]);
        }
      }
    }
  }

  if (sub8 == 0) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      mixedF32[t * 2560 + c] = accMix[t];
      if (mixedQ8 != nullptr) stage[t][cLocal] = accMix[t];
    }
  }
  if (mixedQ8 == nullptr) return;
  syncBlock();
  if (wave < N) {
    quantizeWave32(stage[wave][lane], mixedQ8 + wave * 80 + blk, lane);
  }
}

// Fused dual Q8_0 dense projection (GDN QKV 10240 + Gate 6144, K=2560) sharing xQ8.
// Uses 1 row/wave (32 lanes/row = 8 blocks/iter -> ONLY 2 bursts of 5 blocks for N=1!).
template <int N>
DEVICE void q8DualDense2Rows(const unsigned char *wA, const unsigned char *wB,
                             const Q8Block *x, float *outA, float *outB,
                             unsigned cols, unsigned rowsA, unsigned rowsB) {
  const unsigned grp = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const bool isA = grp < rowsA;
  const unsigned row = isA ? grp : grp - rowsA;
  const unsigned rows = isA ? rowsA : rowsB;
  if (row >= rows) return;
  const unsigned char *w = isA ? wA : wB;
  float *out = isA ? outA : outB;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned rowBytes = blocks * 34;
  const unsigned char *wp = w + static_cast<unsigned long>(row) * rowBytes;
  float sum[N] = {};

  if constexpr (N == 1) {
    sum[0] = q8Dot1RowN1(wp, x, blocks, kb0, kqs, qsOff);
  } else {
    for (unsigned kb = kb0; kb < blocks; kb += 8) {
      const unsigned char *bw = wp + kb * 34;
      float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      int2 vw = loadQ8Pair(bw + qsOff);
      int2 u[N];
      float xd[N];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const Q8Block *xt = x + t * blocks + kb;
        u[t] = loadActPair(xt, kqs);
        xd[t] = xt->d;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int si = dp4a(vw.y, u[t].y, dp4a(vw.x, u[t].x, 0));
        sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xd[t], sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float v = waveSum(sum[t]);
    if (lane == 0) out[t * rows + row] = v;
  }
}

// Fused triple Q8_0 dense projection (Attn Q 12288 + K 512 + V 512, K=2560) sharing xQ8.
// Uses 1 row/wave (32 lanes/row = 8 blocks/iter -> ONLY 2 bursts of 5 blocks for N=1!).
template <int N>
DEVICE void q8TripleDense2Rows(const unsigned char *wQ, const unsigned char *wK,
                               const unsigned char *wV, const Q8Block *x,
                               float *outQ, float *outK, float *outV,
                               unsigned cols, unsigned rowsQ, unsigned rowsK,
                               unsigned rowsV) {
  const unsigned grp = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned endQK = rowsQ + rowsK;
  const unsigned char *w;
  float *out;
  unsigned rows, row;
  if (grp < rowsQ) {
    w = wQ;
    out = outQ;
    rows = rowsQ;
    row = grp;
  } else if (grp < endQK) {
    w = wK;
    out = outK;
    rows = rowsK;
    row = grp - rowsQ;
  } else {
    w = wV;
    out = outV;
    rows = rowsV;
    row = grp - endQK;
  }
  if (row >= rows) return;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned rowBytes = blocks * 34;
  const unsigned char *wp = w + static_cast<unsigned long>(row) * rowBytes;
  float sum[N] = {};

  if constexpr (N == 1) {
    sum[0] = q8Dot1RowN1(wp, x, blocks, kb0, kqs, qsOff);
  } else {
    for (unsigned kb = kb0; kb < blocks; kb += 8) {
      const unsigned char *bw = wp + kb * 34;
      float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      int2 vw = loadQ8Pair(bw + qsOff);
      int2 u[N];
      float xd[N];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const Q8Block *xt = x + t * blocks + kb;
        u[t] = loadActPair(xt, kqs);
        xd[t] = xt->d;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) {
        int si = dp4a(vw.y, u[t].y, dp4a(vw.x, u[t].x, 0));
        sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xd[t], sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float v = waveSum(sum[t]);
    if (lane == 0) out[t * rows + row] = v;
  }
}

// Fast float4 dual F32 projection sharing a 2560-wide input across N = 1..8 tokens!
// Grid = (na + nb, 1, 1), threads = 128 (4 waves/row = 384 waves for GDN, 2052 for Router!).
template <int N>
DEVICE void dualF32Vec4(const float4 *x, const float4 *wa, const float4 *wb,
                        float *ya, float *yb, unsigned na, unsigned nb) {
  const unsigned id = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const bool first = id < na;
  const unsigned r = first ? id : id - na;
  const unsigned rows = first ? na : nb;
  const float4 *w = (first ? wa : wb) + static_cast<unsigned long>(r) * 640;
  float *out = first ? ya : yb;

  float4 acc[N];
#pragma unroll
  for (int t = 0; t < N; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
  // 640 float4s / 4 waves = 160 float4s per wave = 5 exact iterations of 32 lanes.
  const int base = wave * 160 + lane;
  if constexpr (N == 1) {
    float4 w0 = w[base], w1 = w[base + 32];
    float4 x0 = x[base], x1 = x[base + 32];
    acc[0] = __builtin_elementwise_fma(x0, w0, acc[0]);
    float4 w2 = w[base + 64], x2 = x[base + 64];
    acc[0] = __builtin_elementwise_fma(x1, w1, acc[0]);
    float4 w3 = w[base + 96], x3 = x[base + 96];
    acc[0] = __builtin_elementwise_fma(x2, w2, acc[0]);
    float4 w4 = w[base + 128], x4 = x[base + 128];
    acc[0] = __builtin_elementwise_fma(x3, w3, acc[0]);
    acc[0] = __builtin_elementwise_fma(x4, w4, acc[0]);
  } else {
#pragma clang loop unroll(disable)
    for (int i = 0; i < 160; i += 32) {
      float4 wv = w[base + i];
#pragma unroll
      for (int t = 0; t < N; ++t)
        acc[t] = __builtin_elementwise_fma(x[t * 640 + base + i], wv, acc[t]);
    }
  }
  __attribute__((shared)) float partial[4][N];
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float s = waveSum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
    if (lane == 0) partial[wave][t] = s;
  }
  syncBlock();
  if (tid == 0) {
#pragma unroll
    for (int t = 0; t < N; ++t)
      out[t * rows + r] =
          (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]);
  }
}

// ============================================================================
// Multi-token Routed MoE (Q4_K / Q5_K Gate+Up and Q5_1 / Q8_0 Down)
// Splits ntok==1 (low-VGPR fast path) vs ntok>=2 (multi-token reuse)!
// ============================================================================
struct MoeGroup {
  int expert;
  int ntok;
  int tok[8];
  int slot[8];
};

// O(1) LDS-atomic grouping for n = 2..8 routed experts!
// outCounts[0] = ntok<=2 groups (stored at groups[0..c0-1]),
// outCounts[1] = ntok>=3 groups (stored at groups[80..80+c1-1]).
// Grid = (1, 1, 1), threads = 128.
extern "C" __attribute__((global, launch_bounds(128))) void
fn_moe_group(const unsigned long *table, const unsigned long *banks,
             int *outCounts, MoeGroup *groups, unsigned n) {
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int total = static_cast<int>(n * 10);
  const unsigned long base = banks[0];
  const unsigned stride = static_cast<unsigned>(banks[1]);

  __attribute__((shared)) int cnt[512];
  __attribute__((shared)) int gidMap[512];
  __attribute__((shared)) int gCounts[2];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    cnt[i * 128 + tid] = 0;
  }
  if (tid < 2) gCounts[tid] = 0;
  syncBlock();

  int eid = 0, t = 0, slot = 0, pos = -1;
  if (tid < total) {
    t = (tid * 205) >> 11;  // exact tid / 10 for tid < 80
    const int k = tid - t * 10;
    slot = t * 11 + k;
    unsigned delta4k = static_cast<unsigned>((table[t * 33 + k] - base) >> 12);
    unsigned div4k = stride >> 12;
    if (div4k == 225U) {
      eid = static_cast<int>((static_cast<unsigned long>(delta4k) * 152709949ULL) >> 35);
    } else if (div4k == 275U) {
      eid = static_cast<int>((static_cast<unsigned long>(delta4k) * 124944504ULL) >> 35);
    } else {
      eid = static_cast<int>(delta4k / div4k);
    }
    pos = __hip_atomic_fetch_add(&cnt[eid], 1, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  syncBlock();

  if (pos == 0) {
    const int c = cnt[eid];
    int g;
    if (c == 1) {
      g = __hip_atomic_fetch_add(&gCounts[0], 1, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_WORKGROUP);
    } else {
      g = 80 + __hip_atomic_fetch_add(&gCounts[1], 1, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    gidMap[eid] = g;
    groups[g].expert = eid;
    groups[g].ntok = c;
  }
  syncBlock();

  if (tid < total) {
    MoeGroup *dst = groups + gidMap[eid];
    dst->tok[pos] = t;
    dst->slot[pos] = slot;
  }
  if (tid == 0) {
    outCounts[0] = gCounts[0];
    outCounts[1] = gCounts[1];
  }
}

// Decode Q4_K/Q5_K scales directly from a single 16-byte uint4 header load
// {d|dmin, sc[0..3], sc[4..7], sc[8..11]} — ZERO byte loads!
DEVICE void decodeKScalesU4(uint4 hdr, int g, unsigned &s0, unsigned &m0,
                            unsigned &s1, unsigned &m1) {
  // hdr.y = sc[0..3], hdr.z = sc[4..7], hdr.w = sc[8..11].
  if (g == 0) {
    s0 = hdr.y & 63U;
    m0 = hdr.z & 63U;
    s1 = (hdr.y >> 8) & 63U;
    m1 = (hdr.z >> 8) & 63U;
  } else if (g == 1) {
    s0 = (hdr.y >> 16) & 63U;
    m0 = (hdr.z >> 16) & 63U;
    s1 = (hdr.y >> 24) & 63U;
    m1 = (hdr.z >> 24) & 63U;
  } else if (g == 2) {
    // j=4: sc[8]&0xF | (sc[0]>>6)<<4, m: (sc[8]>>4)&0xF | (sc[4]>>6)<<4
    // j=5: sc[9]&0xF | (sc[1]>>6)<<4, m: (sc[9]>>4)&0xF | (sc[5]>>6)<<4
    s0 = (hdr.w & 0x0FU) | (((hdr.y >> 6) & 3U) << 4);
    m0 = ((hdr.w >> 4) & 0x0FU) | (((hdr.z >> 6) & 3U) << 4);
    s1 = ((hdr.w >> 8) & 0x0FU) | (((hdr.y >> 14) & 3U) << 4);
    m1 = ((hdr.w >> 12) & 0x0FU) | (((hdr.z >> 14) & 3U) << 4);
  } else {
    // j=6: sc[10], sc[2], sc[6]; j=7: sc[11], sc[3], sc[7]
    s0 = ((hdr.w >> 16) & 0x0FU) | (((hdr.y >> 22) & 3U) << 4);
    m0 = ((hdr.w >> 20) & 0x0FU) | (((hdr.z >> 22) & 3U) << 4);
    s1 = ((hdr.w >> 24) & 0x0FU) | (((hdr.y >> 30) & 3U) << 4);
    m1 = ((hdr.w >> 28) & 0x0FU) | (((hdr.z >> 30) & 3U) << 4);
  }
}

// Direct n=1 Q4_K / Q5_K Gate+Up+SwiGLU + Producer-Fused Q8_1 Quantization!
// Single-pass Grid = (20, 10, 1), threads = 512 (8 Gate + 8 Up waves, 4 rows/wave = 32 rows/block!).
// Eliminates 48 fn_quant_q8 launches + 4x fewer xQ8 loads + 1 single pass (zero outer pass loop)!
template <bool IsQ5K>
DEVICE void moeGateUpDirectQ8(const unsigned long *table, const Q8Block *xQ8,
                              Q8Block *outQ8) {
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const unsigned gid = __builtin_amdgcn_workgroup_id_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int isUp = wave >> 3;
  const int w8 = wave & 7;
  const unsigned r0 = blk * 32 + w8 * 4;

  constexpr unsigned blockBytes = IsQ5K ? 176 : 144;
  constexpr unsigned rowBytes = 10 * blockBytes;
  const int sbStart = lane >> 4;
  const int sub16 = lane & 15;
  const int grp = sub16 >> 2;
  const int iq = sub16 & 3;
  const int qsOff = (IsQ5K ? 48 : 16) + grp * 32 + iq * 8;
  const int qhOff = 16 + iq * 8;
  const int kqs = iq * 2;
  const unsigned char *wBase =
      reinterpret_cast<const unsigned char *>(table[isUp ? 11 + gid : gid]);

  __attribute__((shared)) float upVals[32];
  __attribute__((shared)) float swiglu[32];

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  if (gid == 10U) {
    // Shared expert (slot 10) uses Q8_0 weights (80 blocks/row, 34 bytes/block).
    constexpr unsigned q8RowBytes = 80 * 34;
    const unsigned char *wR0 = wBase + r0 * q8RowBytes;
    const unsigned char *wR1 = wR0 + q8RowBytes;
    const unsigned char *wR2 = wR1 + q8RowBytes;
    const unsigned char *wR3 = wR2 + q8RowBytes;
    const int kb0 = lane >> 2;
    const int kqs8 = (lane & 3) * 2;
    const int qsOff8 = 2 + kqs8 * 4;
#pragma clang loop unroll(disable)
    for (int it = 0; it < 10; ++it) {
      const int kb = kb0 + it * 8;
      const Q8Block *xb = xQ8 + kb;
      const int2 u = loadActPair(xb, kqs8);
      const float xd = xb->d;
      const unsigned char *rows[4] = {wR0 + kb * 34, wR1 + kb * 34,
                                      wR2 + kb * 34, wR3 + kb * 34};
      float d[4];
      int2 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        d[r] = static_cast<float>(*reinterpret_cast<const _Float16 *>(rows[r]));
        v[r] = loadQ8Pair(rows[r] + qsOff8);
      }
      s0 = __builtin_fmaf(d[0] * static_cast<float>(dp4a(v[0].y, u.y, dp4a(v[0].x, u.x, 0))), xd, s0);
      s1 = __builtin_fmaf(d[1] * static_cast<float>(dp4a(v[1].y, u.y, dp4a(v[1].x, u.x, 0))), xd, s1);
      s2 = __builtin_fmaf(d[2] * static_cast<float>(dp4a(v[2].y, u.y, dp4a(v[2].x, u.x, 0))), xd, s2);
      s3 = __builtin_fmaf(d[3] * static_cast<float>(dp4a(v[3].y, u.y, dp4a(v[3].x, u.x, 0))), xd, s3);
    }
  } else {
    const unsigned char *wR0 = wBase + r0 * rowBytes;
    const unsigned char *wR1 = wR0 + rowBytes;
    const unsigned char *wR2 = wR1 + rowBytes;
    const unsigned char *wR3 = wR2 + rowBytes;

#pragma clang loop unroll(disable)
    for (int it = 0; it < 5; ++it) {
      const int sb = sbStart + it * 2;
      const int xOff = sb * 8 + grp * 2;
      const Q8Block *xLo = xQ8 + xOff;
      const Q8Block *xHi = xLo + 1;
      const int2 uLo = loadActPair(xLo, kqs);
      const int2 uHi = loadActPair(xHi, kqs);
      const float dLo = xLo->d, sLo = xLo->s * 0.25f;
      const float dHi = xHi->d, sHi = xHi->s * 0.25f;

      const unsigned char *rows[4] = {wR0 + sb * blockBytes, wR1 + sb * blockBytes,
                                      wR2 + sb * blockBytes, wR3 + sb * blockBytes};
      uint4 hdr[4];
      int2 q[4];
      int2 qh[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        hdr[r] = *reinterpret_cast<const uint4 *>(rows[r]);
        q[r] = loadQ8Pair(rows[r] + qsOff);
        if constexpr (IsQ5K) qh[r] = loadQ8Pair(rows[r] + qhOff);
      }
      float acc[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const Half2 dm = __builtin_bit_cast(Half2, hdr[r].x);
        unsigned sc0, mn0, sc1, mn1;
        decodeKScalesU4(hdr[r], grp, sc0, mn0, sc1, mn1);
        int v0_lo = q[r].x & 0x0F0F0F0F, v1_lo = q[r].y & 0x0F0F0F0F;
        int v0_hi = (q[r].x >> 4) & 0x0F0F0F0F, v1_hi = (q[r].y >> 4) & 0x0F0F0F0F;
        if constexpr (IsQ5K) {
          const int sh0 = 2 * grp, sh1 = 2 * grp + 1;
          v0_lo |= ((qh[r].x >> sh0) & 0x01010101) << 4;
          v1_lo |= ((qh[r].y >> sh0) & 0x01010101) << 4;
          v0_hi |= ((qh[r].x >> sh1) & 0x01010101) << 4;
          v1_hi |= ((qh[r].y >> sh1) & 0x01010101) << 4;
        }
        int dotLo = dp4a(v0_lo, uLo.x, dp4a(v1_lo, uLo.y, 0));
        int dotHi = dp4a(v0_hi, uHi.x, dp4a(v1_hi, uHi.y, 0));
        float fd = __builtin_fmaf(
            dLo, static_cast<float>(dotLo * static_cast<int>(sc0)),
            dHi * static_cast<float>(dotHi * static_cast<int>(sc1)));
        float fm = __builtin_fmaf(sLo, static_cast<float>(mn0),
                                  sHi * static_cast<float>(mn1));
        acc[r] = __builtin_fmaf(static_cast<float>(dm.x), fd,
                                -static_cast<float>(dm.y) * fm);
      }
      s0 += acc[0];
      s1 += acc[1];
      s2 += acc[2];
      s3 += acc[3];
    }
  }
  s0 = waveSum(s0);
  s1 = waveSum(s1);
  s2 = waveSum(s2);
  s3 = waveSum(s3);
  if (isUp && lane == 0) {
    upVals[w8 * 4 + 0] = s0;
    upVals[w8 * 4 + 1] = s1;
    upVals[w8 * 4 + 2] = s2;
    upVals[w8 * 4 + 3] = s3;
  }
  syncBlock();
  if (!isUp && lane == 0) {
    swiglu[w8 * 4 + 0] = siluF(s0) * upVals[w8 * 4 + 0];
    swiglu[w8 * 4 + 1] = siluF(s1) * upVals[w8 * 4 + 1];
    swiglu[w8 * 4 + 2] = siluF(s2) * upVals[w8 * 4 + 2];
    swiglu[w8 * 4 + 3] = siluF(s3) * upVals[w8 * 4 + 3];
  }
  syncBlock();
  if (wave == 0) {
    quantizeWave32(swiglu[lane], outQ8 + gid * 20 + blk, lane);
  }
}

// Pure Single-token (ntok == 1) Q4_K / Q5_K Gate+Up+SwiGLU (low VGPR ~37!).
template <bool IsQ5K, bool DirectN1>
DEVICE void moeGateUpSingle(const unsigned char *gateBase,
                            const unsigned char *upBase,
                            const unsigned long *table, const Q8Block *xQ8,
                            const int *groupCount, const MoeGroup *groups,
                            float *gateOut) {
  const unsigned gCount = DirectN1 ? 10U : static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = DirectN1 ? 10U : __builtin_amdgcn_grid_size_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const int isUp = tid >> 5;
  const unsigned row0 = __builtin_amdgcn_workgroup_id_x() * 2;

  constexpr unsigned blockBytes = IsQ5K ? 176 : 144;
  constexpr unsigned rowBytes = 10 * blockBytes;
  constexpr unsigned expertBytes = 640 * rowBytes;
  const int sbStart = lane >> 4;
  const int sub16 = lane & 15;
  const int grp = sub16 >> 2;
  const int iq = sub16 & 3;
  const int qsOff = (IsQ5K ? 48 : 16) + grp * 32 + iq * 8;
  const int qhOff = 16 + iq * 8;
  const int kqs = iq * 2;
  __attribute__((shared)) float upVals[2];

  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const unsigned char *wBase;
    int tok0 = 0, slot0 = 0;
    if constexpr (DirectN1) {
      wBase = reinterpret_cast<const unsigned char *>(table[isUp ? 11 + gid : gid]);
      slot0 = static_cast<int>(gid);
    } else {
      const MoeGroup *gp = groups + gid;
      wBase = (isUp ? upBase : gateBase) +
              static_cast<unsigned long>(gp->expert) * expertBytes;
      tok0 = gp->tok[0];
      slot0 = gp->slot[0];
    }
    const unsigned char *wRow0 = wBase + row0 * rowBytes;
    const unsigned char *wRow1 = wRow0 + rowBytes;
    const Q8Block *xBase0 = xQ8 + tok0 * 80;

    float sum0_0 = 0.0f, sum1_0 = 0.0f;

#pragma clang loop unroll(disable)
    for (int it = 0; it < 5; ++it) {
      const int sb = sbStart + it * 2;
      const unsigned char *b0Cur = wRow0 + sb * blockBytes;
      const unsigned char *b1Cur = wRow1 + sb * blockBytes;
      const uint4 hdr0 = *reinterpret_cast<const uint4 *>(b0Cur);
      const uint4 hdr1 = *reinterpret_cast<const uint4 *>(b1Cur);
      const int2 q0 = loadQ8Pair(b0Cur + qsOff);
      const int2 q1 = loadQ8Pair(b1Cur + qsOff);
      int2 qh0 = {}, qh1 = {};
      if constexpr (IsQ5K) {
        qh0 = loadQ8Pair(b0Cur + qhOff);
        qh1 = loadQ8Pair(b1Cur + qhOff);
      }

      const Half2 dm0 = __builtin_bit_cast(Half2, hdr0.x);
      const Half2 dm1 = __builtin_bit_cast(Half2, hdr1.x);
      unsigned s0_0, m0_0, s1_0, m1_0, s0_1, m0_1, s1_1, m1_1;
      decodeKScalesU4(hdr0, grp, s0_0, m0_0, s1_0, m1_0);
      decodeKScalesU4(hdr1, grp, s0_1, m0_1, s1_1, m1_1);

      int v0_lo0 = q0.x & 0x0F0F0F0F, v1_lo0 = q0.y & 0x0F0F0F0F;
      int v0_hi0 = (q0.x >> 4) & 0x0F0F0F0F, v1_hi0 = (q0.y >> 4) & 0x0F0F0F0F;
      int v0_lo1 = q1.x & 0x0F0F0F0F, v1_lo1 = q1.y & 0x0F0F0F0F;
      int v0_hi1 = (q1.x >> 4) & 0x0F0F0F0F, v1_hi1 = (q1.y >> 4) & 0x0F0F0F0F;
      if constexpr (IsQ5K) {
        const int sh0 = 2 * grp, sh1 = 2 * grp + 1;
        v0_lo0 |= ((qh0.x >> sh0) & 0x01010101) << 4;
        v1_lo0 |= ((qh0.y >> sh0) & 0x01010101) << 4;
        v0_hi0 |= ((qh0.x >> sh1) & 0x01010101) << 4;
        v1_hi0 |= ((qh0.y >> sh1) & 0x01010101) << 4;
        v0_lo1 |= ((qh1.x >> sh0) & 0x01010101) << 4;
        v1_lo1 |= ((qh1.y >> sh0) & 0x01010101) << 4;
        v0_hi1 |= ((qh1.x >> sh1) & 0x01010101) << 4;
        v1_hi1 |= ((qh1.y >> sh1) & 0x01010101) << 4;
      }

      const int xOff = sb * 8 + grp * 2;
      const Q8Block *xLo = xBase0 + xOff;
      const Q8Block *xHi = xLo + 1;
      int2 uLo = loadActPair(xLo, kqs);
      int2 uHi = loadActPair(xHi, kqs);
      float dLo = xLo->d, sLo = xLo->s * 0.25f;
      float dHi = xHi->d, sHi = xHi->s * 0.25f;
      int dotLo0 = dp4a(v0_lo0, uLo.x, dp4a(v1_lo0, uLo.y, 0));
      int dotHi0 = dp4a(v0_hi0, uHi.x, dp4a(v1_hi0, uHi.y, 0));
      float fd0 = __builtin_fmaf(dLo, static_cast<float>(dotLo0 * static_cast<int>(s0_0)),
                                 dHi * static_cast<float>(dotHi0 * static_cast<int>(s1_0)));
      float fm0 = __builtin_fmaf(sLo, static_cast<float>(m0_0),
                                 sHi * static_cast<float>(m1_0));
      sum0_0 += __builtin_fmaf(static_cast<float>(dm0.x), fd0, -static_cast<float>(dm0.y) * fm0);

      int dotLo1 = dp4a(v0_lo1, uLo.x, dp4a(v1_lo1, uLo.y, 0));
      int dotHi1 = dp4a(v0_hi1, uHi.x, dp4a(v1_hi1, uHi.y, 0));
      float fd1 = __builtin_fmaf(dLo, static_cast<float>(dotLo1 * static_cast<int>(s0_1)),
                                 dHi * static_cast<float>(dotHi1 * static_cast<int>(s1_1)));
      float fm1 = __builtin_fmaf(sLo, static_cast<float>(m0_1),
                                 sHi * static_cast<float>(m1_1));
      sum1_0 += __builtin_fmaf(static_cast<float>(dm1.x), fd1, -static_cast<float>(dm1.y) * fm1);
    }

    float v0_0 = waveSum(sum0_0), v1_0 = waveSum(sum1_0);
    if (isUp && lane == 0) {
      upVals[0] = v0_0;
      upVals[1] = v1_0;
    }
    syncBlock();
    if (!isUp && lane == 0) {
      const int outOff0 = slot0 * 640 + row0;
      gateOut[outOff0] = siluF(v0_0) * upVals[0];
      gateOut[outOff0 + 1] = siluF(v1_0) * upVals[1];
    }
    if constexpr (!DirectN1) {
      if (gid + gStep < gCount) syncBlock();
    }
  }
}

// Single-wave (32 threads, 0 LDS, 0 syncBlock!) Multi-token (ntok >= 2) Q4_K / Q5_K Gate+Up+SwiGLU!
// Loads each token's xQ8 ONCE and applies it to BOTH Gate and Up (halves activation loads!).
template <bool IsQ5K>
DEVICE void moeGateUpMulti(const unsigned char *gateBase,
                           const unsigned char *upBase, const Q8Block *xQ8,
                           const int *groupCount, const MoeGroup *groups,
                           float *gateOut) {
  const unsigned gCount = static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = __builtin_amdgcn_grid_size_y();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned row = __builtin_amdgcn_workgroup_id_x();
  constexpr unsigned blockBytes = IsQ5K ? 176 : 144;
  constexpr unsigned rowBytes = 10 * blockBytes;
  constexpr unsigned expertBytes = 640 * rowBytes;
  const int sbStart = lane >> 4;
  const int sub16 = lane & 15;
  const int grp = sub16 >> 2;
  const int iq = sub16 & 3;
  const int qsOff = (IsQ5K ? 48 : 16) + grp * 32 + iq * 8;
  const int qhOff = 16 + iq * 8;
  const int kqs = iq * 2;

  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const MoeGroup *gp = groups + gid;
    const int expert = gp->expert;
    const int ntok = gp->ntok;
    int tok[8], slot[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      tok[t] = t < ntok ? gp->tok[t] : 0;
      slot[t] = t < ntok ? gp->slot[t] : 0;
    }
    const unsigned long eOff =
        static_cast<unsigned long>(expert) * expertBytes + row * rowBytes;
    const unsigned char *gRow = gateBase + eOff;
    const unsigned char *uRow = upBase + eOff;

    float sumG[8] = {};
    float sumU[8] = {};
#pragma clang loop unroll(disable)
    for (int it = 0; it < 5; ++it) {
      const int sb = sbStart + it * 2;
      const unsigned char *bg = gRow + sb * blockBytes;
      const unsigned char *bu = uRow + sb * blockBytes;
      const uint4 hg = *reinterpret_cast<const uint4 *>(bg);
      const uint4 hu = *reinterpret_cast<const uint4 *>(bu);
      const int2 qg = loadQ8Pair(bg + qsOff);
      const int2 qu = loadQ8Pair(bu + qsOff);
      int2 qhg = {}, qhu = {};
      if constexpr (IsQ5K) {
        qhg = loadQ8Pair(bg + qhOff);
        qhu = loadQ8Pair(bu + qhOff);
      }

      const Half2 dmg = __builtin_bit_cast(Half2, hg.x);
      const Half2 dmu = __builtin_bit_cast(Half2, hu.x);
      unsigned sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
      decodeKScalesU4(hg, grp, sg0, mg0, sg1, mg1);
      decodeKScalesU4(hu, grp, su0, mu0, su1, mu1);

      int vg0_lo = qg.x & 0x0F0F0F0F, vg1_lo = qg.y & 0x0F0F0F0F;
      int vg0_hi = (qg.x >> 4) & 0x0F0F0F0F, vg1_hi = (qg.y >> 4) & 0x0F0F0F0F;
      int vu0_lo = qu.x & 0x0F0F0F0F, vu1_lo = qu.y & 0x0F0F0F0F;
      int vu0_hi = (qu.x >> 4) & 0x0F0F0F0F, vu1_hi = (qu.y >> 4) & 0x0F0F0F0F;
      if constexpr (IsQ5K) {
        const int sh0 = 2 * grp, sh1 = 2 * grp + 1;
        vg0_lo |= ((qhg.x >> sh0) & 0x01010101) << 4;
        vg1_lo |= ((qhg.y >> sh0) & 0x01010101) << 4;
        vg0_hi |= ((qhg.x >> sh1) & 0x01010101) << 4;
        vg1_hi |= ((qhg.y >> sh1) & 0x01010101) << 4;
        vu0_lo |= ((qhu.x >> sh0) & 0x01010101) << 4;
        vu1_lo |= ((qhu.y >> sh0) & 0x01010101) << 4;
        vu0_hi |= ((qhu.x >> sh1) & 0x01010101) << 4;
        vu1_hi |= ((qhu.y >> sh1) & 0x01010101) << 4;
      }

      const int xBlkLo = sb * 8 + grp * 2;
#pragma clang loop unroll(disable)
      for (int t = 0; t < ntok; ++t) {
        const Q8Block *xLo = xQ8 + tok[t] * 80 + xBlkLo;
        const Q8Block *xHi = xLo + 1;
        const int2 uLo = loadActPair(xLo, kqs);
        const int2 uHi = loadActPair(xHi, kqs);
        const float dLo = xLo->d, sLo = xLo->s * 0.25f;
        const float dHi = xHi->d, sHi = xHi->s * 0.25f;

        int dotLoG = dp4a(vg0_lo, uLo.x, dp4a(vg1_lo, uLo.y, 0));
        int dotHiG = dp4a(vg0_hi, uHi.x, dp4a(vg1_hi, uHi.y, 0));
        float fdG = __builtin_fmaf(dLo, static_cast<float>(dotLoG * static_cast<int>(sg0)),
                                   dHi * static_cast<float>(dotHiG * static_cast<int>(sg1)));
        float fmG = __builtin_fmaf(sLo, static_cast<float>(mg0), sHi * static_cast<float>(mg1));
        sumG[t] += __builtin_fmaf(static_cast<float>(dmg.x), fdG, -static_cast<float>(dmg.y) * fmG);

        int dotLoU = dp4a(vu0_lo, uLo.x, dp4a(vu1_lo, uLo.y, 0));
        int dotHiU = dp4a(vu0_hi, uHi.x, dp4a(vu1_hi, uHi.y, 0));
        float fdU = __builtin_fmaf(dLo, static_cast<float>(dotLoU * static_cast<int>(su0)),
                                   dHi * static_cast<float>(dotHiU * static_cast<int>(su1)));
        float fmU = __builtin_fmaf(sLo, static_cast<float>(mu0), sHi * static_cast<float>(mu1));
        sumU[t] += __builtin_fmaf(static_cast<float>(dmu.x), fdU, -static_cast<float>(dmu.y) * fmU);
      }
    }

#pragma clang loop unroll(disable)
    for (int t = 0; t < ntok; ++t) {
      float vg = waveSum(sumG[t]);
      float vu = waveSum(sumU[t]);
      if (lane == 0) {
        gateOut[slot[t] * 640 + row] = siluF(vg) * vu;
      }
    }
  }
}

// Single- or Pair-slot (ntok <= 2) Q5_1 routed Down (32-thread unrolled for full MLP!).
template <bool DirectN1>
DEVICE void moeDownQ51Single(const unsigned char *downBase,
                             const unsigned long *table, const Q8Block *actQ8,
                             const int *groupCount, const MoeGroup *groups,
                             float *outY) {
  const unsigned gCount = DirectN1 ? 11U : static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = DirectN1 ? 11U : __builtin_amdgcn_grid_size_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const unsigned row = DirectN1
                           ? (__builtin_amdgcn_workgroup_id_x() * 4 + (lane >> 3))
                           : ((__builtin_amdgcn_workgroup_id_x() * 4 + (tid >> 5)) * 4 + (lane >> 3));
  const int sub8 = lane & 7;
  const int kb0 = sub8 >> 1;
  const int half = sub8 & 1;

  if constexpr (DirectN1) {
    if (gid0 == 10U) {
      // Shared expert Down (slot 10) is Q8_0 (20 blocks/row, 34 bytes/block).
      const unsigned char *wp =
          reinterpret_cast<const unsigned char *>(table[32]) +
          static_cast<unsigned long>(row) * (20 * 34);
      const Q8Block *xBase = actQ8 + 10 * 20;
      float sum0 = 0.0f;
#pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int kb = kb0 + it * 4;
        const unsigned char *b = wp + kb * 34;
        const float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(b));
        const int2 wLo = loadQ8Pair(b + 2 + half * 16);
        const int2 wHi = loadQ8Pair(b + 10 + half * 16);
        const Q8Block *xb = xBase + kb;
        const int2 uLo = loadActPair(xb, half * 4);
        const int2 uHi = loadActPair(xb, half * 4 + 2);
        int si = dp4a(wLo.x, uLo.x, 0);
        si = dp4a(wLo.y, uLo.y, si);
        si = dp4a(wHi.x, uHi.x, si);
        si = dp4a(wHi.y, uHi.y, si);
        sum0 = __builtin_fmaf(dw * static_cast<float>(si), xb->d, sum0);
      }
      sum0 += xorLaneF(sum0, 4);
      sum0 += xorLaneF(sum0, 2);
      sum0 += xorLaneF(sum0, 1);
      if (sub8 == 0) outY[10 * 2560 + row] = sum0;
      return;
    }
  }

  constexpr unsigned rowBytes = 20 * 24;
  constexpr unsigned expertBytes = 2560 * rowBytes;

  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const unsigned char *wp;
    int ntok = 1, slot0 = 0, slot1 = 0;
    if constexpr (DirectN1) {
      wp = reinterpret_cast<const unsigned char *>(table[22 + gid]) + row * rowBytes;
      slot0 = static_cast<int>(gid);
    } else {
      const MoeGroup *gp = groups + gid;
      wp = downBase + static_cast<unsigned long>(gp->expert) * expertBytes +
           row * rowBytes;
      ntok = gp->ntok;
      slot0 = gp->slot[0];
      if (ntok == 2) slot1 = gp->slot[1];
    }
    const Q8Block *xBase0 = actQ8 + slot0 * 20;
    const Q8Block *xBase1 = actQ8 + slot1 * 20;

    float sum0 = 0.0f, sum1 = 0.0f;
#pragma clang loop unroll(disable)
    for (int it = 0; it < 5; ++it) {
      const int kb = kb0 + it * 4;
      const unsigned char *b = wp + kb * 24;
      const Half2 dm = *reinterpret_cast<const Half2 *>(b);
      unsigned qh;
      __builtin_memcpy(&qh, b + 4, 4);
      int2 vl = loadQ8Pair(b + 8 + half * 8);

      const unsigned qhLo = qh >> (8 * half);
      const unsigned qhHi = qh >> (16 + 8 * half);
      const int vi0 = (vl.x & 0x0F0F0F0F) | static_cast<int>(spreadHighBits(qhLo & 15U));
      const int vi1 = (vl.y & 0x0F0F0F0F) | static_cast<int>(spreadHighBits((qhLo >> 4) & 15U));
      const int vi2 = ((vl.x >> 4) & 0x0F0F0F0F) | static_cast<int>(spreadHighBits(qhHi & 15U));
      const int vi3 = ((vl.y >> 4) & 0x0F0F0F0F) | static_cast<int>(spreadHighBits((qhHi >> 4) & 15U));

      {
        const Q8Block *xb = xBase0 + kb;
        int2 uLo = loadActPair(xb, half * 2);
        int2 uHi = loadActPair(xb, 4 + half * 2);
        int si = dp4a(vi0, uLo.x, 0);
        si = dp4a(vi1, uLo.y, si);
        si = dp4a(vi2, uHi.x, si);
        si = dp4a(vi3, uHi.y, si);
        float p = static_cast<float>(dm.x) * static_cast<float>(si);
        sum0 += __builtin_fmaf(p, xb->d, (static_cast<float>(dm.y) * 0.5f) * xb->s);
      }
      if constexpr (!DirectN1) {
        if (ntok == 2) {
          const Q8Block *xb = xBase1 + kb;
          int2 uLo = loadActPair(xb, half * 2);
          int2 uHi = loadActPair(xb, 4 + half * 2);
          int si = dp4a(vi0, uLo.x, 0);
          si = dp4a(vi1, uLo.y, si);
          si = dp4a(vi2, uHi.x, si);
          si = dp4a(vi3, uHi.y, si);
          float p = static_cast<float>(dm.x) * static_cast<float>(si);
          sum1 += __builtin_fmaf(p, xb->d, (static_cast<float>(dm.y) * 0.5f) * xb->s);
        }
      }
    }
    sum0 += xorLaneF(sum0, 4);
    sum0 += xorLaneF(sum0, 2);
    sum0 += xorLaneF(sum0, 1);
    if (sub8 == 0) outY[slot0 * 2560 + row] = sum0;
    if constexpr (!DirectN1) {
      if (ntok == 2) {
        sum1 += xorLaneF(sum1, 4);
        sum1 += xorLaneF(sum1, 2);
        sum1 += xorLaneF(sum1, 1);
        if (sub8 == 0) outY[slot1 * 2560 + row] = sum1;
      }
    }
  }
}

template <int MaxN>
DEVICE void moeDownQ51Multi(const unsigned char *downBase, const Q8Block *actQ8,
                            const int *groupCount, const MoeGroup *groups,
                            float *outY) {
  const unsigned gCount = static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = __builtin_amdgcn_grid_size_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const unsigned row = (__builtin_amdgcn_workgroup_id_x() * 4 + (tid >> 5)) * 4 + (lane >> 3);
  const int sub8 = lane & 7;
  const int kb0 = sub8 >> 1;
  const int half = sub8 & 1;
  constexpr unsigned rowBytes = 20 * 24;
  constexpr unsigned expertBytes = 2560 * rowBytes;

  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const MoeGroup *gp = groups + gid;
    const int expert = gp->expert;
    const int ntok = gp->ntok;
    int slot[MaxN];
#pragma unroll
    for (int t = 0; t < MaxN; ++t) slot[t] = t < ntok ? gp->slot[t] : 0;
    const unsigned char *wp =
        downBase + static_cast<unsigned long>(expert) * expertBytes +
        row * rowBytes;

    float sum[MaxN] = {};
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int kb = kb0 + it * 4;
      const unsigned char *b = wp + kb * 24;
      const Half2 dm = *reinterpret_cast<const Half2 *>(b);
      const float d5 = static_cast<float>(dm.x);
      const float m5 = static_cast<float>(dm.y);
      unsigned qh;
      __builtin_memcpy(&qh, b + 4, 4);
      int2 vl = loadQ8Pair(b + 8 + half * 8);

      const unsigned qhLo = qh >> (8 * half);
      const unsigned qhHi = qh >> (16 + 8 * half);
      const int vi0 = (vl.x & 0x0F0F0F0F) | static_cast<int>(spreadHighBits(qhLo & 15U));
      const int vi1 = (vl.y & 0x0F0F0F0F) | static_cast<int>(spreadHighBits((qhLo >> 4) & 15U));
      const int vi2 = ((vl.x >> 4) & 0x0F0F0F0F) | static_cast<int>(spreadHighBits(qhHi & 15U));
      const int vi3 = ((vl.y >> 4) & 0x0F0F0F0F) | static_cast<int>(spreadHighBits((qhHi >> 4) & 15U));

#pragma unroll
      for (int t = 0; t < MaxN; ++t) {
        if (t >= ntok) break;
        const Q8Block *xb = actQ8 + slot[t] * 20 + kb;
        int2 uLo = loadActPair(xb, half * 2);
        int2 uHi = loadActPair(xb, 4 + half * 2);
        int si = dp4a(vi0, uLo.x, 0);
        si = dp4a(vi1, uLo.y, si);
        si = dp4a(vi2, uHi.x, si);
        si = dp4a(vi3, uHi.y, si);
        float p = d5 * static_cast<float>(si);
        sum[t] += __builtin_fmaf(p, xb->d, (m5 * 0.5f) * xb->s);
      }
    }
#pragma unroll
    for (int t = 0; t < MaxN; ++t) {
      if (t >= ntok) break;
      float v = sum[t];
      v += xorLaneF(v, 4);
      v += xorLaneF(v, 2);
      v += xorLaneF(v, 1);
      if (sub8 == 0) outY[slot[t] * 2560 + row] = v;
    }
  }
}

template <bool DirectN1>
DEVICE void moeDownQ80Single(const unsigned char *downBase,
                             const unsigned long *table, const Q8Block *actQ8,
                             const int *groupCount, const MoeGroup *groups,
                             float *outY) {
  const unsigned gCount =
      DirectN1 ? __builtin_amdgcn_grid_size_y() : static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = __builtin_amdgcn_grid_size_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const unsigned row =
      DirectN1 ? (__builtin_amdgcn_workgroup_id_x() * 4 + (lane >> 3))
               : ((__builtin_amdgcn_workgroup_id_x() * 4 + (tid >> 5)) * 4 + (lane >> 3));
  const int sub8 = lane & 7;
  const int kb0 = sub8 >> 1;
  const int half = sub8 & 1;

  constexpr unsigned rowBytes = 20 * 34;
  constexpr unsigned expertBytes = 2560 * rowBytes;
  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const unsigned char *wp;
    int ntok = 1, slot0 = 0, slot1 = 0;
    if constexpr (DirectN1) {
      wp = reinterpret_cast<const unsigned char *>(table[22 + gid]) + row * rowBytes;
      slot0 = static_cast<int>(gid);
    } else {
      const MoeGroup *gp = groups + gid;
      wp = downBase + static_cast<unsigned long>(gp->expert) * expertBytes +
           row * rowBytes;
      ntok = gp->ntok;
      slot0 = gp->slot[0];
      if (ntok == 2) slot1 = gp->slot[1];
    }
    const Q8Block *xBase0 = actQ8 + slot0 * 20;
    const Q8Block *xBase1 = actQ8 + slot1 * 20;
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int kb = kb0 + it * 4;
      const unsigned char *bw = wp + kb * 34;
      const float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      const int2 wLo = loadQ8Pair(bw + 2 + half * 16);
      const int2 wHi = loadQ8Pair(bw + 10 + half * 16);
      {
        const Q8Block *xb = xBase0 + kb;
        const int2 uLo = loadActPair(xb, half * 4);
        const int2 uHi = loadActPair(xb, half * 4 + 2);
        int si = dp4a(wLo.x, uLo.x, 0);
        si = dp4a(wLo.y, uLo.y, si);
        si = dp4a(wHi.x, uHi.x, si);
        si = dp4a(wHi.y, uHi.y, si);
        sum0 = __builtin_fmaf(dw * static_cast<float>(si), xb->d, sum0);
      }
      if constexpr (!DirectN1) {
        if (ntok == 2) {
          const Q8Block *xb = xBase1 + kb;
          const int2 uLo = loadActPair(xb, half * 4);
          const int2 uHi = loadActPair(xb, half * 4 + 2);
          int si = dp4a(wLo.x, uLo.x, 0);
          si = dp4a(wLo.y, uLo.y, si);
          si = dp4a(wHi.x, uHi.x, si);
          si = dp4a(wHi.y, uHi.y, si);
          sum1 = __builtin_fmaf(dw * static_cast<float>(si), xb->d, sum1);
        }
      }
    }
    sum0 += xorLaneF(sum0, 4);
    sum0 += xorLaneF(sum0, 2);
    sum0 += xorLaneF(sum0, 1);
    if (sub8 == 0) outY[slot0 * 2560 + row] = sum0;
    if constexpr (!DirectN1) {
      if (ntok == 2) {
        sum1 += xorLaneF(sum1, 4);
        sum1 += xorLaneF(sum1, 2);
        sum1 += xorLaneF(sum1, 1);
        if (sub8 == 0) outY[slot1 * 2560 + row] = sum1;
      }
    }
  }
}

template <int MaxN>
DEVICE void moeDownQ80Multi(const unsigned char *downBase, const Q8Block *actQ8,
                            const int *groupCount, const MoeGroup *groups,
                            float *outY) {
  const unsigned gCount = static_cast<unsigned>(*groupCount);
  const unsigned gid0 = __builtin_amdgcn_workgroup_id_y();
  if (gid0 >= gCount) return;
  const unsigned gStep = __builtin_amdgcn_grid_size_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const unsigned row =
      (__builtin_amdgcn_workgroup_id_x() * 4 + (tid >> 5)) * 4 + (lane >> 3);
  const int sub8 = lane & 7;
  const int kb0 = sub8 >> 1;
  const int half = sub8 & 1;
  constexpr unsigned rowBytes = 20 * 34;
  constexpr unsigned expertBytes = 2560 * rowBytes;

  for (unsigned gid = gid0; gid < gCount; gid += gStep) {
    const MoeGroup *gp = groups + gid;
    const int expert = gp->expert;
    const int ntok = gp->ntok;
    int slot[MaxN];
#pragma unroll
    for (int t = 0; t < MaxN; ++t) slot[t] = t < ntok ? gp->slot[t] : 0;
    const unsigned char *wp =
        downBase + static_cast<unsigned long>(expert) * expertBytes +
        row * rowBytes;

    float sum[MaxN] = {};
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int kb = kb0 + it * 4;
      const unsigned char *bw = wp + kb * 34;
      const float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      const int2 wLo = loadQ8Pair(bw + 2 + half * 16);
      const int2 wHi = loadQ8Pair(bw + 10 + half * 16);
#pragma unroll
      for (int t = 0; t < MaxN; ++t) {
        if (t >= ntok) break;
        const Q8Block *xb = actQ8 + slot[t] * 20 + kb;
        const int2 uLo = loadActPair(xb, half * 4);
        const int2 uHi = loadActPair(xb, half * 4 + 2);
        int si = dp4a(wLo.x, uLo.x, 0);
        si = dp4a(wLo.y, uLo.y, si);
        si = dp4a(wHi.x, uHi.x, si);
        si = dp4a(wHi.y, uHi.y, si);
        sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xb->d, sum[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < MaxN; ++t) {
      if (t >= ntok) break;
      float v = sum[t];
      v += xorLaneF(v, 4);
      v += xorLaneF(v, 2);
      v += xorLaneF(v, 1);
      if (sub8 == 0) outY[slot[t] * 2560 + row] = v;
    }
  }
}

// Q8_0 routed Gate+Up+SwiGLU for MTP layer 48 (direct n=1 from table).
extern "C" __attribute__((global, launch_bounds(64))) void
fn_moe_gu_q80_1(const unsigned long *table, const Q8Block *xQ8, float *gateOut) {
  const unsigned gid = __builtin_amdgcn_workgroup_id_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const int isUp = tid >> 5;
  const unsigned row0 = __builtin_amdgcn_workgroup_id_x() * 2;
  constexpr unsigned rowBytes = 80 * 34;
  const unsigned char *wBase =
      reinterpret_cast<const unsigned char *>(table[isUp ? 11 + gid : gid]);
  const unsigned char *wRow0 = wBase + row0 * rowBytes;
  const unsigned char *wRow1 = wRow0 + rowBytes;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;

  float sum0 = 0.0f, sum1 = 0.0f;
  for (int kb = kb0; kb < 80; kb += 8) {
    const unsigned char *b0 = wRow0 + kb * 34;
    const unsigned char *b1 = wRow1 + kb * 34;
    float d0 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b0));
    float d1 = static_cast<float>(*reinterpret_cast<const _Float16 *>(b1));
    int2 v0 = loadQ8Pair(b0 + qsOff);
    int2 v1 = loadQ8Pair(b1 + qsOff);
    const Q8Block *xb = xQ8 + kb;
    int2 u = loadActPair(xb, kqs);
    float xd = xb->d;
    int s0 = dp4a(v0.y, u.y, dp4a(v0.x, u.x, 0));
    int s1 = dp4a(v1.y, u.y, dp4a(v1.x, u.x, 0));
    sum0 = __builtin_fmaf(d0 * static_cast<float>(s0), xd, sum0);
    sum1 = __builtin_fmaf(d1 * static_cast<float>(s1), xd, sum1);
  }
  __attribute__((shared)) float upVals[2];
  float v0 = waveSum(sum0);
  float v1 = waveSum(sum1);
  if (isUp && lane == 0) {
    upVals[0] = v0;
    upVals[1] = v1;
  }
  syncBlock();
  if (!isUp && lane == 0) {
    const int outOff = gid * 640 + row0;
    gateOut[outOff] = siluF(v0) * upVals[0];
    gateOut[outOff + 1] = siluF(v1) * upVals[1];
  }
}

// Fused GDN head RMSNorm (eps = 128*1e-6) + sigmoid(z) gate -> emits Q8Block.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_gdn_head_q8(float4 *x, const float4 *gate, const float4 *weight,
               Q8Block *outQ8) {
  const unsigned head = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned idx = head * 32 + lane;
  float4 v = x[idx];
  float4 g = gate[idx];
  float4 w = weight[lane];
  float4 sq = v * v;
  float total = waveSum((sq.x + sq.y) + (sq.z + sq.w));
  float inv = 1.0f / __builtin_sqrtf(total * (1.0f / 128.0f) + 128e-6f);
  float4 act = {sigmoidF(g.x), sigmoidF(g.y), sigmoidF(g.z), sigmoidF(g.w)};
  float4 res = ((v * inv) * w) * act;
  x[idx] = res;
  quantizeSub8(res, outQ8 + head * 4 + (lane >> 3), lane & 7);
}

// Shared expert Down (2560 x 640 Q8_0) -> writes directly to slot 10 of each token.
// Uses 8 lanes/row (4 rows/wave, 2 lanes/block) to stay 100% bit-identical with
// DirectN1 moeDownQ51Single (gid0 == 10) and moeDownQ80Single!
template <int N>
DEVICE void q8SharedDown640(const unsigned char *w, const Q8Block *x,
                            float *outY) {
  const unsigned grp = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned row = grp * 4 + (lane >> 3);
  const int sub8 = lane & 7;
  const int kb0 = sub8 >> 1;
  const int half = sub8 & 1;
  const unsigned char *wp = w + static_cast<unsigned long>(row) * (20 * 34);
  float sum[N] = {};
#pragma unroll
  for (int it = 0; it < 5; ++it) {
    const int kb = kb0 + it * 4;
    const unsigned char *bw = wp + kb * 34;
    const float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
    const int2 wLo = loadQ8Pair(bw + 2 + half * 16);
    const int2 wHi = loadQ8Pair(bw + 10 + half * 16);
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const Q8Block *xt = x + t * 20 + kb;
      const int2 uLo = loadActPair(xt, half * 4);
      const int2 uHi = loadActPair(xt, half * 4 + 2);
      int si = dp4a(wLo.x, uLo.x, 0);
      si = dp4a(wLo.y, uLo.y, si);
      si = dp4a(wHi.x, uHi.x, si);
      si = dp4a(wHi.y, uHi.y, si);
      sum[t] = __builtin_fmaf(dw * static_cast<float>(si), xt->d, sum[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    float v = sum[t];
    v += xorLaneF(v, 4);
    v += xorLaneF(v, 2);
    v += xorLaneF(v, 1);
    if (sub8 == 0) outY[(t * 11 + 10) * 2560 + row] = v;
  }
}

// 8-wave x 2-rows/wave (16 rows/WG) Q8_0 dense projection for N == 1!
// 100% bit-identical to q8Dense1Row<N> (N = 2..8).
DEVICE void q8Dense1RowPairN1(const unsigned char *w, const Q8Block *x,
                              float *out, unsigned cols, unsigned rows) {
  const unsigned wg = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned r0 = wg * 16U + static_cast<unsigned>(wave) * 2U;
  if (r0 >= rows) return;
  const unsigned r1 = r0 + 1U;
  const bool has1 = r1 < rows;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned long rowBytes = static_cast<unsigned long>(blocks) * 34UL;
  const unsigned char *wp0 = w + static_cast<unsigned long>(r0) * rowBytes;
  const unsigned char *wp1 =
      w + static_cast<unsigned long>(has1 ? r1 : r0) * rowBytes;
  float sum0, sum1;
  q8DotPairN1(wp0, wp1, x, blocks, kb0, kqs, qsOff, sum0, sum1);
  float v0 = waveSum(sum0);
  float v1 = waveSum(sum1);
  if (lane == 0) {
    out[r0] = v0;
    if (has1) out[r1] = v1;
  }
}

DEVICE void q8DualDensePairN1(const unsigned char *wA, const unsigned char *wB,
                              const Q8Block *x, float *outA, float *outB,
                              unsigned cols, unsigned rowsA, unsigned rowsB) {
  const unsigned wg = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned g0 = wg * 16U + static_cast<unsigned>(wave) * 2U;
  const unsigned total = rowsA + rowsB;
  if (g0 >= total) return;
  const unsigned g1 = g0 + 1U;
  const bool has1 = g1 < total;
  const bool isA0 = g0 < rowsA;
  const unsigned r0 = isA0 ? g0 : (g0 - rowsA);
  const bool isA1 = has1 ? (g1 < rowsA) : isA0;
  const unsigned r1 = has1 ? (isA1 ? g1 : (g1 - rowsA)) : r0;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned long rowBytes = static_cast<unsigned long>(blocks) * 34UL;
  const unsigned char *wp0 =
      (isA0 ? wA : wB) + static_cast<unsigned long>(r0) * rowBytes;
  const unsigned char *wp1 =
      (isA1 ? wA : wB) + static_cast<unsigned long>(r1) * rowBytes;
  float sum0, sum1;
  q8DotPairN1(wp0, wp1, x, blocks, kb0, kqs, qsOff, sum0, sum1);
  float v0 = waveSum(sum0);
  float v1 = waveSum(sum1);
  if (lane == 0) {
    (isA0 ? outA : outB)[r0] = v0;
    if (has1) (isA1 ? outA : outB)[r1] = v1;
  }
}

DEVICE void q8TripleDensePairN1(const unsigned char *wQ,
                                const unsigned char *wK,
                                const unsigned char *wV, const Q8Block *x,
                                float *outQ, float *outK, float *outV,
                                unsigned cols, unsigned rowsQ, unsigned rowsK,
                                unsigned rowsV) {
  const unsigned wg = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned g0 = wg * 16U + static_cast<unsigned>(wave) * 2U;
  const unsigned endQK = rowsQ + rowsK;
  const unsigned total = endQK + rowsV;
  if (g0 >= total) return;
  const unsigned g1 = g0 + 1U;
  const bool has1 = g1 < total;
  auto resolve = [&](unsigned g, const unsigned char *&w, float *&out,
                     unsigned &r) {
    if (g < rowsQ) {
      w = wQ;
      out = outQ;
      r = g;
    } else if (g < endQK) {
      w = wK;
      out = outK;
      r = g - rowsQ;
    } else {
      w = wV;
      out = outV;
      r = g - endQK;
    }
  };
  const unsigned char *w0, *w1;
  float *o0, *o1;
  unsigned r0, r1;
  resolve(g0, w0, o0, r0);
  resolve(has1 ? g1 : g0, w1, o1, r1);
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  const unsigned blocks = cols >> 5;
  const unsigned long rowBytes = static_cast<unsigned long>(blocks) * 34UL;
  float sum0, sum1;
  q8DotPairN1(w0 + static_cast<unsigned long>(r0) * rowBytes,
              w1 + static_cast<unsigned long>(r1) * rowBytes, x, blocks, kb0,
              kqs, qsOff, sum0, sum1);
  float v0 = waveSum(sum0);
  float v1 = waveSum(sum1);
  if (lane == 0) {
    o0[r0] = v0;
    if (has1) o1[r1] = v1;
  }
}

#define DEFINE_Q8_KERNELS(N)                                                   \
  extern "C" __attribute__((global, launch_bounds(N == 1 ? 256 : 32))) void    \
  fn_q8_vec_##N(const unsigned char *w, const Q8Block *x, float *out,          \
                unsigned cols, unsigned rows) {                                \
    if constexpr (N == 1) {                                                    \
      q8Dense1RowPairN1(w, x, out, cols, rows);                                \
    } else {                                                                   \
      q8Dense1Row<N>(w, x, out, cols, rows);                                   \
    }                                                                          \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(32))) void                   \
  fn_q8_dual_vec_##N(const unsigned char *wA, const unsigned char *wB,         \
                     const Q8Block *x, float *outA, float *outB,               \
                     unsigned cols, unsigned rowsA, unsigned rowsB) {          \
    q8DualDense2Rows<N>(wA, wB, x, outA, outB, cols, rowsA, rowsB);            \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(32))) void                   \
  fn_q8_triple_vec_##N(const unsigned char *wQ, const unsigned char *wK,       \
                       const unsigned char *wV, const Q8Block *x, float *outQ, \
                       float *outK, float *outV, unsigned cols,                \
                       unsigned rowsQ, unsigned rowsK, unsigned rowsV) {       \
    q8TripleDense2Rows<N>(wQ, wK, wV, x, outQ, outK, outV, cols, rowsQ, rowsK, \
                          rowsV);                                              \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(64))) void                   \
  fn_q8_gated_##N(const unsigned char *wUp, const unsigned char *wGate,        \
                  const Q8Block *x, float *out, unsigned cols,                 \
                  unsigned rows) {                                             \
    q8GatedSplit<N>(wUp, wGate, x, out, cols, rows);                           \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(128))) void                  \
  fn_hc_down_##N(const unsigned char *downW, const float *injectW,             \
                 const float *normF32, const Q8Block *normQ8, float *lowOut,   \
                 float *injectPartials) {                                      \
    hcDownInject4W<N>(downW, injectW, normF32, normQ8, lowOut,                 \
                      injectPartials);                                         \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(256))) void                  \
  fn_hc_up_##N(const unsigned char *upW, const float *lowF32,                  \
               const float *normF32, float *mixedF32, Q8Block *mixedQ8,        \
               const float *injectPartials, float *coeffOut) {                 \
    hcUpMixQ8<N>(upW, lowF32, normF32, mixedF32, mixedQ8, injectPartials,      \
                 coeffOut);                                                    \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(256))) void                  \
  fn_hc_fused_##N(float4 *resBase, const float4 *delta, float *coeffBase,      \
                  const float4 *normW, const unsigned char *downW,             \
                  const unsigned char *upW, const float *injectW,              \
                  float4 *normF32, Q8Block *normQ8, float *lowBuf,             \
                  float *injectPartials, float *mixedF32, Q8Block *mixedQ8,    \
                  const float4 *moeParts, const float *moeWeights,             \
                  const float *moeGate, float4 *saveResDst,                    \
                  unsigned *syncBuf, unsigned target0, unsigned target1) {     \
    hcFused<N>(resBase, delta, coeffBase, normW, downW, upW, injectW, normF32, \
               normQ8, lowBuf, injectPartials, mixedF32, mixedQ8, moeParts,    \
               moeWeights, moeGate, saveResDst, syncBuf, target0, target1);    \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(128))) void                  \
  fn_dual_f32_##N(const float4 *x, const float4 *wa, const float4 *wb,         \
                  float *ya, float *yb, unsigned na, unsigned nb) {            \
    dualF32Vec4<N>(x, wa, wb, ya, yb, na, nb);                                 \
  }                                                                            \
  extern "C" __attribute__((global, launch_bounds(32))) void                   \
  fn_shared_down_##N(const unsigned char *w, const Q8Block *x, float *outY) {  \
    q8SharedDown640<N>(w, x, outY);                                            \
  }

DEFINE_Q8_KERNELS(1)
DEFINE_Q8_KERNELS(2)
DEFINE_Q8_KERNELS(3)
DEFINE_Q8_KERNELS(4)
DEFINE_Q8_KERNELS(5)
DEFINE_Q8_KERNELS(6)
DEFINE_Q8_KERNELS(7)
DEFINE_Q8_KERNELS(8)

extern "C" __attribute__((global, launch_bounds(512))) void
fn_moe_gu_q4k_1(const unsigned long *table, const Q8Block *x, Q8Block *outQ8) {
  moeGateUpDirectQ8<false>(table, x, outQ8);
}
extern "C" __attribute__((global, launch_bounds(64))) void
fn_moe_gu_q4k_s(const unsigned char *g, const unsigned char *u,
                const Q8Block *x, const int *cnt, const MoeGroup *grp,
                float *out) {
  moeGateUpSingle<false, false>(g, u, nullptr, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(32))) void
fn_moe_gu_q4k_m(const unsigned char *g, const unsigned char *u,
                const Q8Block *x, const int *cnt, const MoeGroup *grp,
                float *out) {
  moeGateUpMulti<false>(g, u, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(512))) void
fn_moe_gu_q5k_1(const unsigned long *table, const Q8Block *x, Q8Block *outQ8) {
  moeGateUpDirectQ8<true>(table, x, outQ8);
}
extern "C" __attribute__((global, launch_bounds(64))) void
fn_moe_gu_q5k_s(const unsigned char *g, const unsigned char *u,
                const Q8Block *x, const int *cnt, const MoeGroup *grp,
                float *out) {
  moeGateUpSingle<true, false>(g, u, nullptr, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(32))) void
fn_moe_gu_q5k_m(const unsigned char *g, const unsigned char *u,
                const Q8Block *x, const int *cnt, const MoeGroup *grp,
                float *out) {
  moeGateUpMulti<true>(g, u, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(32))) void
fn_moe_down_q51_1(const unsigned long *table, const Q8Block *x, float *out) {
  moeDownQ51Single<true>(nullptr, table, x, nullptr, nullptr, out);
}
extern "C" __attribute__((global, launch_bounds(128))) void
fn_moe_down_q51_s(const unsigned char *w, const Q8Block *x, const int *cnt,
                  const MoeGroup *grp, float *out) {
  moeDownQ51Single<false>(w, nullptr, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(128))) void
fn_moe_down_q51_m(const unsigned char *w, const Q8Block *x, const int *cnt,
                  const MoeGroup *grp, float *out) {
  moeDownQ51Multi<8>(w, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(32))) void
fn_moe_down_q80_1(const unsigned long *table, const Q8Block *x, float *out) {
  moeDownQ80Single<true>(nullptr, table, x, nullptr, nullptr, out);
}
extern "C" __attribute__((global, launch_bounds(128))) void
fn_moe_down_q80_s(const unsigned char *w, const Q8Block *x, const int *cnt,
                  const MoeGroup *grp, float *out) {
  moeDownQ80Single<false>(w, nullptr, x, cnt, grp, out);
}
extern "C" __attribute__((global, launch_bounds(128))) void
fn_moe_down_q80_m(const unsigned char *w, const Q8Block *x, const int *cnt,
                  const MoeGroup *grp, float *out) {
  moeDownQ80Multi<8>(w, x, cnt, grp, out);
}

// ============================================================================
// Graph-capturable decode/verify helper kernels
// ============================================================================

// Broadcast n x 2560 embeddings into 4-stream n x 10240 raw residual,
// zero syncBuf[0..3] & syncBuf[12..15], and mirror ctrlHost[0..7] into VRAM syncBuf[4..11]!
// Grid = ((n * 640 + 255) / 256, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_flash_embed_prep(const float4 *embIn, float4 *raw, unsigned n,
                    unsigned *syncBuf, const unsigned *ctrlIn) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (syncBuf != nullptr) {
    if (idx < 4U || (idx >= 12U && idx < 16U)) {
      syncBuf[idx] = 0U;
    } else if (idx < 12U && ctrlIn != nullptr) {
      syncBuf[idx] = ctrlIn[idx - 4U];
    }
  }
  if (idx >= n * 640) return;
  const unsigned t = idx / 640;
  const unsigned c = idx - t * 640;
  const float4 v = embIn[idx];
  float4 *dst = raw + t * 2560 + c;
  dst[0] = v;
  dst[640] = v;
  dst[1280] = v;
  dst[1920] = v;
}

// Fused exact full Q8_0 lm_head (rows x 2560) + argmax for n = 1!
// 256 threads = 8 waves, 2 rows/wave = 16 rows/workgroup (15,520 WGs instead of 248,320 WGs!).
// Reuses xQ8 across 2 weight rows per burst, skips 993 KiB logit DRAM write/read and argmax launch,
// and uses exact IEEE order-preserving uint64 atomicMax (100% bit-identical to fn_q8_vec1r_1 + argmax!).
// Grid = ((rows + 15) / 16, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_lm_head_argmax(const unsigned char *w, const Q8Block *x, unsigned rows,
                  unsigned long long *bestPair, unsigned *exitCnt,
                  int *outToken, unsigned gridX) {
  const unsigned wg = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned r0 = wg * 16U + static_cast<unsigned>(wave) * 2U;
  const unsigned r1 = r0 + 1U;
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  constexpr unsigned rowBytes = 80U * 34U;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  const bool has0 = r0 < rows;
  const bool has1 = r1 < rows;
  const unsigned char *wp0 =
      w + static_cast<unsigned long>(has0 ? r0 : (rows - 1U)) * rowBytes;
  const unsigned char *wp1 =
      w + static_cast<unsigned long>(has1 ? r1 : (rows - 1U)) * rowBytes;

#pragma clang loop unroll(disable)
  for (unsigned burst = 0; burst < 2U; ++burst) {
    const unsigned kbBase = kb0 + burst * 40U;
    int2 u[5];
    float xd[5];
    _Float16 d[5];
    int2 v[5];
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      const Q8Block *xb = x + (kbBase + s * 8U);
      u[s] = loadActPair(xb, kqs);
      xd[s] = xb->d;
      const unsigned char *b0 = wp0 + (kbBase + s * 8U) * 34U;
      d[s] = *reinterpret_cast<const _Float16 *>(b0);
      v[s] = loadQ8Pair(b0 + qsOff);
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
      sum0 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                            xd[s], sum0);
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      const unsigned char *b1 = wp1 + (kbBase + s * 8U) * 34U;
      d[s] = *reinterpret_cast<const _Float16 *>(b1);
      v[s] = loadQ8Pair(b1 + qsOff);
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      int si = dp4a(v[s].y, u[s].y, dp4a(v[s].x, u[s].x, 0));
      sum1 = __builtin_fmaf(static_cast<float>(d[s]) * static_cast<float>(si),
                            xd[s], sum1);
    }
  }

  float v0 = has0 ? waveSum(sum0) : -__builtin_huge_valf();
  float v1 = has1 ? waveSum(sum1) : -__builtin_huge_valf();

  __attribute__((shared)) float sVal[8];
  __attribute__((shared)) unsigned sRow[8];
  if (lane == 0) {
    if (v1 > v0) {
      sVal[wave] = v1;
      sRow[wave] = r1;
    } else {
      sVal[wave] = v0;
      sRow[wave] = r0;
    }
  }
  syncBlock();

  if (tid == 0) {
    float bv = sVal[0];
    unsigned br = sRow[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      float cv = sVal[i];
      unsigned cr = sRow[i];
      if (cv > bv || (cv == bv && cr < br)) {
        bv = cv;
        br = cr;
      }
    }
    if (bv == bv) {
      unsigned bits = __builtin_bit_cast(unsigned, bv);
      unsigned ord = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
      unsigned long long key = (static_cast<unsigned long long>(ord) << 32) |
                               (0xFFFFFFFFULL - static_cast<unsigned long long>(br));
      unsigned long long cur = __hip_atomic_load(bestPair, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT);
      if (key > cur) {
        __hip_atomic_fetch_max(bestPair, key, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    if (__hip_atomic_fetch_add(exitCnt, 1U, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_AGENT) == gridX - 1U) {
      unsigned long long win = __hip_atomic_load(bestPair, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT);
      *outToken = static_cast<int>(0xFFFFFFFFULL - (win & 0xFFFFFFFFULL));
    }
  }
}

// Fast float4 copy for trunkHidden snapshot and PLE history shift/restore.
// Grid = ((count4 + 255) / 256, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_copy_f32(const float4 *src, float4 *dst, unsigned count4) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx < count4) dst[idx] = src[idx];
}

// Fused Q/K RMSNorm + RoPE + direct KV store (FP16 or FP32) at ctrl[0]!
// Eliminates 12 fn_store_kv_ind launches + K temp write/re-read per token!
// Grid = (26, n, 1), threads = 32.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_rot_store_kv_ind(float *q, const float *kTmp, const float *vTmp,
                    const float *normW, const float *ropeBase, void *keysBase,
                    void *valsBase, const int *ctrl, unsigned halfKV) {
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const unsigned t = __builtin_amdgcn_workgroup_id_y();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned pos = static_cast<unsigned>(ctrl[0]);
  const bool isQ = h < 24U;
  const float *src = isQ ? (q + t * 12288U + h * 512U + lane)
                         : (kTmp + t * 512U + (h - 24U) * 256U + lane);
  const float *wp = normW + (isQ ? 0U : 256U) + lane;

  float x[8], w[8];
  float sumSq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = src[j * 32];
    w[j] = wp[j * 32];
    sumSq = __builtin_fmaf(x[j], x[j], sumSq);
  }
  const float total = waveSum(sumSq);
  const float scale = 1.0f / __builtin_sqrtf(total * (1.0f / 256.0f) + 1e-6f);
  const float *ang = ropeBase + (pos + t) * 64U + lane;
  const float sn = ang[0];
  const float cs = ang[32];

  const float a0 = (x[0] * scale) * w[0];
  const float b0 = (x[1] * scale) * w[1];
  float y[8];
  y[0] = a0 * cs - b0 * sn;
  y[1] = a0 * sn + b0 * cs;
#pragma unroll
  for (int j = 2; j < 8; ++j) y[j] = (x[j] * scale) * w[j];

  if (isQ) {
    float *dst = q + t * 12288U + h * 512U + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j * 32] = y[j];
  } else {
    const unsigned kh = h - 24U;
    const unsigned long off =
        static_cast<unsigned long>(pos + t) * 512UL + kh * 256UL + lane;
    const float *vp = vTmp + t * 512U + kh * 256U + lane;
    if (halfKV == 0U) {
      float *kd = reinterpret_cast<float *>(keysBase) + off;
      float *vd = reinterpret_cast<float *>(valsBase) + off;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        kd[j * 32] = y[j];
        vd[j * 32] = vp[j * 32];
      }
    } else {
      _Float16 *kd = reinterpret_cast<_Float16 *>(keysBase) + off;
      _Float16 *vd = reinterpret_cast<_Float16 *>(valsBase) + off;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        kd[j * 32] = static_cast<_Float16>(y[j]);
        vd[j * 32] = static_cast<_Float16>(vp[j * 32]);
      }
    }
  }
}

// Fused merge_attention (16 splits) + sigmoid(gate) + Q8_1 quantization directly into subQ8!
// Eliminates 12 fn_quant_q8 launches + 24 KB out buffer write/re-read per layer!
// Grid = (24 * n, 1, 1), threads = 256 (8 waves/head = 1 Q8Block per wave!).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_merge_attn_q8(const float *q, const float *scratch, Q8Block *subQ8) {
  const unsigned r = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float *first = scratch + static_cast<unsigned long>(r) * (528UL * 8UL);

  float peak = -1e38f;
  float z = 0.0f;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float *part = first + j * (33 * 8);
    const float v = part[tid];
    const float m = part[256];
    const float d = part[257];
    const float high = peak >= m ? peak : m;
    const float a = __builtin_elementwise_exp2(peak - high);
    const float b = __builtin_elementwise_exp2(m - high);
    z = __builtin_fmaf(d, b, z * a);
    acc = __builtin_fmaf(v, b, acc * a);
    peak = high;
  }
  const float gate = q[static_cast<unsigned long>(r) * 512UL + 256UL + tid];
  const float res = (acc * (1.0f / z)) * sigmoidF(gate);
  quantizeWave32(res, subQ8 + r * 8 + wave, lane);
}

// Store n x 512 rotated K & V into KV bank at position ctrl[0] (FP32 or FP16).
// Grid = ((n * 128 + 255) / 256, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_store_kv_ind(const float4 *kTmp, const float4 *vTmp, void *keysBase,
                void *valsBase, const int *ctrl, unsigned n, unsigned halfKV) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= n * 128) return;
  const unsigned long pos = static_cast<unsigned long>(ctrl[0]);
  const unsigned long off4 = pos * 128 + idx;
  const float4 kv = kTmp[idx];
  const float4 vv = vTmp[idx];
  if (halfKV == 0) {
    reinterpret_cast<float4 *>(keysBase)[off4] = kv;
    reinterpret_cast<float4 *>(valsBase)[off4] = vv;
  } else {
    using Half4 = _Float16 __attribute__((ext_vector_type(4)));
    Half4 hk = {static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
    Half4 hv = {static_cast<_Float16>(vv.x), static_cast<_Float16>(vv.y),
                static_cast<_Float16>(vv.z), static_cast<_Float16>(vv.w)};
    reinterpret_cast<Half4 *>(keysBase)[off4] = hk;
    reinterpret_cast<Half4 *>(valsBase)[off4] = hv;
  }
}

// ============================================================================
// MTP Draft Layer & 2-Bit Sketch + Q4_K Rescore Draft Head
// ============================================================================

// Fused MTP enorm(emb) + hnorm(h) + 4-stream concat [emb_norm, h_norm_s] + Q8_1!
// Grid = (n, 1, 1), threads = 256.
// Output: n*4 rows of 160 Q8Blocks (5120 floats/row = [2560 emb, 2560 h_s]).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_mtp_eh_norm_q8(const float4 *embIn, const float4 *hIn, const float4 *eNorm,
                  const float4 *hNorm, Q8Block *outQ8) {
  const unsigned t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 7;

  __attribute__((shared)) float partialE[8];
  __attribute__((shared)) float partialH[8];
  __attribute__((shared, aligned(16))) Q8Block embQ8[80];

  const float4 *eSrc = embIn + t * 640;
  const float4 *hSrc = hIn + t * 2560;

  // 1. RMSNorm(emb, eNorm) over 2560 floats (640 float4s).
  float4 eCache[3];
  float sumE = 0.0f;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int idx = c * 256 + tid;
    if (idx < 640) {
      float4 v = eSrc[idx];
      eCache[c] = v;
      float4 sq = v * v;
      sumE += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  // 2. RMSNorm(h, hNorm) over ALL 10240 floats (2560 float4s).
  float sumH = 0.0f;
  for (int idx = tid; idx < 2560; idx += 256) {
    float4 v = hSrc[idx];
    float4 sq = v * v;
    sumH += (sq.x + sq.y) + (sq.z + sq.w);
  }
  float we = waveSum(sumE);
  float wh = waveSum(sumH);
  if (lane == 0) {
    partialE[wave] = we;
    partialH[wave] = wh;
  }
  syncBlock();
  float totE = 0.0f, totH = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    totE += partialE[w];
    totH += partialH[w];
  }
  const float invE = 1.0f / __builtin_sqrtf(totE * (1.0f / 2560.0f) + 1e-6f);
  const float invH = 1.0f / __builtin_sqrtf(totH * (1.0f / 10240.0f) + 1e-6f);

  // Quantize emb_norm once into LDS embQ8[0..79].
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int idx = c * 256 + tid;
    if (idx < 640) {
      float4 n = (eCache[c] * invE) * eNorm[idx];
      quantizeSub8(n, &embQ8[idx >> 3], sub);
    }
  }
  syncBlock();

  // For each stream s = 0..3, emit [embQ8[0..79], quant(h_norm_s)[0..79]].
  for (int s = 0; s < 4; ++s) {
    Q8Block *rowDst = outQ8 + (t * 4 + s) * 160;
    // Copy 80 Q8Blocks (80 * 40 = 3200 bytes = 800 uint32s).
    const unsigned *srcU = reinterpret_cast<const unsigned *>(embQ8);
    unsigned *dstU = reinterpret_cast<unsigned *>(rowDst);
    for (int i = tid; i < 800; i += 256) dstU[i] = srcU[i];
    // Normalize & quantize stream s of h into rowDst[80..159].
    const int hBase = s * 640;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int idx = c * 256 + tid;
      if (idx < 640) {
        float4 n = (hSrc[hBase + idx] * invH) * hNorm[hBase + idx];
        quantizeSub8(n, rowDst + 80 + (idx >> 3), sub);
      }
    }
  }
}

// Load-time 2-bit sketch builder directly from already-resident Q8_0 output head!
// Zero Q4_K intermediate allocation (saves 141+ MiB VRAM and avoids double quantization).
// Grid = (rows, 1, 1), threads = 256 (groups = cols/32 = 80).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_sketch_q80(const unsigned char *q8, uint2 *codes, unsigned char *scales,
              float *rowScales, unsigned groups) {
  __attribute__((shared)) float largest[8];
  const unsigned long row = __builtin_amdgcn_workgroup_id_x();
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const bool active = tid < groups;
  const unsigned long g = row * groups + (active ? tid : 0);
  const unsigned char *b = q8 + g * 34;
  const float d = static_cast<float>(*reinterpret_cast<const _Float16 *>(b));
  const signed char *qs = reinterpret_cast<const signed char *>(b + 2);
  float x[32];
  float sum2 = 0.0f;
  for (int i = 0; i < 32; ++i) {
    x[i] = d * static_cast<float>(qs[i]);
    sum2 += x[i] * x[i];
  }
  auto codeOf = [](float v, float scale) -> int {
    int c = static_cast<int>(__builtin_floorf(v / scale + 2.0f));
    return c < 0 ? 0 : (c > 3 ? 3 : c);
  };
  auto errOf = [&](float scale) -> float {
    float err = 0.0f;
    for (int i = 0; i < 32; ++i) {
      float diff = (static_cast<float>(codeOf(x[i], scale)) - 1.5f) * scale - x[i];
      err += diff * diff;
    }
    return err;
  };
  const float rms = __builtin_sqrtf(sum2 * (1.0f / 32.0f));
  float bestScale = 0.0f;
  float bestErr = 1e38f;
  if (rms > 0.0f) {
    for (int step = 0; step <= 16; ++step) {
      float scale = rms * (0.6f + 0.05f * static_cast<float>(step));
      float err = errOf(scale);
      if (err < bestErr) {
        bestErr = err;
        bestScale = scale;
      }
    }
  }
  if (!active) bestScale = 0.0f;
  float top = waveMax(bestScale);
  if ((tid & 31) == 0) largest[tid >> 5] = top;
  syncBlock();
  float rScale = 0.0f;
  for (int w = 0; w < 8; ++w) rScale = rScale > largest[w] ? rScale : largest[w];
  if (!active) return;
  if (tid == 0) rowScales[row] = rScale;
  int e = 255;
  float scale = 0.0f;
  if (bestScale > 0.0f) {
    float exact = -16.0f * __builtin_elementwise_log2(bestScale / rScale);
    int lo = static_cast<int>(__builtin_floorf(exact));
    lo = lo < 0 ? 0 : (lo > 255 ? 255 : lo);
    int hi = lo < 255 ? lo + 1 : 255;
    float sLo = rScale * __builtin_elementwise_exp2(-static_cast<float>(lo) * 0.0625f);
    float sHi = rScale * __builtin_elementwise_exp2(-static_cast<float>(hi) * 0.0625f);
    e = errOf(sLo) <= errOf(sHi) ? lo : hi;
    scale = (e == lo) ? sLo : sHi;
  }
  unsigned w0 = 0, w1 = 0;
  for (int i = 0; i < 32; ++i) {
    const unsigned c = scale > 0.0f ? static_cast<unsigned>(codeOf(x[i], scale)) : 0U;
    const int within = i & 15;
    const unsigned shift = 8 * (within & 3) + 2 * (within >> 2);
    if (i < 16)
      w0 |= c << shift;
    else
      w1 |= c << shift;
  }
  codes[g] = uint2{w0, w1};
  scales[g] = static_cast<unsigned char>(e);
}

DEVICE unsigned sketchOrder(float v) {
  unsigned u = __builtin_bit_cast(unsigned, v);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

DEVICE float sketchUnorder(unsigned w) {
  return __builtin_bit_cast(float, (w & 0x80000000U) ? (w & 0x7FFFFFFFU) : ~w);
}

// 2-bit sketch GEMV over 98,304 draft head rows (reads only 71 MB -> ~0.31 ms!).
// Grid = ((rows + 31) / 32, 1, 1), threads = 512 (16 waves x 2 rows/wave = 32 rows/block).
extern "C" __attribute__((global, launch_bounds(512))) void
fn_sketch2_draft(const uint2 *codes, const unsigned char *scales,
                 const float *rowScales, const Q8Block *input, float *output,
                 unsigned *maxWord, unsigned groups, unsigned rows) {
  constexpr int kGroups = 3;  // 80 groups <= 3 * 32
  constexpr int kWaves = 16;
  __attribute__((shared)) float blockMax[kWaves];
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  int xq[kGroups][8];
  float xd[kGroups], xs[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const unsigned gi = static_cast<unsigned>(lane + 32 * g);
    const Q8Block &x = input[gi < groups ? gi : 0];
    __builtin_memcpy(xq[g], x.qs, 32);
    xd[g] = x.d;
    xs[g] = x.s;
  }

  float best = -1e38f;
  const unsigned row0 = (__builtin_amdgcn_workgroup_id_x() * kWaves + wave) * 2;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const unsigned row = row0 + r;
    if (row >= rows) break;
    float acc = 0.0f;
    const float rScale = rowScales[row];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const unsigned gi = static_cast<unsigned>(lane + 32 * g);
      if (gi < groups) {
        const unsigned long idx = static_cast<unsigned long>(row) * groups + gi;
        const uint2 c = codes[idx];
        const float dw =
            rScale * __builtin_elementwise_exp2(
                         -0.0625f * static_cast<float>(scales[idx]));
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int wLo = static_cast<int>((c.x >> (2 * s)) & 0x03030303U);
          int wHi = static_cast<int>((c.y >> (2 * s)) & 0x03030303U);
          isum = __builtin_amdgcn_sudot4(false, wLo, true, xq[g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, wHi, true, xq[g][4 + s], isum, false);
        }
        acc = __builtin_fmaf(dw, __builtin_fmaf(xd[g], static_cast<float>(isum), -1.5f * xs[g]), acc);
      }
    }
    acc = waveSum(acc);
    if (lane == 0) output[row] = acc;
    best = best > acc ? best : acc;
  }
  if (lane == 0) blockMax[wave] = best;
  syncBlock();
  if (tid == 0) {
    float m = blockMax[0];
    for (int w = 1; w < kWaves; ++w) m = m > blockMax[w] ? m : blockMax[w];
    if (m > -1e37f) __atomic_fetch_max(maxWord, sketchOrder(m), __ATOMIC_RELAXED);
  }
}

// Exact Q8_0 rescore directly from resident output.weight for rows within
// `margin` of maxWord (~0.02 ms, zero extra Q4_K memory, exact Q8_0 accuracy!).
// Last exiting workgroup resets maxWord and exited to 0.
// Grid = ((rows + 31) / 32, 1, 1), threads = 32.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_rescore_q80_draft(const unsigned char *wQ8, const Q8Block *xQ8,
                     float *output, unsigned *maxWord, unsigned *exited,
                     unsigned rows, unsigned numBlocks, float margin) {
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned base = __builtin_amdgcn_workgroup_id_x() * 32;
  const float threshold =
      sketchUnorder(__atomic_load_n(maxWord, __ATOMIC_RELAXED)) - margin;
  const bool cand = (base + lane < rows) && (output[base + lane] >= threshold);
  unsigned pending = __builtin_amdgcn_ballot_w32(cand);

  // K = 2560 = 80 Q8_0 blocks; 32 lanes -> 8 blocks/iter -> 10 iters!
  const int kb0 = lane >> 2;
  const int kqs = (lane & 3) * 2;
  const int qsOff = 2 + kqs * 4;
  constexpr unsigned rowBytes = 80 * 34;

  while (pending != 0U) {
    const unsigned row = base + static_cast<unsigned>(__builtin_ctz(pending));
    pending &= pending - 1U;
    const unsigned char *wp = wQ8 + static_cast<unsigned long>(row) * rowBytes;
    float sum = 0.0f;
#pragma unroll
    for (int it = 0; it < 10; ++it) {
      const int kb = kb0 + it * 8;
      const unsigned char *bw = wp + kb * 34;
      float dw = static_cast<float>(*reinterpret_cast<const _Float16 *>(bw));
      int2 vw = loadQ8Pair(bw + qsOff);
      const Q8Block *xb = xQ8 + kb;
      int2 u = loadActPair(xb, kqs);
      int si = dp4a(vw.y, u.y, dp4a(vw.x, u.x, 0));
      sum = __builtin_fmaf(dw * static_cast<float>(si), xb->d, sum);
    }
    sum = waveSum(sum);
    if (lane == 0) output[row] = sum;
  }

  if (lane == 0 &&
      __atomic_fetch_add(exited, 1U, __ATOMIC_ACQ_REL) == numBlocks - 1U) {
    __atomic_store_n(maxWord, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(exited, 0U, __ATOMIC_RELAXED);
  }
}

// ============================================================================
// Fused Single-Launch GDN Decode/Verify + Rank-1 State Chaining
// Replaces 5 kernels (alpha/beta + gates + conv_norm + delta + gdn_head_q8)
// with ONE 59-block x 512-thread DAG launch and skips 113 MiB state writeback!
// ============================================================================
constexpr unsigned kGdnChainStride = 2048 + 48 + 6144;  // 8240 floats/slot

DEVICE float deltaDot4(float4 a, float4 b) {
  float s = a.x * b.x;
  s = __builtin_fmaf(a.y, b.y, s);
  s = __builtin_fmaf(a.z, b.z, s);
  s = __builtin_fmaf(a.w, b.w, s);
  return s;
}

DEVICE float deltaDot128_8(float4 a0, float4 a1, float4 a2, float4 a3,
                           float4 b0, float4 b1, float4 b2, float4 b3) {
  float s0 = deltaDot4(a0, b0);
  float s1 = deltaDot4(a1, b1);
  float s2 = deltaDot4(a2, b2);
  float s3 = deltaDot4(a3, b3);
  float s = (s0 + s2) + (s1 + s3);
  s += xorLaneF(s, 4);
  s += xorLaneF(s, 2);
  s += xorLaneF(s, 1);
  return s;
}

DEVICE void ntStoreFloat4(float4 v, float4 *dst) {
  float *p = reinterpret_cast<float *>(dst);
  __builtin_nontemporal_store(v.x, p + 0);
  __builtin_nontemporal_store(v.y, p + 1);
  __builtin_nontemporal_store(v.z, p + 2);
  __builtin_nontemporal_store(v.w, p + 3);
}

// Grid = (59, 1, 1), threads = 512 (16 waves/block):
//   Blocks  0.. 5 (6 blocks):  Alpha (48) + Beta (48) F32 GEMV + fused gates27 -> coeff
//   Blocks  6..10 (5 blocks):  Conv4 + SiLU + Q/K L2-norm + history (+ verify snap)
//   Blocks 11..58 (48 blocks): 1 block per V-head h=0..47:
//     - Prefetch S[h] + replay chainLen rank-1 slots BEFORE waiting on Stage 0!
//     - Wait on syncBuf[0] (11 prep blocks)
//     - N delta steps -> LDS headOut[N][128] + append rank-1 chain OR nt-flush S[h]
//     - Fused gdn_head_q8 directly from LDS -> subQ8!
template <int N>
DEVICE void gdnFused(const float4 *xF32, const uint4 *wAlpha,
                     const uint4 *wBeta, const float *aVec, const float *dtVec,
                     float *qkv, const float *gate, const float4 *convW,
                     float4 *history, float4 *histSnapBase, float4 *state,
                     float *chainBuf, float *coeff, const float4 *normW,
                     Q8Block *subQ8, unsigned *syncBuf, unsigned target0,
                     const unsigned *gdnCtrl) {
  const unsigned convReset = gdnCtrl[0];
  const unsigned chainReset = gdnCtrl[1];
  const unsigned chainLen = gdnCtrl[2];
  const unsigned flushState = gdnCtrl[3];
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;

  // ---- Blocks 0..5: Alpha/Beta F16 GEMV (16 waves = 8 alpha + 8 beta) + gates27 ----
  if (blk < 6U) {
    __attribute__((shared)) float sAlpha[N][8];
    __attribute__((shared)) float sBeta[N][8];
    const int isBeta = wave >> 3;
    const int localH = wave & 7;
    const unsigned h = blk * 8 + localH;
    const uint4 *wRow = (isBeta ? wBeta : wAlpha) + h * 320;

    float4 acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N == 1) {
#pragma unroll
      for (int i = lane; i < 320; i += 64) {
        uint4 w0 = wRow[i];
        uint4 w1 = wRow[i + 32];
        float4 x0a = xF32[i * 2];
        float4 x0b = xF32[i * 2 + 1];
        float4 x1a = xF32[(i + 32) * 2];
        float4 x1b = xF32[(i + 32) * 2 + 1];
        acc[0] = __builtin_elementwise_fma(x0a, unpackHalf4(uint2{w0.x, w0.y}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x0b, unpackHalf4(uint2{w0.z, w0.w}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x1a, unpackHalf4(uint2{w1.x, w1.y}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x1b, unpackHalf4(uint2{w1.z, w1.w}), acc[0]);
      }
    } else {
#pragma clang loop unroll(disable)
      for (int i = lane; i < 320; i += 32) {
        uint4 wv = wRow[i];
        float4 wLo = unpackHalf4(uint2{wv.x, wv.y});
        float4 wHi = unpackHalf4(uint2{wv.z, wv.w});
#pragma unroll
        for (int t = 0; t < N; ++t) {
          acc[t] = __builtin_elementwise_fma(xF32[t * 640 + i * 2], wLo, acc[t]);
          acc[t] = __builtin_elementwise_fma(xF32[t * 640 + i * 2 + 1], wHi, acc[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float s = waveSum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
      if (lane == 0) {
        if (isBeta)
          sBeta[t][localH] = s;
        else
          sAlpha[t][localH] = s;
      }
    }
    syncBlock();
    if (tid < N * 8) {
      const int t = tid >> 3;
      const int lh = tid & 7;
      const unsigned gh = blk * 8 + lh;
      const float av = sAlpha[t][lh];
      const float bv = sBeta[t][lh];
      const float w = aVec[gh];
      const float bias = dtVec[gh];
      const float sig = sigmoidF(bv);
      const float xv = av + bias;
      const float absx = __builtin_fabsf(xv);
      const float e = __builtin_elementwise_exp2(-1.4426950408889634f * absx);
      const float ln =
          __builtin_elementwise_log2(e + 1.0f) * 0.6931471824645996f;
      const float corr = (e < 2.44140625e-4f) ? e : ln;
      const float sp = (xv > 0.0f ? xv : 0.0f) + corr;
      const float decay =
          __builtin_elementwise_exp2(w * sp * 1.4426950408889634f);
      coeff[t * 96 + gh] = decay;
      coeff[t * 96 + 48 + gh] = sig;
    }
    agentSignal(&syncBuf[0], tid);
    return;
  }

  // ---- Blocks 6..10: Conv4 + SiLU + Q/K L2-norm + history (+ verify snap) ----
  if (blk < 11U) {
    const unsigned gw = (blk - 6U) * 16 + wave;  // 0..79 (80 waves = 2560 float4s)
    const unsigned i = gw * 32 + lane;           // 0..2559
    const bool isQK = gw < 32U;

    float4 u0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 u1 = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 u2 = {0.0f, 0.0f, 0.0f, 0.0f};
    if (convReset == 0U) {
      u0 = history[i];
      u1 = history[i + 2560];
      u2 = history[i + 5120];
    }
    // Load 4 channels x 4 taps = 16 floats and transpose to w0, w1, w2, w3.
    const float4 *wp = convW + i * 4;
    float4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
    float4 w0 = {c0.x, c1.x, c2.x, c3.x};
    float4 w1 = {c0.y, c1.y, c2.y, c3.y};
    float4 w2 = {c0.z, c1.z, c2.z, c3.z};
    float4 w3 = {c0.w, c1.w, c2.w, c3.w};

    float4 *qkv4 = reinterpret_cast<float4 *>(qkv);
#pragma clang loop unroll(disable)
    for (int t = 0; t < N; ++t) {
      float4 v = qkv4[t * 2560 + i];
      float4 s = ((v * w3) + (u0 * w0)) + (u1 * w1) + (u2 * w2);
      float4 out = {siluF(s.x), siluF(s.y), siluF(s.z), siluF(s.w)};
      if (isQK) {
        float4 sq = out * out;
        float tot = waveSum((sq.x + sq.y) + (sq.z + sq.w));
        float inv = 1.0f / __builtin_sqrtf(tot + 1e-6f);
        out = out * inv;
      }
      qkv4[t * 2560 + i] = out;
      if (histSnapBase != nullptr && t + 1 < N) {
        float4 *snap = histSnapBase + t * (3 * 2560);
        snap[i] = u1;
        snap[i + 2560] = u2;
        snap[i + 5120] = v;
      }
      u0 = u1;
      u1 = u2;
      u2 = v;
    }
    history[i] = u0;
    history[i + 2560] = u1;
    history[i + 5120] = u2;
    agentSignal(&syncBuf[0], tid);
    return;
  }

  // ---- Blocks 11..58: Head h = blk - 11 (Delta + Chain Replay/Append + Head Q8) ----
  const unsigned h = blk - 11U;
  const unsigned kh = h & 15U;
  const int sg = tid >> 3;  // 0..63 (64 subgroups x 2 rows = 128 rows!)
  const int sl = tid & 7;   // 0..7
  const int rA = sg * 2;
  const int rB = rA + 1;

  float4 *spA = state + (h * 128 + rA) * 32 + sl;
  float4 *spB = spA + 32;
  float4 sA0 = {0, 0, 0, 0}, sA1 = {0, 0, 0, 0}, sA2 = {0, 0, 0, 0}, sA3 = {0, 0, 0, 0};
  float4 sB0 = {0, 0, 0, 0}, sB1 = {0, 0, 0, 0}, sB2 = {0, 0, 0, 0}, sB3 = {0, 0, 0, 0};
  if (chainReset == 0U) {
    sA0 = spA[0];
    sA1 = spA[8];
    sA2 = spA[16];
    sA3 = spA[24];
    sB0 = spB[0];
    sB1 = spB[8];
    sB2 = spB[16];
    sB3 = spB[24];
  }

  const float *prior = chainBuf + gdnCtrl[4];
  float *append = chainBuf + gdnCtrl[5];
  // Replay pending rank-1 chain slots BEFORE waiting on Stage 0 (100% overlapped)!
  for (unsigned c = 0; c < chainLen; ++c) {
    const float *slot = prior + c * kGdnChainStride;
    const float4 *ck4 = reinterpret_cast<const float4 *>(slot) + kh * 32 + sl;
    const float4 k0 = ck4[0], k1 = ck4[8], k2 = ck4[16], k3 = ck4[24];
    const float d = slot[2048 + h];
    const float diffA = slot[2048 + 48 + h * 128 + rA];
    const float diffB = slot[2048 + 48 + h * 128 + rB];
    auto upd = [](float4 &s, float4 k, float dS, float fS) {
      s.x = __builtin_fmaf(k.x, fS, s.x * dS);
      s.y = __builtin_fmaf(k.y, fS, s.y * dS);
      s.z = __builtin_fmaf(k.z, fS, s.z * dS);
      s.w = __builtin_fmaf(k.w, fS, s.w * dS);
    };
    upd(sA0, k0, d, diffA);
    upd(sA1, k1, d, diffA);
    upd(sA2, k2, d, diffA);
    upd(sA3, k3, d, diffA);
    upd(sB0, k0, d, diffB);
    upd(sB1, k1, d, diffB);
    upd(sB2, k2, d, diffB);
    upd(sB3, k3, d, diffB);
  }

  // Commit only confirmed rows before consuming this verification batch.
  // Its rank-1 updates go into a separate bank, allowing any suffix to rewind.
  if (flushState == 2U) {
    ntStoreFloat4(sA0, spA + 0);
    ntStoreFloat4(sA1, spA + 8);
    ntStoreFloat4(sA2, spA + 16);
    ntStoreFloat4(sA3, spA + 24);
    ntStoreFloat4(sB0, spB + 0);
    ntStoreFloat4(sB1, spB + 8);
    ntStoreFloat4(sB2, spB + 16);
    ntStoreFloat4(sB3, spB + 24);
  }

  // Wait for Stage 0 (6 AB+Gates blocks + 5 Conv+Norm blocks = 11 blocks).
  agentWait(&syncBuf[0], target0, tid);

  __attribute__((shared, aligned(16))) float headOut[N][128];
  const float4 *qkv4 = reinterpret_cast<const float4 *>(qkv);

#pragma clang loop unroll(disable)
  for (int t = 0; t < N; ++t) {
    const float4 *qp = qkv4 + t * 2560 + kh * 32 + sl;
    const float4 *kp = qp + 512;
    const float d = coeff[t * 96 + h];
    const float beta = coeff[t * 96 + 48 + h];
    const float vA = qkv[t * 10240 + 4096 + h * 128 + rA];
    const float vB = qkv[t * 10240 + 4096 + h * 128 + rB];

    // Scalar d/diffA/diffB (no 12-VGPR float4 broadcasts) + split k/q lifetimes -> <= 76 VGPRs!
    {
      const float4 k0 = kp[0], k1 = kp[8], k2 = kp[16], k3 = kp[24];
      const float rawA = deltaDot128_8(sA0, sA1, sA2, sA3, k0, k1, k2, k3);
      const float rawB = deltaDot128_8(sB0, sB1, sB2, sB3, k0, k1, k2, k3);
      const float diffA = (vA - rawA * d) * beta;
      const float diffB = (vB - rawB * d) * beta;
      auto upd = [](float4 &s, float4 k, float dS, float fS) {
        s.x = __builtin_fmaf(k.x, fS, s.x * dS);
        s.y = __builtin_fmaf(k.y, fS, s.y * dS);
        s.z = __builtin_fmaf(k.z, fS, s.z * dS);
        s.w = __builtin_fmaf(k.w, fS, s.w * dS);
      };
      upd(sA0, k0, d, diffA);
      upd(sA1, k1, d, diffA);
      upd(sA2, k2, d, diffA);
      upd(sA3, k3, d, diffA);
      upd(sB0, k0, d, diffB);
      upd(sB1, k1, d, diffB);
      upd(sB2, k2, d, diffB);
      upd(sB3, k3, d, diffB);
      if (flushState != 1U) {
        float *slot = append + static_cast<unsigned>(t) * kGdnChainStride;
        if (sl == 0) {
          slot[2048 + 48 + h * 128 + rA] = diffA;
          slot[2048 + 48 + h * 128 + rB] = diffB;
        }
        if (tid == 0) slot[2048 + h] = d;
        if (h < 16U && tid < 32) {
          reinterpret_cast<float4 *>(slot)[h * 32 + tid] =
              qkv4[t * 2560 + 512 + h * 32 + tid];
        }
      }
    }
    // Compiler barrier keeps k0..k3 dead before q0..q3 loads!
    asm volatile("" ::: "memory");
    {
      const float4 q0 = qp[0], q1 = qp[8], q2 = qp[16], q3 = qp[24];
      const float scA = deltaDot128_8(sA0, sA1, sA2, sA3, q0, q1, q2, q3);
      const float scB = deltaDot128_8(sB0, sB1, sB2, sB3, q0, q1, q2, q3);
      if (sl == 0) {
        headOut[t][rA] = scA;
        headOut[t][rB] = scB;
      }
    }
  }

  if (flushState == 1U) {
    ntStoreFloat4(sA0, spA + 0);
    ntStoreFloat4(sA1, spA + 8);
    ntStoreFloat4(sA2, spA + 16);
    ntStoreFloat4(sA3, spA + 24);
    ntStoreFloat4(sB0, spB + 0);
    ntStoreFloat4(sB1, spB + 8);
    ntStoreFloat4(sB2, spB + 16);
    ntStoreFloat4(sB3, spB + 24);
  }

  // Fused gdn_head_q8 directly from LDS headOut -> subQ8!
  syncBlock();
  if (wave < N) {
    const unsigned headIdx = static_cast<unsigned>(wave) * 48U + h;
    const float4 v = reinterpret_cast<const float4 *>(headOut[wave])[lane];
    const float4 g = reinterpret_cast<const float4 *>(gate)[headIdx * 32 + lane];
    const float4 w = normW[lane];
    float4 sq = v * v;
    float total = waveSum((sq.x + sq.y) + (sq.z + sq.w));
    float inv = 1.0f / __builtin_sqrtf(total * (1.0f / 128.0f) + 128e-6f);
    float4 act = {sigmoidF(g.x), sigmoidF(g.y), sigmoidF(g.z), sigmoidF(g.w)};
    float4 res = ((v * inv) * w) * act;
    quantizeSub8(res, subQ8 + headIdx * 4 + (lane >> 3), lane & 7);
  }
}

// Flush pending rank-1 chain slots into S (used before prefill fallback).
// Grid = (48, 1, 1), threads = 512.
extern "C" __attribute__((global, launch_bounds(512))) void
fn_gdn_flush(float4 *state, const float *chainBuf, unsigned chainReset,
             unsigned chainLen) {
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const unsigned kh = h & 15U;
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int sg = tid >> 3;
  const int sl = tid & 7;
  const int rA = sg * 2;
  const int rB = rA + 1;
  float4 *spA = state + (h * 128 + rA) * 32 + sl;
  float4 *spB = spA + 32;
  float4 sA0 = {0, 0, 0, 0}, sA1 = {0, 0, 0, 0}, sA2 = {0, 0, 0, 0}, sA3 = {0, 0, 0, 0};
  float4 sB0 = {0, 0, 0, 0}, sB1 = {0, 0, 0, 0}, sB2 = {0, 0, 0, 0}, sB3 = {0, 0, 0, 0};
  if (chainReset == 0U) {
    sA0 = spA[0];
    sA1 = spA[8];
    sA2 = spA[16];
    sA3 = spA[24];
    sB0 = spB[0];
    sB1 = spB[8];
    sB2 = spB[16];
    sB3 = spB[24];
  }
  for (unsigned c = 0; c < chainLen; ++c) {
    const float *slot = chainBuf + c * kGdnChainStride;
    const float4 *ck4 = reinterpret_cast<const float4 *>(slot) + kh * 32 + sl;
    const float4 k0 = ck4[0], k1 = ck4[8], k2 = ck4[16], k3 = ck4[24];
    const float d = slot[2048 + h];
    const float diffA = slot[2048 + 48 + h * 128 + rA];
    const float diffB = slot[2048 + 48 + h * 128 + rB];
    const float4 dv = {d, d, d, d};
    const float4 fA = {diffA, diffA, diffA, diffA};
    const float4 fB = {diffB, diffB, diffB, diffB};
    sA0 = __builtin_elementwise_fma(k0, fA, sA0 * dv);
    sA1 = __builtin_elementwise_fma(k1, fA, sA1 * dv);
    sA2 = __builtin_elementwise_fma(k2, fA, sA2 * dv);
    sA3 = __builtin_elementwise_fma(k3, fA, sA3 * dv);
    sB0 = __builtin_elementwise_fma(k0, fB, sB0 * dv);
    sB1 = __builtin_elementwise_fma(k1, fB, sB1 * dv);
    sB2 = __builtin_elementwise_fma(k2, fB, sB2 * dv);
    sB3 = __builtin_elementwise_fma(k3, fB, sB3 * dv);
  }
  ntStoreFloat4(sA0, spA + 0);
  ntStoreFloat4(sA1, spA + 8);
  ntStoreFloat4(sA2, spA + 16);
  ntStoreFloat4(sA3, spA + 24);
  ntStoreFloat4(sB0, spB + 0);
  ntStoreFloat4(sB1, spB + 8);
  ntStoreFloat4(sB2, spB + 16);
  ntStoreFloat4(sB3, spB + 24);
}

// Rewind conv history for ALL 36 GDN layers in ONE single kernel launch!
// Grid = (30, 36, 1), threads = 256 (30 * 256 = 7680 float4s = 3 * 2560 float4s).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_gdn_rewind_hist(const unsigned long *histDsts, const unsigned long *snapBases,
                   unsigned snapSlot) {
  const unsigned layer = __builtin_amdgcn_workgroup_id_y();
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= 3 * 2560) return;
  float4 *dst = reinterpret_cast<float4 *>(histDsts[layer]);
  const float4 *src =
      reinterpret_cast<const float4 *>(snapBases[layer]) + snapSlot * (3 * 2560);
  dst[idx] = src[idx];
}

#define DEFINE_GDN_FUSED(N)                                                    \
  extern "C" __attribute__((global, launch_bounds(512))) void                  \
  fn_gdn_banked_##N(const float4 *xF32, const uint4 *wAlpha,                    \
                   const uint4 *wBeta, const float *aVec, const float *dtVec,  \
                   float *qkv, const float *gate, const float4 *convW,         \
                   float4 *history, float4 *histSnapBase, float4 *state,       \
                   float *chainBuf, float *coeff, const float4 *normW,         \
                   Q8Block *subQ8, unsigned *syncBuf, unsigned target0,        \
                   const unsigned *gdnCtrl) {                                  \
    gdnFused<N>(xF32, wAlpha, wBeta, aVec, dtVec, qkv, gate, convW, history,   \
                histSnapBase, state, chainBuf, coeff, normW, subQ8, syncBuf,   \
                target0, gdnCtrl);                                             \
  }

DEFINE_GDN_FUSED(1)
DEFINE_GDN_FUSED(2)
DEFINE_GDN_FUSED(3)
DEFINE_GDN_FUSED(4)
DEFINE_GDN_FUSED(5)
DEFINE_GDN_FUSED(6)
DEFINE_GDN_FUSED(7)
DEFINE_GDN_FUSED(8)

// High-bandwidth Fused F16 Router (512x2560 F16) + SharedGate (1x2560 F32) + Top-10 Softmax/Table
// + (for N >= 2) O(1) LDS MoeGroup in ONE single launch (zero spinning, low VGPRs <= 48!).
// Grid = (129, 1, 1), threads = 128 (4 waves/block = 4 rows/block, 1 wave/row -> balanced across 40 CUs!).
template <int N>
DEVICE void routeFused(const float4 *xF32, const uint4 *wRouter,
                       const float4 *wShared, const unsigned long *banks,
                       float *scores, float *scalar, unsigned long *table,
                       float *weights, int *outCounts, MoeGroup *groups,
                       unsigned *syncPtr, unsigned targetLast) {
  const unsigned blk = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;

  if (blk < 128U) {
    const unsigned row = blk * 4 + wave;
    const uint4 *wRow = wRouter + row * 320;
    float4 acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N == 1) {
#pragma clang loop unroll(disable)
      for (int i = lane; i < 320; i += 64) {
        uint4 w0 = wRow[i];
        uint4 w1 = wRow[i + 32];
        float4 x0a = xF32[i * 2];
        float4 x0b = xF32[i * 2 + 1];
        float4 x1a = xF32[(i + 32) * 2];
        float4 x1b = xF32[(i + 32) * 2 + 1];
        acc[0] = __builtin_elementwise_fma(x0a, unpackHalf4(uint2{w0.x, w0.y}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x0b, unpackHalf4(uint2{w0.z, w0.w}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x1a, unpackHalf4(uint2{w1.x, w1.y}), acc[0]);
        acc[0] = __builtin_elementwise_fma(x1b, unpackHalf4(uint2{w1.z, w1.w}), acc[0]);
      }
    } else {
#pragma clang loop unroll(disable)
      for (int i = lane; i < 320; i += 32) {
        uint4 wv = wRow[i];
        float4 wLo = unpackHalf4(uint2{wv.x, wv.y});
        float4 wHi = unpackHalf4(uint2{wv.z, wv.w});
#pragma unroll
        for (int t = 0; t < N; ++t) {
          acc[t] = __builtin_elementwise_fma(xF32[t * 640 + i * 2], wLo, acc[t]);
          acc[t] = __builtin_elementwise_fma(xF32[t * 640 + i * 2 + 1], wHi, acc[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float s = waveSum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
      if (lane == 0) scores[t * 512 + row] = s;
    }
  } else {
    __attribute__((shared)) float partial[4][N];
    float4 acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int base = wave * 160 + lane;
    const int end = (wave + 1) * 160;
#pragma clang loop unroll(disable)
    for (int i = base; i < end; i += 32) {
      float4 wv = wShared[i];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        acc[t] = __builtin_elementwise_fma(xF32[t * 640 + i], wv, acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
      float s = waveSum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
      if (lane == 0) partial[wave][t] = s;
    }
    syncBlock();
    if (tid < N) {
      scalar[tid] = (partial[0][tid] + partial[1][tid]) +
                    (partial[2][tid] + partial[3][tid]);
    }
  }

  __attribute__((shared)) unsigned isLast;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  syncBlock();
  if (tid == 0) {
    unsigned prev = __hip_atomic_fetch_add(syncPtr, 1U, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    isLast = (prev == targetLast) ? 1U : 0U;
  }
  syncBlock();
  if (isLast == 0U) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  if constexpr (N == 1) {
    // Fast 4-wave parallel register top-10 (128 threads x 4 floats = 512 scores, 0 LDS array!).
    float4 sc4 = reinterpret_cast<const float4 *>(scores)[tid];
    float v[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
    const int baseId = tid * 4;
    __attribute__((shared)) float sWVal[4];
    __attribute__((shared)) int sWId[4];
    int myExpert = 0;
    float myLogit = -1e38f;
    float maxLogit = -1e38f;

#pragma unroll
    for (int r = 0; r < 10; ++r) {
      float lv = v[0];
      int lid = 0;
      if (v[1] > lv) { lv = v[1]; lid = 1; }
      if (v[2] > lv) { lv = v[2]; lid = 2; }
      if (v[3] > lv) { lv = v[3]; lid = 3; }
      float wMax = waveMax(lv);
      unsigned mask = __builtin_amdgcn_ballot_w32(wMax == lv);
      int winLane = __builtin_ctz(mask);
      int wId = __builtin_amdgcn_ds_bpermute(winLane * 4, baseId + lid);
      if (lane == 0) {
        sWVal[wave] = wMax;
        sWId[wave] = wId;
      }
      syncBlock();
      float gv = sWVal[0];
      int gid = sWId[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (sWVal[w] > gv || (sWVal[w] == gv && sWId[w] < gid)) {
          gv = sWVal[w];
          gid = sWId[w];
        }
      }
      if ((gid >> 2) == tid) {
        v[gid & 3] = -1e38f;
      }
      if (r == 0) maxLogit = gv;
      if (wave == 0 && lane == r) {
        myExpert = gid;
        myLogit = gv;
      }
      syncBlock();
    }
    if (wave == 0) {
      const bool active = lane < 10;
      float w = active ? __builtin_elementwise_exp2((myLogit - maxLogit) *
                                                    1.4426950408889634f)
                       : 0.0f;
      float total = waveSum(w);
      float myW = active ? (w / total) : 0.0f;
      int sortId = active ? myExpert : 999999;
#pragma unroll
      for (int step = 0; step < 10; ++step) {
        int partner = (lane & 1) == (step & 1) ? (lane + 1) : (lane - 1);
        if (partner < 0 || partner >= 10 || !active) partner = lane;
        int pId = __builtin_amdgcn_ds_bpermute(partner * 4, sortId);
        float pW = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(partner * 4, __builtin_bit_cast(int, myW)));
        bool takeMin = lane < partner;
        if ((takeMin && pId < sortId) || (!takeMin && pId > sortId)) {
          sortId = pId;
          myW = pW;
        }
      }
      myExpert = sortId;
      if (active) weights[lane] = myW;
      if (lane < 11) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          unsigned long base = banks[b * 3 + 0];
          unsigned long size = banks[b * 3 + 1];
          unsigned long sh = banks[b * 3 + 2];
          table[b * 11 + lane] =
              active ? (base + static_cast<unsigned long>(myExpert) * size) : sh;
        }
      }
    }
    return;
  }

  // Keep scores in LDS sVals[4][512] (8 KiB) and run up to 4 tokens in parallel across 4 waves!
  __attribute__((shared)) float sVals[4][512];
  __attribute__((shared)) int chosenIds[80];
  for (int t = wave; t < N; t += 4) {
    const float *sc = scores + t * 512;
#pragma clang loop unroll(disable)
    for (int i = lane; i < 512; i += 32) sVals[wave][i] = sc[i];
    const int first = lane * 16;
    int myExpert = 0;
    float myLogit = -1e38f;
    float maxLogit = -1e38f;
    for (int r = 0; r < 10; ++r) {
      float local = sVals[wave][first];
      int jBest = 0;
#pragma clang loop unroll(disable)
      for (int j = 1; j < 16; ++j) {
        float v = sVals[wave][first + j];
        if (v > local) {
          local = v;
          jBest = j;
        }
      }
      float best = waveMax(local);
      unsigned mask = __builtin_amdgcn_ballot_w32(best == local);
      int winner = __builtin_ctz(mask);
      int winId = __builtin_amdgcn_ds_bpermute(winner * 4, first + jBest);
      if (lane == winner) sVals[wave][winId] = -1e38f;
      if (r == 0) maxLogit = best;
      if (lane == r) {
        myExpert = winId;
        myLogit = best;
      }
    }
    const bool active = lane < 10;
    float w = active ? __builtin_elementwise_exp2((myLogit - maxLogit) *
                                                  1.4426950408889634f)
                     : 0.0f;
    float total = waveSum(w);
    float myW = active ? (w / total) : 0.0f;
    // Sort the 10 chosen experts ascending by expert ID so MoE Gate+Up & Down
    // stream through the 80 GiB expert bank in ascending VRAM order (bit-identical N=1..8!).
    int sortId = active ? myExpert : 999999;
#pragma unroll
    for (int step = 0; step < 10; ++step) {
      int partner = (lane & 1) == (step & 1) ? (lane + 1) : (lane - 1);
      if (partner < 0 || partner >= 10 || !active) partner = lane;
      int pId = __builtin_amdgcn_ds_bpermute(partner * 4, sortId);
      float pW = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(partner * 4, __builtin_bit_cast(int, myW)));
      bool takeMin = lane < partner;
      if ((takeMin && pId < sortId) || (!takeMin && pId > sortId)) {
        sortId = pId;
        myW = pW;
      }
    }
    myExpert = sortId;
    if (active) {
      weights[t * 32 + lane] = myW;
      if constexpr (N >= 2) chosenIds[t * 10 + lane] = myExpert;
    }
    if (lane < 11) {
      unsigned long *tbl = table + t * 33;
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        unsigned long base = banks[b * 3 + 0];
        unsigned long size = banks[b * 3 + 1];
        unsigned long sh = banks[b * 3 + 2];
        tbl[b * 11 + lane] =
            active ? (base + static_cast<unsigned long>(myExpert) * size) : sh;
      }
    }
  }
  syncBlock();

  if constexpr (N >= 2) {
    __attribute__((shared)) int cnt[512];
    __attribute__((shared)) int gidMap[512];
    __attribute__((shared)) int gCounts[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) cnt[i * 128 + tid] = 0;
    if (tid < 2) gCounts[tid] = 0;
    syncBlock();

    const int total = N * 10;
    int eid = 0, t = 0, slot = 0, pos = -1;
    if (tid < total) {
      t = (tid * 205) >> 11;
      const int k = tid - t * 10;
      slot = t * 11 + k;
      eid = chosenIds[tid];
      pos = __hip_atomic_fetch_add(&cnt[eid], 1, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    syncBlock();
    if (pos == 0) {
      const int c = cnt[eid];
      int g;
      if (c == 1) {
        g = __hip_atomic_fetch_add(&gCounts[0], 1, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_WORKGROUP);
      } else {
        g = 80 + __hip_atomic_fetch_add(&gCounts[1], 1, __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_WORKGROUP);
      }
      gidMap[eid] = g;
      groups[g].expert = eid;
      groups[g].ntok = c;
    }
    syncBlock();
    if (tid < total) {
      MoeGroup *dst = groups + gidMap[eid];
      dst->tok[pos] = t;
      dst->slot[pos] = slot;
    }
    if (tid == 0) {
      outCounts[0] = gCounts[0];
      outCounts[1] = gCounts[1];
    }
  }
}

#define DEFINE_ROUTE_FUSED(N)                                                  \
  extern "C" __attribute__((global, launch_bounds(128))) void                  \
  fn_route_fused_##N(const float4 *xF32, const uint4 *wRouter,                \
                     const float4 *wShared, const unsigned long *banks,        \
                     float *scores, float *scalar, unsigned long *table,       \
                     float *weights, int *outCounts, MoeGroup *groups,         \
                     unsigned *syncPtr, unsigned targetLast) {                 \
    routeFused<N>(xF32, wRouter, wShared, banks, scores, scalar, table,        \
                  weights, outCounts, groups, syncPtr, targetLast);            \
  }

DEFINE_ROUTE_FUSED(1)
DEFINE_ROUTE_FUSED(2)
DEFINE_ROUTE_FUSED(3)
DEFINE_ROUTE_FUSED(4)
DEFINE_ROUTE_FUSED(5)
DEFINE_ROUTE_FUSED(6)
DEFINE_ROUTE_FUSED(7)
DEFINE_ROUTE_FUSED(8)

// Direct-Q8_0 Int8 W8A8 Blocked WMMA prefill kernels for Qwen3.8-Flash-Next
// on AMD gfx1151 (RDNA 3.5). Compiled standalone with Clang (-nogpuinc -nogpulib).
// Adapted from Gufo v0.43.0 (MIT, see ../../../model/qwen4/GUFO-LICENSE).
#define DEVICE __attribute__((device, always_inline)) inline

using int4 = int __attribute__((ext_vector_type(4)));
using int8v = int __attribute__((ext_vector_type(8)));
using float4 = float __attribute__((ext_vector_type(4)));
using float2 = float __attribute__((ext_vector_type(2)));
using Float8 = float __attribute__((ext_vector_type(8)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using uint8v = unsigned __attribute__((ext_vector_type(8)));
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));

constexpr unsigned kQ8ActTileTokens = 16;
constexpr unsigned kQ8ActScaleOffset = 512;
constexpr unsigned kQ8ActTileBytes = 576; // 16*32 int8 codes + 16 float scales

DEVICE void syncBlock() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  asm volatile("" ::: "memory");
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

DEVICE float sigmoidF(float x) {
  return 1.0f / (1.0f + __builtin_elementwise_exp2(-1.4426950408889634f * x));
}

DEVICE float hcScaledSilu(float value) {
  float scaled = value * 0.25f;
  asm volatile("" : "+v"(scaled));
  float result = scaled * sigmoidF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

DEVICE int8v wmmaI8(int4 a, int4 b, int8v c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

// Quantize 8 lanes x float4 (= 32 contiguous floats) into tiled Q8 layout!
// tile = dst + (tt * numBlocks + blk) * 576
DEVICE void quantSub8ToTile(float4 v, signed char *dst, unsigned numBlocks,
                            unsigned tok, unsigned blk, unsigned lane8) {
  float m0 = __builtin_fabsf(v.x), m1 = __builtin_fabsf(v.y);
  float m2 = __builtin_fabsf(v.z), m3 = __builtin_fabsf(v.w);
  float amax = (m0 > m1 ? m0 : m1);
  float amax2 = (m2 > m3 ? m2 : m3);
  amax = amax > amax2 ? amax : amax2;
  float o = xorLaneF(amax, 4);
  amax = amax > o ? amax : o;
  o = xorLaneF(amax, 2);
  amax = amax > o ? amax : o;
  o = xorLaneF(amax, 1);
  amax = amax > o ? amax : o;
  const float d = amax * (1.0f / 127.0f);
  const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
  auto qv = [&](float f) -> unsigned {
    int q = static_cast<int>(__builtin_rintf(f * inv));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q)));
  };
  unsigned packed = qv(v.x) | (qv(v.y) << 8) | (qv(v.z) << 16) | (qv(v.w) << 24);
  const unsigned tt = tok >> 4;
  const unsigned tl = tok & 15;
  signed char *tile =
      dst + (static_cast<unsigned long>(tt) * numBlocks + blk) * kQ8ActTileBytes;
  const unsigned pos = lane8 * 4;
  *reinterpret_cast<unsigned *>(tile + ((pos >> 4) * 256) + (tl * 16) +
                                (pos & 15)) = packed;
  if (lane8 == 0) {
    *reinterpret_cast<float *>(tile + kQ8ActScaleOffset + tl * 4) = d;
  }
}

DEVICE void zeroSub8Tile(signed char *dst, unsigned numBlocks, unsigned tok,
                         unsigned blk, unsigned lane8) {
  const unsigned tt = tok >> 4;
  const unsigned tl = tok & 15;
  signed char *tile =
      dst + (static_cast<unsigned long>(tt) * numBlocks + blk) * kQ8ActTileBytes;
  const unsigned pos = lane8 * 4;
  *reinterpret_cast<unsigned *>(tile + ((pos >> 4) * 256) + (tl * 16) +
                                (pos & 15)) = 0U;
  if (lane8 == 0) {
    *reinterpret_cast<float *>(tile + kQ8ActScaleOffset + tl * 4) = 0.0f;
  }
}

// Quantize FP32 [batch][k] -> tiled Q8 [paddedBatch/16][k/32], zeroing tok >= batch.
// Grid = ((paddedBatch * (k/32) * 8 + 255) / 256, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_quant_q8t_f32(const float *x, signed char *dst, unsigned batch, unsigned k) {
  const unsigned numBlocks = k >> 5;
  const unsigned padded = (batch + 15U) & ~15U;
  const unsigned gid = __builtin_amdgcn_workgroup_id_x() * 256 +
                       __builtin_amdgcn_workitem_id_x();
  const unsigned bIdx = gid >> 3;
  const unsigned lane8 = gid & 7U;
  if (bIdx >= padded * numBlocks) return;
  const unsigned tok = bIdx / numBlocks;
  const unsigned blk = bIdx - tok * numBlocks;
  if (tok >= batch) {
    zeroSub8Tile(dst, numBlocks, tok, blk, lane8);
    return;
  }
  const float4 v = *reinterpret_cast<const float4 *>(
      x + static_cast<unsigned long>(tok) * k + blk * 32 + lane8 * 4);
  quantSub8ToTile(v, dst, numBlocks, tok, blk, lane8);
}

// Fused Residual update (+ optional delta) + RMSNorm (compact rms) + emit tiled Q8 (k=10240) for W8A8 hc.down!
// Grid = (4, paddedBatch, 1), threads = 256 (each block handles 1 stream of 1 token = 640 float4s).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_res_q8t_compact(float4 *rawBase, const float4 *deltaBase,
                   const float *coeffBase, const float4 *gammaBase,
                   float *rmsOut, signed char *q8tDst, unsigned n) {
  const unsigned t = __builtin_amdgcn_workgroup_id_y();
  const unsigned s = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned lane8 = static_cast<unsigned>(lane & 7);

  if (t >= n) {
    // Zero-pad tail rows up to multiple of 16 for W8A8!
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int i = c * 256 + tid;
      if (i < 640) {
        zeroSub8Tile(q8tDst, 320U, t, s * 80U + static_cast<unsigned>(i >> 3),
                     lane8);
      }
    }
    return;
  }

  float4 *res = rawBase + static_cast<unsigned long>(t) * 2560 + s * 640;
  const float gain =
      deltaBase != nullptr
          ? 2.0f * sigmoidF(coeffBase[t * 4 + s] * 0.25f)
          : 0.0f;
  const float4 *dPtr =
      deltaBase != nullptr
          ? deltaBase + static_cast<unsigned long>(t) * 640
          : nullptr;

  float4 vCache[3];
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int i = c * 256 + tid;
    if (i < 640) {
      float4 r = res[i];
      if (dPtr != nullptr) {
        float4 dv = dPtr[i];
        r.x = __builtin_fmaf(dv.x, gain, r.x);
        r.y = __builtin_fmaf(dv.y, gain, r.y);
        r.z = __builtin_fmaf(dv.z, gain, r.z);
        r.w = __builtin_fmaf(dv.w, gain, r.w);
        res[i] = r;
      }
      vCache[c] = r;
      float4 sq = r * r;
      ss += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  __attribute__((shared)) float partial[8];
  float wsum = waveSum(ss);
  if (lane == 0) partial[wave] = wsum;
  syncBlock();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total += partial[w];
  const float scale = 1.0f / __builtin_sqrtf(total * (1.0f / 2560.0f) + 1e-6f);
  if (tid == 0) rmsOut[t * 4 + s] = scale;

  const float4 *gPtr = gammaBase + s * 640;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int i = c * 256 + tid;
    if (i < 640) {
      float4 nv = (vCache[c] * scale) * gPtr[i];
      quantSub8ToTile(nv, q8tDst, 320U, t,
                      s * 80U + static_cast<unsigned>(i >> 3), lane8);
    }
  }
}

// Fused FP32 MoE Combine + Residual update + RMSNorm (compact rms) + emit tiled Q8 (k=10240)!
// Grid = (paddedBatch, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_combine_exact_q8t(const float4 *parts, const float *weights,
                     const float *gate, float4 *res, const float *inject,
                     const float4 *gamma, float *rms, signed char *q8tDst,
                     unsigned n) {
  constexpr int width = 640;
  const unsigned t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned lane8 = static_cast<unsigned>(lane & 7);

  if (t >= n) {
    for (unsigned s = 0; s < 4; ++s) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const int i = c * 256 + tid;
        if (i < width) {
          zeroSub8Tile(q8tDst, 320U, t, s * 80U + static_cast<unsigned>(i >> 3),
                       lane8);
        }
      }
    }
    return;
  }

  parts += static_cast<unsigned long>(t) * 11 * width;
  res += static_cast<unsigned long>(t) * 4 * width;
  const float g = sigmoidF(gate[t]);
  float gain[4], ss[4] = {};
  float4 v[4][3];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    gain[s] = 2.0f * sigmoidF(inject[4 * t + s] * 0.25f);
  }
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int i = c * 256 + tid;
    if (i >= width) continue;
    float4 b = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      float wk = weights[t * 32 + k];
      float4 pk = parts[k * width + i];
      b.x = __builtin_fmaf(pk.x, wk, b.x);
      b.y = __builtin_fmaf(pk.y, wk, b.y);
      b.z = __builtin_fmaf(pk.z, wk, b.z);
      b.w = __builtin_fmaf(pk.w, wk, b.w);
    }
    float4 sh = parts[10 * width + i];
    b.x = __builtin_fmaf(sh.x, g, b.x);
    b.y = __builtin_fmaf(sh.y, g, b.y);
    b.z = __builtin_fmaf(sh.z, g, b.z);
    b.w = __builtin_fmaf(sh.w, g, b.w);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float4 r = res[s * width + i];
      r.x = __builtin_fmaf(b.x, gain[s], r.x);
      r.y = __builtin_fmaf(b.y, gain[s], r.y);
      r.z = __builtin_fmaf(b.z, gain[s], r.z);
      r.w = __builtin_fmaf(b.w, gain[s], r.w);
      res[s * width + i] = r;
      v[s][c] = r;
      float4 sq = r * r;
      ss[s] += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  __attribute__((shared)) float partial[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float ws = waveSum(ss[s]);
    if (lane == 0) partial[s][wave] = ws;
  }
  syncBlock();
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partial[s][w];
    const float scale = 1.0f / __builtin_sqrtf(sum * (1.0f / 2560.0f) + 1e-6f);
    if (tid == 0) rms[t * 4 + s] = scale;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int i = c * 256 + tid;
      if (i < width) {
        float4 nv = (v[s][c] * scale) * gamma[s * width + i];
        quantSub8ToTile(nv, q8tDst, 320U, t,
                        static_cast<unsigned>(s) * 80U +
                            static_cast<unsigned>(i >> 3),
                        lane8);
      }
    }
  }
}

// Fused FP16-routed + FP32-shared MoE Combine + Residual + RMSNorm + tiled Q8!
// Grid = (paddedBatch, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_combine_moe_q8t(const Half4 *parts, const float *weights, const float *gate,
                   float4 *res, const float *inject, const float4 *gamma,
                   float *rms, signed char *q8tDst, unsigned n) {
  constexpr int width = 640;
  const unsigned t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const unsigned lane8 = static_cast<unsigned>(lane & 7);

  if (t >= n) {
    for (unsigned s = 0; s < 4; ++s) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const int i = c * 256 + tid;
        if (i < width) {
          zeroSub8Tile(q8tDst, 320U, t, s * 80U + static_cast<unsigned>(i >> 3),
                       lane8);
        }
      }
    }
    return;
  }

  parts += static_cast<unsigned long>(t) * 12 * width;
  res += static_cast<unsigned long>(t) * 4 * width;
  const float g = sigmoidF(gate[t]);
  float gain[4], ss[4] = {};
  float4 v[4][3];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    gain[s] = 2.0f * sigmoidF(inject[4 * t + s] * 0.25f);
  }
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int i = c * 256 + tid;
    if (i >= width) continue;
    const int src = (i & ~3) * 2 + (i & 3);
    float2 even = {0.0f, 0.0f}, odd = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float w = weights[32 * t + k];
      const auto p = reinterpret_cast<const Half2 *>(parts + k * width) + src;
      even = __builtin_elementwise_fma(__builtin_convertvector(p[0], float2),
                                       float2{w, w}, even);
      odd = __builtin_elementwise_fma(__builtin_convertvector(p[4], float2),
                                      float2{w, w}, odd);
    }
    const auto sh = reinterpret_cast<const float2 *>(parts + 10 * width) + src;
    even += g * sh[0];
    odd += g * sh[4];
    const float4 b = __builtin_shufflevector(even, odd, 0, 2, 1, 3);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float4 r = res[s * width + i];
      r.x = __builtin_fmaf(b.x, gain[s], r.x);
      r.y = __builtin_fmaf(b.y, gain[s], r.y);
      r.z = __builtin_fmaf(b.z, gain[s], r.z);
      r.w = __builtin_fmaf(b.w, gain[s], r.w);
      res[s * width + i] = r;
      v[s][c] = r;
      float4 sq = r * r;
      ss[s] += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  __attribute__((shared)) float partial[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float ws = waveSum(ss[s]);
    if (lane == 0) partial[s][wave] = ws;
  }
  syncBlock();
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partial[s][w];
    const float scale = 1.0f / __builtin_sqrtf(sum * (1.0f / 2560.0f) + 1e-6f);
    if (tid == 0) rms[t * 4 + s] = scale;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int i = c * 256 + tid;
      if (i < width) {
        float4 nv = (v[s][c] * scale) * gamma[s * width + i];
        quantSub8ToTile(nv, q8tDst, 320U, t,
                        static_cast<unsigned>(s) * 80U +
                            static_cast<unsigned>(i >> 3),
                        lane8);
      }
    }
  }
}

// Fused GDN Head RMSNorm (eps=128e-6) + sigmoid(gate) -> emit tiled Q8 (k=6144)!
// Grid = (48, paddedBatch, 1), threads = 32 (1 wave = 128-wide head = 4 Q8 blocks).
extern "C" __attribute__((global, launch_bounds(32))) void
fn_gdn_head_q8t(const float4 *x, const float4 *gate, const float4 *weight,
                signed char *q8tDst, unsigned n) {
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const unsigned t = __builtin_amdgcn_workgroup_id_y();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned blk = h * 4U + static_cast<unsigned>(lane >> 3);
  const unsigned lane8 = static_cast<unsigned>(lane & 7);
  if (t >= n) {
    zeroSub8Tile(q8tDst, 192U, t, blk, lane8);
    return;
  }
  const unsigned long idx =
      (static_cast<unsigned long>(t) * 48 + h) * 32 + lane;
  const float4 v = x[idx];
  const float4 g = gate[idx];
  const float4 w = weight[lane];
  float4 sq = v * v;
  float total = waveSum((sq.x + sq.y) + (sq.z + sq.w));
  float inv = 1.0f / __builtin_sqrtf(total * (1.0f / 128.0f) + 128e-6f);
  float4 act = {sigmoidF(g.x), sigmoidF(g.y), sigmoidF(g.z), sigmoidF(g.w)};
  float4 res = ((v * inv) * w) * act;
  quantSub8ToTile(res, q8tDst, 192U, t, blk, lane8);
}

// Grouped raster tile ordering for L2 locality on gfx1151.
struct RasterTile {
  unsigned tokenTile;
  unsigned rowTile;
};

DEVICE unsigned rasterGroupTokens(unsigned batch, unsigned m, unsigned k) {
  if (static_cast<unsigned long>(m) * (k >> 5) * 34UL <= (8UL << 20))
    return 256U;
  return batch >= 4096U ? 1024U : 4096U;
}

template <int BN>
DEVICE RasterTile groupedRasterTile(unsigned groupTokens, unsigned gridX,
                                    unsigned gridY) {
  const unsigned groupTiles = (groupTokens / BN) > 1U ? (groupTokens / BN) : 1U;
  const unsigned perGroup = groupTiles * gridY;
  const unsigned linear =
      __builtin_amdgcn_workgroup_id_y() * gridX + __builtin_amdgcn_workgroup_id_x();
  const unsigned group = linear / perGroup;
  const unsigned first = group * groupTiles;
  const unsigned remTiles = gridX - first;
  const unsigned width = groupTiles < remTiles ? groupTiles : remTiles;
  const unsigned rem = linear - group * perGroup;
  return {first + (rem % width), rem / width};
}

// Direct-Q8_0 W8A8 Blocked WMMA GEMM:
//   w: raw GGML Q8_0 [m][k/32 * 34] (ZERO packQ8!)
//   xBlocks: tiled Q8 [paddedBatch/16][k/32 * 576] (zero-padded tail -> ZERO tail kernel!)
//   y: [batch][m] FP32 (or FP16 with hcScaledSilu when kHcDown == true)
template <int BM, int BN, int BK, int WM, int WN, bool kHcDown = false>
DEVICE void w8a8BlockedGemm(const unsigned char *w, const signed char *xBlocks,
                            void *yRaw, unsigned batch, unsigned m, unsigned k,
                            unsigned gridX, unsigned gridY) {
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  __attribute__((shared, aligned(16))) unsigned char lds[kLdsBytes];

  auto *sA = reinterpret_cast<int4 (*)[kRowTiles][32]>(lds);
  auto *sDw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto *sB = reinterpret_cast<int4 (*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto *sDx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                         kDwBytes + kBBytes);

  const unsigned numBlocks = k >> 5;
  const unsigned padded = (batch + 15U) & ~15U;
  const unsigned numTokTiles = padded >> 4;
  const int tid = static_cast<int>(__builtin_amdgcn_workitem_id_x());
  const int waveId = tid >> 5;
  const int laneId = tid & 31;
  const int subLane = laneId & 15;
  const int halfId = laneId >> 4;
  const int waveRow = waveId / WN;
  const int waveTok = waveId % WN;

  const RasterTile tile =
      groupedRasterTile<BN>(rasterGroupTokens(batch, m, k), gridX, gridY);
  const unsigned rBlock = tile.rowTile * BM;
  const unsigned tBlock = tile.tokenTile * BN;
  const unsigned ttBlock = tBlock >> 4;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j)
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[i][j][l] = 0.0f;

  constexpr int kPrefetch = (BM * BK) / 256;
  int4 rQ0[kPrefetch], rQ1[kPrefetch];
  float rDw[kPrefetch];
  int4 rB[BK];
  float rDx[BK];

  const int numKb = static_cast<int>(numBlocks);
  const int mI = static_cast<int>(m);
  const unsigned long rowBytes = static_cast<unsigned long>(numBlocks) * 34UL;
  const unsigned char *wRow[kPrefetch];
  float rowLive[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(rBlock) + ((p * 256 + tid) / BK);
    const int rc = r < mI ? r : (mI - 1);
    wRow[p] = w + static_cast<unsigned long>(rc) * rowBytes;
    rowLive[p] = r < mI ? 1.0f : 0.0f;
  }
  const int bTile = waveId;
  const bool bLive =
      (bTile < kTokTiles) && (ttBlock + static_cast<unsigned>(bTile) < numTokTiles);
  const unsigned ttClamped =
      bLive ? (ttBlock + static_cast<unsigned>(bTile)) : 0U;
  const signed char *bBase =
      xBlocks +
      static_cast<unsigned long>(ttClamped) * numBlocks * kQ8ActTileBytes;

  auto fetchStage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + ((p * 256 + tid) % BK);
      const int kbc = kb < numKb ? kb : (numKb - 1);
      const unsigned char *blk = wRow[p] + kbc * 34;
      __builtin_memcpy(&rQ0[p], blk + 2, 16);
      __builtin_memcpy(&rQ1[p], blk + 18, 16);
      float d = static_cast<float>(*reinterpret_cast<const _Float16 *>(blk));
      rDw[p] = d * (kb < numKb ? rowLive[p] : 0.0f);
    }
    if (bTile < kTokTiles) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kbc = kb < numKb ? kb : (numKb - 1);
        const signed char *tb =
            bBase + static_cast<unsigned long>(kbc) * kQ8ActTileBytes;
        rB[i] = reinterpret_cast<const int4 *>(tb)[laneId];
        rDx[i] = (bLive && kb < numKb)
                     ? reinterpret_cast<const float *>(
                           tb + kQ8ActScaleOffset)[laneId & 15]
                     : 0.0f;
      }
    }
  };

  auto commitStage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = p * 256 + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr >> 4;
      const int rl = rr & 15;
      sA[kk][rs][rl] = rQ0[p];
      sA[kk][rs][16 + rl] = rQ1[p];
      sDw[kk][rs][(rl & 1) == 0 ? (rl >> 1) : (8 + (rl >> 1))] = rDw[p];
    }
    if (bTile < kTokTiles) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        sB[i][bTile][laneId] = rB[i];
        if (laneId < 16) sDx[i][bTile][laneId] = rDx[i];
      }
    }
  };

  fetchStage(0);
  for (int kb0 = 0; kb0 < numKb; kb0 += BK) {
    commitStage();
    syncBlock();
    if (kb0 + BK < numKb) fetchStage(kb0 + BK);

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int4 a0[kWaveRowTiles], a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = waveRow * kWaveRowTiles + i;
        a0[i] = sA[kb][rs][subLane];
        a1[i] = sA[kb][rs][16 + subLane];
        const float4 lo =
            *reinterpret_cast<const float4 *>(&sDw[kb][rs][halfId * 8]);
        const float4 up =
            *reinterpret_cast<const float4 *>(&sDw[kb][rs][halfId * 8 + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = waveTok * kWaveTokTiles + j;
        const int4 b0 = sB[kb][ts][subLane];
        const int4 b1 = sB[kb][ts][16 + subLane];
        const float dx = sDx[kb][ts][subLane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int8v c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = wmmaI8(a0[i], b0, c);
          c = wmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] = __builtin_fmaf(dx * static_cast<float>(c[l]),
                                          dw[i][l], acc[i][j][l]);
          }
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    syncBlock();
  }

  // Transpose 16 x 32 tiles through LDS for coalesced 128-byte stores!
  constexpr unsigned kOutStride = 32;
  float *tileScratch = reinterpret_cast<float *>(lds) + waveId * 16 * kOutStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tileScratch[subLane * kOutStride + 2 * l + halfId] = acc[i][j][l];
        tileScratch[subLane * kOutStride + 16 + 2 * l + halfId] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const unsigned r0 = rBlock + static_cast<unsigned>((waveRow * kWaveRowTiles + i) * 16);
      const unsigned t0 = tBlock + static_cast<unsigned>((waveTok * kWaveTokTiles + j) * 16);
      const int tokL = laneId >> 1;
      const int rowL = (laneId & 1) * 16;
      const unsigned tok = t0 + static_cast<unsigned>(tokL);
      const float4 *src = reinterpret_cast<const float4 *>(
          tileScratch + tokL * kOutStride + rowL);
      if constexpr (kHcDown) {
        _Float16 *yH = reinterpret_cast<_Float16 *>(yRaw);
        if (tok < batch && r0 + 32 <= m) {
          Half4 *dst = reinterpret_cast<Half4 *>(
              yH + static_cast<unsigned long>(tok) * m + r0 + rowL);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float4 v = src[q];
            float4 a = {hcScaledSilu(v.x), hcScaledSilu(v.y), hcScaledSilu(v.z),
                        hcScaledSilu(v.w)};
            dst[q] = __builtin_convertvector(a, Half4);
          }
        } else if (tok < batch) {
#pragma unroll
          for (int q = 0; q < 16; ++q) {
            const unsigned r = r0 + static_cast<unsigned>(rowL + q);
            if (r < m) {
              yH[static_cast<unsigned long>(tok) * m + r] =
                  static_cast<_Float16>(
                      hcScaledSilu(tileScratch[tokL * kOutStride + rowL + q]));
            }
          }
        }
      } else {
        float *y = reinterpret_cast<float *>(yRaw);
        if (tok < batch && r0 + 32 <= m) {
          float4 *dst = reinterpret_cast<float4 *>(
              y + static_cast<unsigned long>(tok) * m + r0 + rowL);
#pragma unroll
          for (int q = 0; q < 4; ++q) dst[q] = src[q];
        } else if (tok < batch) {
#pragma unroll
          for (int q = 0; q < 16; ++q) {
            const unsigned r = r0 + static_cast<unsigned>(rowL + q);
            if (r < m) {
              y[static_cast<unsigned long>(tok) * m + r] =
                  tileScratch[tokL * kOutStride + rowL + q];
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_w8a8_128x128(const unsigned char *w, const signed char *xBlocks, float *y,
                unsigned batch, unsigned m, unsigned k, unsigned gridX,
                unsigned gridY) {
  w8a8BlockedGemm<128, 128, 2, 4, 2, false>(w, xBlocks, y, batch, m, k, gridX,
                                            gridY);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_w8a8_64x128(const unsigned char *w, const signed char *xBlocks, float *y,
               unsigned batch, unsigned m, unsigned k, unsigned gridX,
               unsigned gridY) {
  w8a8BlockedGemm<64, 128, 4, 2, 4, false>(w, xBlocks, y, batch, m, k, gridX,
                                           gridY);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_w8a8_hc_down(const unsigned char *w, const signed char *xBlocks,
                _Float16 *y, unsigned batch, unsigned m, unsigned k,
                unsigned gridX, unsigned gridY) {
  w8a8BlockedGemm<64, 128, 4, 2, 4, true>(w, xBlocks, y, batch, m, k, gridX,
                                          gridY);
}

// ============================================================================
// Direct-Q8_0 FP16 WMMA Prefill Kernels (ZERO packQ8, flat FP16 activations)
// ============================================================================

DEVICE Float8 wmmaF16(Half16 a, Half16 b, Float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

DEVICE unsigned swapHalves(unsigned v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                      false);
}

DEVICE void codesToHalves(unsigned codes, Half2 magic, Half2 scale2, Half2 &lo,
                          Half2 &hi) {
  constexpr unsigned kHalfMagic = 0x64646464U;
  const unsigned p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const unsigned p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = (__builtin_bit_cast(Half2, p0) + magic) * scale2;
  hi = (__builtin_bit_cast(Half2, p1) + magic) * scale2;
}

DEVICE float siluF(float x) { return x * sigmoidF(x); }

DEVICE float clampF16(float x) {
  x = x > 65504.0f ? 65504.0f : x;
  return x < -65504.0f ? -65504.0f : x;
}

DEVICE float4 loadBF16x4(const unsigned short *p) {
  Half4 h = *reinterpret_cast<const Half4 *>(p);
  return float4{static_cast<float>(h.x), static_cast<float>(h.y),
                static_cast<float>(h.z), static_cast<float>(h.w)};
}

DEVICE void storeBF16x4(unsigned short *p, float4 v) {
  *reinterpret_cast<Half4 *>(p) = Half4{
      static_cast<_Float16>(clampF16(v.x)),
      static_cast<_Float16>(clampF16(v.y)),
      static_cast<_Float16>(clampF16(v.z)),
      static_cast<_Float16>(clampF16(v.w))};
}

// Convert FP32 [count] -> clamped FP16 [count] (10-bit mantissa = 8x higher precision than BF16!).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_f32_to_bf16(const float4 *src, uint2 *dst, unsigned totalFloat4) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
  if (idx < totalFloat4) {
    float4 v = src[idx];
    Half4 h = Half4{static_cast<_Float16>(clampF16(v.x)),
                    static_cast<_Float16>(clampF16(v.y)),
                    static_cast<_Float16>(clampF16(v.z)),
                    static_cast<_Float16>(clampF16(v.w))};
    dst[idx] = __builtin_bit_cast(uint2, h);
  }
}

// Convert FP16 [count] -> FP32 [count] (count multiple of 4).
extern "C" __attribute__((global, launch_bounds(256))) void
fn_bf16_to_f32(const uint2 *src, float4 *dst, unsigned totalFloat4) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
  if (idx < totalFloat4) {
    Half4 h = __builtin_bit_cast(Half4, src[idx]);
    dst[idx] = float4{static_cast<float>(h.x), static_cast<float>(h.y),
                      static_cast<float>(h.z), static_cast<float>(h.w)};
  }
}

// 1-block-per-token Clamped-FP16 Residual update (+ optional delta) + RMSNorm +
// flat padded FP16 norm (k=10240, stride=10304) + fused Inject [4] dot product!
// Grid = (n, 1, 1), threads = 320 (10 waves x 2 exact iters = 640 Half4s, <= 64 VGPRs!).
extern "C" __attribute__((global, launch_bounds(320))) void
fn_res_bf16_q8t(unsigned short *rawFP16, const float4 *deltaBase,
                const float *coeffIn, const float4 *gammaBase,
                const float4 *injectW, float *rmsOut, float *coeffOut,
                Half4 *normF16Dst, unsigned n) {
  constexpr int width = 640;
  constexpr unsigned normStride4 = 10304U / 4U;
  const unsigned t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (t >= n) return;

  unsigned short *res = rawFP16 + static_cast<unsigned long>(t) * 10240UL;
  const float4 *dPtr =
      deltaBase != nullptr ? (deltaBase + static_cast<unsigned long>(t) * width)
                           : nullptr;
  float gain[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    gain[s] = dPtr != nullptr ? (2.0f * sigmoidF(coeffIn[t * 4 + s] * 0.25f))
                              : 0.0f;
  }

  float4 v[4][2];
  float ss[4] = {};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = c * 320 + tid;
    float4 dv = dPtr != nullptr ? dPtr[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      unsigned short *rp = res + (s * width + i) * 4;
      float4 r = loadBF16x4(rp);
      if (dPtr != nullptr) {
        r.x = r.x + dv.x * gain[s];
        r.y = r.y + dv.y * gain[s];
        r.z = r.z + dv.z * gain[s];
        r.w = r.w + dv.w * gain[s];
        storeBF16x4(rp, r);
      }
      v[s][c] = r;
      float4 sq = r * r;
      ss[s] += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  if (gammaBase == nullptr) return;

  __attribute__((shared)) float partial[4][10];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float ws = waveSum(ss[s]);
    if (lane == 0) partial[s][wave] = ws;
  }
  syncBlock();

  Half4 *dstRow = normF16Dst + static_cast<unsigned long>(t) * normStride4;
  float injAcc[4] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) sum += partial[s][w];
    const float scale = 1.0f / __builtin_sqrtf(sum * (1.0f / 2560.0f) + 1e-6f);
    if (tid == 0) rmsOut[t * 4 + s] = scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = c * 320 + tid;
      const unsigned j = static_cast<unsigned>(s) * width + i;
      float4 nv = (v[s][c] * scale) * gammaBase[j];
      dstRow[j] = __builtin_convertvector(nv, Half4);
      if (injectW != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float4 iw = injectW[r * 2560U + j];
          injAcc[r] = __builtin_fmaf(nv.x, iw.x, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.y, iw.y, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.z, iw.z, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.w, iw.w, injAcc[r]);
        }
      }
    }
  }
  if (injectW != nullptr) {
    syncBlock();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float ws = waveSum(injAcc[r]);
      if (lane == 0) partial[r][wave] = ws;
    }
    syncBlock();
    if (tid < 4) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 10; ++w) total += partial[tid][w];
      coeffOut[t * 4 + tid] = total;
    }
  }
}

// 1-block-per-token MoE Combine (FP16-routed when halfParts!=0, FP32-routed when halfParts==0)
// + Clamped-FP16 Residual + RMSNorm + flat padded FP16 norm (stride=10304) + fused Inject [4]!
// Grid = (n, 1, 1), threads = 320 (10 waves x 2 exact iters = 640 Half4s!).
extern "C" __attribute__((global, launch_bounds(320))) void
fn_combine_moe_bf16_q8t(const void *partsRaw, const float *weights,
                        const float *gate, unsigned short *rawFP16,
                        const float *coeffIn, const float4 *gammaBase,
                        const float4 *injectW, float *rmsOut, float *coeffOut,
                        Half4 *normF16Dst, unsigned n, unsigned halfParts) {
  constexpr int width = 640;
  constexpr unsigned normStride4 = 10304U / 4U;
  const unsigned t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (t >= n) return;

  unsigned short *res = rawFP16 + static_cast<unsigned long>(t) * 10240UL;
  const float g = sigmoidF(gate[t]);
  float gain[4], ss[4] = {};
  float4 v[4][2];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    gain[s] = 2.0f * sigmoidF(coeffIn[4 * t + s] * 0.25f);
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = c * 320 + tid;
    float4 b;
    if (halfParts != 0U) {
      const Half4 *parts = reinterpret_cast<const Half4 *>(partsRaw) +
                           static_cast<unsigned long>(t) * 12 * width;
      const int src = (i & ~3) * 2 + (i & 3);
      float2 even = {0.0f, 0.0f}, odd = {0.0f, 0.0f};
#pragma unroll
      for (int k = 0; k < 10; ++k) {
        const float w = weights[32 * t + k];
        const auto p = reinterpret_cast<const Half2 *>(parts + k * width) + src;
        even = __builtin_elementwise_fma(__builtin_convertvector(p[0], float2),
                                         float2{w, w}, even);
        odd = __builtin_elementwise_fma(__builtin_convertvector(p[4], float2),
                                        float2{w, w}, odd);
      }
      const auto sh = reinterpret_cast<const float2 *>(parts + 10 * width) + src;
      even += g * sh[0];
      odd += g * sh[4];
      b = __builtin_shufflevector(even, odd, 0, 2, 1, 3);
    } else {
      const float4 *parts = reinterpret_cast<const float4 *>(partsRaw) +
                            static_cast<unsigned long>(t) * 11 * width;
      b = float4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int k = 0; k < 10; ++k) {
        const float w = weights[32 * t + k];
        const float4 pk = parts[k * width + i];
        b.x = b.x + pk.x * w;
        b.y = b.y + pk.y * w;
        b.z = b.z + pk.z * w;
        b.w = b.w + pk.w * w;
      }
      const float4 sh = parts[10 * width + i];
      b.x = b.x + sh.x * g;
      b.y = b.y + sh.y * g;
      b.z = b.z + sh.z * g;
      b.w = b.w + sh.w * g;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      unsigned short *rp = res + (s * width + i) * 4;
      float4 r = loadBF16x4(rp);
      r.x = r.x + b.x * gain[s];
      r.y = r.y + b.y * gain[s];
      r.z = r.z + b.z * gain[s];
      r.w = r.w + b.w * gain[s];
      storeBF16x4(rp, r);
      v[s][c] = r;
      float4 sq = r * r;
      ss[s] += (sq.x + sq.y) + (sq.z + sq.w);
    }
  }
  if (gammaBase == nullptr) return;

  __attribute__((shared)) float partial[4][10];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float ws = waveSum(ss[s]);
    if (lane == 0) partial[s][wave] = ws;
  }
  syncBlock();

  Half4 *dstRow = normF16Dst + static_cast<unsigned long>(t) * normStride4;
  float injAcc[4] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) sum += partial[s][w];
    const float scale = 1.0f / __builtin_sqrtf(sum * (1.0f / 2560.0f) + 1e-6f);
    if (tid == 0) rmsOut[t * 4 + s] = scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = c * 320 + tid;
      const unsigned j = static_cast<unsigned>(s) * width + i;
      float4 nv = (v[s][c] * scale) * gammaBase[j];
      dstRow[j] = __builtin_convertvector(nv, Half4);
      if (injectW != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float4 iw = injectW[r * 2560U + j];
          injAcc[r] = __builtin_fmaf(nv.x, iw.x, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.y, iw.y, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.z, iw.z, injAcc[r]);
          injAcc[r] = __builtin_fmaf(nv.w, iw.w, injAcc[r]);
        }
      }
    }
  }
  if (injectW != nullptr) {
    syncBlock();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float ws = waveSum(injAcc[r]);
      if (lane == 0) partial[r][wave] = ws;
    }
    syncBlock();
    if (tid < 4) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 10; ++w) total += partial[tid][w];
      coeffOut[t * 4 + tid] = total;
    }
  }
}

// Flat FP32 -> FP16 narrowing with optional padded row stride to avoid L1/L2
// 4096-byte set conflicts (e.g. k=6144 -> stride=6208 halves).
// Grid = ((n * (k / 4) + 255) / 256, 1, 1), threads = 256.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_narrow_f16(const float4 *src, Half4 *dst, unsigned n, unsigned k,
              unsigned dstStride) {
  const unsigned idx =
      __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
  const unsigned k4 = k >> 2;
  if (idx >= n * k4) return;
  const unsigned row = idx / k4;
  const unsigned col4 = idx - row * k4;
  dst[static_cast<unsigned long>(row) * (dstStride >> 2) + col4] =
      __builtin_convertvector(src[idx], Half4);
}

// Fused GDN Head RMSNorm (eps=128e-6) + sigmoid(gate) -> FP16 [n][dstStride].
// Grid = (48, n, 1), threads = 32.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_gdn_head_f16(const float4 *x, const float4 *gate, const float4 *weight,
                Half4 *dst, unsigned dstStride) {
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const unsigned t = __builtin_amdgcn_workgroup_id_y();
  const int lane = __builtin_amdgcn_workitem_id_x();
  const unsigned long srcIdx =
      (static_cast<unsigned long>(t) * 48 + h) * 32 + lane;
  const unsigned long dstIdx =
      static_cast<unsigned long>(t) * (dstStride >> 2) + h * 32 + lane;
  const float4 v = x[srcIdx];
  const float4 g = gate[srcIdx];
  const float4 w = weight[lane];
  float4 sq = v * v;
  float total = waveSum((sq.x + sq.y) + (sq.z + sq.w));
  float inv = 1.0f / __builtin_sqrtf(total * (1.0f / 128.0f) + 128e-6f);
  float4 act = {sigmoidF(g.x), sigmoidF(g.y), sigmoidF(g.z), sigmoidF(g.w)};
  float4 res = ((v * inv) * w) * act;
  dst[dstIdx] = __builtin_convertvector(res, Half4);
}

// Fast FP32 alpha & beta dual GEMM (48x2560 each) for GDN prefill.
// Each block handles 16 tokens x 8 output rows (4 waves = 4 tokens/wave x 8 rows).
// Grid = (12, (n + 15) / 16, 1), threads = 128 (bx < 6: alpha, bx >= 6: beta).
extern "C" __attribute__((global, launch_bounds(128))) void
fn_f32_ab_prefill(const float4 *x, const float4 *wa, const float4 *wb,
                  float *ya, float *yb, unsigned n) {
  const unsigned bx = __builtin_amdgcn_workgroup_id_x();
  const unsigned by = __builtin_amdgcn_workgroup_id_y();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const bool isB = bx >= 6U;
  const unsigned r0 = (isB ? (bx - 6U) : bx) * 8U;
  const float4 *wBase = (isB ? wb : wa) + static_cast<unsigned long>(r0) * 640;
  float *yBase = isB ? yb : ya;

  const unsigned tBase = by * 16U + static_cast<unsigned>(wave) * 4U;
  const float4 *xPtr[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned t = tBase + static_cast<unsigned>(j);
    xPtr[j] = t < n ? (x + static_cast<unsigned long>(t) * 640) : nullptr;
  }

  float acc[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[j][r] = 0.0f;

  for (int k = lane; k < 640; k += 32) {
    float4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xv[j] = xPtr[j] ? xPtr[j][k] : float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float4 wv = wBase[r * 640 + k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[j][r] = __builtin_fmaf(xv[j].x, wv.x, acc[j][r]);
        acc[j][r] = __builtin_fmaf(xv[j].y, wv.y, acc[j][r]);
        acc[j][r] = __builtin_fmaf(xv[j].z, wv.z, acc[j][r]);
        acc[j][r] = __builtin_fmaf(xv[j].w, wv.w, acc[j][r]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned t = tBase + static_cast<unsigned>(j);
    if (t >= n) continue;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float sum = waveSum(acc[j][r]);
      if (lane == 0) yBase[static_cast<unsigned long>(t) * 48 + r0 + r] = sum;
    }
  }
}

// Direct-Q8_0 FP16 WMMA Blocked GEMM:
//   w: raw GGML Q8_0 [m][k/32 * 34] (ZERO packQ8!)
//   x: flat FP16 [batch][k]
//   y: FP32 [batch][m] (or raw boundary buffer when kSsmConv == true)
template <int BM, int BN, int BK, int WM, int WN, bool kRegisterWeights,
          bool kSsmConv, bool kHcMix = false, bool kHcDown = false>
DEVICE void f16Q8BlockedGemm(const unsigned char *w, const _Float16 *x,
                             float *y, unsigned batch, unsigned m, unsigned k,
                             unsigned xStride, unsigned gridX, unsigned gridY,
                             const float *convW = nullptr,
                             float *convOut = nullptr,
                             const unsigned short *rawFP16 = nullptr,
                             const float *rms = nullptr,
                             const float *gamma = nullptr) {
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  constexpr unsigned kOutStride = 36;
  constexpr unsigned kOutTokens = kSsmConv ? 32 : 16;
  constexpr unsigned kOutGroups = kOutTokens / 16;
  constexpr int kLdsChunks = BK * ((kRegisterWeights ? 0 : BM) + BN) * 4;
  constexpr int kTransChunks = 8 * kOutTokens * kOutStride * 4 / 16;
  constexpr int kLdsStorage =
      kLdsChunks < kTransChunks ? kTransChunks : kLdsChunks;
  __attribute__((shared, aligned(16))) uint4 sLds[kLdsStorage];

  auto *sA = reinterpret_cast<uint4 (*)[BM][4]>(sLds);
  auto *sB = reinterpret_cast<uint4 (*)[BN][4]>(
      sLds + (kRegisterWeights ? 0 : BK * BM * 4));
  auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int numKb = static_cast<int>(k >> 5);
  const int mI = static_cast<int>(m);
  const int tid = static_cast<int>(__builtin_amdgcn_workitem_id_x());
  const int waveId = tid >> 5;
  const int laneId = tid & 31;
  const int subLane = laneId & 15;
  const int halfId = laneId >> 4;
  const int waveRow = waveId / WN;
  const int waveTok = waveId % WN;

  const RasterTile tile =
      groupedRasterTile<BN>(rasterGroupTokens(batch, m, k), gridX, gridY);
  const unsigned rBlock = tile.rowTile * BM;
  const unsigned tBlock = tile.tokenTile * BN;

  const unsigned long rowBytes = static_cast<unsigned long>(numKb) * 34UL;
  const unsigned char *aPtr[kAPer];
  bool aLive[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = p * 256 + tid;
    const int r = static_cast<int>(rBlock) + (kRegisterWeights ? tid : idx / BK);
    aLive[p] = idx < kAUnits && r < mI;
    const int wRow = kHcMix ? ((r & 3) * (mI >> 2) + (r >> 2)) : r;
    const int rc = aLive[p] ? wRow : (mI - 1);
    aPtr[p] = w + static_cast<unsigned long>(rc) * rowBytes;
  }

  const _Float16 *bPtr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = p * 256 + tid;
    const unsigned t = tBlock + static_cast<unsigned>(idx / BK);
    bPtr[p] = (idx < kBUnits && t < batch)
                  ? (x + static_cast<unsigned long>(t) * xStride)
                  : nullptr;
  }

  uint4 aCodes[kAPer][2];
  unsigned aD[kAPer];
  uint4 bData[kBPer][4];

  auto fetchStage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (kRegisterWeights ? p : ((p * 256 + tid) % BK));
      const bool live = aLive[p] && kb < numKb;
      const unsigned char *blk =
          aPtr[p] + static_cast<unsigned long>(live ? kb : (numKb - 1)) * 34UL;
      aD[p] = live ? *reinterpret_cast<const unsigned short *>(blk) : 0U;
      __builtin_memcpy(&aCodes[p][0], blk + 2, 16);
      __builtin_memcpy(&aCodes[p][1], blk + 18, 16);
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + ((p * 256 + tid) % BK);
      if (bPtr[p] != nullptr && kb < numKb) {
        const uint4 *src = reinterpret_cast<const uint4 *>(bPtr[p] + kb * 32);
#pragma unroll
        for (int c = 0; c < 4; ++c) bData[p][c] = src[c];
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) bData[p][c] = uint4{0U, 0U, 0U, 0U};
      }
    }
  };

  const Half2 magic = {static_cast<_Float16>(-1152.0f),
                       static_cast<_Float16>(-1152.0f)};
  Half16 ownALo[kRegisterWeights ? BK : 1];
  Half16 ownAHi[kRegisterWeights ? BK : 1];

  auto commitStage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = p * 256 + tid;
      if (idx >= kAUnits) break;
      const int row = idx / BK;
      const int kk = idx % BK;
      const unsigned words[8] = {aCodes[p][0].x, aCodes[p][0].y, aCodes[p][0].z,
                                 aCodes[p][0].w, aCodes[p][1].x, aCodes[p][1].y,
                                 aCodes[p][1].z, aCodes[p][1].w};
      const _Float16 dh =
          __builtin_bit_cast(_Float16, static_cast<unsigned short>(aD[p]));
      const Half2 scale2 = {dh, dh};
      Half2 h[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        codesToHalves(words[i] ^ 0x80808080U, magic, scale2, h[2 * i],
                      h[2 * i + 1]);
      }
      if constexpr (kRegisterWeights) {
        __builtin_memcpy(&ownALo[p], &h[0], 32);
        __builtin_memcpy(&ownAHi[p], &h[8], 32);
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          sA[kk][row][swizzle(row, c)] = v;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = p * 256 + tid;
      if (idx >= kBUnits) break;
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        sB[kk][t][swizzle(t, c)] = bData[p][c];
      }
    }
  };

  Float8 acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j)
      acc[i][j] = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  fetchStage(0);
  for (int kb0 = 0; kb0 < numKb; kb0 += BK) {
    commitStage();
    syncBlock();
    if (kb0 + BK < numKb) fetchStage(kb0 + BK);
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      Half16 aLo[kWaveRowTiles], aHi[kWaveRowTiles];
      if constexpr (kRegisterWeights) {
        const uint8v ownLo = __builtin_bit_cast(uint8v, ownALo[kb]);
        const uint8v ownHi = __builtin_bit_cast(uint8v, ownAHi[kb]);
        uint8v peerLo, peerHi;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          peerLo[q] = swapHalves(ownLo[q]);
          peerHi[q] = swapHalves(ownHi[q]);
        }
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          aLo[i] = __builtin_bit_cast(Half16, halfId == i ? ownLo : peerLo);
          aHi[i] = __builtin_bit_cast(Half16, halfId == i ? ownHi : peerHi);
        }
      } else {
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          const int row = (waveRow * kWaveRowTiles + i) * 16 + subLane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) c[q] = sA[kb][row][swizzle(row, q)];
          __builtin_memcpy(&aLo[i], &c[0], 32);
          __builtin_memcpy(&aHi[i], &c[2], 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (waveTok * kWaveTokTiles + j) * 16 + subLane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) c[q] = sB[kb][t][swizzle(t, q)];
        Half16 bLo, bHi;
        __builtin_memcpy(&bLo, &c[0], 32);
        __builtin_memcpy(&bHi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = wmmaF16(aLo[i], bLo, acc[i][j]);
          acc[i][j] = wmmaF16(aHi[i], bHi, acc[i][j]);
        }
      }
    }
    syncBlock();
  }

  // Coalesced 128-byte epilogue via LDS transpose.
  float *tileScratch =
      reinterpret_cast<float *>(sLds) + waveId * kOutTokens * kOutStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutGroups) {
#pragma unroll
      for (unsigned grp = 0; grp < kOutGroups; ++grp) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          tileScratch[(subLane + grp * 16) * kOutStride + 2 * l + halfId] =
              acc[i][j + grp][l];
          tileScratch[(subLane + grp * 16) * kOutStride + 16 + 2 * l + halfId] =
              acc[i + 1][j + grp][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const unsigned r0 =
          rBlock + static_cast<unsigned>((waveRow * kWaveRowTiles + i) * 16);
      const unsigned t0 =
          tBlock + static_cast<unsigned>((waveTok * kWaveTokTiles + j) * 16);
      if constexpr (kSsmConv) {
#pragma unroll
        for (unsigned grp = 0; grp < kOutGroups; ++grp) {
          const int tokL = (laneId >> 1) + static_cast<int>(grp * 16);
          const int rowL = (laneId & 1) * 16;
          const unsigned tok = t0 + static_cast<unsigned>(tokL);
          const float4 *src = reinterpret_cast<const float4 *>(
              tileScratch + tokL * kOutStride + rowL);
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + static_cast<unsigned>(rowL + v * 4);
              const float4 cur = src[v];
              if (tokL < 3 || tokL >= static_cast<int>(kOutTokens - 3) ||
                  tok + 3 >= batch) {
                *reinterpret_cast<float4 *>(
                    y + static_cast<unsigned long>(tok) * m + row) = cur;
              }
              if (tokL >= 3) {
                const float4 x0 = *reinterpret_cast<const float4 *>(
                    tileScratch + (tokL - 3) * kOutStride + rowL + v * 4);
                const float4 x1 = *reinterpret_cast<const float4 *>(
                    tileScratch + (tokL - 2) * kOutStride + rowL + v * 4);
                const float4 x2 = *reinterpret_cast<const float4 *>(
                    tileScratch + (tokL - 1) * kOutStride + rowL + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4 *>(convW + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4 *>(convW + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4 *>(convW + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4 *>(convW + (row + 3) * 4);
                float4 cv = {
                    siluF(cur.x * w0.w + x0.x * w0.x + x1.x * w0.y + x2.x * w0.z),
                    siluF(cur.y * w1.w + x0.y * w1.x + x1.y * w1.y + x2.y * w1.z),
                    siluF(cur.z * w2.w + x0.z * w2.x + x1.z * w2.y + x2.z * w2.z),
                    siluF(cur.w * w3.w + x0.w * w3.x + x1.w * w3.y + x2.w * w3.z)};
                *reinterpret_cast<float4 *>(
                    convOut + static_cast<unsigned long>(tok) * m + row) = cv;
              }
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      } else if constexpr (kHcMix) {
        // r0 is in interleaved [0, 10240) space -> hidden channel h0 = r0 / 4.
        // Each wave owns 8 consecutive hidden channels (32 interleaved rows) x 16 tokens.
        const int tokL = laneId >> 1;
        const int blk4 = laneId & 1;
        const unsigned tok = t0 + static_cast<unsigned>(tokL);
        if (tok < batch) {
          const unsigned h = (r0 >> 2) + static_cast<unsigned>(blk4 * 4);
          const unsigned long rawOff = static_cast<unsigned long>(tok) * 10240UL;
          const float *gRow = tileScratch + tokL * kOutStride + blk4 * 16;
          float4 mix4 = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (unsigned s = 0; s < 4; ++s) {
            const float sc = rms[tok * 4U + s];
            const float4 rv = loadBF16x4(rawFP16 + rawOff + s * 2560U + h);
            const float4 gv =
                *reinterpret_cast<const float4 *>(gamma + s * 2560U + h);
            const float4 nv = (rv * sc) * gv;
            mix4.x = __builtin_fmaf(nv.x, sigmoidF(gRow[0 + s]) * 0.25f, mix4.x);
            mix4.y = __builtin_fmaf(nv.y, sigmoidF(gRow[4 + s]) * 0.25f, mix4.y);
            mix4.z = __builtin_fmaf(nv.z, sigmoidF(gRow[8 + s]) * 0.25f, mix4.z);
            mix4.w = __builtin_fmaf(nv.w, sigmoidF(gRow[12 + s]) * 0.25f, mix4.w);
          }
          *reinterpret_cast<float4 *>(
              y + static_cast<unsigned long>(tok) * 2560UL + h) = mix4;
        }
        __builtin_amdgcn_wave_barrier();
      } else if constexpr (kHcDown) {
        const int tokL = laneId >> 1;
        const int rowL = (laneId & 1) * 16;
        const unsigned tok = t0 + static_cast<unsigned>(tokL);
        if (tok < batch && r0 + static_cast<unsigned>(rowL) < m) {
          const float4 *src = reinterpret_cast<const float4 *>(
              tileScratch + tokL * kOutStride + rowL);
          Half4 *dst = reinterpret_cast<Half4 *>(
              reinterpret_cast<_Float16 *>(y) +
              static_cast<unsigned long>(tok) * m + r0 + rowL);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float4 sv = src[q];
            float4 act = {siluF(sv.x * 0.25f), siluF(sv.y * 0.25f),
                          siluF(sv.z * 0.25f), siluF(sv.w * 0.25f)};
            dst[q] = __builtin_convertvector(act, Half4);
          }
        }
        __builtin_amdgcn_wave_barrier();
      } else {
        const int tokL = laneId >> 1;
        const int rowL = (laneId & 1) * 16;
        const unsigned tok = t0 + static_cast<unsigned>(tokL);
        const float4 *src = reinterpret_cast<const float4 *>(
            tileScratch + tokL * kOutStride + rowL);
        if (tok < batch && r0 + 32 <= m) {
          float4 *dst = reinterpret_cast<float4 *>(
              y + static_cast<unsigned long>(tok) * m + r0 + rowL);
#pragma unroll
          for (int q = 0; q < 4; ++q) dst[q] = src[q];
        } else if (tok < batch) {
#pragma unroll
          for (int q = 0; q < 16; ++q) {
            const unsigned r = r0 + static_cast<unsigned>(rowL + q);
            if (r < m) {
              y[static_cast<unsigned long>(tok) * m + r] =
                  tileScratch[tokL * kOutStride + rowL + q];
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_f16_q8_256x128(const unsigned char *w, const _Float16 *x, float *y,
                  unsigned batch, unsigned m, unsigned k, unsigned xStride,
                  unsigned gridX, unsigned gridY) {
  f16Q8BlockedGemm<256, 128, 2, 8, 1, true, false>(w, x, y, batch, m, k,
                                                   xStride, gridX, gridY);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_f16_q8_128x128(const unsigned char *w, const _Float16 *x, float *y,
                  unsigned batch, unsigned m, unsigned k, unsigned xStride,
                  unsigned gridX, unsigned gridY) {
  f16Q8BlockedGemm<128, 128, 2, 4, 2, false, false>(w, x, y, batch, m, k,
                                                    xStride, gridX, gridY);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_f16_q8_qkv_conv(const unsigned char *w, const _Float16 *x, float *rawOut,
                   const float *convW, float *convOut, unsigned batch,
                   unsigned xStride, unsigned gridX, unsigned gridY) {
  f16Q8BlockedGemm<256, 128, 2, 8, 1, true, true, false>(
      w, x, rawOut, batch, 10240U, 2560U, xStride, gridX, gridY, convW, convOut);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_hc_up_bf16(const unsigned char *w, const _Float16 *lowF16,
              const unsigned short *rawFP16, const float *rms,
              const float *gamma, float *mixedOut, unsigned batch,
              unsigned gridX, unsigned gridY) {
  f16Q8BlockedGemm<256, 128, 2, 8, 1, true, false, true>(
      w, lowF16, mixedOut, batch, 10240U, 320U, 320U, gridX, gridY, nullptr,
      nullptr, rawFP16, rms, gamma);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_f16_q8_hc_down(const unsigned char *w, const _Float16 *xF16, _Float16 *lowF16,
                  unsigned batch, unsigned gridX, unsigned gridY) {
  f16Q8BlockedGemm<256, 128, 2, 8, 1, true, false, false, true>(
      w, xF16, reinterpret_cast<float *>(lowF16), batch, 320U, 10240U, 10304U,
      gridX, gridY);
}

// Finish the 3 boundary rows at the start of every 32-token tile + save final
// 3 raw rows into history[0..2].
// Grid = (80, (n + 31) / 32, 1), threads = 32 (1 wave = 128-wide head).
extern "C" __attribute__((global, launch_bounds(32))) void
fn_conv_boundary32(const float4 *rawOut, const float *convW, float4 *history,
                   float4 *convOut, unsigned reset, unsigned n) {
  const unsigned h = __builtin_amdgcn_workgroup_id_x();
  const unsigned tile = __builtin_amdgcn_workgroup_id_y();
  const unsigned lane = __builtin_amdgcn_workitem_id_x();
  const unsigned ch4 = h * 32U + lane; // float4 channel index in [0, 2560)
  const unsigned tStart = tile * 32U;

  float4 u0, u1, u2;
  if (tile == 0) {
    if (reset != 0) {
      u0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
      u1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
      u2 = float4{0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      u0 = history[ch4];
      u1 = history[2560U + ch4];
      u2 = history[5120U + ch4];
    }
  } else {
    u0 = rawOut[static_cast<unsigned long>(tStart - 3U) * 2560U + ch4];
    u1 = rawOut[static_cast<unsigned long>(tStart - 2U) * 2560U + ch4];
    u2 = rawOut[static_cast<unsigned long>(tStart - 1U) * 2560U + ch4];
  }

  const unsigned row = ch4 * 4U;
  const float4 w0 = *reinterpret_cast<const float4 *>(convW + (row + 0) * 4);
  const float4 w1 = *reinterpret_cast<const float4 *>(convW + (row + 1) * 4);
  const float4 w2 = *reinterpret_cast<const float4 *>(convW + (row + 2) * 4);
  const float4 w3 = *reinterpret_cast<const float4 *>(convW + (row + 3) * 4);

#pragma unroll
  for (unsigned dt = 0; dt < 3; ++dt) {
    const unsigned t = tStart + dt;
    if (t >= n) break;
    const float4 v = rawOut[static_cast<unsigned long>(t) * 2560U + ch4];
    float4 cv = {
        siluF(v.x * w0.w + u0.x * w0.x + u1.x * w0.y + u2.x * w0.z),
        siluF(v.y * w1.w + u0.y * w1.x + u1.y * w1.y + u2.y * w1.z),
        siluF(v.z * w2.w + u0.z * w2.x + u1.z * w2.y + u2.z * w2.z),
        siluF(v.w * w3.w + u0.w * w3.x + u1.w * w3.y + u2.w * w3.z)};
    convOut[static_cast<unsigned long>(t) * 2560U + ch4] = cv;
    u0 = u1;
    u1 = u2;
    u2 = v;
  }
}

// ============================================================================
// Fused GDN Prefill Kernel (gates + Q/K L2-norm + 3-window prefetch recurrence
// + Head RMSNorm + sigmoid(z) -> padded FP16 [n][outStride] for w.Out!)
// Grid = (48, 1, 1), threads = 256 (8 waves = 1 block per value head).
// ============================================================================

DEVICE float softplusF(float x) {
  float ax = __builtin_fabsf(x);
  float e = __builtin_elementwise_exp2(-1.4426950408889634f * ax);
  float ln = __builtin_elementwise_log2(1.0f + e) * 0.6931471805599453f;
  float corr = e < 2.44140625e-4f ? e : ln;
  return (x > 0.0f ? x : 0.0f) + corr;
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_gdn_prefill_f16(const float *convOut, const float *alpha, const float *beta,
                   const float *a, const float *dt, const float *z,
                   const float4 *normW, float *state, Half4 *outHalf,
                   const float4 *rawOut, float4 *history,
                   unsigned outStride, unsigned reset, unsigned n) {
  constexpr int kRows = 2;
  constexpr int kWaves = 8;
  constexpr int d = 128;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = 8;
  constexpr int kLanesPerRow = 4;
  constexpr int kRowsPerWave = 16;
  constexpr int kW = 4;
  constexpr int kAhead = 3;
  constexpr int kChannels = 10240;

  const int h = static_cast<int>(__builtin_amdgcn_workgroup_id_x());
  const int tid = static_cast<int>(__builtin_amdgcn_workitem_id_x());
  // Save final 3 raw QKV rows into history[0..2] AFTER fn_conv_boundary32 has finished
  // reading the previous batch's history (eliminates tile==0 vs lastTile data race!).
  if (h < 10 && rawOut != nullptr && history != nullptr && n >= 3U) {
    const unsigned ch4 = static_cast<unsigned>(h) * 256U + static_cast<unsigned>(tid);
    history[ch4] = rawOut[static_cast<unsigned long>(n - 3U) * 2560U + ch4];
    history[2560U + ch4] = rawOut[static_cast<unsigned long>(n - 2U) * 2560U + ch4];
    history[5120U + ch4] = rawOut[static_cast<unsigned long>(n - 1U) * 2560U + ch4];
  }
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane & 3;
  const int rowGroup = lane >> 2;
  const int kh = h & 15;
  const int vec0 = segment * kVec;
  const int last = static_cast<int>(n) - 1;
  const int nWindows = (static_cast<int>(n) + kW - 1) / kW;

  auto rowLocal = [&](int rr) {
    return wave * kRowsPerWave + rr * 8 + rowGroup;
  };

  __attribute__((shared, aligned(16))) float4 sQk[2][2][kW][32];
  __attribute__((shared, aligned(16))) float4 sV[2][kW][32];
  __attribute__((shared)) float sMisc[2][kW][5];
  __attribute__((shared, aligned(16))) float sO[2][kW][d];
  __attribute__((shared, aligned(16))) float4 sZ[3][kW][32];

  float4 s[kRows][kVec];
  if (reset != 0) {
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr)
#pragma unroll
      for (int i = 0; i < kVec; ++i) s[rr][i] = float4{0.0f, 0.0f, 0.0f, 0.0f};
  } else {
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
      const float4 *state4 = reinterpret_cast<const float4 *>(
          state + (static_cast<unsigned long>(h) * d + rowLocal(rr)) * d);
#pragma unroll
      for (int i = 0; i < kVec; ++i) s[rr][i] = state4[vec0 + i];
    }
  }

  const bool qkWave = wave < kW;
  const int loadTok = wave & 3;
  const float *src0 =
      convOut + (qkWave ? kh * d : (32 + h) * d) + lane * 4;
  const float *src1 = qkWave ? (src0 + 16 * d) : (z + h * d + lane * 4);
  const unsigned long stride1 = qkWave ? kChannels : 6144UL;
  const float *gateSrc = (lane & 1) == 0 ? (alpha + h) : (beta + h);
  const float aH = a[h];
  const float dtH = dt[h];
  const int qkSlot = ((lane & 7) * kLanesPerRow) + (lane >> 3);

  struct Window {
    float4 x0;
    float4 x1;
    float gate;
  };
  Window r0, r1, r2;

  auto loadWindow = [&](int w, Window &r) {
    int ti = w * kW + loadTok;
    if (ti > last) ti = last;
    const unsigned long t = static_cast<unsigned long>(ti);
    r.x0 = *reinterpret_cast<const float4 *>(src0 + t * kChannels);
    r.x1 = *reinterpret_cast<const float4 *>(src1 + t * stride1);
    r.gate = gateSrc[t * 48UL];
  };

  auto commitWindow = [&](const Window &r, int lds, int zslot) {
    if (qkWave) {
      const float4 q4 = r.x0;
      const float4 k4 = r.x1;
      sQk[lds][0][loadTok][qkSlot] = q4;
      sQk[lds][1][loadTok][qkSlot] = k4;
      float4 qq = q4 * q4;
      float4 kk = k4 * k4;
      float4 kq4 = k4 * q4;
      float qs = waveSum((qq.x + qq.y) + (qq.z + qq.w));
      float ks = waveSum((kk.x + kk.y) + (kk.z + kk.w));
      float kq = waveSum((kq4.x + kq4.y) + (kq4.z + kq4.w));
      if (lane == 0) {
        sMisc[lds][loadTok][0] = 1.0f / __builtin_sqrtf(ks + 1e-6f);
        sMisc[lds][loadTok][1] =
            (1.0f / __builtin_sqrtf(qs + 1e-6f)) * 0.08838834764831845f;
        sMisc[lds][loadTok][2] = kq;
      }
    } else {
      sV[lds][loadTok][lane] = r.x0;
      sZ[zslot][loadTok][lane] = r.x1;
      if (lane == 0) {
        sMisc[lds][loadTok][3] = __builtin_elementwise_exp2(
            1.4426950408889634f * aH * softplusF(r.gate + dtH));
      } else if (lane == 1) {
        sMisc[lds][loadTok][4] = sigmoidF(r.gate);
      }
    }
  };

  const int epilogueGroup = wave >> 2;
  const float4 nw4 = normW[lane];
  const unsigned long outStride4 = static_cast<unsigned long>(outStride >> 2);

  auto epilogue = [&](int w, int zslot) {
    const int t = w * kW + loadTok;
    if (t >= static_cast<int>(n)) return;
    const float4 v4 = reinterpret_cast<const float4 *>(sO[w & 1][loadTok])[lane];
    const float4 z4 = sZ[zslot][loadTok][lane];
    float4 sq = v4 * v4;
    float total = waveSum((sq.x + sq.y) + (sq.z + sq.w));
    float inv = 1.0f / __builtin_sqrtf(total * (1.0f / 128.0f) + 1e-6f);
    float4 act = {sigmoidF(z4.x), sigmoidF(z4.y), sigmoidF(z4.z), sigmoidF(z4.w)};
    float4 res = ((v4 * inv) * nw4) * act;
    outHalf[static_cast<unsigned long>(t) * outStride4 + h * 32 + lane] =
        __builtin_convertvector(res, Half4);
  };

  // LDS-only barrier: keeps global prefetches for windows w+1..w+3 in flight!
  auto ldsBarrier = []() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  loadWindow(0, r0);
  loadWindow(1, r1);
  loadWindow(2, r2);
  commitWindow(r0, 0, 0);
  ldsBarrier();

  auto runWindow = [&](int w, int kSlot, Window &cur, const Window &next) {
    if (w >= nWindows) return;
    const int lds = w & 1;
    loadWindow(w + kAhead, cur);
    const int tEnd = (static_cast<int>(n) - w * kW) < kW
                         ? (static_cast<int>(n) - w * kW)
                         : kW;
    for (int tl = 0; tl < tEnd; ++tl) {
      const float4 *q4 = sQk[lds][0][tl];
      const float4 *k4 = sQk[lds][1][tl];
      const float decay = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(
                     __builtin_bit_cast(int, sMisc[lds][tl][3])));
      float u[kRows], p[kRows];
      float4 kc[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[i * kLanesPerRow + segment];
        kc[i] = k4[i * kLanesPerRow + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i] = s[rr][i] * decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float invK = sMisc[lds][tl][0];
      const float qScale = sMisc[lds][tl][1];
      const float kq = sMisc[lds][tl][2];
      const float betaVal = sMisc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        u[rr] += xorLaneF(u[rr], 2);
        u[rr] += xorLaneF(u[rr], 1);
        p[rr] += xorLaneF(p[rr], 2);
        p[rr] += xorLaneF(p[rr], 1);
        const int row = rowLocal(rr);
        const float v = reinterpret_cast<const float *>(sV[lds][tl])[row];
        const float delta = __builtin_fmaf(-u[rr], invK, v) * betaVal;
        const float update = delta * invK;
        sO[lds][tl][row] = __builtin_fmaf(kq, update, p[rr]) * qScale;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
      }
    }
    if (w + 1 < nWindows) {
      commitWindow(next, lds ^ 1, (kSlot + 1) % 3);
    }
    ldsBarrier();
    if (epilogueGroup == lds) {
      epilogue(w, kSlot);
    }
  };

  for (int w = 0; w < nWindows; w += kAhead) {
    runWindow(w, 0, r0, r1);
    runWindow(w + 1, 1, r1, r2);
    runWindow(w + 2, 2, r2, r0);
  }

#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    float4 *state4 = reinterpret_cast<float4 *>(
        state + (static_cast<unsigned long>(h) * d + rowLocal(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) state4[vec0 + i] = s[rr][i];
  }
}

// Compact 128-token MoE job generator (replaces fn_jobs64 when paired pair+down
// run with BN=128, eliminating ~30% wasted grid blocks and odd-job skips!).
// Grid = (513, 1, 1), threads = 32.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_jobs128(int *counts, int *jobsRaw, unsigned pitch) {
  const unsigned e = __builtin_amdgcn_workgroup_id_x();
  const unsigned lane = __builtin_amdgcn_workitem_id_x();
  const unsigned count = static_cast<unsigned>(counts[e]);
  const unsigned tiles = (count + 127U) >> 7;
  unsigned base = 0;
  if (lane == 0 && tiles > 0) {
    base = static_cast<unsigned>(__hip_atomic_fetch_add(
        &counts[513], static_cast<int>(tiles), __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT));
  }
  const unsigned start = static_cast<unsigned>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(base)));
  const unsigned row = e * pitch;
  for (unsigned i = lane; i < tiles; i += 32U) {
    const unsigned id = start + i;
    const unsigned off = i << 7;
    jobsRaw[id * 2] = static_cast<int>(row + off);
    jobsRaw[id * 2 + 1] = static_cast<int>(count - off);
  }
}

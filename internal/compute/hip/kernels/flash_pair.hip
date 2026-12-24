// Adapted from Gufo v0.43.0 (b4ffa663), qwen4exp_engine/rocm/
// kernels_gemm.hip.cpp (RoutedPairF16Kernel, RoutedDownF16Kernel),
// kernels.hip.cpp (HcCombineMoeF16Kernel)
// and kernels_common.hip.hpp.
// Copyright (c) 2026 gufo contributors. MIT, see
// ../../../model/qwen4/GUFO-LICENSE.
//
// Flash Next, gfx1151. Use Clang builtins so the LLVM-only installation
// can build this kernel without HIP headers or device libraries.
#define DEVICE __attribute__((device, always_inline)) inline
using int2 = int __attribute__((ext_vector_type(2)));
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
DEVICE void syncBlock() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  asm volatile("" ::: "memory");
}
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
constexpr unsigned kHalfMagic = 0x64646464U;
DEVICE v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
DEVICE unsigned SwapHalves(unsigned v) {
  unsigned old;
  asm("" : "=v"(old));
  return static_cast<unsigned>(
      __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}
DEVICE void CodesToHalves(unsigned codes, Half2 magic, Half2 scale2,
                          Half2 bias2, Half2 &lo, Half2 &hi) {
  const unsigned p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01060004U);
  const unsigned p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070105U);
  lo = __builtin_elementwise_fma(__builtin_bit_cast(Half2, p0) + magic, scale2,
                                 bias2);
  hi = __builtin_elementwise_fma(__builtin_bit_cast(Half2, p1) + magic, scale2,
                                 bias2);
}
DEVICE unsigned SpreadHighBits(unsigned bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return ((bits * 0x00204081U) & 0x01010101U) << 4U;
}
// Flipping the sign bit maps each signed Q8 code to q + 128. The high
// byte 0x64 adds 1024 exactly, so subtract 1152 before applying the scale.
// Match the 0,2,1,3 lane order of the packed SwiGLU input.
DEVICE v16h q8Values(const unsigned char *p, _Float16 scale) {
  uint4 bytes;
  __builtin_memcpy(&bytes, p, 16);
  Half2 v[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned codes = bytes[i] ^ 0x80808080U;
    unsigned p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01060004U);
    unsigned p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070105U);
    v[2 * i] = (__builtin_bit_cast(Half2, p0) - Half2{1152, 1152}) * scale;
    v[2 * i + 1] = (__builtin_bit_cast(Half2, p1) - Half2{1152, 1152}) * scale;
  }
  v16h result;
  __builtin_memcpy(&result, v, 32);
  return result;
}

namespace gate_up {
constexpr int BN = 128;
constexpr int BK = 2; // K32 blocks per stage: one nibble group
constexpr int kTokTiles = BN / 16;
constexpr int kRows = 64; // output rows (gate/up pairs) per block
// Two 16 KiB panels alternate. XOR the token with its K8 fragment
// to spread a wave's stores across banks without padding either panel.
constexpr int kActStride = BN;
constexpr int kPanelChunks = BK * 4 * kActStride;
constexpr int kActBytes = 2 * kPanelChunks * sizeof(uint4);
constexpr int kPairStride = kRows + 8;
constexpr int kEpilogueBytes = BN * kPairStride * 2;
constexpr int kLdsBytes =
    kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;

template <int Kind>
DEVICE void paired(int2 job, const int *slots, const unsigned char *w_gate,
                   const unsigned char *w_up, const _Float16 *x, _Float16 *out,
                   unsigned char *lds) {
  constexpr bool kQ5K = Kind == 13;
  constexpr int m = 640, k = 2560;
  constexpr unsigned kBlockBytes = kQ5K ? 176 : 144;
  auto *s_act = reinterpret_cast<uint4 *>(lds);

  const int bucket_begin = job.x, bucket_rows = job.y;
  const int live_tok_tiles =
      bucket_rows >= BN ? kTokTiles : (bucket_rows + 15) / 16;
  constexpr int num_sb = k / 256;
  constexpr int row_bytes = Kind == 8 ? k / 32 * 34 : num_sb * kBlockBytes;

  const int tid = static_cast<int>(__builtin_amdgcn_workitem_id_x());
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block =
      static_cast<int>(__builtin_amdgcn_workgroup_id_x()) * kRows;
  // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
  const int row = r_block + (wave_id * 8) + (sub_lane % 8);
  const int f_c = half_id ^ (sub_lane & 1);
  const auto w_row = (sub_lane < 8 ? w_gate : w_up) + row * row_bytes;

  constexpr int kActFetch = BN * BK * 4 / 256;
  const _Float16 *a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t;
    const int src = c_row < bucket_rows ? slots[bucket_begin + c_row] / 11 : -1;
    a_src[i] =
        src >= 0 ? x + (static_cast<unsigned>(src) * k) + (sub * 8) : nullptr;
    a_slot[i] = (sub * kActStride) + (t ^ sub);
  }

  // A superblock's raw header, high bits and this lane's code chunks,
  // loaded with its first stage's fetch and decoded at that stage's commit.
  uint4 raw_header;
  uint4 raw_codes[4]; ///< chunk f_c of groups 0-3
  uint4 raw_qh;       ///< Q5_K: high bits for this lane's K16
  // The committed superblock: header, nibble-packed codes per group.
  uint4 header = uint4{};
  uint4 codes[4]{};
  uint4 qh;
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = uint4{};

  const auto fetch_stage = [&]<int G>(int sb) {
    if constexpr (Kind != 8 && G == 0) {
      const unsigned char *blk = w_row + (sb * kBlockBytes);
      const auto *chunks = reinterpret_cast<const uint4 *>(blk);
      constexpr int kCodeChunk = kQ5K ? 3 : 1;
      raw_header = chunks[0];
      if constexpr (kQ5K)
        raw_qh = chunks[1 + f_c];
#pragma unroll
      for (int g = 0; g < 4; ++g)
        raw_codes[g] = chunks[kCodeChunk + (g * 2) + f_c];
    }
    const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + (kb0 * 32));
    }
  };

  // Decode both K32 scale/bias pairs locally. Unrolling makes all
  // header shifts constant and avoids a cross-lane scale exchange.
  Half2 factors[BK];
  const auto commit_stage = [&]<int G>() {
    if constexpr (Kind != 8) {
      if constexpr (G == 0) {
        header = raw_header;
#pragma unroll
        for (int g = 0; g < 4; ++g)
          codes[g] = raw_codes[g];
        if constexpr (kQ5K)
          qh = raw_qh;
      }
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        const int sb32 = (2 * G) + b;
        // The first four scale/min bytes live in y/z; the others' low nibbles
        // share w, their high two bits reuse those y/z bytes.
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const unsigned scale_byte = header.y >> shift;
        const unsigned min_byte = header.z >> shift;
        unsigned sc;
        unsigned mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const unsigned packed = header.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const Half2 dm = __builtin_bit_cast(Half2, header.x);
        // Both six-bit integers are exact in the FP16 range [1024,1087].
        const Half2 ints =
            __builtin_bit_cast(Half2, 0x64006400U | sc | (mn << 16)) -
            Half2{1024, 1024};
        factors[b] = ints * Half2{dm.x, -dm.y};
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[(G & 1) * kPanelChunks + a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  const Half2 magic = Half2{-1024, -1024};
  const auto compute_stage = [&]<int G>(int block) {
    const uint4 c = codes[G];
    const unsigned words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo, a_hi;
      if constexpr (Kind == 8) {
        const auto p = w_row + (8 * block + 2 * G + kb) * 34;
        const auto d = *reinterpret_cast<const _Float16 *>(p);
        a_lo = q8Values(p + 2 + 16 * f_c, d);
      } else {
        const Half2 scale2 = factors[kb].xx;
        const Half2 bias2 = factors[kb].yy;
        Half2 h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          unsigned nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
          // Q5_K stores one high-bit byte per column. Extract this
          // block's bit directly from the four matching columns.
          if constexpr (kQ5K)
            nib |= ((qh[i] >> (2 * G + kb)) & 0x01010101U) << 4U;
          CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
        }
        __builtin_memcpy(&a_lo, h, 32);
      }
      // Each lane decodes only the K16 half used by its first WMMA.
      // Exchange halves within the wave for the second WMMA.
      using v8u = unsigned __attribute__((ext_vector_type(8)));
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(__builtin_bit_cast(v8u, a_lo)[i]);
      a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        // Jobs are nonempty, so the first tile always runs.
        if (j != 0 && j >= live_tok_tiles)
          continue;
        const uint4 *frag = s_act + (G & 1) * kPanelChunks +
                            kb * 4 * kActStride + j * 16;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride + (sub_lane ^ (kb * 4 + q))];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int G>(int sb) {
    // The previous stage read the other panel. This barrier publishes
    // our writes and finishes all reads before that panel is reused.
    commit_stage.template operator()<G>();
    syncBlock();
    if constexpr (G < 3)
      fetch_stage.template operator()<G + 1>(sb);
    else if (sb + 1 < num_sb)
      fetch_stage.template operator()<0>(sb + 1);
    compute_stage.template operator()<G>(sb);
  };
  fetch_stage.template operator()<0>(0);
  for (int sb = 0; sb < num_sb; ++sb) {
    run_stage.template operator()<0>(sb);
    run_stage.template operator()<1>(sb);
    run_stage.template operator()<2>(sb);
    run_stage.template operator()<3>(sb);
  }

  syncBlock(); // All waves must finish reading before reusing LDS.
  // Lane (token n, rows 2l + half) holds gate rows in acc[j][l] and the
  // matching up rows in acc[j][l + 4]. SwiGLU in registers, then all F16
  // results are staged once so stores cover the full 64-column output row.
  _Float16 *scratch = reinterpret_cast<_Float16 *>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j != 0 && j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const float g = acc[j][l];
      const float sig =
          1.0f / (1.0f + __builtin_elementwise_exp2(-1.4426950408889634f * g));
      float value = (g * sig) * acc[j][l + 4];
      // Round the product to FP32 before converting it to packed FP16.
      asm volatile("" : "+v"(value));
      scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 4 * (l / 2) +
              2 * half_id + (l & 1)] = _Float16(value);
    }
  }
  syncBlock();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (8 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 8;
    const int t = flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows) {
      const int offset = slots[bucket_begin + t] * m + r;
      const int src = (flat / kRows) * kPairStride + flat % kRows;
      *reinterpret_cast<uint4 *>(out + offset) =
          *reinterpret_cast<const uint4 *>(scratch + src);
    }
  }
}
template <int Kind>
DEVICE void dispatch(const int *counts, const int2 *jobs, const int *slots,
                     const unsigned char *const *table, const _Float16 *x,
                     _Float16 *out, unsigned pitch) {
  const unsigned id = __builtin_amdgcn_workgroup_id_y();
  if (id >= unsigned(counts[513]))
    return;
  const auto job = jobs[id];
  // Down uses 64-token jobs. Pair consecutive jobs within each expert,
  // even if the slot array pitch itself is not a multiple of 64.
  if ((job.x % pitch) & 64)
    return;
  const int leader = slots[job.x];
  const int idx = leader + 22 * (leader / 11);
  // Shared and routed experts are mutually exclusive for a job. Allocate
  // one LDS buffer here so the two paired specializations reuse it.
  __attribute__((shared, aligned(16))) unsigned char lds[kLdsBytes];
  if (leader % 11 == 10)
    paired<8>(job, slots, table[idx], table[idx + 11], x, out, lds);
  else
    paired<Kind>(job, slots, table[idx], table[idx + 11], x, out, lds);
}
} // namespace gate_up

extern "C" __attribute__((global, launch_bounds(256))) void
fn_pair_12(const int *counts, const int2 *jobs, const int *slots,
           const unsigned char *const *table, const _Float16 *x, _Float16 *out,
           unsigned pitch) {
  gate_up::dispatch<12>(counts, jobs, slots, table, x, out, pitch);
}
extern "C" __attribute__((global, launch_bounds(256))) void
fn_pair_13(const int *counts, const int2 *jobs, const int *slots,
           const unsigned char *const *table, const _Float16 *x, _Float16 *out,
           unsigned pitch) {
  gate_up::dispatch<13>(counts, jobs, slots, table, x, out, pitch);
}

// Q5_1 and Q8_0 Down. Each of eight waves computes 16 output rows. Use the same
// pair of 64-token jobs as Gate/Up but read the packed activation by slot
// and keep the WMMA accumulators in FP32 until the final store.
template <bool Q51, class Output, bool Mixed = false>
DEVICE void execDown(const int2 job, const int *slots,
                     const unsigned char *const *table, const _Float16 *x,
                     Output *out, int leader, unsigned char *buf) {
  constexpr int BN = gate_up::BN;
  const int tid = __builtin_amdgcn_workitem_id_x(), wave = tid / 32,
            l = tid % 16, h = (tid % 32) / 16;
  const int row0 = __builtin_amdgcn_workgroup_id_x() * 128;
  constexpr int blockBytes = Q51 ? 24 : 34;
  const auto w = table[leader + 22 * (leader / 11) + 22] +
                 (row0 + wave * 16 + l) * (20 * blockBytes);
  // Double-buffer LDS for Mixed Down (2 x 16 KiB = 32 KiB) so we prefetch next
  // activation panel while WMMA runs AND cut barriers from 2 to 1 per K-step!
  constexpr bool doubleBuf = Mixed;
  constexpr bool prefetch = (!Q51 && sizeof(Output) == 4) || doubleBuf;
  // XOR the K8 fragment into the token index to avoid padding the
  // prefetched panel. The same mapping is used by producers and readers.
  constexpr int stride = prefetch ? BN : BN + 1;
  constexpr int panelChunks = 8 * stride;
  const auto index = [](int chunk, int token) {
    return chunk * stride + (prefetch ? token ^ chunk : token);
  };
  auto a = reinterpret_cast<uint4 *>(buf);
  const int tileCount = job.y >= BN ? BN / 16 : (job.y + 15) / 16;
  v8f acc[BN / 16] = {};
  const uint4 *src[BN / 32];
#pragma unroll
  for (int i = 0; i < BN / 32; i++) {
    int t = tid / 8 + 32 * i;
    src[i] =
        reinterpret_cast<const uint4 *>(x + slots[t < job.y ? t : 0] * 640) +
        (tid % 8);
  }
  uint4 data[BN / 32];
  if constexpr (prefetch) {
#pragma unroll
    for (int i = 0; i < BN / 32; i++)
      data[i] = src[i][0];
  }
#pragma unroll 1
  for (int k = 0; k < 20; k += 2) {
    const int stage = doubleBuf ? ((k >> 1) & 1) : 0;
    uint4 *aStage = a + stage * panelChunks;
    if constexpr (!prefetch) {
#pragma unroll
      for (int i = 0; i < BN / 32; i++)
        data[i] = src[i][k * 4];
    }
    // WMMA consumes opposite halves for alternating rows. Decode one
    // half of each Q8 block per lane and obtain the other via permlanex16.
    v16h own[2];
#pragma unroll
    for (int b = 0; b < 2; b++) {
      const auto p = w + (k + b) * blockBytes;
      const int half = h ^ (l & 1);
      if constexpr (Q51) {
        Half2 dm = *reinterpret_cast<const Half2 *>(p);
        unsigned high =
            *reinterpret_cast<const unsigned *>(p + 4) >> (16 * half);
        uint4 words;
        __builtin_memcpy(&words, p + 8, 16);
        Half2 v[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          auto nib = ((words[i] >> (4 * half)) & 0x0f0f0f0fU) |
                     SpreadHighBits((high >> (4 * i)) & 15);
          CodesToHalves(nib, Half2{-1024, -1024}, dm.xx, dm.yy, v[2 * i],
                        v[2 * i + 1]);
        }
        __builtin_memcpy(&own[b], v, 32);
      } else {
        own[b] =
            q8Values(p + 2 + 16 * half, *reinterpret_cast<const _Float16 *>(p));
      }
    }
#pragma unroll
    for (int i = 0; i < BN / 32; i++)
      aStage[index(tid % 8, tid / 8 + 32 * i)] = data[i];
    syncBlock();
    if constexpr (prefetch) {
      if (k + 2 < 20) {
#pragma unroll
        for (int i = 0; i < BN / 32; i++)
          data[i] = src[i][(k + 2) * 4];
      }
    }
#pragma unroll
    for (int b = 0; b < 2; b++) {
      using u8 = unsigned __attribute__((ext_vector_type(8)));
      u8 peer;
#pragma unroll
      for (int i = 0; i < 8; i++)
        peer[i] = SwapHalves(__builtin_bit_cast(u8, own[b])[i]);
#pragma unroll
      for (int j = 0; j < BN / 16; j++) {
        if (j >= tileCount)
          continue;
        uint4 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
          v[i] = aStage[index(b * 4 + i, 16 * j + l)];
        v16h lo, hi;
        __builtin_memcpy(&lo, v, 32);
        __builtin_memcpy(&hi, v + 2, 32);
        acc[j] = Wmma(own[b], lo, acc[j]);
        acc[j] = Wmma(__builtin_bit_cast(v16h, peer), hi, acc[j]);
      }
    }
    if constexpr (!doubleBuf)
      syncBlock();
  }
#pragma unroll
  for (int j = 0; j < BN / 16; j++)
    if (j * 16 + l < job.y) {
      const int slot = slots[j * 16 + l];
      // In the mixed layout the shared FP32 row occupies two FP16 slots.
      const int offset = row0 + wave * 16;
      auto dst = out + (Mixed ? slot + slot / 11 : slot) * 2560 + offset;
      if constexpr (Mixed && !Q51) {
        if (leader % 11 == 10) {
          auto shared = reinterpret_cast<float *>(dst - offset) + offset;
          reinterpret_cast<v8f *>(shared)[h] = acc[j];
          continue;
        }
      }
      if constexpr (sizeof(Output) == 2) {
        // Keep the WMMA even/odd halves separate until after mixing.
        using v8h = _Float16 __attribute__((ext_vector_type(8)));
        reinterpret_cast<v8h *>(dst)[h] = __builtin_convertvector(acc[j], v8h);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++)
          dst[2 * i + h] = acc[j][i];
      }
    }
}

template <bool Q51, class Output, bool Mixed = false>
DEVICE void down(const int *counts, const int2 *jobs, const int *slots,
                 const unsigned char *const *table, const _Float16 *x,
                 Output *out, unsigned pitch) {
  constexpr int BN = gate_up::BN;
  const unsigned id = __builtin_amdgcn_workgroup_id_y();
  if (id >= unsigned(counts[513]))
    return;
  const int2 job = jobs[id];
  if ((job.x % pitch) & 64)
    return;
  slots += job.x;
  const int leader = slots[0];

  // Q5 needs the padded panel even though its shared expert uses Q8.
  constexpr int stride = (!Q51 && sizeof(Output) == 4) || Mixed ? BN : BN + 1;
  constexpr int stages = Mixed ? 2 : 1;
  __attribute__((shared, aligned(16))) unsigned char buf[stages * 8 * stride * 16];
  // Shared slots always use Q8_0. Specialize the entire K loop so
  // both the block stride and the decoder are fixed before the first load.
  if (Q51 && leader % 11 != 10)
    execDown<true, Output, Mixed>(job, slots, table, x, out, leader, buf);
  else
    execDown<false, Output, Mixed>(job, slots, table, x, out, leader, buf);
}

extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_7(const int *counts, const int2 *jobs, const int *slots,
          const unsigned char *const *table, const _Float16 *x, float *out,
          unsigned pitch) {
  down<true>(counts, jobs, slots, table, x, out, pitch);
}
extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_8(const int *counts, const int2 *jobs, const int *slots,
          const unsigned char *const *table, const _Float16 *x, float *out,
          unsigned pitch) {
  down<false>(counts, jobs, slots, table, x, out, pitch);
}
extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_half_7(const int *counts, const int2 *jobs, const int *slots,
          const unsigned char *const *table, const _Float16 *x, _Float16 *out,
          unsigned pitch) {
  down<true>(counts, jobs, slots, table, x, out, pitch);
}
extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_half_8(const int *counts, const int2 *jobs, const int *slots,
          const unsigned char *const *table, const _Float16 *x, _Float16 *out,
          unsigned pitch) {
  down<false>(counts, jobs, slots, table, x, out, pitch);
}

// Ten routed slots followed by the shared expert. Restore channel order
// once, after accumulating in the same FP32 order as flash_next_batch_mix.
using v16f = float __attribute__((ext_vector_type(16)));
extern "C" __attribute__((global, launch_bounds(32))) void
fn_mix_half(const v16h *parts, const float *weights, v16f *out,
            const float *gate) {
  constexpr int groups = 2560 / 16;
  const int t = __builtin_amdgcn_workgroup_id_y();
  const int c = __builtin_amdgcn_workgroup_id_x() * 32 +
                __builtin_amdgcn_workitem_id_x();
  parts += t * 11 * groups + c;
  v16f sum = {};
#pragma unroll
  for (int j = 0; j < 10; j++)
    sum += __builtin_convertvector(parts[j * groups], v16f) * weights[t * 32 + j];
  const float sig =
      1.0f / (1.0f + __builtin_elementwise_exp2(-1.4426950408889634f * gate[t]));
  sum += __builtin_convertvector(parts[10 * groups], v16f) * sig;
  out[t * groups + c] = __builtin_shufflevector(
      sum, sum, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
}

// Recompute the shortlist with flash_router8's FP32 FMA and reduction
// order. One wave reuses the token across all 16 candidate dot products.
extern "C" __attribute__((global, launch_bounds(32))) void
fn_router_refine(const float *weights, const float *input, const int *ids,
                 float *scores) {
  const int t = __builtin_amdgcn_workgroup_id_x();
  const int lane = __builtin_amdgcn_workitem_id_x();
  ids += t * 16;
  input += t * 2560;
  const bool full = ids[0] < 0;
  for (int base = 0; base < (full ? 512 : 16); base += 16) {
    int chosen[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
      chosen[i] = full ? base + i : ids[i];
    float acc[16] = {};
#pragma unroll 2
    for (int k = lane; k < 2560; k += 32) {
      const float x = input[k];
#pragma unroll
      for (int i = 0; i < 16; i++)
        acc[i] = __builtin_fmaf(weights[chosen[i] * 2560 + k], x, acc[i]);
    }
    float score = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      float sum = acc[i];
#pragma unroll
      for (int mask = 16; mask; mask >>= 1) {
        int peer = __builtin_amdgcn_ds_bpermute((lane ^ mask) * 4,
                                               __builtin_bit_cast(int, sum));
        sum += __builtin_bit_cast(float, peer);
      }
      if (lane == i)
        score = sum;
    }
    if (lane < 16)
      scores[t * 512 + chosen[lane]] = score;
  }
}

// Flash-Next mixed Down: ten routed FP16 rows and one FP32 shared row.
// Keep both in WMMA even/odd order until the combine pass.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_mixed_7(const int *counts, const int2 *jobs, const int *slots,
                const unsigned char *const *table, const _Float16 *x,
                _Float16 *out, unsigned pitch) {
  down<true, _Float16, true>(counts, jobs, slots, table, x, out, pitch);
}
extern "C" __attribute__((global, launch_bounds(256))) void
fn_down_mixed_8(const int *counts, const int2 *jobs, const int *slots,
                const unsigned char *const *table, const _Float16 *x,
                _Float16 *out, unsigned pitch) {
  down<false, _Float16, true>(counts, jobs, slots, table, x, out, pitch);
}

using f4 = float __attribute__((ext_vector_type(4)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));
DEVICE float flashSigmoid(float x) {
  return 1.0f / (1.0f + __builtin_elementwise_exp2(-1.4426950408889634f * x));
}

// One block combines a token and updates all four residual streams.
// The final layer of a span needs only the residual, not another HC panel.
extern "C" __attribute__((global, launch_bounds(256))) void
fn_combine_moe(const h4 *parts, const float *weights, const float *gate,
               f4 *res, const float *inject, const f4 *gamma, float *rms,
               h4 *packed) {
  constexpr int width = 640; // float4 per stream
  const int t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid % 32;
  parts += t * 12 * width;
  res += t * 4 * width;
  const float g = flashSigmoid(gate[t]);
  float gain[4], ss[4] = {};
  f4 v[4][3];
#pragma unroll
  for (int s = 0; s < 4; ++s)
    gain[s] = 2.0f * flashSigmoid(inject[4 * t + s] * 0.25f);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int i = c * 256 + tid;
    if (i >= width)
      continue;
    f4 prior[4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
      prior[s] = res[s * width + i];
    // WMMA stores eight even channels followed by eight odd ones.
    using f2 = float __attribute__((ext_vector_type(2)));
    const int src = (i & ~3) * 2 + (i & 3);
    f2 even = {}, odd = {};
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float w = weights[32 * t + k];
      const auto p = reinterpret_cast<const Half2 *>(parts + k * width) + src;
      even = __builtin_elementwise_fma(__builtin_convertvector(p[0], f2), (f2)w,
                                       even);
      odd = __builtin_elementwise_fma(__builtin_convertvector(p[4], f2), (f2)w,
                                      odd);
    }
    const auto sh = reinterpret_cast<const f2 *>(parts + 10 * width) + src;
    even += g * sh[0];
    odd += g * sh[4];
    const f4 b = __builtin_shufflevector(even, odd, 0, 2, 1, 3);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const f4 r = prior[s] + b * gain[s];
      res[s * width + i] = r;
      v[s][c] = r;
      // Gufo's fixed FP32 square accumulation order for each stream.
      if (s == 3) {
        ss[s] = __builtin_fmaf(r.w, r.w, ss[s]);
        ss[s] = __builtin_fmaf(r.y, r.y, ss[s]);
        ss[s] = __builtin_fmaf(r.z, r.z, ss[s]);
        ss[s] = __builtin_fmaf(r.x, r.x, ss[s]);
      } else {
        if (s == 0 && c == 0)
          ss[s] = __builtin_fmaf(r.x, r.x, r.y * r.y);
        else {
          ss[s] = __builtin_fmaf(r.x, r.x, ss[s]);
          ss[s] = __builtin_fmaf(r.y, r.y, ss[s]);
        }
        ss[s] = __builtin_fmaf(r.z, r.z, ss[s]);
        ss[s] = __builtin_fmaf(r.w, r.w, ss[s]);
      }
    }
  }
  if (!gamma)
    return;
  __attribute__((shared)) float partial[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
      int peer = __builtin_amdgcn_ds_bpermute((lane ^ mask) * 4,
                                              __builtin_bit_cast(int, ss[s]));
      ss[s] += __builtin_bit_cast(float, peer);
    }
    if (!lane)
      partial[s][tid / 32] = ss[s];
  }
  syncBlock();
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    float sum = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q)
      sum += partial[s][q];
    const float scale = __builtin_amdgcn_rsqf(sum / 2560.0f + 1e-6f);
    if (!tid)
      rms[t * 4 + s] = scale;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int i = c * 256 + tid;
      if (i >= width)
        continue;
      const int j = s * width + i;
      const f4 norm = (v[s][c] * scale) * gamma[j];
      const int dst = (t / 16) * 40960 + (j & ~3) * 16 + (t % 16) * 4 + (j & 3);
      packed[dst] = __builtin_convertvector(norm, h4);
    }
  }
}

// Match flash_next_batch_mix + flash_next_residual_compact exactly.
// Four waves first share one FP32 expert reduction in LDS. Each wave then
// owns one residual stream, preserving the old 20-step dot product order.
extern "C" __attribute__((global, launch_bounds(128))) void
fn_combine_exact(const f4 *parts, const float *weights, const float *gate,
                 f4 *res, const float *inject, const f4 *gamma, float *rms,
                 h4 *packed) {
  constexpr int width = 640;
  const int t = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid % 32, s = tid / 32;
  parts += t * 11 * width;
  res += t * 4 * width;
  const float g = flashSigmoid(gate[t]);
  const float gain = 2.0f * flashSigmoid(inject[4 * t + s] * 0.25f);
  __attribute__((shared)) f4 mix[width];
#pragma unroll
  for (int i = tid; i < width; i += 128) {
    f4 b = {};
#pragma unroll
    for (int k = 0; k < 10; ++k)
      b += parts[k * width + i] * weights[t * 32 + k];
    mix[i] = b + parts[10 * width + i] * g;
  }
  syncBlock();
  f4 sums = {}, v[20];
#pragma unroll
  for (int c = 0; c < 20; ++c) {
    const int i = c * 32 + lane, j = s * width + i;
    f4 r = res[j] + mix[i] * gain;
    res[j] = r;
    v[c] = r;
    sums = __builtin_elementwise_fma(r, r, sums);
  }
  float sum = sums.x + sums.y + sums.z + sums.w;
#pragma unroll
  for (int mask = 16; mask; mask >>= 1) {
    int peer = __builtin_amdgcn_ds_bpermute((lane ^ mask) * 4,
                                            __builtin_bit_cast(int, sum));
    sum += __builtin_bit_cast(float, peer);
  }
  const float scale = 1.0f / __builtin_sqrtf(sum / 2560.0f + 1e-6f);
  if (!lane)
    rms[t * 4 + s] = scale;
#pragma unroll
  for (int c = 0; c < 20; ++c) {
    const int j = s * width + c * 32 + lane;
    f4 norm = (v[c] * scale) * gamma[j];
    asm volatile("" : "+v"(norm));
    const int dst = (t / 16) * 40960 + (j & ~3) * 16 + (t % 16) * 4 + (j & 3);
    packed[dst] = __builtin_convertvector(norm, h4);
  }
}

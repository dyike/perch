#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

// The Go session owns all device storage. All launches use the default stream.
extern "C" int initBlas(rocblas_handle *h) { return rocblas_create_handle(h); }
extern "C" int closeBlas(rocblas_handle h) { return rocblas_destroy_handle(h); }
extern "C" int allocBuf(float **p, size_t n) { return hipMalloc(p, n); }
extern "C" int freeBuf(float *p) { return hipFree(p); }
extern "C" int copyBuf(float *dst, const float *src, size_t size, int kind) {
  if (kind == 3)
    return hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDevice);
  return hipMemcpy(dst, src, size, (hipMemcpyKind)kind);
}

__device__ float sum(float a) {
  __shared__ float buf[256];
  int i = threadIdx.x;
  buf[i] = a;
  __syncthreads();
  for (int s = blockDim.x / 2; s; s /= 2) {
    if (i < s)
      buf[i] += buf[i + s];
    __syncthreads();
  }
  float r = buf[0];
  __syncthreads();
  return r;
}
__global__ void mv(const float *x, const float *w, float *y, int k) {
  int r = blockIdx.x;
  float v = 0;
  for (int i = threadIdx.x; i < k / 4; i += blockDim.x) {
    float4 a = ((const float4 *)x)[i], b = ((const float4 *)w)[r * (k / 4) + i];
    v += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  v = sum(v);
  if (!threadIdx.x)
    y[r] = v;
}
extern "C" int linear(rocblas_handle h, const float *x, const float *w,
                      float *y, int n, int k, int m) {
  if (n == 1 && k % 4 == 0) {
    mv<<<m, 128>>>(x, w, y, k);
    return hipGetLastError();
  }
  float one = 1, zero = 0;
  return rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none,
                       m, n, k, &one, w, k, x, k, &zero, y, m);
}
__global__ void normRow(const float *x, const float *w, const float *b,
                        float *y, int k, int mode) {
  int r = blockIdx.x;
  x += r * k;
  y += r * k;
  float mean = 0, v = 0;
  if (b) {
    for (int i = threadIdx.x; i < k; i += blockDim.x)
      mean += x[i];
    mean = sum(mean) / k;
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    float a = x[i] - mean;
    v += a * a;
  }
  v = rsqrtf(sum(v) / k + (mode ? 1e-5f : 1e-6f));
  for (int i = threadIdx.x; i < k; i += blockDim.x)
    y[i] = (x[i] - mean) * v * w[i] + (b ? b[i] : 0.f);
}
extern "C" int normalize(const float *x, const float *w, const float *b,
                         float *y, int n, int k, int mode) {
  normRow<<<n, 128>>>(x, w, b, y, k, mode);
  return hipGetLastError();
}
__global__ void pointwise(float *x, const float *b, const float *c, int n,
                          int k, int mode) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float v = x[i];
  int j = i % k;
  switch (mode) {
  case 0:
    v += b[j];
    break;
  case 1:
    v = 0.5f * v * (1.f + erff(v * 0.70710678118f));
    break;
  case 2:
    v = v / (1.f + expf(-v)) * (b ? b[i] : 1.f);
    break;
  case 3:
    v += b[i] * (c ? c[j] : 1.f);
    break;
  case 4: {
    float a = sinf(expf(b[j]) * v);
    v += a * a / (expf(c[j]) + 1.e-9f);
    break;
  }
  case 5:
    v = 0.5f * v * (1.f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
    break;
  case 6:
    v = __uint_as_float(((unsigned *)b)[i / 2] >> (16 * (i % 2)) << 16);
    break;
  }
  x[i] = v;
}
extern "C" int point(float *x, const float *b, const float *c, int n, int k,
                     int op) {
  pointwise<<<(n + 255) / 256, 256>>>(x, b, c, n, k, op);
  return hipGetLastError();
}
__global__ void rotate(float *x, int heads, int d, int pos, float theta) {
  int r = blockIdx.x, j = threadIdx.x;
  x += r * d;
  float angle = (pos + r / heads) * powf(theta, -2.f * j / d);
  float a = x[j], b = x[j + d / 2], s = sinf(angle), c = cosf(angle);
  x[j] = a * c - b * s;
  x[j + d / 2] = b * c + a * s;
}
extern "C" int rope(float *x, int n, int heads, int d, int pos, int theta) {
  rotate<<<n * heads, d / 2>>>(x, heads, d, pos, theta);
  return hipGetLastError();
}
// causal = 0 for the bidirectional ASR encoder, >0 for a sliding causal window.
template <int d>
__global__ void attend(const float *__restrict__ q, const float *__restrict__ k,
                       const float *__restrict__ v, float *y, int n, int pos,
                       int kv, int causal) {
  __shared__ float scores[2048], tmp[128];
  int row = blockIdx.x, head = row % 16, t = threadIdx.x;
  int end = causal ? pos + row / 16 + 1 : n,
      start = causal ? max(0, end - causal) : 0;
  q += row * d;
  k += head / (16 / kv) * d;
  v += head / (16 / kv) * d;
  float peak = -INFINITY;
  for (int i = start + t; i < end; i += 128) {
    float a = 0;
#pragma unroll
    for (int j = 0; j < d; j += 4) {
      float4 u = ((const float4 *)q)[j / 4],
             b = ((const float4 *)(k + i * kv * d))[j / 4];
      a += u.x * b.x;
      a += u.y * b.y;
      a += u.z * b.z;
      a += u.w * b.w;
    }
    a *= rsqrtf((float)d);
    scores[i - start] = a;
    peak = fmaxf(peak, a);
  }
  tmp[t] = peak;
  __syncthreads();
  for (int w = 64; w; w /= 2) {
    if (t < w)
      tmp[t] = fmaxf(tmp[t], tmp[t + w]);
    __syncthreads();
  }
  float total = 0;
  for (int i = t; i < end - start; i += 128) {
    float p = expf(scores[i] - tmp[0]);
    scores[i] = p;
    total += p;
  }
  total = sum(total);
  if (t < d) {
    float z = 0;
#pragma unroll 8
    for (int i = start; i < end; i++)
      z += scores[i - start] * v[i * kv * d + t];
    y[row * d + t] = z / total;
  }
}
extern "C" int attention(const float *q, const float *k, const float *v,
                         float *y, int n, int pos, int kv, int d, int causal) {
  if (n + pos > 2048 || d > 128)
    return -1;
  if (d == 128)
    attend<128><<<n * 16, 128>>>(q, k, v, y, n, pos, kv, causal);
  else if (d == 64)
    attend<64><<<n * 16, 128>>>(q, k, v, y, n, pos, kv, causal);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}
// NHWC stride-two convolutions for the ASR encoder.
__global__ void patches(const float *x, float *y, int count, int h, int w,
                        int c) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int r = i / (9 * c), u = r % ((w + 1) / 2), v = r / ((w + 1) / 2),
      batch = v / ((h + 1) / 2);
  u = u * 2 + i % 3 - 1;
  v = v % ((h + 1) / 2) * 2 + i / 3 % 3 - 1;
  y[i] = (u < 0 || v < 0 || u >= w || v >= h)
             ? 0
             : x[((batch * h + v) * w + u) * c + i / 9 % c];
}
__global__ void flatten(const float *x, float *y, int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int r = i / 7680;
  y[i] = x[((r / 13 * 16 + i % 16) * 13 + r % 13) * 480 + i / 16 % 480];
}
extern "C" int unfold(const float *x, float *y, int count, int h, int w,
                      int c) {
  if (h)
    patches<<<(count + 255) / 256, 256>>>(x, y, count, h, w, c);
  else
    flatten<<<(count + 255) / 256, 256>>>(x, y, count);
  return hipGetLastError();
}

// Causal convolutions and overlap-add for the 12.5 Hz waveform decoder.
__global__ void columns(const float *x, float *y, int count, int k, int taps,
                        int dilation) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int t = i / (k * taps) - (taps - 1 - i % taps) * dilation;
  y[i] = t < 0 ? 0 : x[t * k + i / taps % k];
}
__global__ void depthwise(const float *x, const float *w, float *y, int count,
                          int k) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  float a = 0;
  for (int j = 0; j < 7; j++) {
    int t = i - (6 - j) * k;
    if (t >= 0)
      a += x[t] * w[i % k * 7 + j];
  }
  y[i] = a;
}
__global__ void overlap(const float *x, float *y, int count, int k, int taps,
                        int stride) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int t = i / k;
  float a = 0;
  for (int j = t % stride; j < taps && j <= t; j += stride)
    a += x[((t - j) / stride * k + i % k) * taps + j];
  y[i] = a;
}
extern "C" int conv(rocblas_handle h, const float *x, const float *w, float *y,
                    float *tmp, int n, int k, int m, int taps, int dilation,
                    int stride) {
  if (!stride) {
    if (!dilation) {
      depthwise<<<(n * k + 255) / 256, 256>>>(x, w, y, n * k, k);
      return hipGetLastError();
    }
    columns<<<(n * k * taps + 255) / 256, 256>>>(x, tmp, n * k * taps, k, taps,
                                                 dilation);
    return linear(h, tmp, w, y, n, k * taps, m);
  }
  float one = 1, zero = 0;
  auto rc =
      rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, m * taps,
                    n, k, &one, w, m * taps, x, k, &zero, tmp, m * taps);
  if (rc)
    return rc;
  overlap<<<(n * stride * m + 255) / 256, 256>>>(tmp, y, n * stride * m, m,
                                                 taps, stride);
  return hipGetLastError();
}

__global__ void padWeights(const uint4 *src, uint4 *dst, int k, int stride) {
  int row = blockIdx.x;
  for (int j = threadIdx.x; j < k; j += blockDim.x)
    dst[row * stride + j] = src[row * k + j];
}
extern "C" int padRows(uint4 *dst, const uint4 *src, int n, int k, int stride) {
  padWeights<<<n, 256>>>(src, dst, k / 8, stride / 8);
  return hipGetLastError();
}

// A tile of 512 BF16 weights stores 128 groups of four. Keep sign and
// 12 low bits per weight, omitting the common exponent prefix 011.
// Three weights occupy bits 0..11 and 15 of three halfwords. The fourth
// uses the remaining three 3-bit gaps and a separate 4-bit plane.
__global__ void compactTiles(const uint2 *src, unsigned *dst, int *invalid) {
  int t = threadIdx.x;
  auto w = src[blockIdx.x * 128 + t];
  auto p = dst + blockIdx.x * 208;
  unsigned a = w.x, b = w.y;
  if ((a & 0x70007000) != 0x30003000 || (b & 0x70007000) != 0x30003000)
    atomicExch(invalid, 1);
  p[t] = (a & 0x8fff8fff) | ((b & 0x70000) >> 4) | ((b & 0x380000) << 9);
  ((unsigned short *)(p + 128))[t] = (b & 0x8fff) | ((b >> 10) & 0x7000);
  unsigned z = ((b >> 25) & 7) | ((b >> 28) & 8);
  z <<= 4 * (t % 8);
  for (int i = 4; i; i /= 2)
    z |= __shfl_down(z, i, 8);
  if (t % 8 == 0)
    p[192 + t / 8] = z;
}
// Work in the upload arena and use the original tensor on any exception.
extern "C" int compactBF(const uint2 *src, unsigned *dst, int n, int *invalid) {
  int *flag = (int *)(dst + n / 32 * 13);
  auto rc = hipMemsetAsync(flag, 0, sizeof(int));
  if (rc)
    return rc;
  compactTiles<<<n / 512, 128>>>(src, dst, flag);
  rc = hipGetLastError();
  if (rc)
    return rc;
  return hipMemcpy(invalid, flag, sizeof(int), hipMemcpyDeviceToHost);
}
__device__ uint2 readCompact(const unsigned *p, int t) {
  unsigned u = __builtin_nontemporal_load(p + t);
  unsigned v =
      __builtin_nontemporal_load((const unsigned short *)(p + 128) + t);
  unsigned z = __builtin_nontemporal_load(p + 192 + t / 8) >> (4 * (t % 8));
  unsigned a = (u & 0x8fff8fff) | 0x30003000;
  unsigned b = (v & 0x8fff) | ((u & 0x7000) << 4) | ((u & 0x70000000) >> 9) |
               ((v & 0x7000) << 10) | ((z & 7) << 25) | ((z & 8) << 28) |
               0x30003000;
  return make_uint2(a, b);
}

// Decode directly from BF16 to reduce bandwidth on single-token steps.
// Fixed widths let the compiler issue independent weight reads together.
// Four 32-lane waves reduce in the same order as the original 128-lane tree.
template <int K, int Parts = 1, bool Add = false, int N = 1,
          bool Compact = false>
__global__ void bf16mv(const float4 *__restrict__ x,
                       const uint2 *__restrict__ w, float *y, int stride,
                       const uint2 *second = nullptr,
                       const uint2 *third = nullptr, float *values = nullptr) {
  int row = blockIdx.x, lane = threadIdx.x;
  if constexpr (Parts == 3) {
    if (row >= 3072) {
      w = third;
      row -= 3072;
      y = values;
    } else if (row >= 2048) {
      w = second;
      row -= 2048;
      y += 2048;
    }
  } else if constexpr (Parts == 2) {
    if (row >= 3 * K) {
      w = second;
      row -= 3 * K;
      y += 3 * K;
    }
  }
  // Stream weights once and reuse them across the two inputs of the
  // predictor's first step. Leave the frequently reused activations cached.
  static_assert(N == 1 || (N == 2 && Parts == 1 && !Add));
  float acc[N] = {};
#pragma unroll
  for (int i = 0; i < K / 512; i++) {
    int col = i * 128 + lane;
    using pair = unsigned __attribute__((ext_vector_type(2)));
    uint2 b;
    if constexpr (Compact) {
      b = readCompact((const unsigned *)w + (row * (K / 512) + i) * 208, lane);
    } else {
      auto bits = __builtin_nontemporal_load(
          (const pair *)&w[row * (stride / 4) + col]);
      b = make_uint2(bits.x, bits.y);
    }
#pragma unroll
    for (int j = 0; j < N; j++) {
      float4 a = x[j * (K / 4) + col];
      acc[j] += a.x * __uint_as_float(b.x << 16) +
                a.y * __uint_as_float(b.x & 0xffff0000) +
                a.z * __uint_as_float(b.y << 16) +
                a.w * __uint_as_float(b.y & 0xffff0000);
    }
  }
  __shared__ float partial[N][128];
  for (int j = 0; j < N; j++)
    partial[j][lane] = acc[j];
  __syncthreads();
  if (lane < 32) {
#pragma unroll
    for (int j = 0; j < N; j++) {
      auto p = partial[j];
      float r = (p[lane] + p[lane + 64]) + (p[lane + 32] + p[lane + 96]);
      for (int s = 16; s; s /= 2)
        r += __shfl_down(r, s, 32);
      if (!lane) {
        if constexpr (Add)
          y[row] += r;
        else
          y[j * gridDim.x + row] = r;
      }
    }
  }
}
// A single-token residual projection can write straight back into the
// residual stream: no intermediate tensor or second pointwise launch.
extern "C" int bfAdd(const float4 *x, const uint2 *w, float *y, int k, int m,
                     int stride) {
  switch (k) {
  case 2048:
    if (!stride)
      bf16mv<2048, 1, true, 1, true><<<m, 128>>>(x, w, y, stride);
    else
      bf16mv<2048, 1, true><<<m, 128>>>(x, w, y, stride);
    break;
  case 3072:
    if (!stride)
      bf16mv<3072, 1, true, 1, true><<<m, 128>>>(x, w, y, stride);
    else
      bf16mv<3072, 1, true><<<m, 128>>>(x, w, y, stride);
    break;
  case 6144:
    bf16mv<6144, 1, true><<<m, 128>>>(x, w, y, stride);
    break;
  default:
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

template <int K>
void launchMV(const float4 *x, const uint2 *w, float *y, int m, int stride,
              int n) {
  if (!stride) {
    if (n == 2)
      bf16mv<K, 1, false, 2, true><<<m, 128>>>(x, w, y, stride);
    else
      bf16mv<K, 1, false, 1, true><<<m, 128>>>(x, w, y, stride);
  } else if (n == 2)
    bf16mv<K, 1, false, 2><<<m, 128>>>(x, w, y, stride);
  else
    bf16mv<K><<<m, 128>>>(x, w, y, stride);
}
extern "C" int bfLinear(const float4 *x, const uint2 *w, float *y, int k, int m,
                        int stride, int n) {
  switch (k) {
  case 1024:
    launchMV<1024>(x, w, y, m, stride, n);
    break;
  case 2048:
    launchMV<2048>(x, w, y, m, stride, n);
    break;
  case 3072:
    launchMV<3072>(x, w, y, m, stride, n);
    break;
  case 6144:
    launchMV<6144>(x, w, y, m, stride, n);
    break;
  default:
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

// A stable reduction keeps the lowest token number on a tie.
__device__ int blockWinner(const float *logits, int id) {
  __shared__ int ids[256];
  int t = threadIdx.x;
  ids[t] = id;
  __syncthreads();
  for (int n = 128; n; n /= 2) {
    if (t < n) {
      int other = ids[t + n];
      if (logits[other] > logits[id] ||
          (logits[other] == logits[id] && other < id))
        id = other;
      ids[t] = id;
    }
    __syncthreads();
  }

  return ids[0];
}
__global__ void candidates(const float *logits, int n, int *winners) {
  int id = blockIdx.x * 256 + threadIdx.x;
  id = blockWinner(logits, min(id, n - 1));
  if (!threadIdx.x)
    winners[blockIdx.x] = id;
}
__global__ void bestToken(const float *logits, int n, int *winners) {
  int id = winners[min((int)threadIdx.x, n - 1)];
  for (int i = threadIdx.x + 256; i < n; i += 256) {
    int other = winners[i];
    if (logits[other] > logits[id])
      id = other;
  }
  id = blockWinner(logits, id);
  if (!threadIdx.x)
    *winners = id;
}
extern "C" int greedy(const float *logits, int n, int *winners) {
  int blocks = (n + 255) / 256;
  candidates<<<blocks, 256>>>(logits, n, winners);
  bestToken<<<1, 256>>>(logits, blocks, winners);
  return hipGetLastError();
}
// The next residual code depends only on the previous winner. Keep both
// selection and embedding lookup on the GPU until the frame is complete.
__global__ void selectCode(const float *logits, const float *table,
                           float *token, float *row, float *next) {
  int t = threadIdx.x, id = t;
  for (int j = t + 256; j < 2048; j += 256)
    if (logits[j] > logits[id])
      id = j;
  id = blockWinner(logits, id);

  if (t == 0)
    *token = id;
  for (int j = t; j < 2048; j += 256) {
    float value = table[id * 2048 + j];
    row[j] = value;
    next[j] += value;
  }
}
extern "C" int choose(const float *logits, const float *table, float *token,
                      float *row, float *next) {
  selectCode<<<1, 256>>>(logits, table, token, row, next);
  return hipGetLastError();
}

// Expand one projection into temporary padded rows for prompt WMMA.
__global__ void expandTiles(const unsigned *w, uint2 *out, int k) {
  int group = blockIdx.x, lane = threadIdx.x;
  // Each row contains k/512 tiles and 64 BF16 padding elements.
  int row = group / (k / 512);
  out[group * 128 + row * 16 + lane] = readCompact(w + group * 208, lane);
}
// Round activations to BF16 before the batched projection.
__global__ void packBF(const unsigned *input, unsigned short *dst, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    unsigned bits = input[i];
    dst[i] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
  }
}
// Each wave computes R by C tiles. Both halves read the same
// operands and return alternating rows of each 16 by 16 result.
using bfTile = short __attribute__((ext_vector_type(16)));
using accumTile = float __attribute__((ext_vector_type(8)));
template <int R, int C>
__global__ void promptTiles(const bfTile *__restrict__ w,
                            const bfTile *__restrict__ x, float *y, int n,
                            int tiles, int m, int stride) {
  int lane = threadIdx.x % 16, row = blockIdx.x * 16 * R + lane,
      col = blockIdx.y * 16 * C + lane;
  accumTile acc[R][C] = {};
#pragma unroll 2
  for (int i = 0; i < tiles; i++) {
    bfTile a[R], b[C];
#pragma unroll
    for (int r = 0; r < R; r++)
      a[r] = w[(row + r * 16) * stride + i];
#pragma unroll
    for (int c = 0; c < C; c++)
      b[c] = x[min(n - 1, col + c * 16) * tiles + i];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
      for (int c = 0; c < C; c++)
        acc[r][c] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[r], b[c], acc[r][c]);
    }
  }
  for (int r = 0; r < R; r++)
    for (int c = 0; c < C; c++)
      if (col + 16 * c < n)
        for (int u = 0; u < 8; u++)
          y[(col + 16 * c) * m + row - lane + 16 * r + 2 * u +
            threadIdx.x / 16] = acc[r][c][u];
}
extern "C" int bfBatch(rocblas_handle h, const float *x, const void *w,
                       float *y, void *scratch, int n, int k, int m,
                       int stride) {
  packBF<<<(n * k + 255) / 256, 256>>>((const unsigned *)x,
                                       (unsigned short *)scratch, n * k);
  float one = 1, zero = 0;
  if (!stride) {
    auto expanded = (uint2 *)((unsigned short *)scratch + n * k);
    expandTiles<<<m *(k / 512), 128>>>((const unsigned *)w, expanded, k);
    w = expanded;
    stride = k + 64;
  }
  if (stride != k && m % 32 == 0) {
    promptTiles<2, 2><<<dim3(m / 32, (n + 31) / 32), 32>>>(
        (const bfTile *)w, (const bfTile *)scratch, y, n, k / 16, m,
        stride / 16);
    return hipGetLastError();
  }
  if (n <= 32 && k % 128 == 0 && m % 16 == 0 && m >= 1024) {
    promptTiles<1, 2><<<m / 16, 32>>>((const bfTile *)w,
                                      (const bfTile *)scratch, y, n, k / 16, m,
                                      stride / 16);
    return hipGetLastError();
  }
  return rocblas_gemm_ex(
      h, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &one, w,
      rocblas_datatype_bf16_r, stride, scratch, rocblas_datatype_bf16_r, k,
      &zero, y, rocblas_datatype_f32_r, m, y, rocblas_datatype_f32_r, m,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
}

// Q/K/V or gate/up share one input. Select a matrix per block and put V
// directly into the cache. Q and K stay adjacent for the normalization pass.
template <int K>
void project(const float4 *x, const uint2 *a, const uint2 *b, const uint2 *c,
             float *y, float *values, int stride) {
  if (!stride) {
    if (c)
      bf16mv<K, 3, false, 1, true>
          <<<4096, 128>>>(x, a, y, stride, b, c, values);
    else
      bf16mv<K, 2, false, 1, true><<<6 * K, 128>>>(x, a, y, stride, b);
  } else if (c)
    bf16mv<K, 3><<<4096, 128>>>(x, a, y, stride, b, c, values);
  else
    bf16mv<K, 2><<<6 * K, 128>>>(x, a, y, stride, b);
}
extern "C" int projectGroup(const float4 *x, const uint2 *a, const uint2 *b,
                            const uint2 *c, float *y, float *values, int k,
                            int stride) {
  if (k == 1024)
    project<1024>(x, a, b, c, y, values, stride);
  else if (k == 2048)
    project<2048>(x, a, b, c, y, values, stride);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}
// Each lane owns a rotary pair. Pairing halves first preserves the original
// 128-element RMS reduction order.
__global__ void normRotate(float *qk, const float *qw, const float *kw,
                           float *keys, int pos) {
  int head = blockIdx.x, j = threadIdx.x;
  float *in = qk + 128 * head;
  float *out = head < 16 ? in : keys + (head - 16) * 128;
  const float *w = head < 16 ? qw : kw;
  float a = in[j], b = in[j + 64];
  float aa = a * a, bb = b * b;
  float inv = rsqrtf(sum(aa + bb) / 128.f + 1e-6f);
  a = a * inv * w[j];
  b = b * inv * w[j + 64];
  float angle = pos * powf(1000000.f, -2.f * j / 128.f);
  float s = sinf(angle), c = cosf(angle);
  out[j] = a * c - b * s;
  out[j + 64] = b * c + a * s;
}
extern "C" int rotateGroup(float *qk, const float *qw, const float *kw,
                           float *keys, int pos) {
  normRotate<<<24, 64>>>(qk, qw, kw, keys, pos);
  return hipGetLastError();
}

// The launch copies only the device addresses from the host.
struct Codebooks {
  const float *table[16][2];
};
__global__ void gatherCodes(Codebooks books, const float *ids, float *rows) {
  int t = blockIdx.x, j = threadIdx.x;
  float rest = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    int id = (int)ids[t * 16 + i];
    float value =
        books.table[i][0][id * 256 + j] / fmaxf(1e-5f, books.table[i][1][id]);
    if (i == 0)
      rows[t * 256 + j] = value;
    else
      rest += value;
  }
  rows[(gridDim.x + t) * 256 + j] = rest;
}
extern "C" int lookupCodes(const Codebooks *books, const float *ids,
                           float *rows, int n) {
  gatherCodes<<<n, 256>>>(*books, ids, rows);
  return hipGetLastError();
}

#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include "quant_tables.cuh"
#include "gguf.hpp"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// Q8_1 Activation Block (32 elements -> 40 bytes, 100% 4-byte aligned for dp4a!)
// ============================================================================
struct block_q8_1_fast {
    float d;          // scale = max_abs / 127
    float s;          // d * sum(qs[0..31])
    int8_t qs[32];    // quantized int8 activations
};
static_assert(sizeof(block_q8_1_fast) == 40, "block_q8_1_fast");

// ============================================================================
// SM 8.6 Hardware PTX / Warp Helpers
// ============================================================================
static __device__ __forceinline__ int dp4a_s8_s8(int a, int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ int dp4a_u8_s8(uint32_t a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Zero-memory-lookup sign expansion:
// 1) ksigns_fast(s7): exact 8-bit even-parity sign byte (replaces ksigns_iq2xs[128] L1 lookup!)
// 2) sign_mask_fast(s4): expands 4 sign bits to 4 byte masks 0xFF/0x00 in 3 ALU ops!
static __device__ __forceinline__ uint32_t ksigns_fast(uint32_t s7) {
    return s7 | ((uint32_t)(__popc(s7) & 1) << 7);
}

static __device__ __forceinline__ int dp4a_signed_grid4(uint32_t g4, uint32_t sign4, int x4) {
    const uint32_t m_neg = ((sign4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    int pos = dp4a_u8_s8(g4 & ~m_neg, x4, 0);
    int neg = dp4a_u8_s8(g4 &  m_neg, x4, 0);
    return pos - neg;
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

static __device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
static __device__ __forceinline__ float fast_silu(float x)    { return x / (1.0f + __expf(-x)); }
static __device__ __forceinline__ float fast_softplus(float x){ return x > 20.0f ? x : log1pf(__expf(x)); }

// Fast 2-byte-aligned uint32 load (for 34/66/74/82/98/210-byte GGML structs -> 2x fewer LDG ops!)
static __device__ __forceinline__ uint32_t load_u32_u16(const void * p) {
    const uint16_t * h = (const uint16_t *)p;
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Fast 4-byte-aligned K4 scale/min unpack (loads 12-byte scales[] using 3 aligned uint32 loads!)
static __device__ __forceinline__ void get_scale_min_k4_aligned(
        int il, const uint8_t * scales, uint8_t & sc0, uint8_t & m0, uint8_t & sc1, uint8_t & m1) {
    // block_q4_K / block_q5_K are 16-byte aligned (144 / 176 B); scales is at offset 4 (4-byte aligned!)
    const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t *>(scales + 0));
    const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t *>(scales + 4));
    if (il < 2) {
        const int sh0 = (2 * il) * 8;
        const int sh1 = sh0 + 8;
        sc0 = (s0 >> sh0) & 63; m0 = (s1 >> sh0) & 63;
        sc1 = (s0 >> sh1) & 63; m1 = (s1 >> sh1) & 63;
    } else {
        const uint32_t s2 = __ldg(reinterpret_cast<const uint32_t *>(scales + 8));
        const int k0 = 2 * il - 4; // 0 or 2
        const int sh0 = k0 * 8;
        const int sh1 = (k0 + 1) * 8;
        const uint32_t b0 = (s2 >> sh0) & 0xFF;
        const uint32_t b1 = (s2 >> sh1) & 0xFF;
        sc0 = (b0 & 0xF) | (((s0 >> (sh0 + 6)) & 3) << 4);
        m0  = (b0 >> 4)  | (((s1 >> (sh0 + 6)) & 3) << 4);
        sc1 = (b1 & 0xF) | (((s0 >> (sh1 + 6)) & 3) << 4);
        m1  = (b1 >> 4)  | (((s1 >> (sh1 + 6)) & 3) << 4);
    }
}

// ============================================================================
// Quantize FP32 -> Q8_1 (standalone + fused helpers!)
// ============================================================================
static __device__ __forceinline__ void warp_quantize_q8_1(float v, block_q8_1_fast * dst_blk, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * inv_d);

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down_sync(0xffffffff, qsum, off);

    dst_blk->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst_blk->d = d;
        dst_blk->s = d * (float)qsum;
    }
}

__global__ void quantize_q8_1_kernel(const float * __restrict__ x, block_q8_1_fast * __restrict__ out, int n) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int idx  = warp * 32 + lane;
    if (warp * 32 >= n) return;
    warp_quantize_q8_1((idx < n) ? x[idx] : 0.0f, out + warp, lane);
}

inline void launch_quantize_q8_1(const float * x, block_q8_1_fast * out, int n, cudaStream_t stream) {
    quantize_q8_1_kernel<<<(n + 127) / 128, 128, 0, stream>>>(x, out, n);
}

// ============================================================================
// Vectorized SM 8.6 Hardware __dp4a Dot-Product Helpers
// ============================================================================
static __device__ __forceinline__ float dot_q8_0_q8_1_range(
        const block_q8_0 * row, const block_q8_1_fast * xq, int b_start, int b_end, int lane) {
    const int blk_in_w = lane >> 3;
    const int sub      = (lane & 7) * 4;
    float acc = 0.0f;
    for (int b = b_start + blk_in_w; b < b_end; b += 4) {
        const block_q8_0 * wb = row + b;
        const block_q8_1_fast * xb = xq + b;
        const int w4 = (int)load_u32_u16(wb->qs + sub);
        const int x4 = *reinterpret_cast<const int *>(xb->qs + sub);
        const int dot = dp4a_s8_s8(w4, x4, 0);
        acc = fmaf(__half2float(__ldg(&wb->d)) * xb->d, (float)dot, acc);
    }
    return acc;
}

static __device__ __forceinline__ float dot_q4_k_q8_1_range(
        const block_q4_K * row, const block_q8_1_fast * xq, int b_start, int b_end, int lane) {
    const int il = lane >> 3; // 0..3
    const int ir = lane & 7;  // 0..7
    float acc = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const block_q4_K * wb = row + b;
        const half2 dm = __ldg(&wb->dm);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_aligned(il, wb->scales, sc0, m0, sc1, m1);

        // block_q4_K is 144 B (16-byte aligned!), qs starts at offset 16 -> native 32-bit aligned LDG!
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(wb->qs + 32 * il + 4 * ir));
        const uint32_t q_lo =  q4       & 0x0F0F0F0Fu;
        const uint32_t q_hi = (q4 >> 4) & 0x0F0F0F0Fu;

        const block_q8_1_fast * xb0 = xq + b * 8 + 2 * il + 0;
        const block_q8_1_fast * xb1 = xq + b * 8 + 2 * il + 1;
        const int x0 = *reinterpret_cast<const int *>(xb0->qs + 4 * ir);
        const int x1 = *reinterpret_cast<const int *>(xb1->qs + 4 * ir);

        acc = fmaf(dall * (float)sc0 * xb0->d, (float)dp4a_u8_s8(q_lo, x0, 0), acc);
        acc = fmaf(dall * (float)sc1 * xb1->d, (float)dp4a_u8_s8(q_hi, x1, 0), acc);
        if (ir == 0) {
            acc = fmaf(-dmin * (float)m0, xb0->s, acc);
            acc = fmaf(-dmin * (float)m1, xb1->s, acc);
        }
    }
    return acc;
}

static __device__ __forceinline__ float dot_q5_k_q8_1_range(
        const block_q5_K * row, const block_q8_1_fast * xq, int b_start, int b_end, int lane) {
    const int il = lane >> 3;
    const int ir = lane & 7;
    const uint32_t shift0 = 2 * il;
    const uint32_t shift1 = 2 * il + 1;
    float acc = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const block_q5_K * wb = row + b;
        const half2 dm = __ldg(&wb->dm);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_aligned(il, wb->scales, sc0, m0, sc1, m1);

        // block_q5_K is 176 B (16-byte aligned!), qh at offset 16, qs at offset 48 -> native 32-bit aligned LDG!
        const uint32_t ql = __ldg(reinterpret_cast<const uint32_t *>(wb->qs + 32 * il + 4 * ir));
        const uint32_t qh = __ldg(reinterpret_cast<const uint32_t *>(wb->qh + 4 * ir));

        const uint32_t q_lo = ( ql       & 0x0F0F0F0Fu) | (((qh >> shift0) & 0x01010101u) << 4);
        const uint32_t q_hi = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> shift1) & 0x01010101u) << 4);

        const block_q8_1_fast * xb0 = xq + b * 8 + 2 * il + 0;
        const block_q8_1_fast * xb1 = xq + b * 8 + 2 * il + 1;
        const int x0 = *reinterpret_cast<const int *>(xb0->qs + 4 * ir);
        const int x1 = *reinterpret_cast<const int *>(xb1->qs + 4 * ir);

        acc = fmaf(dall * (float)sc0 * xb0->d, (float)dp4a_u8_s8(q_lo, x0, 0), acc);
        acc = fmaf(dall * (float)sc1 * xb1->d, (float)dp4a_u8_s8(q_hi, x1, 0), acc);
        if (ir == 0) {
            acc = fmaf(-dmin * (float)m0, xb0->s, acc);
            acc = fmaf(-dmin * (float)m1, xb1->s, acc);
        }
    }
    return acc;
}

static __device__ __forceinline__ float dot_q6_k_q8_1_range(
        const block_q6_K * row, const block_q8_1_fast * xq, int b_start, int b_end, int lane) {
    const int qtr    = lane >> 3; // 0..3
    const int r      = lane & 7;  // 0..7
    const int ql_off = (qtr & 1) * 32 + 4 * r;
    const int ql_sh  = (qtr >> 1) * 4;
    const int qh_sh  = qtr * 2;
    const int sc_off = qtr * 2 + (r >> 2);

    float acc = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const block_q6_K * wb = row + b;
        const float d = __half2float(__ldg(&wb->d));
        float b_acc = 0.0f;
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const uint32_t ql = load_u32_u16(wb->ql + 64 * ip + ql_off);
            const uint32_t qh = load_u32_u16(wb->qh + 32 * ip + 4 * r);
            const uint32_t q_u = ((ql >> ql_sh) & 0x0F0F0F0Fu) | (((qh >> qh_sh) & 0x03030303u) << 4);
            const block_q8_1_fast * xb = xq + b * 8 + 4 * ip + qtr;
            const int x4 = *reinterpret_cast<const int *>(xb->qs + 4 * r);
            const int dot_s = dp4a_u8_s8(q_u, x4, 0) - (dp4a_u8_s8(0x01010101u, x4, 0) << 5);
            const int sc = (int)__ldg(&wb->scales[8 * ip + sc_off]);
            b_acc = fmaf((float)sc * xb->d, (float)dot_s, b_acc);
        }
        acc = fmaf(d, b_acc, acc);
    }
    return acc;
}

static __device__ __forceinline__ float dot_iq2_xxs_q8_1(
        const block_iq2_xxs * row, const block_q8_1_fast * xq, int nb, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_xxs * blk = row + b;
        const uint16_t * q2 = blk->qs + 4 * ib;
        const uint8_t grid_i = (il < 2) ? (uint8_t)((__ldg(q2) >> (8 * il)) & 0xFF)
                                        : (uint8_t)((__ldg(q2 + 1) >> (8 * (il - 2))) & 0xFF);
        const uint64_t g64 = __ldg(iq2xxs_grid + grid_i);
        const uint32_t aux32 = (uint32_t)__ldg(q2 + 2) | ((uint32_t)__ldg(q2 + 3) << 16);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
        const uint32_t signs = ksigns_fast((aux32 >> (7 * il)) & 127);

        const block_q8_1_fast * xb = xq + b * 8 + ib;
        const int x_lo = *reinterpret_cast<const int *>(xb->qs + 8 * il + 0);
        const int x_hi = *reinterpret_cast<const int *>(xb->qs + 8 * il + 4);

        const int dot = dp4a_signed_grid4((uint32_t)(g64 & 0xFFFFFFFFu), signs & 0xFu, x_lo)
                      + dp4a_signed_grid4((uint32_t)(g64 >> 32),          signs >> 4,   x_hi);
        acc = fmaf(d * xb->d, (float)dot, acc);
    }
    return acc;
}

static __device__ __forceinline__ float dot_iq2_xs_q8_1(
        const block_iq2_xs * row, const block_q8_1_fast * xq, int nb, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_xs * blk = row + b;
        const uint16_t q = __ldg(blk->qs + 4 * ib + il);
        const uint64_t g64 = __ldg(iq2xs_grid + (q & 511));
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)((__ldg(&blk->scales[ib]) >> (4 * (il >> 1))) & 0xF)) * 0.25f;
        const uint32_t signs = ksigns_fast(q >> 9);

        const block_q8_1_fast * xb = xq + b * 8 + ib;
        const int x_lo = *reinterpret_cast<const int *>(xb->qs + 8 * il + 0);
        const int x_hi = *reinterpret_cast<const int *>(xb->qs + 8 * il + 4);

        const int dot = dp4a_signed_grid4((uint32_t)(g64 & 0xFFFFFFFFu), signs & 0xFu, x_lo)
                      + dp4a_signed_grid4((uint32_t)(g64 >> 32),          signs >> 4,   x_hi);
        acc = fmaf(d * xb->d, (float)dot, acc);
    }
    return acc;
}

static __device__ __forceinline__ float dot_iq2_s_q8_1(
        const block_iq2_s * row, const block_q8_1_fast * xq, int nb, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_s * blk = row + b;
        const int gidx = (int)__ldg(&blk->qs[4 * ib + il]) | (((int)__ldg(&blk->qh[ib]) << (8 - 2 * il)) & 0x300);
        const uint64_t g64 = __ldg(iq2s_grid + gidx);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)((__ldg(&blk->scales[ib]) >> (4 * (il >> 1))) & 0xF)) * 0.25f;
        const uint32_t signs = __ldg(&blk->qs[32 + 4 * ib + il]);

        const block_q8_1_fast * xb = xq + b * 8 + ib;
        const int x_lo = *reinterpret_cast<const int *>(xb->qs + 8 * il + 0);
        const int x_hi = *reinterpret_cast<const int *>(xb->qs + 8 * il + 4);

        const int dot = dp4a_signed_grid4((uint32_t)(g64 & 0xFFFFFFFFu), signs & 0xFu, x_lo)
                      + dp4a_signed_grid4((uint32_t)(g64 >> 32),          signs >> 4,   x_hi);
        acc = fmaf(d * xb->d, (float)dot, acc);
    }
    return acc;
}

static __device__ __forceinline__ float dot_iq3_xxs_q8_1(
        const block_iq3_xxs * row, const block_q8_1_fast * xq, int nb, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_iq3_xxs * blk = row + b;
        const uint16_t q16 = __ldg(reinterpret_cast<const uint16_t *>(blk->qs + 8 * ib + 2 * il));
        const uint32_t g1 = __ldg(iq3xxs_grid + (q16 & 0xFF));
        const uint32_t g2 = __ldg(iq3xxs_grid + (q16 >> 8));
        const uint32_t aux32 = load_u32_u16(blk->qs + 64 + 4 * ib);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const uint32_t signs = ksigns_fast((aux32 >> (7 * il)) & 127);

        const block_q8_1_fast * xb = xq + b * 8 + ib;
        const int x_lo = *reinterpret_cast<const int *>(xb->qs + 8 * il + 0);
        const int x_hi = *reinterpret_cast<const int *>(xb->qs + 8 * il + 4);

        const int dot = dp4a_signed_grid4(g1, signs & 0xFu, x_lo)
                      + dp4a_signed_grid4(g2, signs >> 4,   x_hi);
        acc = fmaf(d * xb->d, (float)dot, acc);
    }
    return acc;
}

// ============================================================================
// High-Occupancy GEMV Kernels:
//  - Split-K (4 warps per row = 1 CTA per row!) when M <= 512 and K >= 2048
//    (saturates all 28 SMs on HC down_inject M=260,K=8192 & Router M=256,K=2048!)
//  - 4 warps = 4 rows per block when M > 512 (caches xq in smem when K <= 4096!)
// ============================================================================
template <int TYPE>
__global__ void gemv_dp4a_splitk_kernel(const void * __restrict__ W,
                                        const block_q8_1_fast * __restrict__ xq,
                                        float * __restrict__ y,
                                        int M, int K, float out_scale) {
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;

    float acc = 0.0f;
    if constexpr (TYPE == GGML_Q8_0) {
        const int nb = K / 32;
        const int chunk = (nb + 3) / 4;
        const int b0 = warp * chunk;
        const int b1 = min(b0 + chunk, nb);
        acc = dot_q8_0_q8_1_range((const block_q8_0 *)W + (size_t)row * nb, xq, b0, b1, lane);
    } else if constexpr (TYPE == GGML_Q4_K) {
        const int nb = K / 256;
        const int chunk = (nb + 3) / 4;
        const int b0 = warp * chunk;
        const int b1 = min(b0 + chunk, nb);
        acc = dot_q4_k_q8_1_range((const block_q4_K *)W + (size_t)row * nb, xq, b0, b1, lane);
    } else if constexpr (TYPE == GGML_Q6_K) {
        const int nb = K / 256;
        const int chunk = (nb + 3) / 4;
        const int b0 = warp * chunk;
        const int b1 = min(b0 + chunk, nb);
        acc = dot_q6_k_q8_1_range((const block_q6_K *)W + (size_t)row * nb, xq, b0, b1, lane);
    } else if constexpr (TYPE == GGML_Q5_K) {
        const int nb = K / 256;
        const int chunk = (nb + 3) / 4;
        const int b0 = warp * chunk;
        const int b1 = min(b0 + chunk, nb);
        acc = dot_q5_k_q8_1_range((const block_q5_K *)W + (size_t)row * nb, xq, b0, b1, lane);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (ws[0] + ws[1] + ws[2] + ws[3]) * out_scale;
}

template <int TYPE>
__global__ void gemv_fp_splitk_kernel(const void * __restrict__ W,
                                      const float * __restrict__ x,
                                      float * __restrict__ y,
                                      int M, int K, float out_scale) {
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    if constexpr (TYPE == GGML_F32) {
        const float * wrow = (const float *)W + (size_t)row * K;
        for (int i = tid * 4; i < K; i += 512) {
            const float4 wv = __ldg(reinterpret_cast<const float4 *>(wrow + i));
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + i));
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else if constexpr (TYPE == GGML_BF16) {
        const __nv_bfloat16 * wrow = (const __nv_bfloat16 *)W + (size_t)row * K;
        for (int i = tid * 4; i < K; i += 512) {
            const __nv_bfloat162 b0 = __ldg(reinterpret_cast<const __nv_bfloat162 *>(wrow + i));
            const __nv_bfloat162 b1 = __ldg(reinterpret_cast<const __nv_bfloat162 *>(wrow + i + 2));
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + i));
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            acc = fmaf(f0.x, xv.x, acc);
            acc = fmaf(f0.y, xv.y, acc);
            acc = fmaf(f1.x, xv.z, acc);
            acc = fmaf(f1.y, xv.w, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) y[row] = (ws[0] + ws[1] + ws[2] + ws[3]) * out_scale;
}

// 4-Row-Per-Block High-Occupancy GEMV (1 warp per row, compact smem-cached Q8_1!)
template <int TYPE>
__global__ void gemv_dp4a_4row_kernel(const void * __restrict__ W,
                                      const block_q8_1_fast * __restrict__ xq_g,
                                      float * __restrict__ y,
                                      int M, int K, float out_scale) {
    extern __shared__ block_q8_1_fast sxq[];
    const int n_q8 = K >> 5;
    const int total_ints = (n_q8 * sizeof(block_q8_1_fast)) >> 2;
    const int * src_i = reinterpret_cast<const int *>(xq_g);
    int * dst_i = reinterpret_cast<int *>(sxq);
    for (int i = threadIdx.x; i < total_ints; i += 128) dst_i[i] = src_i[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= M) return;

    float acc = 0.0f;
    if constexpr (TYPE == GGML_Q4_K) {
        const int nb = K >> 8;
        acc = dot_q4_k_q8_1_range((const block_q4_K *)W + (size_t)row * nb, sxq, 0, nb, lane);
    } else if constexpr (TYPE == GGML_Q5_K) {
        const int nb = K >> 8;
        acc = dot_q5_k_q8_1_range((const block_q5_K *)W + (size_t)row * nb, sxq, 0, nb, lane);
    } else if constexpr (TYPE == GGML_Q6_K) {
        const int nb = K >> 8;
        acc = dot_q6_k_q8_1_range((const block_q6_K *)W + (size_t)row * nb, sxq, 0, nb, lane);
    } else if constexpr (TYPE == GGML_Q8_0) {
        const int nb = K >> 5;
        acc = dot_q8_0_q8_1_range((const block_q8_0 *)W + (size_t)row * nb, sxq, 0, nb, lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc * out_scale;
}

// Fused FP16 Router + Shared-Expert Gate GEMV ([257, 2048] half -> 256 moe_logits + 1 shexp_gate!)
__global__ void router_shexp_fp16_gemv_kernel(const half * __restrict__ W,
                                              const float * __restrict__ x,
                                              float * __restrict__ moe_logits,
                                              float * __restrict__ shexp_gate,
                                              int n_expert, int K) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x; // 128 threads
    for (int i = tid * 4; i < K; i += 512) {
        *reinterpret_cast<float4 *>(sx + i) = __ldg(reinterpret_cast<const float4 *>(x + i));
    }
    __syncthreads();

    const int row  = blockIdx.x; // 0 .. n_expert (256 = shexp_gate)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const half * wrow = W + (size_t)row * K;

    float acc = 0.0f;
    for (int i = tid * 8; i < K; i += 1024) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wrow + i));
        const float4 x0 = *reinterpret_cast<const float4 *>(sx + i);
        const float4 x1 = *reinterpret_cast<const float4 *>(sx + i + 4);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&wv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&wv.w));
        acc = fmaf(f0.x, x0.x, acc); acc = fmaf(f0.y, x0.y, acc);
        acc = fmaf(f1.x, x0.z, acc); acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc); acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc); acc = fmaf(f3.y, x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float sum = ws[0] + ws[1] + ws[2] + ws[3];
        if (row < n_expert) moe_logits[row] = sum;
        else                shexp_gate[0]   = sum;
    }
}

inline void launch_gemv_q8(const void * W, uint32_t type,
                           const block_q8_1_fast * xq, const float * xf,
                           float * y, int M, int K, float out_scale, cudaStream_t stream) {
    if (type == GGML_F32) {
        gemv_fp_splitk_kernel<GGML_F32><<<M, 128, 0, stream>>>(W, xf, y, M, K, out_scale);
        return;
    }
    if (type == GGML_BF16) {
        gemv_fp_splitk_kernel<GGML_BF16><<<M, 128, 0, stream>>>(W, xf, y, M, K, out_scale);
        return;
    }
    if (M <= 512 && K >= 1024) {
        switch (type) {
            case GGML_Q8_0: gemv_dp4a_splitk_kernel<GGML_Q8_0><<<M, 128, 0, stream>>>(W, xq, y, M, K, out_scale); return;
            case GGML_Q4_K: gemv_dp4a_splitk_kernel<GGML_Q4_K><<<M, 128, 0, stream>>>(W, xq, y, M, K, out_scale); return;
            case GGML_Q5_K: gemv_dp4a_splitk_kernel<GGML_Q5_K><<<M, 128, 0, stream>>>(W, xq, y, M, K, out_scale); return;
            case GGML_Q6_K: gemv_dp4a_splitk_kernel<GGML_Q6_K><<<M, 128, 0, stream>>>(W, xq, y, M, K, out_scale); return;
            default: break;
        }
    }
    size_t smem = (size_t)(K >> 5) * sizeof(block_q8_1_fast);
    dim3 grid((M + 3) / 4), block(128);
    switch (type) {
        case GGML_Q4_K: gemv_dp4a_4row_kernel<GGML_Q4_K><<<grid, block, smem, stream>>>(W, xq, y, M, K, out_scale); break;
        case GGML_Q5_K: gemv_dp4a_4row_kernel<GGML_Q5_K><<<grid, block, smem, stream>>>(W, xq, y, M, K, out_scale); break;
        case GGML_Q6_K: gemv_dp4a_4row_kernel<GGML_Q6_K><<<grid, block, smem, stream>>>(W, xq, y, M, K, out_scale); break;
        case GGML_Q8_0: gemv_dp4a_4row_kernel<GGML_Q8_0><<<grid, block, smem, stream>>>(W, xq, y, M, K, out_scale); break;
        default: fprintf(stderr, "Unsupported GEMV type %u\n", type); exit(1);
    }
}

// ============================================================================
// Warp-Parallel Top-8 Softmax Router (replaces 2048-iter serial thread-0 loop!)
// ============================================================================
__global__ void moe_softmax_topk8_kernel(const float * __restrict__ logits,
                                         int32_t * __restrict__ topk_ids,
                                         float * __restrict__ topk_w,
                                         int n_expert) {
    // 1 block of 256 threads (8 warps): parallel max, parallel exp/sum, parallel 8-round argmax!
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float v = (tid < n_expert) ? logits[tid] : -1e30f;

    __shared__ float wval[8];
    __shared__ int32_t wid[8];

    float lm = warp_reduce_max(v);
    if (lane == 0) wval[warp] = lm;
    __syncthreads();
    lm = (tid < 8) ? wval[tid] : -1e30f;
    if (tid < 32) {
        lm = warp_reduce_max(lm);
        if (tid == 0) wval[0] = lm;
    }
    __syncthreads();
    const float max_v = wval[0];

    float p = (tid < n_expert) ? __expf(v - max_v) : 0.0f;
    float ls = warp_reduce_sum(p);
    if (lane == 0) wval[warp] = ls;
    __syncthreads();
    ls = (tid < 8) ? wval[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wval[0] = 1.0f / ls;
    }
    __syncthreads();
    p *= wval[0];

    // 8 parallel argmax rounds across all 256 threads (only 8 iterations instead of 2048!)
    __shared__ float top_p[8];
    __shared__ int32_t top_i[8];
    for (int k = 0; k < 8; ++k) {
        float bv = p;
        int32_t bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wval[warp] = bv; wid[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gbv = wval[0]; int32_t gbi = wid[0];
            for (int w = 1; w < 8; ++w) {
                if (wval[w] > gbv || (wval[w] == gbv && wid[w] < gbi)) { gbv = wval[w]; gbi = wid[w]; }
            }
            top_p[k] = gbv;
            top_i[k] = gbi;
        }
        __syncthreads();
        if (tid == top_i[k]) p = -2.0f;
    }
    if (tid < 8) {
        float w_sum = top_p[0] + top_p[1] + top_p[2] + top_p[3] + top_p[4] + top_p[5] + top_p[6] + top_p[7];
        topk_ids[tid] = top_i[tid];
        topk_w[tid]   = top_p[tid] / fmaxf(w_sum, 6.103515625e-5f);
    }
}

// 8-Expert Gate + Up + SiLU(gate)*up: caches compact Q8_1 (2.5 KB) in shared memory!
template <int TYPE>
__global__ void moe_gate_up_silu_dp4a_kernel(const void * const * __restrict__ gate_ptrs,
                                             const void * const * __restrict__ up_ptrs,
                                             const int32_t * __restrict__ topk_ids,
                                             const block_q8_1_fast * __restrict__ xq_g,
                                             float * __restrict__ hidden,
                                             int n_ff, int K) {
    extern __shared__ block_q8_1_fast sxq[];
    const int total_ints = ((K >> 5) * sizeof(block_q8_1_fast)) >> 2;
    const int * src_i = reinterpret_cast<const int *>(xq_g);
    int * dst_i = reinterpret_cast<int *>(sxq);
    for (int i = threadIdx.x; i < total_ints; i += 128) dst_i[i] = src_i[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int k    = blockIdx.y;
    if (row >= n_ff) return;

    const int eid = topk_ids[k];
    const void * wg = gate_ptrs[eid];
    const void * wu = up_ptrs[eid];
    const int nb = K >> 8;

    float g = 0.0f, u = 0.0f;
    if constexpr (TYPE == GGML_IQ2_XXS) {
        g = dot_iq2_xxs_q8_1((const block_iq2_xxs *)wg + (size_t)row * nb, sxq, nb, lane);
        u = dot_iq2_xxs_q8_1((const block_iq2_xxs *)wu + (size_t)row * nb, sxq, nb, lane);
    } else if constexpr (TYPE == GGML_IQ2_XS) {
        g = dot_iq2_xs_q8_1((const block_iq2_xs *)wg + (size_t)row * nb, sxq, nb, lane);
        u = dot_iq2_xs_q8_1((const block_iq2_xs *)wu + (size_t)row * nb, sxq, nb, lane);
    } else if constexpr (TYPE == GGML_IQ2_S) {
        g = dot_iq2_s_q8_1((const block_iq2_s *)wg + (size_t)row * nb, sxq, nb, lane);
        u = dot_iq2_s_q8_1((const block_iq2_s *)wu + (size_t)row * nb, sxq, nb, lane);
    } else if constexpr (TYPE == GGML_IQ3_XXS) {
        g = dot_iq3_xxs_q8_1((const block_iq3_xxs *)wg + (size_t)row * nb, sxq, nb, lane);
        u = dot_iq3_xxs_q8_1((const block_iq3_xxs *)wu + (size_t)row * nb, sxq, nb, lane);
    } else if constexpr (TYPE == GGML_Q4_K) {
        g = dot_q4_k_q8_1_range((const block_q4_K *)wg + (size_t)row * nb, sxq, 0, nb, lane);
        u = dot_q4_k_q8_1_range((const block_q4_K *)wu + (size_t)row * nb, sxq, 0, nb, lane);
    }
    g = warp_reduce_sum(g);
    u = warp_reduce_sum(u);
    if (lane == 0) hidden[k * n_ff + row] = fast_silu(g) * u;
}

// 8-Expert Down + Fused Q8_0 Shared Expert Down + Weighted Sum: caches 5.6 KB hidden_q8 in smem & reduces ONCE!
template <int TYPE>
__global__ void moe_down_reduce_dp4a_kernel(const void * const * __restrict__ down_ptrs,
                                            const int32_t * __restrict__ topk_ids,
                                            const float * __restrict__ topk_w,
                                            const block_q8_1_fast * __restrict__ hidden_q8_g,
                                            const block_q8_0 * __restrict__ shexp_down_q8,
                                            const float * __restrict__ shexp_out,
                                            const float * __restrict__ shexp_gate_logit,
                                            float * __restrict__ out,
                                            int n_embd, int n_ff) {
    extern __shared__ block_q8_1_fast sh_q8[];
    const int q8_stride = n_ff >> 5;
    const int n_vecs = (shexp_down_q8 != nullptr) ? 9 : 8;
    const int total_ints = (n_vecs * q8_stride * sizeof(block_q8_1_fast)) >> 2;
    const int * src_i = reinterpret_cast<const int *>(hidden_q8_g);
    int * dst_i = reinterpret_cast<int *>(sh_q8);
    for (int i = threadIdx.x; i < total_ints; i += 128) dst_i[i] = src_i[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int nb = n_ff >> 8;
    float lane_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int eid = topk_ids[k];
        const void * wd = down_ptrs[eid];
        const block_q8_1_fast * hk = sh_q8 + k * q8_stride;
        float d = 0.0f;
        if constexpr (TYPE == GGML_IQ2_XXS) {
            d = dot_iq2_xxs_q8_1((const block_iq2_xxs *)wd + (size_t)row * nb, hk, nb, lane);
        } else if constexpr (TYPE == GGML_IQ2_XS) {
            d = dot_iq2_xs_q8_1((const block_iq2_xs *)wd + (size_t)row * nb, hk, nb, lane);
        } else if constexpr (TYPE == GGML_IQ2_S) {
            d = dot_iq2_s_q8_1((const block_iq2_s *)wd + (size_t)row * nb, hk, nb, lane);
        } else if constexpr (TYPE == GGML_IQ3_XXS) {
            d = dot_iq3_xxs_q8_1((const block_iq3_xxs *)wd + (size_t)row * nb, hk, nb, lane);
        } else if constexpr (TYPE == GGML_Q4_K) {
            d = dot_q4_k_q8_1_range((const block_q4_K *)wd + (size_t)row * nb, hk, 0, nb, lane);
        }
        lane_acc = fmaf(topk_w[k], d, lane_acc);
    }
    const float sh_g = fast_sigmoid(shexp_gate_logit[0]);
    if (shexp_down_q8 != nullptr) {
        const float d_sh = dot_q8_0_q8_1_range(shexp_down_q8 + (size_t)row * q8_stride, sh_q8 + 8 * q8_stride, 0, q8_stride, lane);
        lane_acc = fmaf(sh_g, d_sh, lane_acc);
    }
    // Single warp reduction across all 8 routed experts (+ fused shared expert)!
    const float total = warp_reduce_sum(lane_acc);
    if (lane == 0) {
        out[row] = (shexp_down_q8 != nullptr) ? total : (total + sh_g * shexp_out[row]);
    }
}

template <int TYPE>
__global__ void shexp_gate_up_silu_dp4a_kernel(const void * __restrict__ wg,
                                               const void * __restrict__ wu,
                                               const block_q8_1_fast * __restrict__ xq_g,
                                               float * __restrict__ hidden,
                                               int n_ff, int K) {
    extern __shared__ block_q8_1_fast sxq[];
    const int total_ints = ((K >> 5) * sizeof(block_q8_1_fast)) >> 2;
    const int * src_i = reinterpret_cast<const int *>(xq_g);
    int * dst_i = reinterpret_cast<int *>(sxq);
    for (int i = threadIdx.x; i < total_ints; i += 64) dst_i[i] = src_i[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 2 + warp;
    if (row >= n_ff) return;

    float g = 0.0f, u = 0.0f;
    if constexpr (TYPE == GGML_Q8_0) {
        const int nb = K >> 5;
        g = dot_q8_0_q8_1_range((const block_q8_0 *)wg + (size_t)row * nb, sxq, 0, nb, lane);
        u = dot_q8_0_q8_1_range((const block_q8_0 *)wu + (size_t)row * nb, sxq, 0, nb, lane);
    } else if constexpr (TYPE == GGML_Q4_K) {
        const int nb = K >> 8;
        g = dot_q4_k_q8_1_range((const block_q4_K *)wg + (size_t)row * nb, sxq, 0, nb, lane);
        u = dot_q4_k_q8_1_range((const block_q4_K *)wu + (size_t)row * nb, sxq, 0, nb, lane);
    }
    g = warp_reduce_sum(g);
    u = warp_reduce_sum(u);
    if (lane == 0) hidden[row] = fast_silu(g) * u;
}

// ============================================================================
// Fused Hyper-Connection + Q8_1 Kernels (cuts ~240 tiny kernel launches/token!)
// ============================================================================
// Fused: Grouped RMSNorm -> xn[hc, n_embd] AND quantize directly into xq[hc*64]!
__global__ void grouped_rms_norm_q8_kernel(const float * __restrict__ x,
                                           const float * __restrict__ w,
                                           float * out,
                                           block_q8_1_fast * __restrict__ out_q8,
                                           int n_embd, float eps) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * xc = x + c * n_embd;
    const float * wc = w + c * n_embd;
    float * oc = out + c * n_embd;

    float sum2 = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = xc[i];
        sum2 = fmaf(v, v, sum2);
    }
    __shared__ float wsum[8];
    float ls = warp_reduce_sum(sum2);
    if (lane == 0) wsum[warp] = ls;
    __syncthreads();
    ls = (tid < 8) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wsum[0] = rsqrtf(ls / (float)n_embd + eps);
    }
    __syncthreads();
    const float scale = wsum[0];

    const int n_blocks = n_embd >> 5; // 64 blocks of 32
    block_q8_1_fast * q_base = out_q8 + c * n_blocks;
    for (int b = warp; b < n_blocks; b += 8) {
        const int idx = b * 32 + lane;
        const float val = xc[idx] * scale * wc[idx];
        oc[idx] = val;
        if (out_q8) warp_quantize_q8_1(val, q_base + b, lane);
    }
}

// Fused: SiLU(lo[0..255]) + quantize_q8_1(lo -> d_xq[0..7]) in 1 block of 256 threads!
__global__ void silu_quantize_q8_kernel(float * __restrict__ x, block_q8_1_fast * __restrict__ out_q8, int n) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid >= n) return;
    const float v = fast_silu(x[tid]);
    x[tid] = v;
    warp_quantize_q8_1(v, out_q8 + warp, lane);
}

// Fused: HC Gate Collapse -> mixed[2048] AND quantize directly into d_xq[0..63]!
// Grid: 16 blocks, Block: 128 threads (4 warps = 4 Q8_1 blocks of 32!)
__global__ void hc_gate_collapse_q8_kernel(const float * __restrict__ xn,
                                           const float * __restrict__ gate,
                                           float * __restrict__ mixed,
                                           block_q8_1_fast * __restrict__ out_q8,
                                           int n_embd, int hc) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int i = warp * 32 + lane;
    if (i >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const int idx = c * n_embd + i;
        acc = fmaf(xn[idx], fast_sigmoid(gate[idx]), acc);
    }
    const float val = acc * (1.0f / (float)hc);
    mixed[i] = val;
    warp_quantize_q8_1(val, out_q8 + warp, lane);
}

__global__ void hc_combine_kernel(float * __restrict__ res_hc,
                                  const float * __restrict__ block_out,
                                  const float * __restrict__ inject,
                                  int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float bo = block_out[i];
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * fast_sigmoid(inject[c]);
        res_hc[c * n_embd + i] = fmaf(bo, w, res_hc[c * n_embd + i]);
    }
}

// Fused: HC Combine + Grouped RMSNorm + Q8_1 Quantization (eliminates 80 launches + 5.1 MB VRAM traffic/token!)
__global__ void hc_combine_rms_norm_q8_kernel(float * __restrict__ res_hc,
                                              const float * __restrict__ block_out,
                                              const float * __restrict__ inject,
                                              const float * __restrict__ w_norm,
                                              float * __restrict__ out,
                                              block_q8_1_fast * __restrict__ out_q8,
                                              int n_embd, float eps) {
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float * xc = res_hc + c * n_embd;
    const float * wc = w_norm + c * n_embd;
    float * oc = out + c * n_embd;
    const float w_inj = 2.0f * fast_sigmoid(inject[c]);

    float sum2 = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = fmaf(block_out[i], w_inj, xc[i]);
        xc[i] = v;
        sum2 = fmaf(v, v, sum2);
    }
    __shared__ float wsum[8];
    float ls = warp_reduce_sum(sum2);
    if (lane == 0) wsum[warp] = ls;
    __syncthreads();
    ls = (tid < 8) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wsum[0] = rsqrtf(ls / (float)n_embd + eps);
    }
    __syncthreads();
    const float scale = wsum[0];

    const int n_blocks = n_embd >> 5;
    block_q8_1_fast * q_base = out_q8 + c * n_blocks;
    for (int b = warp; b < n_blocks; b += 8) {
        const int idx = b * 32 + lane;
        const float val = xc[idx] * scale * wc[idx];
        oc[idx] = val;
        warp_quantize_q8_1(val, q_base + b, lane);
    }
}

__global__ void hc_init_kernel(const float * __restrict__ emb, float * __restrict__ res_hc, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float v = emb[i];
    for (int c = 0; c < hc; ++c) res_hc[c * n_embd + i] = v;
}

// ============================================================================
// PLE (Per-Layer Embedding) Kernels (Layer 1 only)
// ============================================================================
__global__ void ple_gate_value_kernel(const float * __restrict__ key_n,
                                      const float * __restrict__ qry_n,
                                      const float * __restrict__ val,
                                      float * __restrict__ gated,
                                      int n_embd) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float * kc = key_n + c * n_embd;
    const float * qc = qry_n + c * n_embd;

    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) dot = fmaf(kc[i], qc[i], dot);
    __shared__ float wsum[8];
    float ls = warp_reduce_sum(dot);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 8) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) {
            float s = ls * rsqrtf((float)n_embd);
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            wsum[0] = fast_sigmoid(sgn * mag);
        }
    }
    __syncthreads();
    const float g = wsum[0];
    float * oc = gated + c * n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) oc[i] = val[i] * g;
}

__global__ void ple_conv_add_kernel(const float * __restrict__ normed,
                                    const float * __restrict__ gated,
                                    const half * __restrict__ conv_w,
                                    float * __restrict__ hist,
                                    float * __restrict__ res_hc,
                                    int hc_dim) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    const float h0 = hist[0 * hc_dim + ch], h1 = hist[1 * hc_dim + ch], h2 = hist[2 * hc_dim + ch];
    const float h3 = hist[3 * hc_dim + ch], h4 = hist[4 * hc_dim + ch], h5 = hist[5 * hc_dim + ch];
    const float h6 = hist[6 * hc_dim + ch], h7 = hist[7 * hc_dim + ch], h8 = hist[8 * hc_dim + ch];
    const float cur = normed[ch];

    const half * w = conv_w + ch * 4;
    float y = __half2float(w[0]) * h0 + __half2float(w[1]) * h3
            + __half2float(w[2]) * h6 + __half2float(w[3]) * cur;

    hist[0 * hc_dim + ch] = h1; hist[1 * hc_dim + ch] = h2; hist[2 * hc_dim + ch] = h3;
    hist[3 * hc_dim + ch] = h4; hist[4 * hc_dim + ch] = h5; hist[5 * hc_dim + ch] = h6;
    hist[6 * hc_dim + ch] = h7; hist[7 * hc_dim + ch] = h8; hist[8 * hc_dim + ch] = cur;
    res_hc[ch] += gated[ch] + fast_silu(y);
}

// ============================================================================
// Gated DeltaNet Linear Attention Kernels (30 recurrent layers)
// ============================================================================
// Fused GDN Conv1D + SiLU + QK L2-Norm + Beta/Gate (eliminates 30 kernel launches & global round-trip!)
__global__ void gdn_conv1d_silu_l2norm_kernel(const float * __restrict__ qkv_in,
                                              const float * __restrict__ conv_w,
                                              float * __restrict__ conv_state,
                                              float * __restrict__ conv_out,
                                              const float * __restrict__ ba,
                                              const float * __restrict__ ssm_dt,
                                              const float * __restrict__ ssm_a,
                                              float * __restrict__ beta_out,
                                              float * __restrict__ gate_out,
                                              float eps) {
    // Grid: 64 blocks of 128 threads (8192 channels total: blocks 0..31 = Q/K heads 0..31, blocks 32..63 = V)
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int ch  = b * 128 + tid;
    const int channels = 8192;

    const float h0 = conv_state[0 * channels + ch];
    const float h1 = conv_state[1 * channels + ch];
    const float h2 = conv_state[2 * channels + ch];
    const float x  = qkv_in[ch];
    const float * w = conv_w + ch * 4;
    float y = fast_silu(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
    conv_state[0 * channels + ch] = h1;
    conv_state[1 * channels + ch] = h2;
    conv_state[2 * channels + ch] = x;

    if (b < 32) {
        __shared__ float wsum[4];
        float ls = warp_reduce_sum(y * y);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 4) ? wsum[tid] : 0.0f;
        if (tid < 32) {
            ls = warp_reduce_sum(ls);
            if (tid == 0) wsum[0] = rsqrtf(ls + eps);
        }
        __syncthreads();
        conv_out[ch] = y * wsum[0];
        if (tid == 0) {
            beta_out[b] = fast_sigmoid(ba[b]);
            gate_out[b] = fast_softplus(ba[32 + b] + ssm_dt[b]) * ssm_a[b];
        }
    } else {
        conv_out[ch] = y;
    }
}

__global__ void gdn_recurrent_step_kernel(const float * __restrict__ conv_out,
                                          const float * __restrict__ beta_in,
                                          const float * __restrict__ gate_in,
                                          float * __restrict__ ssm_state,
                                          float * __restrict__ attn_out) {
    const int h    = blockIdx.x;
    const int hk   = h & 15;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.y * 4 + warp;

    const float * q = conv_out + hk * 128;
    const float * k = conv_out + 2048 + hk * 128;
    const float v_col = conv_out[4096 + h * 128 + col];
    const float g_val = __expf(gate_in[h]);
    const float b_val = beta_in[h];

    float * s_row = ssm_state + ((size_t)h * 128 + col) * 128;
    float4 s4 = *reinterpret_cast<const float4 *>(s_row + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4 *>(k + lane * 4);
    const float4 q4 = *reinterpret_cast<const float4 *>(q + lane * 4);

    float kv = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
    kv = warp_reduce_sum(kv);
    kv = __shfl_sync(0xffffffff, kv, 0);

    const float delta = (v_col - g_val * kv) * b_val;

    s4.x = fmaf(g_val, s4.x, k4.x * delta);
    s4.y = fmaf(g_val, s4.y, k4.y * delta);
    s4.z = fmaf(g_val, s4.z, k4.z * delta);
    s4.w = fmaf(g_val, s4.w, k4.w * delta);
    *reinterpret_cast<float4 *>(s_row + lane * 4) = s4;

    float out_p = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
    out_p = warp_reduce_sum(out_p);
    if (lane == 0) attn_out[h * 128 + col] = out_p * 0.08838834764831845f;
}

// Fused: Gated RMSNorm + Q8_1 quantization directly into d_xq[128] (32 heads * 4 warps = 128 Q8_1 blocks!)
__global__ void gdn_gated_rms_norm_q8_kernel(const float * __restrict__ attn_out,
                                             const float * __restrict__ z,
                                             const float * __restrict__ ssm_norm,
                                             block_q8_1_fast * __restrict__ out_q8,
                                             float eps) {
    const int h    = blockIdx.x;     // 0..31
    const int tid  = threadIdx.x;    // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx  = h * 128 + tid;
    const float v  = attn_out[idx];

    __shared__ float wsum[4];
    float ls = warp_reduce_sum(v * v);
    if (lane == 0) wsum[warp] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const float val = v * wsum[0] * ssm_norm[tid] * fast_sigmoid(z[idx]);
    warp_quantize_q8_1(val, out_q8 + h * 4 + warp, lane);
}

// ============================================================================
// Full Attention + QSA Kernels (10 attention layers) with INT8 KV + Fused Q8_1 Output!
// ============================================================================
__global__ void attn_qkv_norm_rope_store_i8_kernel(const float * __restrict__ q_full,
                                                   const float * __restrict__ k_in,
                                                   const float * __restrict__ v_in,
                                                   const float * __restrict__ q_norm,
                                                   const float * __restrict__ k_norm,
                                                   float * __restrict__ q_out,
                                                   float * __restrict__ gate_out,
                                                   int8_t * __restrict__ k_cache,
                                                   half * __restrict__ k_scales,
                                                   int8_t * __restrict__ v_cache,
                                                   half * __restrict__ v_scales,
                                                   const int32_t * __restrict__ pos_ptr,
                                                   float freq_base, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = *pos_ptr;

    __shared__ float smem[256];
    __shared__ float wsum[8];

    if (b < 16) {
        const float * qh = q_full + b * 512;
        gate_out[b * 256 + tid] = qh[256 + tid];
        float v = qh[tid];
        float ls = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) {
            ls = warp_reduce_sum(ls);
            if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        smem[tid] = v * wsum[0] * q_norm[tid];
        __syncthreads();

        float out_v = smem[tid];
        if (tid < 32) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / 64.0f);
            float c, s; __sincosf(theta, &s, &c);
            out_v = smem[tid] * c - smem[tid + 32] * s;
        } else if (tid < 64) {
            int j = tid - 32;
            float theta = (float)pos * powf(freq_base, -2.0f * (float)j / 64.0f);
            float c, s; __sincosf(theta, &s, &c);
            out_v = smem[j] * s + smem[j + 32] * c;
        }
        q_out[b * 256 + tid] = out_v;
    } else {
        const int h = b - 16;
        const size_t slot = (size_t)pos * 2 + h;

        float vv = v_in[h * 256 + tid];
        float vmax = warp_reduce_max(fabsf(vv));
        if ((tid & 31) == 0) wsum[tid >> 5] = vmax;
        __syncthreads();
        vmax = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) {
            vmax = warp_reduce_max(vmax);
            if (tid == 0) {
                v_scales[slot] = __float2half(vmax * (1.0f / 127.0f));
                wsum[0] = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
            }
        }
        __syncthreads();
        v_cache[slot * 256 + tid] = (int8_t)__float2int_rn(vv * wsum[0]);

        float v = k_in[h * 256 + tid];
        float ls = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) {
            ls = warp_reduce_sum(ls);
            if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        smem[tid] = v * wsum[0] * k_norm[tid];
        __syncthreads();

        float out_v = smem[tid];
        if (tid < 32) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / 64.0f);
            float c, s; __sincosf(theta, &s, &c);
            out_v = smem[tid] * c - smem[tid + 32] * s;
        } else if (tid < 64) {
            int j = tid - 32;
            float theta = (float)pos * powf(freq_base, -2.0f * (float)j / 64.0f);
            float c, s; __sincosf(theta, &s, &c);
            out_v = smem[j] * s + smem[j + 32] * c;
        }
        float kmax = warp_reduce_max(fabsf(out_v));
        if ((tid & 31) == 0) wsum[tid >> 5] = kmax;
        __syncthreads();
        kmax = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) {
            kmax = warp_reduce_max(kmax);
            if (tid == 0) {
                k_scales[slot] = __float2half(kmax * (1.0f / 127.0f));
                wsum[0] = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
            }
        }
        __syncthreads();
        k_cache[slot * 256 + tid] = (int8_t)__float2int_rn(out_v * wsum[0]);
    }
}

__global__ void qsa_store_pool_k_kernel(const float * __restrict__ k_raw,
                                        const float * __restrict__ idx_k_norm,
                                        half * __restrict__ idx_k_raw_ring, // [4, 128] ring!
                                        half * __restrict__ idx_k_pool_cache,
                                        const int32_t * __restrict__ pos_ptr,
                                        float freq_base, float eps) {
    const int tid = threadIdx.x;
    const int pos = *pos_ptr;
    idx_k_raw_ring[(pos & 3) * 128 + tid] = __float2half(k_raw[tid]);

    if (((pos + 1) & 3) != 0) return;
    const int p0 = pos - 3;
    float m = 0.25f * (__half2float(idx_k_raw_ring[0 * 128 + tid])
                     + __half2float(idx_k_raw_ring[1 * 128 + tid])
                     + __half2float(idx_k_raw_ring[2 * 128 + tid])
                     + k_raw[tid]);

    __shared__ float smem[128];
    __shared__ float wsum[4];
    float ls = warp_reduce_sum(m * m);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    smem[tid] = m * wsum[0] * idx_k_norm[tid];
    __syncthreads();

    float out_v = smem[tid];
    if (tid < 32) {
        float theta = (float)p0 * powf(freq_base, -2.0f * (float)tid / 64.0f);
        float c, s; __sincosf(theta, &s, &c);
        out_v = smem[tid] * c - smem[tid + 32] * s;
    } else if (tid < 64) {
        int j = tid - 32;
        float theta = (float)p0 * powf(freq_base, -2.0f * (float)j / 64.0f);
        float c, s; __sincosf(theta, &s, &c);
        out_v = smem[j] * s + smem[j + 32] * c;
    }
    idx_k_pool_cache[(size_t)(pos >> 2) * 128 + tid] = __float2half(out_v);
}

__global__ void qsa_q_norm_rope_kernel(float * __restrict__ q_idx,
                                       const float * __restrict__ q_norm,
                                       const int32_t * __restrict__ pos_ptr,
                                       float freq_base, float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = *pos_ptr;
    float * qh = q_idx + h * 128;
    float v = qh[tid];

    __shared__ float smem[128];
    __shared__ float wsum[4];
    float ls = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) {
        ls = warp_reduce_sum(ls);
        if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    smem[tid] = v * wsum[0] * q_norm[tid];
    __syncthreads();

    float out_v = smem[tid];
    if (tid < 32) {
        float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / 64.0f);
        float c, s; __sincosf(theta, &s, &c);
        out_v = smem[tid] * c - smem[tid + 32] * s;
    } else if (tid < 64) {
        int j = tid - 32;
        float theta = (float)pos * powf(freq_base, -2.0f * (float)j / 64.0f);
        float c, s; __sincosf(theta, &s, &c);
        out_v = smem[j] * s + smem[j + 32] * c;
    }
    qh[tid] = out_v;
}

__global__ void qsa_score_pools_kernel(const float * __restrict__ q_idx,
                                       const half * __restrict__ idx_k_pool,
                                       float * __restrict__ scores,
                                       const int32_t * __restrict__ pos_ptr) {
    const int n_pools = (*pos_ptr + 1) >> 2;
    const int p = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (p >= n_pools) return;

    const half * kp = idx_k_pool + (size_t)p * 128;
    float k0 = __half2float(kp[lane * 4 + 0]);
    float k1 = __half2float(kp[lane * 4 + 1]);
    float k2 = __half2float(kp[lane * 4 + 2]);
    float k3 = __half2float(kp[lane * 4 + 3]);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float * qh = q_idx + h * 128 + lane * 4;
        float d = qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3;
        d = warp_reduce_sum(d);
        if (lane == 0) total += fmaxf(0.0f, d);
    }
    if (lane == 0) scores[p] = total * 0.08838834764831845f;
}

__global__ void qsa_select_top512_kernel(const float * __restrict__ scores,
                                         int32_t * __restrict__ sel_tokens,
                                         int32_t * __restrict__ n_sel_out,
                                         const int32_t * __restrict__ pos_ptr) {
    const int pos = *pos_ptr;
    const int n_kv = pos + 1;
    const int n_pools = n_kv >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (n_pools <= 512) {
        for (int i = tid; i < n_kv; i += blockDim.x) sel_tokens[i] = i;
        if (tid == 0) *n_sel_out = n_kv;
        return;
    }
    __shared__ float s_lo, s_hi, wmax[8];
    __shared__ int s_cnt, wcnt[8];
    float lmax = 0.0f;
    for (int p = tid; p < n_pools; p += 256) lmax = fmaxf(lmax, scores[p]);
    lmax = warp_reduce_max(lmax);
    if (lane == 0) wmax[warp] = lmax;
    __syncthreads();
    if (tid < 32) {
        lmax = (tid < 8) ? wmax[tid] : 0.0f;
        lmax = warp_reduce_max(lmax);
        if (tid == 0) { s_lo = 0.0f; s_hi = lmax + 1e-6f; }
    }
    __syncthreads();
    for (int it = 0; it < 15; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int p = tid; p < n_pools; p += 256) if (scores[p] > mid) c++;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffff, c, off);
        if (lane == 0) wcnt[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = wcnt[0]+wcnt[1]+wcnt[2]+wcnt[3]+wcnt[4]+wcnt[5]+wcnt[6]+wcnt[7];
            if (tot > 512) s_lo = mid; else s_hi = mid;
        }
        __syncthreads();
    }
    const float thresh = s_hi;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int p = tid; p < n_pools; p += 256) {
        if (scores[p] > thresh) {
            int slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) {
                sel_tokens[slot * 4 + 0] = p * 4 + 0; sel_tokens[slot * 4 + 1] = p * 4 + 1;
                sel_tokens[slot * 4 + 2] = p * 4 + 2; sel_tokens[slot * 4 + 3] = p * 4 + 3;
            }
        }
    }
    __syncthreads();
    for (int p = tid; p < n_pools; p += 256) {
        if (scores[p] == thresh) {
            int slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) {
                sel_tokens[slot * 4 + 0] = p * 4 + 0; sel_tokens[slot * 4 + 1] = p * 4 + 1;
                sel_tokens[slot * 4 + 2] = p * 4 + 2; sel_tokens[slot * 4 + 3] = p * 4 + 3;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int used = min(s_cnt, 512) * 4;
        for (int t = n_pools * 4; t < n_kv; ++t) sel_tokens[used++] = t;
        *n_sel_out = used;
    }
}

// Split-KV FlashDecoding (32 splits x 16 heads = 512 warps, 64-bit int2 KV loads, ZERO __syncthreads()!)
static constexpr int ATTN_DECODE_SPLITS = 32;

__global__ void gqa_flash_decode_splitkv_kernel(const float * __restrict__ q,
                                                const int8_t * __restrict__ k_cache,
                                                const half * __restrict__ k_scales,
                                                const int8_t * __restrict__ v_cache,
                                                const half * __restrict__ v_scales,
                                                const int32_t * __restrict__ pos_ptr,
                                                const int32_t * __restrict__ sel_tokens,
                                                const int32_t * __restrict__ n_sel_ptr,
                                                float * __restrict__ part_m, // [16, 8]
                                                float * __restrict__ part_l, // [16, 8]
                                                float * __restrict__ part_o) // [16, 8, 256]
{
    const int qh    = blockIdx.x; // 0..15
    const int kvh   = qh >> 3;
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31; // 0..31 -> owns 8 dims (lane*8 .. lane*8+7)
    const int split = blockIdx.y * 4 + warp; // 0..7
    const int pos   = *pos_ptr;
    const bool sparse = (pos >= 2048) && (sel_tokens != nullptr);
    const int n_steps = sparse ? (*n_sel_ptr) : (pos + 1);
    const int d0 = lane * 8;

    const float4 q0 = *reinterpret_cast<const float4 *>(q + qh * 256 + d0 + 0);
    const float4 q1 = *reinterpret_cast<const float4 *>(q + qh * 256 + d0 + 4);
    const float qv[8] = {
        q0.x * 0.0625f, q0.y * 0.0625f, q0.z * 0.0625f, q0.w * 0.0625f,
        q1.x * 0.0625f, q1.y * 0.0625f, q1.z * 0.0625f, q1.w * 0.0625f
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc[8] = {0,0,0,0,0,0,0,0};

    for (int s = split; s < n_steps; s += ATTN_DECODE_SPLITS) {
        const int t = sparse ? sel_tokens[s] : s;
        const size_t slot = (size_t)t * 2 + kvh;
        const float k_sc = __half2float(__ldg(&k_scales[slot]));
        const float v_sc = __half2float(__ldg(&v_scales[slot]));
        const uint2 kb = __ldg(reinterpret_cast<const uint2 *>(k_cache + slot * 256 + d0));
        const uint2 vb = __ldg(reinterpret_cast<const uint2 *>(v_cache + slot * 256 + d0));
        const int8_t * ks8 = reinterpret_cast<const int8_t *>(&kb);
        const int8_t * vs8 = reinterpret_cast<const int8_t *>(&vb);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], (float)ks8[j], dot);
        dot *= k_sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

        if (dot > m_max) {
            const float alpha = __expf(m_max - dot);
            m_max = dot;
            l_sum = fmaf(l_sum, alpha, 1.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[j] = fmaf(o_acc[j], alpha, v_sc * (float)vs8[j]);
        } else {
            const float p_un = __expf(dot - m_max);
            const float pv   = p_un * v_sc;
            l_sum += p_un;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[j] = fmaf(pv, (float)vs8[j], o_acc[j]);
        }
    }

    const int ps = qh * ATTN_DECODE_SPLITS + split;
    if (lane == 0) {
        part_m[ps] = m_max;
        part_l[ps] = l_sum;
    }
    float * dst = part_o + ps * 256 + d0;
    *reinterpret_cast<float4 *>(dst + 0) = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
    *reinterpret_cast<float4 *>(dst + 4) = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
}

__global__ void gqa_flash_combine_gated_q8_kernel(const float * __restrict__ part_m,
                                                  const float * __restrict__ part_l,
                                                  const float * __restrict__ part_o,
                                                  const float * __restrict__ gate,
                                                  block_q8_1_fast * __restrict__ out_q8) {
    const int qh   = blockIdx.x;  // 0..15
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = qh * ATTN_DECODE_SPLITS;

    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < ATTN_DECODE_SPLITS; ++sp) {
        if (part_l[base + sp] > 0.0f) m_max = fmaxf(m_max, part_m[base + sp]);
    }
    float l_sum = 0.0f, o_acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < ATTN_DECODE_SPLITS; ++sp) {
        const float lp = part_l[base + sp];
        if (lp > 0.0f) {
            const float w = __expf(part_m[base + sp] - m_max);
            l_sum = fmaf(lp, w, l_sum);
            o_acc = fmaf(part_o[(base + sp) * 256 + tid], w, o_acc);
        }
    }
    const float val = ((l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f) * fast_sigmoid(gate[qh * 256 + tid]);
    warp_quantize_q8_1(val, out_q8 + qh * 8 + warp, lane);
}

__global__ void argmax_kernel(const float * __restrict__ logits, int n_vocab,
                              int32_t * __restrict__ out_id, float * __restrict__ out_val) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { s_val[tid >> 5] = best_v; s_id[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0]; int32_t bi = s_id[0];
        for (int w = 1; w < 8; ++w) if (s_val[w] > bv) { bv = s_val[w]; bi = s_id[w]; }
        *out_id = bi;
        *out_val = bv;
    }
}

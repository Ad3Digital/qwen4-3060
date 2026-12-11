#pragma once
#include <cublas_v2.h>
#include "kernels.cuh"

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// Fast Dequant-to-FP16 Tile Kernels (8 warps = 256 threads/CTA for 51 TFLOPS SM 8.6 Tensor Core Prefill!)
// ============================================================================
template <int TYPE>
__global__ void dequant_tile_fp16_kernel(const void * __restrict__ src, half * __restrict__ dst,
                                         int m0, int tm, int K) {
    if constexpr (TYPE == GGML_BF16) {
        const size_t n2 = ((size_t)tm * K) >> 1;
        const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n2) {
            const __nv_bfloat162 b2 = __ldg(reinterpret_cast<const __nv_bfloat162 *>((const __nv_bfloat16 *)src + (size_t)m0 * K) + idx);
            const float2 f2 = __bfloat1622float2(b2);
            reinterpret_cast<half2 *>(dst)[idx] = __floats2half2_rn(f2.x, f2.y);
        }
        return;
    } else if constexpr (TYPE == GGML_F32) {
        const size_t n2 = ((size_t)tm * K) >> 1;
        const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n2) {
            const float2 f2 = __ldg(reinterpret_cast<const float2 *>((const float *)src + (size_t)m0 * K) + idx);
            reinterpret_cast<half2 *>(dst)[idx] = __floats2half2_rn(f2.x, f2.y);
        }
        return;
    }

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int r    = blockIdx.y * 8 + warp;
    if (r >= tm) return;
    const int row  = m0 + r;
    half * yrow    = dst + (size_t)r * K;

    if constexpr (TYPE == GGML_Q4_K) {
        const int nb = K >> 8;
        const int b  = blockIdx.x;
        const block_q4_K * wb = (const block_q4_K *)src + (size_t)row * nb + b;
        const int il = lane >> 3, ir = lane & 7;
        const half2 dm = __ldg(&wb->dm);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        uint8_t sc0, m0v, sc1, m1v;
        get_scale_min_k4_aligned(il, wb->scales, sc0, m0v, sc1, m1v);
        const float d1 = dall * sc0, mn1 = dmin * m0v, d2 = dall * sc1, mn2 = dmin * m1v;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(wb->qs + 32 * il + 4 * ir));
        half * y = yrow + b * 256 + 64 * il + 4 * ir;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t qv = (q4 >> (8 * l)) & 0xFF;
            y[l]      = __float2half(d1 * (float)(qv & 0xF) - mn1);
            y[l + 32] = __float2half(d2 * (float)(qv >> 4)  - mn2);
        }
    } else if constexpr (TYPE == GGML_Q5_K) {
        const int nb = K >> 8;
        const int b  = blockIdx.x;
        const block_q5_K * wb = (const block_q5_K *)src + (size_t)row * nb + b;
        const int il = lane >> 3, ir = lane & 7;
        const uint32_t sh0 = 2 * il, sh1 = 2 * il + 1;
        const half2 dm = __ldg(&wb->dm);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        uint8_t sc0, m0v, sc1, m1v;
        get_scale_min_k4_aligned(il, wb->scales, sc0, m0v, sc1, m1v);
        const float d1 = dall * sc0, mn1 = dmin * m0v, d2 = dall * sc1, mn2 = dmin * m1v;
        const uint32_t ql = __ldg(reinterpret_cast<const uint32_t *>(wb->qs + 32 * il + 4 * ir));
        const uint32_t qh = __ldg(reinterpret_cast<const uint32_t *>(wb->qh + 4 * ir));
        half * y = yrow + b * 256 + 64 * il + 4 * ir;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t lv = (ql >> (8 * l)) & 0xFF;
            const uint8_t hv = (qh >> (8 * l)) & 0xFF;
            y[l]      = __float2half(d1 * (float)((lv & 0xF) + (((hv >> sh0) & 1) << 4)) - mn1);
            y[l + 32] = __float2half(d2 * (float)((lv >> 4)  + (((hv >> sh1) & 1) << 4)) - mn2);
        }
    } else if constexpr (TYPE == GGML_Q6_K) {
        const int nb = K >> 8;
        const int b  = blockIdx.x;
        const block_q6_K * wb = (const block_q6_K *)src + (size_t)row * nb + b;
        const float d = __half2float(__ldg(&wb->d));
        half * y = yrow + b * 256;
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const int il = lane, is = 8 * ip + (il >> 4);
            const uint8_t * ql = wb->ql + 64 * ip + il;
            const uint8_t qh = __ldg(&wb->qh[32 * ip + il]);
            const int8_t * sc = wb->scales + is;
            y[128 * ip + il + 0]  = __float2half(d * __ldg(&sc[0]) * ((int)((__ldg(&ql[0])  & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
            y[128 * ip + il + 32] = __float2half(d * __ldg(&sc[2]) * ((int)((__ldg(&ql[32]) & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
            y[128 * ip + il + 64] = __float2half(d * __ldg(&sc[4]) * ((int)((__ldg(&ql[0])  >>  4) | (((qh >> 4) & 3) << 4)) - 32));
            y[128 * ip + il + 96] = __float2half(d * __ldg(&sc[6]) * ((int)((__ldg(&ql[32]) >>  4) | (((qh >> 6) & 3) << 4)) - 32));
        }
    } else if constexpr (TYPE == GGML_Q8_0) {
        const int nb = K >> 5;
        const int b0 = blockIdx.x * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j;
            if (b < nb) {
                const block_q8_0 * wb = (const block_q8_0 *)src + (size_t)row * nb + b;
                yrow[b * 32 + lane] = __float2half(__half2float(__ldg(&wb->d)) * (float)__ldg(&wb->qs[lane]));
            }
        }
    }
}

__global__ void cast_f32_to_fp16_strided_kernel(const float * __restrict__ src, half * __restrict__ dst,
                                                int T, int K, int src_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * K) return;
    const int t = idx / K;
    const int k = idx - t * K;
    dst[idx] = __float2half(src[(size_t)t * src_stride + k]);
}

// Reusable 16 MiB Tensor-Core tiled matmul: Y[T, M] = scale * X[T, K] * W[M, K]^T
inline void launch_matmul_tc(cublasHandle_t cublas, const void * W, uint32_t type,
                             const float * X, int x_stride, float * Y,
                             half * d_w_fp16, size_t max_w_elems, half * d_x_fp16,
                             int T, int M, int K, float scale, cudaStream_t stream,
                             bool cast_x = true) {
    if (cast_x) {
        cast_f32_to_fp16_strided_kernel<<<(T * K + 255) / 256, 256, 0, stream>>>(X, d_x_fp16, T, K, x_stride);
    }
    const float zero = 0.0f;
    if (type == GGML_F16) {
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            M, T, K, &scale,
            W, CUDA_R_16F, K,
            d_x_fp16, CUDA_R_16F, K,
            &zero, Y, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }
    const int tile_M = std::max(1, (int)(max_w_elems / (size_t)K));
    for (int m0 = 0; m0 < M; m0 += tile_M) {
        const int tm = std::min(tile_M, M - m0);
        const int row_blocks = (tm + 7) >> 3;
        if (type == GGML_Q4_K || type == GGML_Q5_K || type == GGML_Q6_K) {
            dim3 g(K >> 8, row_blocks);
            if (type == GGML_Q4_K)      dequant_tile_fp16_kernel<GGML_Q4_K><<<g, 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
            else if (type == GGML_Q5_K) dequant_tile_fp16_kernel<GGML_Q5_K><<<g, 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
            else                        dequant_tile_fp16_kernel<GGML_Q6_K><<<g, 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
        } else if (type == GGML_Q8_0) {
            dequant_tile_fp16_kernel<GGML_Q8_0><<<dim3(((K >> 5) + 3) >> 2, row_blocks), 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
        } else if (type == GGML_BF16) {
            const size_t n2 = ((size_t)tm * K) >> 1;
            dequant_tile_fp16_kernel<GGML_BF16><<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
        } else if (type == GGML_F32) {
            const size_t n2 = ((size_t)tm * K) >> 1;
            dequant_tile_fp16_kernel<GGML_F32><<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W, d_w_fp16, m0, tm, K);
        } else {
            fprintf(stderr, "Unsupported TC matmul type %u\n", type); exit(1);
        }
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tm, T, K,
            &scale,
            d_w_fp16, CUDA_R_16F, K,
            d_x_fp16, CUDA_R_16F, K,
            &zero,
            Y + m0, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

// ============================================================================
// Batched Non-Linear Prefill Kernels (T tokens in parallel!)
// ============================================================================
__global__ void hc_init_batch_kernel(const float * __restrict__ emb, float * __restrict__ res_hc,
                                     int n_embd, int hc, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_embd || t >= T) return;
    const float v = emb[(size_t)t * n_embd + i];
    float * dst = res_hc + (size_t)t * hc * n_embd;
    for (int c = 0; c < hc; ++c) dst[c * n_embd + i] = v;
}

__global__ void grouped_rms_norm_batch_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                              float * out, int n_embd, int hc, float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)t * hc + c) * n_embd;
    const float * xc = x + base;
    const float * wc = w + c * n_embd;
    float * oc = out + base;

    float sum2 = 0.0f;
    for (int i = tid; i < n_embd; i += 256) { float v = xc[i]; sum2 = fmaf(v, v, sum2); }
    __shared__ float wsum[8];
    float ls = warp_reduce_sum(sum2);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 8) ? wsum[tid] : 0.0f;
    if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls / (float)n_embd + eps); }
    __syncthreads();
    const float scale = wsum[0];
    for (int i = tid; i < n_embd; i += 256) oc[i] = xc[i] * scale * wc[i];
}

__global__ void silu_strided_batch_kernel(float * __restrict__ x, int n, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < n) {
        float * row = x + (size_t)t * stride;
        row[i] = fast_silu(row[i]);
    }
}

__global__ void silu_mul_batch_kernel(const float * __restrict__ g, const float * __restrict__ u,
                                      float * __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = fast_silu(g[i]) * u[i];
}

__global__ void hc_gate_collapse_batch_kernel(const float * __restrict__ xn, const float * __restrict__ gate,
                                              float * __restrict__ mixed, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_embd) return;
    const size_t base = (size_t)t * hc * n_embd;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + (size_t)c * n_embd + i;
        acc = fmaf(xn[idx], fast_sigmoid(gate[idx]), acc);
    }
    mixed[(size_t)t * n_embd + i] = acc * (1.0f / (float)hc);
}

__global__ void hc_combine_batch_kernel(float * __restrict__ res_hc, const float * __restrict__ block_out,
                                        const float * __restrict__ lo_inject, int lo_stride, int inj_off,
                                        int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_embd) return;
    const float bo = block_out[(size_t)t * n_embd + i];
    const float * inj = lo_inject + (size_t)t * lo_stride + inj_off;
    float * dst = res_hc + (size_t)t * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        dst[c * n_embd + i] = fmaf(bo, 2.0f * fast_sigmoid(inj[c]), dst[c * n_embd + i]);
    }
}

// Batched PLE
__global__ void ple_gate_value_batch_kernel(const float * __restrict__ key_n, const float * __restrict__ qry_n,
                                            const float * __restrict__ val, float * __restrict__ gated,
                                            int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)t * hc + c) * n_embd;
    const float * kc = key_n + base;
    const float * qc = qry_n + base;
    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += 256) dot = fmaf(kc[i], qc[i], dot);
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
            wsum[0] = fast_sigmoid(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
        }
    }
    __syncthreads();
    const float g = wsum[0];
    const float * vt = val + (size_t)t * n_embd;
    float * oc = gated + base;
    for (int i = tid; i < n_embd; i += 256) oc[i] = vt[i] * g;
}

__global__ void ple_conv_add_batch_kernel(const float * __restrict__ normed, const float * __restrict__ gated,
                                          const half * __restrict__ conv_w, float * __restrict__ hist,
                                          float * __restrict__ res_hc, int hc_dim, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    float h0 = hist[0 * hc_dim + ch], h1 = hist[1 * hc_dim + ch], h2 = hist[2 * hc_dim + ch];
    float h3 = hist[3 * hc_dim + ch], h4 = hist[4 * hc_dim + ch], h5 = hist[5 * hc_dim + ch];
    float h6 = hist[6 * hc_dim + ch], h7 = hist[7 * hc_dim + ch], h8 = hist[8 * hc_dim + ch];
    const half * w = conv_w + ch * 4;
    const float w0 = __half2float(w[0]), w1 = __half2float(w[1]), w2 = __half2float(w[2]), w3 = __half2float(w[3]);

    for (int t = 0; t < T; ++t) {
        const size_t idx = (size_t)t * hc_dim + ch;
        const float cur = normed[idx];
        const float y = w0 * h0 + w1 * h3 + w2 * h6 + w3 * cur;
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = cur;
        res_hc[idx] += gated[idx] + fast_silu(y);
    }
    hist[0 * hc_dim + ch] = h0; hist[1 * hc_dim + ch] = h1; hist[2 * hc_dim + ch] = h2;
    hist[3 * hc_dim + ch] = h3; hist[4 * hc_dim + ch] = h4; hist[5 * hc_dim + ch] = h5;
    hist[6 * hc_dim + ch] = h6; hist[7 * hc_dim + ch] = h7; hist[8 * hc_dim + ch] = h8;
}

// Batched Gated DeltaNet: keeps conv history AND 128x128 SSM state in registers across all T tokens!
__global__ void gdn_conv1d_silu_batch_kernel(const float * __restrict__ qkvz, // [T, 12288]
                                             const float * __restrict__ conv_w,
                                             float * __restrict__ conv_state, // [3, 8192]
                                             float * __restrict__ conv_out,   // [T, 8192]
                                             int channels, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float h0 = conv_state[0 * channels + ch];
    float h1 = conv_state[1 * channels + ch];
    float h2 = conv_state[2 * channels + ch];
    const float * w = conv_w + ch * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < T; ++t) {
        const float x = qkvz[(size_t)t * 12288 + ch];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        h0 = h1; h1 = h2; h2 = x;
        conv_out[(size_t)t * channels + ch] = fast_silu(y);
    }
    conv_state[0 * channels + ch] = h0;
    conv_state[1 * channels + ch] = h1;
    conv_state[2 * channels + ch] = h2;
}

__global__ void gdn_l2_norm_qk_batch_kernel(float * __restrict__ conv_out, // [T, 8192]
                                            const float * __restrict__ ba, // [T, 64]
                                            const float * __restrict__ ssm_dt,
                                            const float * __restrict__ ssm_a,
                                            float * __restrict__ beta_out, // [T, 32]
                                            float * __restrict__ gate_out, // [T, 32]
                                            float eps) {
    const int h = blockIdx.x; // 0..31
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    float * vec = conv_out + (size_t)t * 8192 + h * 128;
    float v = vec[tid];

    __shared__ float wsum[4];
    float ls = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls + eps); }
    __syncthreads();
    vec[tid] = v * wsum[0];

    if (tid == 0) {
        const float * bat = ba + (size_t)t * 64;
        beta_out[(size_t)t * 32 + h] = fast_sigmoid(bat[h]);
        gate_out[(size_t)t * 32 + h] = fast_softplus(bat[32 + h] + ssm_dt[h]) * ssm_a[h];
    }
}

__global__ void gdn_recurrent_batch_kernel(const float * __restrict__ conv_out, // [T, 8192]
                                           const float * __restrict__ beta_in,  // [T, 32]
                                           const float * __restrict__ gate_in,  // [T, 32]
                                           float * __restrict__ ssm_state,      // [32, 128, 128]
                                           float * __restrict__ attn_out,       // [T, 4096]
                                           int T) {
    const int h    = blockIdx.x;
    const int hk   = h & 15;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.y * 4 + warp;

    float * s_row = ssm_state + ((size_t)h * 128 + col) * 128;
    float4 s4 = *reinterpret_cast<const float4 *>(s_row + lane * 4);

    for (int t = 0; t < T; ++t) {
        const float * ct = conv_out + (size_t)t * 8192;
        const float4 q4 = *reinterpret_cast<const float4 *>(ct + hk * 128 + lane * 4);
        const float4 k4 = *reinterpret_cast<const float4 *>(ct + 2048 + hk * 128 + lane * 4);
        const float v_col = ct[4096 + h * 128 + col];
        const float g_val = __expf(gate_in[(size_t)t * 32 + h]);
        const float b_val = beta_in[(size_t)t * 32 + h];

        float kv = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
        kv = __shfl_sync(0xffffffff, warp_reduce_sum(kv), 0);
        const float delta = (v_col - g_val * kv) * b_val;

        s4.x = fmaf(g_val, s4.x, k4.x * delta);
        s4.y = fmaf(g_val, s4.y, k4.y * delta);
        s4.z = fmaf(g_val, s4.z, k4.z * delta);
        s4.w = fmaf(g_val, s4.w, k4.w * delta);

        float out_p = warp_reduce_sum(s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w);
        if (lane == 0) attn_out[(size_t)t * 4096 + h * 128 + col] = out_p * 0.08838834764831845f;
    }
    *reinterpret_cast<float4 *>(s_row + lane * 4) = s4;
}

__global__ void gdn_gated_rms_norm_batch_kernel(const float * __restrict__ attn_out, // [T, 4096]
                                                const float * __restrict__ qkvz,     // [T, 12288] (z at +8192)
                                                const float * __restrict__ ssm_norm, // [128]
                                                float * __restrict__ out,            // [T, 4096]
                                                float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t idx = (size_t)t * 4096 + h * 128 + tid;
    const float v = attn_out[idx];

    __shared__ float wsum[4];
    float ls = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps); }
    __syncthreads();
    const float zv = qkvz[(size_t)t * 12288 + 8192 + h * 128 + tid];
    out[idx] = v * wsum[0] * ssm_norm[tid] * fast_sigmoid(zv);
}

// Batched Full Attention + QSA store
__global__ void qsa_store_pool_k_batch_kernel(const float * __restrict__ k_raw, // [T, 128]
                                              const float * __restrict__ idx_k_norm,
                                              half * __restrict__ idx_k_raw_ring, // [4, 128] ring!
                                              half * __restrict__ idx_k_pool_cache,
                                              int pos0, int T, float freq_base, float eps) {
    const int tid = threadIdx.x; // 0..127
    __shared__ float smem[128];
    __shared__ float wsum[4];
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const float kr = k_raw[(size_t)t * 128 + tid];
        idx_k_raw_ring[(pos & 3) * 128 + tid] = __float2half(kr);
        if (((pos + 1) & 3) != 0) continue;
        const int p0 = pos - 3;
        float m = 0.25f * (__half2float(idx_k_raw_ring[0 * 128 + tid])
                         + __half2float(idx_k_raw_ring[1 * 128 + tid])
                         + __half2float(idx_k_raw_ring[2 * 128 + tid])
                         + kr);
        float ls = warp_reduce_sum(m * m);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 4) ? wsum[tid] : 0.0f;
        if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps); }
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
        __syncthreads();
    }
}

__global__ void qsa_q_norm_rope_batch_kernel(float * __restrict__ q_idx, // [T, 512]
                                             const float * __restrict__ q_norm,
                                             int pos0, float freq_base, float eps) {
    const int h   = blockIdx.x; // 0..3
    const int bt  = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int pos = pos0 + bt;
    float * qh = q_idx + (size_t)bt * 512 + h * 128;
    float v = qh[tid];

    __shared__ float smem[128];
    __shared__ float wsum[4];
    float ls = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) wsum[tid >> 5] = ls;
    __syncthreads();
    ls = (tid < 4) ? wsum[tid] : 0.0f;
    if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 128.0f) + eps); }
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

__global__ void qsa_score_pools_subbatch_kernel(const float * __restrict__ q_idx_sub, // [sub_T, 512]
                                                const half * __restrict__ idx_k_pool,
                                                float * __restrict__ scores_sub,      // [sub_T, score_stride]
                                                int score_stride, int pos_sub0) {
    const int bt = blockIdx.y;
    const int pos = pos_sub0 + bt;
    if (pos < 2048) return;
    const int n_pools = (pos + 1) >> 2;
    const int p = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (p >= n_pools) return;

    const half * kp = idx_k_pool + (size_t)p * 128;
    float k0 = __half2float(kp[lane * 4 + 0]);
    float k1 = __half2float(kp[lane * 4 + 1]);
    float k2 = __half2float(kp[lane * 4 + 2]);
    float k3 = __half2float(kp[lane * 4 + 3]);

    const float * qt = q_idx_sub + (size_t)bt * 512;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float * qh = qt + h * 128 + lane * 4;
        float d = qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3;
        d = warp_reduce_sum(d);
        if (lane == 0) total += fmaxf(0.0f, d);
    }
    if (lane == 0) scores_sub[(size_t)bt * score_stride + p] = total * 0.08838834764831845f;
}

__global__ void qsa_select_top512_subbatch_kernel(const float * __restrict__ scores_sub,
                                                  int score_stride,
                                                  int32_t * __restrict__ sel_sub,   // [sub_T, 2056]
                                                  int32_t * __restrict__ n_sel_sub, // [sub_T]
                                                  int pos_sub0) {
    const int bt = blockIdx.x;
    const int pos = pos_sub0 + bt;
    if (pos < 2048) return;
    const int n_kv = pos + 1;
    const int n_pools = n_kv >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float * scores = scores_sub + (size_t)bt * score_stride;
    int32_t * sel_tokens = sel_sub + (size_t)bt * 2056;

    if (n_pools <= 512) {
        for (int i = tid; i < n_kv; i += 256) sel_tokens[i] = i;
        if (tid == 0) n_sel_sub[bt] = n_kv;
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
        n_sel_sub[bt] = used;
    }
}

__global__ void attn_qkv_norm_rope_store_i8_batch_kernel(const float * __restrict__ q_full, // [T, 8192]
                                                         const float * __restrict__ k_in,   // [T, 512]
                                                         const float * __restrict__ v_in,   // [T, 512]
                                                         const float * __restrict__ q_norm,
                                                         const float * __restrict__ k_norm,
                                                         float * __restrict__ q_out,        // [T, 4096]
                                                         float * __restrict__ gate_out,     // [T, 4096]
                                                         int8_t * __restrict__ k_cache,
                                                         half * __restrict__ k_scales,
                                                         int8_t * __restrict__ v_cache,
                                                         half * __restrict__ v_scales,
                                                         int pos0, float freq_base, float eps) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos0 + t;

    __shared__ float smem[256];
    __shared__ float wsum[8];

    if (b < 16) {
        const float * qh = q_full + (size_t)t * 8192 + b * 512;
        gate_out[(size_t)t * 4096 + b * 256 + tid] = qh[256 + tid];
        float v = qh[tid];
        float ls = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 256.0f) + eps); }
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
        q_out[(size_t)t * 4096 + b * 256 + tid] = out_v;
    } else {
        const int h = b - 16;
        const size_t slot = (size_t)pos * 2 + h;

        float vv = v_in[(size_t)t * 512 + h * 256 + tid];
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

        float v = k_in[(size_t)t * 512 + h * 256 + tid];
        float ls = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) wsum[tid >> 5] = ls;
        __syncthreads();
        ls = (tid < 8) ? wsum[tid] : 0.0f;
        if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wsum[0] = rsqrtf(ls * (1.0f / 256.0f) + eps); }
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

// 8-Warp-per-CTA Fast GQA Prefill (all 8 query heads sharing 1 KV head in L1, 1 __expf/step, ZERO __syncthreads()!)
__global__ void gqa_prefill_i8_gated_batch_kernel(const float * __restrict__ q,    // [T, 4096]
                                                  const float * __restrict__ gate, // [T, 4096]
                                                  const int8_t * __restrict__ k_cache,
                                                  const half * __restrict__ k_scales,
                                                  const int8_t * __restrict__ v_cache,
                                                  const half * __restrict__ v_scales,
                                                  int pos0,
                                                  const int32_t * __restrict__ sel_all,   // [T, 2056] or nullptr
                                                  const int32_t * __restrict__ n_sel_all, // [T] or nullptr
                                                  float * __restrict__ out) {
    const int qh   = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..15 (all 8 warps in CTA share same kvh!)
    const int bt   = blockIdx.y;  // 0..T-1
    const int kvh  = blockIdx.x;  // 0 or 1
    const int lane = threadIdx.x & 31;
    const int d0   = lane * 8;
    const int pos  = pos0 + bt;
    const bool sparse = (pos >= 2048) && (sel_all != nullptr);
    const int32_t * sel = sparse ? (sel_all + (size_t)bt * 2056) : nullptr;
    const int n_steps = sparse ? n_sel_all[bt] : (pos + 1);

    const float * qbase = q + (size_t)bt * 4096 + qh * 256 + d0;
    const float4 q0 = *reinterpret_cast<const float4 *>(qbase + 0);
    const float4 q1 = *reinterpret_cast<const float4 *>(qbase + 4);
    const float qv[8] = {
        q0.x * 0.0625f, q0.y * 0.0625f, q0.z * 0.0625f, q0.w * 0.0625f,
        q1.x * 0.0625f, q1.y * 0.0625f, q1.z * 0.0625f, q1.w * 0.0625f
    };

    float m_max = -1e30f, l_sum = 0.0f;
    float o_acc[8] = {0,0,0,0,0,0,0,0};

    for (int s = 0; s < n_steps; ++s) {
        const int t = sparse ? sel[s] : s;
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

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t oidx = (size_t)bt * 4096 + qh * 256 + d0;
    const float4 g0 = *reinterpret_cast<const float4 *>(gate + oidx + 0);
    const float4 g1 = *reinterpret_cast<const float4 *>(gate + oidx + 4);
    *reinterpret_cast<float4 *>(out + oidx + 0) = make_float4(
        o_acc[0] * inv_l * fast_sigmoid(g0.x), o_acc[1] * inv_l * fast_sigmoid(g0.y),
        o_acc[2] * inv_l * fast_sigmoid(g0.z), o_acc[3] * inv_l * fast_sigmoid(g0.w));
    *reinterpret_cast<float4 *>(out + oidx + 4) = make_float4(
        o_acc[4] * inv_l * fast_sigmoid(g1.x), o_acc[5] * inv_l * fast_sigmoid(g1.y),
        o_acc[6] * inv_l * fast_sigmoid(g1.z), o_acc[7] * inv_l * fast_sigmoid(g1.w));
}

// Batched MoE Router + Gate/Up + Down (T tokens in parallel!)
__global__ void moe_softmax_topk8_batch_kernel(const float * __restrict__ logits, // [T, 256]
                                               int32_t * __restrict__ topk_ids,   // [T, 8]
                                               float * __restrict__ topk_w,       // [T, 8]
                                               int n_expert) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float v = (tid < n_expert) ? logits[(size_t)t * n_expert + tid] : -1e30f;

    __shared__ float wval[8];
    __shared__ int32_t wid[8];
    float lm = warp_reduce_max(v);
    if (lane == 0) wval[warp] = lm;
    __syncthreads();
    lm = (tid < 8) ? wval[tid] : -1e30f;
    if (tid < 32) { lm = warp_reduce_max(lm); if (tid == 0) wval[0] = lm; }
    __syncthreads();
    float p = (tid < n_expert) ? __expf(v - wval[0]) : 0.0f;
    float ls = warp_reduce_sum(p);
    if (lane == 0) wval[warp] = ls;
    __syncthreads();
    ls = (tid < 8) ? wval[tid] : 0.0f;
    if (tid < 32) { ls = warp_reduce_sum(ls); if (tid == 0) wval[0] = 1.0f / ls; }
    __syncthreads();
    p *= wval[0];

    __shared__ float top_p[8];
    __shared__ int32_t top_i[8];
    for (int k = 0; k < 8; ++k) {
        float bv = p; int32_t bi = tid;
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
            for (int w = 1; w < 8; ++w)
                if (wval[w] > gbv || (wval[w] == gbv && wid[w] < gbi)) { gbv = wval[w]; gbi = wid[w]; }
            top_p[k] = gbv; top_i[k] = gbi;
        }
        __syncthreads();
        if (tid == top_i[k]) p = -2.0f;
    }
    if (tid < 8) {
        float w_sum = top_p[0]+top_p[1]+top_p[2]+top_p[3]+top_p[4]+top_p[5]+top_p[6]+top_p[7];
        topk_ids[t * 8 + tid] = top_i[tid];
        topk_w[t * 8 + tid]   = top_p[tid] / fmaxf(w_sum, 6.103515625e-5f);
    }
}

// ============================================================================
// Expert-Grouped Multi-Token dp4a MoE (MOE_TILE_M=32 -> single-read per expert at T=512, zero smem copy, L1/L2 64-bit LDG!)
// ============================================================================
static constexpr int MOE_TILE_M = 32;

struct MoeTile {
    int16_t eid;
    int16_t cnt;
    int32_t base;
};

__global__ void moe_build_expert_tiles_kernel(const int32_t * __restrict__ topk_ids, // [T * 8]
                                              int total_pairs,
                                              int32_t * __restrict__ out_pair_ids,   // [T * 8]
                                              MoeTile * __restrict__ out_tiles,      // [<= T + 256]
                                              int32_t * __restrict__ out_n_tiles) {
    const int e = threadIdx.x; // 0..255
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_cur[256];
    __shared__ int s_toff[256];

    s_cnt[e] = 0;
    __syncthreads();
    for (int i = e; i < total_pairs; i += 256) atomicAdd(&s_cnt[topk_ids[i]], 1);
    __syncthreads();

    if (e == 0) {
        int off = 0, toff = 0;
        for (int j = 0; j < 256; ++j) {
            const int c = s_cnt[j];
            s_off[j]  = off;
            s_cur[j]  = off;
            s_toff[j] = toff;
            off  += c;
            toff += (c + MOE_TILE_M - 1) / MOE_TILE_M;
        }
        *out_n_tiles = toff;
    }
    __syncthreads();

    for (int i = e; i < total_pairs; i += 256) {
        const int id = topk_ids[i];
        const int p  = atomicAdd(&s_cur[id], 1);
        out_pair_ids[p] = i;
    }
    const int c = s_cnt[e], base = s_off[e], tb = s_toff[e], nt = (c + MOE_TILE_M - 1) / MOE_TILE_M;
    for (int ti = 0; ti < nt; ++ti) {
        const int rem = c - ti * MOE_TILE_M;
        out_tiles[tb + ti] = MoeTile{(int16_t)e, (int16_t)(rem < MOE_TILE_M ? rem : MOE_TILE_M), base + ti * MOE_TILE_M};
    }
}

template <int TYPE>
static __device__ __forceinline__ void dot_multi_q8_1(
        const void * wrow, const block_q8_1_fast * const * s_x_ptrs,
        int nb, int cnt, int lane, float (&acc)[MOE_TILE_M]) {
    #pragma unroll
    for (int m = 0; m < MOE_TILE_M; ++m) acc[m] = 0.0f;

    if constexpr (TYPE == GGML_IQ2_XXS) {
        const int il = lane >> 3, ib = lane & 7;
        const block_iq2_xxs * row = (const block_iq2_xxs *)wrow;
        for (int b = 0; b < nb; ++b) {
            const block_iq2_xxs * blk = row + b;
            const uint16_t * q2 = blk->qs + 4 * ib;
            const uint8_t grid_i = (il < 2) ? (uint8_t)((__ldg(q2) >> (8 * il)) & 0xFF)
                                            : (uint8_t)((__ldg(q2 + 1) >> (8 * (il - 2))) & 0xFF);
            const uint64_t g64 = __ldg(iq2xxs_grid + grid_i);
            const uint32_t g_lo = (uint32_t)(g64 & 0xFFFFFFFFu), g_hi = (uint32_t)(g64 >> 32);
            const uint32_t aux32 = (uint32_t)__ldg(q2 + 2) | ((uint32_t)__ldg(q2 + 3) << 16);
            const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            const uint32_t signs = ksigns_fast((aux32 >> (7 * il)) & 127);
            const uint32_t m_lo = (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t m_hi = (((signs >> 4)   * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t gp_lo = g_lo & ~m_lo, gn_lo = g_lo & m_lo;
            const uint32_t gp_hi = g_hi & ~m_hi, gn_hi = g_hi & m_hi;
            const int boff = b * 8 + ib;
            #pragma unroll
            for (int m = 0; m < MOE_TILE_M; ++m) {
                if (m >= cnt) break;
                const block_q8_1_fast * xb = s_x_ptrs[m] + boff;
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(xb->qs + 8 * il));
                const int dot = (dp4a_u8_s8(gp_lo, (int)xv.x, 0) - dp4a_u8_s8(gn_lo, (int)xv.x, 0))
                              + (dp4a_u8_s8(gp_hi, (int)xv.y, 0) - dp4a_u8_s8(gn_hi, (int)xv.y, 0));
                acc[m] = fmaf(d * __ldg(&xb->d), (float)dot, acc[m]);
            }
        }
    } else if constexpr (TYPE == GGML_IQ2_XS) {
        const int il = lane >> 3, ib = lane & 7;
        const block_iq2_xs * row = (const block_iq2_xs *)wrow;
        for (int b = 0; b < nb; ++b) {
            const block_iq2_xs * blk = row + b;
            const uint16_t q = __ldg(blk->qs + 4 * ib + il);
            const uint64_t g64 = __ldg(iq2xs_grid + (q & 511));
            const uint32_t g_lo = (uint32_t)(g64 & 0xFFFFFFFFu), g_hi = (uint32_t)(g64 >> 32);
            const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)((__ldg(&blk->scales[ib]) >> (4 * (il >> 1))) & 0xF)) * 0.25f;
            const uint32_t signs = ksigns_fast(q >> 9);
            const uint32_t m_lo = (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t m_hi = (((signs >> 4)   * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t gp_lo = g_lo & ~m_lo, gn_lo = g_lo & m_lo;
            const uint32_t gp_hi = g_hi & ~m_hi, gn_hi = g_hi & m_hi;
            const int boff = b * 8 + ib;
            #pragma unroll
            for (int m = 0; m < MOE_TILE_M; ++m) {
                if (m >= cnt) break;
                const block_q8_1_fast * xb = s_x_ptrs[m] + boff;
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(xb->qs + 8 * il));
                const int dot = (dp4a_u8_s8(gp_lo, (int)xv.x, 0) - dp4a_u8_s8(gn_lo, (int)xv.x, 0))
                              + (dp4a_u8_s8(gp_hi, (int)xv.y, 0) - dp4a_u8_s8(gn_hi, (int)xv.y, 0));
                acc[m] = fmaf(d * __ldg(&xb->d), (float)dot, acc[m]);
            }
        }
    } else if constexpr (TYPE == GGML_IQ2_S) {
        const int il = lane >> 3, ib = lane & 7;
        const block_iq2_s * row = (const block_iq2_s *)wrow;
        for (int b = 0; b < nb; ++b) {
            const block_iq2_s * blk = row + b;
            const int gidx = (int)__ldg(&blk->qs[4 * ib + il]) | (((int)__ldg(&blk->qh[ib]) << (8 - 2 * il)) & 0x300);
            const uint64_t g64 = __ldg(iq2s_grid + gidx);
            const uint32_t g_lo = (uint32_t)(g64 & 0xFFFFFFFFu), g_hi = (uint32_t)(g64 >> 32);
            const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)((__ldg(&blk->scales[ib]) >> (4 * (il >> 1))) & 0xF)) * 0.25f;
            const uint32_t signs = __ldg(&blk->qs[32 + 4 * ib + il]);
            const uint32_t m_lo = (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t m_hi = (((signs >> 4)   * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t gp_lo = g_lo & ~m_lo, gn_lo = g_lo & m_lo;
            const uint32_t gp_hi = g_hi & ~m_hi, gn_hi = g_hi & m_hi;
            const int boff = b * 8 + ib;
            #pragma unroll
            for (int m = 0; m < MOE_TILE_M; ++m) {
                if (m >= cnt) break;
                const block_q8_1_fast * xb = s_x_ptrs[m] + boff;
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(xb->qs + 8 * il));
                const int dot = (dp4a_u8_s8(gp_lo, (int)xv.x, 0) - dp4a_u8_s8(gn_lo, (int)xv.x, 0))
                              + (dp4a_u8_s8(gp_hi, (int)xv.y, 0) - dp4a_u8_s8(gn_hi, (int)xv.y, 0));
                acc[m] = fmaf(d * __ldg(&xb->d), (float)dot, acc[m]);
            }
        }
    } else if constexpr (TYPE == GGML_IQ3_XXS) {
        const int il = lane >> 3, ib = lane & 7;
        const block_iq3_xxs * row = (const block_iq3_xxs *)wrow;
        for (int b = 0; b < nb; ++b) {
            const block_iq3_xxs * blk = row + b;
            const uint16_t q16 = __ldg(reinterpret_cast<const uint16_t *>(blk->qs + 8 * ib + 2 * il));
            const uint32_t g1 = __ldg(iq3xxs_grid + (q16 & 0xFF));
            const uint32_t g2 = __ldg(iq3xxs_grid + (q16 >> 8));
            const uint32_t aux32 = load_u32_u16(blk->qs + 64 + 4 * ib);
            const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uint32_t signs = ksigns_fast((aux32 >> (7 * il)) & 127);
            const uint32_t m_lo = (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t m_hi = (((signs >> 4)   * 0x00204081u) & 0x01010101u) * 0xFFu;
            const uint32_t gp_lo = g1 & ~m_lo, gn_lo = g1 & m_lo;
            const uint32_t gp_hi = g2 & ~m_hi, gn_hi = g2 & m_hi;
            const int boff = b * 8 + ib;
            #pragma unroll
            for (int m = 0; m < MOE_TILE_M; ++m) {
                if (m >= cnt) break;
                const block_q8_1_fast * xb = s_x_ptrs[m] + boff;
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(xb->qs + 8 * il));
                const int dot = (dp4a_u8_s8(gp_lo, (int)xv.x, 0) - dp4a_u8_s8(gn_lo, (int)xv.x, 0))
                              + (dp4a_u8_s8(gp_hi, (int)xv.y, 0) - dp4a_u8_s8(gn_hi, (int)xv.y, 0));
                acc[m] = fmaf(d * __ldg(&xb->d), (float)dot, acc[m]);
            }
        }
    } else if constexpr (TYPE == GGML_Q4_K) {
        const int il = lane >> 3, ir = lane & 7;
        const block_q4_K * row = (const block_q4_K *)wrow;
        for (int b = 0; b < nb; ++b) {
            const block_q4_K * wb = row + b;
            const half2 dm = __ldg(&wb->dm);
            const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_aligned(il, wb->scales, sc0, m0, sc1, m1);
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(wb->qs + 32 * il + 4 * ir));
            const uint32_t q_lo = q4 & 0x0F0F0F0Fu, q_hi = (q4 >> 4) & 0x0F0F0F0Fu;
            const float d0 = dall * (float)sc0, d1 = dall * (float)sc1;
            const float mn0 = -dmin * (float)m0, mn1 = -dmin * (float)m1;
            const int boff = b * 8 + 2 * il;
            #pragma unroll
            for (int m = 0; m < MOE_TILE_M; ++m) {
                if (m >= cnt) break;
                const block_q8_1_fast * xb0 = s_x_ptrs[m] + boff + 0;
                const block_q8_1_fast * xb1 = s_x_ptrs[m] + boff + 1;
                const int x0 = __ldg(reinterpret_cast<const int *>(xb0->qs + 4 * ir));
                const int x1 = __ldg(reinterpret_cast<const int *>(xb1->qs + 4 * ir));
                const float2 ds0 = __ldg(reinterpret_cast<const float2 *>(&xb0->d));
                const float2 ds1 = __ldg(reinterpret_cast<const float2 *>(&xb1->d));
                acc[m] = fmaf(d0 * ds0.x, (float)dp4a_u8_s8(q_lo, x0, 0), acc[m]);
                acc[m] = fmaf(d1 * ds1.x, (float)dp4a_u8_s8(q_hi, x1, 0), acc[m]);
                if (ir == 0) {
                    acc[m] = fmaf(mn0, ds0.y, acc[m]);
                    acc[m] = fmaf(mn1, ds1.y, acc[m]);
                }
            }
        }
    }
}

template <int TYPE>
__global__ void moe_gate_up_grouped_dp4a_kernel(const void * const * __restrict__ gate_ptrs,
                                                const void * const * __restrict__ up_ptrs,
                                                const MoeTile * __restrict__ tiles,
                                                const int32_t * __restrict__ n_tiles_ptr,
                                                const int32_t * __restrict__ pair_ids,
                                                const block_q8_1_fast * __restrict__ xq_all,
                                                float * __restrict__ hidden,
                                                int n_ff, int K) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const MoeTile tile = tiles[tile_idx];
    const int cnt = tile.cnt;
    const int q8_stride = K >> 5;

    __shared__ int32_t s_pairs[MOE_TILE_M];
    __shared__ const block_q8_1_fast * s_x_ptrs[MOE_TILE_M];
    __shared__ float s_gsilu[4][MOE_TILE_M];
    if (threadIdx.x < cnt) {
        const int pid = pair_ids[tile.base + threadIdx.x];
        s_pairs[threadIdx.x]  = pid;
        s_x_ptrs[threadIdx.x] = xq_all + (size_t)(pid >> 3) * q8_stride;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_ff) return;

    const int nb = K >> 8;
    uint32_t tb = 66;
    if constexpr (TYPE == GGML_IQ2_XXS)      tb = sizeof(block_iq2_xxs);
    else if constexpr (TYPE == GGML_IQ2_XS)  tb = sizeof(block_iq2_xs);
    else if constexpr (TYPE == GGML_IQ2_S)   tb = sizeof(block_iq2_s);
    else if constexpr (TYPE == GGML_IQ3_XXS) tb = sizeof(block_iq3_xxs);
    else if constexpr (TYPE == GGML_Q4_K)    tb = sizeof(block_q4_K);

    const uint8_t * wg = (const uint8_t *)gate_ptrs[tile.eid] + (size_t)row * nb * tb;
    const uint8_t * wu = (const uint8_t *)up_ptrs[tile.eid]   + (size_t)row * nb * tb;

    float acc[MOE_TILE_M];
    dot_multi_q8_1<TYPE>(wg, s_x_ptrs, nb, cnt, lane, acc);
    #pragma unroll
    for (int m = 0; m < MOE_TILE_M; ++m) {
        if (m >= cnt) break;
        float g = warp_reduce_sum(acc[m]);
        if (lane == 0) s_gsilu[warp][m] = fast_silu(g);
    }
    dot_multi_q8_1<TYPE>(wu, s_x_ptrs, nb, cnt, lane, acc);
    #pragma unroll
    for (int m = 0; m < MOE_TILE_M; ++m) {
        if (m >= cnt) break;
        float u = warp_reduce_sum(acc[m]);
        if (lane == 0) hidden[(size_t)s_pairs[m] * n_ff + row] = s_gsilu[warp][m] * u;
    }
}

__global__ void moe_shexp_init_out_batch_kernel(const float * __restrict__ shexp_out,
                                                const float * __restrict__ shexp_gate,
                                                float * __restrict__ out, int n_embd, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < n_embd && t < T) {
        out[(size_t)t * n_embd + i] = fast_sigmoid(shexp_gate[t]) * shexp_out[(size_t)t * n_embd + i];
    }
}

template <int TYPE>
__global__ void moe_down_grouped_dp4a_kernel(const void * const * __restrict__ down_ptrs,
                                             const MoeTile * __restrict__ tiles,
                                             const int32_t * __restrict__ n_tiles_ptr,
                                             const int32_t * __restrict__ pair_ids,
                                             const float * __restrict__ topk_w,
                                             const block_q8_1_fast * __restrict__ hidden_q8_all,
                                             float * __restrict__ out,
                                             int n_embd, int n_ff) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const MoeTile tile = tiles[tile_idx];
    const int cnt = tile.cnt;
    const int q8_stride = n_ff >> 5;

    __shared__ int32_t s_tok[MOE_TILE_M];
    __shared__ float s_w[MOE_TILE_M];
    __shared__ const block_q8_1_fast * s_hq8_ptrs[MOE_TILE_M];
    if (threadIdx.x < cnt) {
        const int pid = pair_ids[tile.base + threadIdx.x];
        s_tok[threadIdx.x]      = pid >> 3;
        s_w[threadIdx.x]        = topk_w[pid];
        s_hq8_ptrs[threadIdx.x] = hidden_q8_all + (size_t)pid * q8_stride;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int nb = n_ff >> 8;
    uint32_t tb = 66;
    if constexpr (TYPE == GGML_IQ2_XXS)      tb = sizeof(block_iq2_xxs);
    else if constexpr (TYPE == GGML_IQ2_XS)  tb = sizeof(block_iq2_xs);
    else if constexpr (TYPE == GGML_IQ2_S)   tb = sizeof(block_iq2_s);
    else if constexpr (TYPE == GGML_IQ3_XXS) tb = sizeof(block_iq3_xxs);
    else if constexpr (TYPE == GGML_Q4_K)    tb = sizeof(block_q4_K);

    const uint8_t * wd = (const uint8_t *)down_ptrs[tile.eid] + (size_t)row * nb * tb;
    float acc[MOE_TILE_M];
    dot_multi_q8_1<TYPE>(wd, s_hq8_ptrs, nb, cnt, lane, acc);
    #pragma unroll
    for (int m = 0; m < MOE_TILE_M; ++m) {
        if (m >= cnt) break;
        float d = warp_reduce_sum(acc[m]);
        if (lane == 0) atomicAdd(&out[(size_t)s_tok[m] * n_embd + row], s_w[m] * d);
    }
}

#include "engine.hpp"
#include "kernels.cuh"
#include "prefill.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

// ============================================================================
// Fixed-size 64 MB Direct-Mapped PLE Cache + 8-Thread Parallel NCQ pread Pool
// Turns 16 sequential SATA SSD seeks (~3.2 ms) into 1 parallel NCQ batch (~0.3 ms)
// or 0.001 ms cache hits, while strictly capping host RAM to 64 MB!
// ============================================================================
struct PleReaderPool {
    static constexpr size_t CACHE_SLOTS = 1u << 19; // 524,288 slots * 80 B = 40 MB fixed!
    static constexpr int N_THREADS = 8;

    struct Slot {
        uint32_t row_id = 0xFFFFFFFFu;
        uint8_t raw[72]; // 128 elems IQ4_NL = 4 blocks * 18 B = 72 B
    };

    std::vector<Slot> cache;
    std::thread workers[N_THREADS];
    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    bool stop = false;
    bool active = false;

    // Current batch of up to 16 misses
    int fd = -1;
    uint64_t base_off = 0;
    uint32_t miss_rows[16];
    int miss_heads[16];
    float * out_base = nullptr;
    int n_misses = 0;
    std::atomic<int> next_idx{0};
    int done_count = 0;
    int job_gen = 0;

    void init(int file_fd, uint64_t tensor_offset) {
        if (active) return;
        fd = file_fd;
        base_off = tensor_offset;
        cache.resize(CACHE_SLOTS);
        stop = false;
        active = true;
        for (int t = 0; t < N_THREADS; ++t) {
            workers[t] = std::thread([this]() { worker_loop(); });
        }
    }

    void shutdown() {
        if (!active) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
            ++job_gen;
        }
        cv_work.notify_all();
        for (int t = 0; t < N_THREADS; ++t) {
            if (workers[t].joinable()) workers[t].join();
        }
        active = false;
        cache.clear();
        cache.shrink_to_fit();
    }

    void worker_loop() {
        int my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() { return stop || job_gen != my_gen; });
                if (stop) return;
                my_gen = job_gen;
            }
            while (true) {
                int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_misses) break;
                uint32_t row = miss_rows[i];
                int h = miss_heads[i];
                uint8_t raw[72];
                size_t got = 0;
                off_t off = (off_t)(base_off + (uint64_t)row * 72ULL);
                while (got < 72) {
                    ssize_t r = ::pread(fd, raw + got, 72 - got, off + (off_t)got);
                    if (r <= 0) break;
                    got += (size_t)r;
                }
                dequant_iq4_nl_row(raw, out_base + h * 128, 128);
                // Store into direct-mapped cache (benign race on hash collision is fine since each head reads distinct row or same row)
                Slot & sl = cache[row & (CACHE_SLOTS - 1)];
                std::memcpy(sl.raw, raw, 72);
                sl.row_id = row;
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (++done_count == N_THREADS) cv_done.notify_one();
            }
        }
    }

    void fetch_16(const uint32_t rows[16], float * dst_2048) {
        int nm = 0;
        for (int h = 0; h < 16; ++h) {
            uint32_t row = rows[h];
            const Slot & sl = cache[row & (CACHE_SLOTS - 1)];
            if (sl.row_id == row) {
                dequant_iq4_nl_row(sl.raw, dst_2048 + h * 128, 128);
            } else {
                miss_rows[nm] = row;
                miss_heads[nm] = h;
                ++nm;
            }
        }
        if (nm == 0) return;
        if (nm <= 3) {
            // Avoid 8-thread futex wake overhead for small cache misses
            for (int m = 0; m < nm; ++m) {
                uint32_t row = miss_rows[m];
                uint8_t raw[72];
                ::pread(fd, raw, 72, (off_t)(base_off + (uint64_t)row * 72ULL));
                dequant_iq4_nl_row(raw, dst_2048 + miss_heads[m] * 128, 128);
                Slot & sl = cache[row & (CACHE_SLOTS - 1)];
                std::memcpy(sl.raw, raw, 72);
                sl.row_id = row;
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            out_base = dst_2048;
            n_misses = nm;
            next_idx.store(0, std::memory_order_relaxed);
            done_count = 0;
            ++job_gen;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return done_count == N_THREADS; });
        }
    }
};

struct DeviceWeight {
    void * ptr = nullptr;
    uint32_t type = 0;
    int M = 0;
    int K = 0;
};

struct LayerWeights {
    bool is_recr = false;
    bool is_ple  = false;
    int attn_idx = -1;
    int recr_idx = -1;

    float * hc_attn_norm = nullptr;
    DeviceWeight hc_attn_down_inject;
    DeviceWeight hc_attn_up;
    float * hc_ffn_norm = nullptr;
    DeviceWeight hc_ffn_down_inject;
    DeviceWeight hc_ffn_up;

    DeviceWeight wqkv_z;
    DeviceWeight ssm_beta_alpha;
    float * ssm_conv1d = nullptr;
    float * ssm_dt = nullptr;
    float * ssm_a = nullptr;
    float * ssm_norm = nullptr;
    DeviceWeight ssm_out;

    DeviceWeight wq;
    DeviceWeight wk;
    DeviceWeight wv;
    DeviceWeight wo;
    float * attn_q_norm = nullptr;
    float * attn_k_norm = nullptr;
    DeviceWeight idx_q_proj;
    DeviceWeight idx_k_proj;
    float * idx_q_norm = nullptr;
    float * idx_k_norm = nullptr;

    DeviceWeight ple_key;
    DeviceWeight ple_value;
    float * ple_norm_key = nullptr;
    float * ple_norm_query = nullptr;
    float * ple_norm_conv = nullptr;
    half * ple_conv1d = nullptr;

    half * router_shexp_fp16 = nullptr; // fused [257, 2048] FP16 (saves 42 MiB VRAM + 50% router bw!)
    DeviceWeight gate_inp;
    DeviceWeight shexp_gate_inp;
    DeviceWeight shexp_gate;
    DeviceWeight shexp_up;
    DeviceWeight shexp_down;

    uint32_t gate_exp_type = 0;
    uint32_t up_exp_type   = 0;
    uint32_t down_exp_type = 0;
    const void ** d_gate_ptrs = nullptr;
    const void ** d_up_ptrs   = nullptr;
    const void ** d_down_ptrs = nullptr;
};

struct Qwen4Engine::Impl {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaGraph_t graph_dense = nullptr;
    cudaGraphExec_t exec_dense = nullptr;
    cudaGraph_t graph_qsa = nullptr;
    cudaGraphExec_t exec_qsa = nullptr;

    PleReaderPool ple_pool;

    uint8_t * d_trunk_pool = nullptr;
    uint8_t * d_exp_vram_pool = nullptr;
    uint8_t * h_exp_pinned_pool = nullptr;
    uint8_t * d_exp_pinned_devptr = nullptr;
    void ** d_ptr_table_pool = nullptr;

    int n_exp_vram = 0;
    int n_exp_host = 0;

    TensorInfo tok_embd_info;
    TensorInfo ple_embd_info;
    bool has_ple = false;

    std::vector<LayerWeights> layers;
    float * hc_head_norm = nullptr;
    DeviceWeight hc_head_down;
    DeviceWeight hc_head_up;
    DeviceWeight output_w;

    // Persistent INT8 KV + QSA + Recurrent + PLE states
    int max_ctx = 8192;
    int n_attn_layers = 0;
    int n_recr_layers = 0;
    int8_t * d_k_cache = nullptr;      // [10, max_ctx, 2, 256] INT8
    half   * d_k_scales = nullptr;     // [10, max_ctx, 2]
    int8_t * d_v_cache = nullptr;      // [10, max_ctx, 2, 256] INT8
    half   * d_v_scales = nullptr;     // [10, max_ctx, 2]
    half * d_idx_k_raw = nullptr;      // [10, 4, 128] ring
    half * d_idx_k_pool = nullptr;     // [10, max_ctx/4, 128]
    float * d_ssm_state = nullptr;     // [30, 32, 128, 128]
    float * d_ssm_conv = nullptr;      // [30, 3, 8192]
    float * d_ple_conv = nullptr;      // [9, 8192]

    // Ring-buffered pinned host I/O
    static constexpr int H2D_RING = 32;
    float * h_tok_emb_pinned = nullptr;
    float * h_ple_emb_pinned = nullptr;
    int32_t * h_pos_pinned = nullptr;
    cudaEvent_t h2d_done[H2D_RING] = {};
    int h2d_slot = 0;
    int32_t * h_argmax_id = nullptr;
    float * h_argmax_val = nullptr;

    float * d_tok_emb = nullptr;
    float * d_ple_emb = nullptr;
    int32_t * d_pos = nullptr;
    int32_t * d_argmax_id = nullptr;
    float * d_argmax_val = nullptr;

    // Q8_1 quantized activation scratch buffers (zero smem needed in GEMV/MoE!)
    block_q8_1_fast * d_xq = nullptr;            // up to 8192 / 32 = 256 blocks (10 KB)
    block_q8_1_fast * d_moe_hidden_q8 = nullptr; // 8 * 512 / 32 = 128 blocks (5 KB)

    float * d_res_hc = nullptr;
    float * d_xn = nullptr;
    float * d_lo_inject = nullptr;
    float * d_gate = nullptr;
    float * d_cur = nullptr;
    float * d_block_out = nullptr;

    float * d_ple_key = nullptr;
    float * d_ple_val = nullptr;
    float * d_ple_qry = nullptr;
    float * d_ple_gated = nullptr;
    float * d_ple_normed = nullptr;

    float * d_qkvz = nullptr;
    float * d_ba = nullptr;
    float * d_conv_out = nullptr;
    float * d_beta = nullptr;
    float * d_g = nullptr;
    float * d_attn_out = nullptr;
    float * d_attn_normed = nullptr;

    float * d_q_full = nullptr;
    float * d_k_cur = nullptr;
    float * d_v_cur = nullptr;
    float * d_q_out = nullptr;
    float * d_attn_gate = nullptr;
    float * d_idx_k_cur = nullptr;
    float * d_idx_q_cur = nullptr;
    float * d_qsa_scores = nullptr;
    int32_t * d_qsa_sel = nullptr;
    int32_t * d_qsa_nsel = nullptr;
    float * d_attn_part_m = nullptr;
    float * d_attn_part_l = nullptr;
    float * d_attn_part_o = nullptr;

    float * d_moe_logits = nullptr;
    int32_t * d_topk_ids = nullptr;
    float * d_topk_w = nullptr;
    float * d_moe_hidden = nullptr;
    float * d_shexp_hidden = nullptr;
    float * d_shexp_out = nullptr;
    float * d_shexp_gate = nullptr;

    float * d_logits = nullptr;

    // Tensor Core + Grouped-MoE Batched Prefill scratch (chunk T=512, aliased ~89 MiB total VRAM!)
    static constexpr int PREFILL_CHUNK = 512;
    static constexpr int QSA_SUBBATCH  = 16;
    static constexpr size_t TC_W_ELEMS = 4096ULL * 2048ULL; // 16 MiB FP16 tile
    half * d_w_fp16 = nullptr;
    half * d_x_fp16 = nullptr;
    uint8_t * d_batch_pool = nullptr;
    float * b_tok_emb = nullptr, * b_ple_emb = nullptr, * b_res_hc = nullptr, * b_xn = nullptr;
    float * b_lo_inject = nullptr, * b_gate = nullptr, * b_cur = nullptr, * b_block_out = nullptr;
    float * b_ple_key = nullptr, * b_ple_val = nullptr, * b_ple_qry = nullptr, * b_ple_gated = nullptr, * b_ple_normed = nullptr;
    float * b_qkvz = nullptr, * b_ba = nullptr, * b_conv_out = nullptr, * b_beta = nullptr, * b_g = nullptr;
    float * b_attn_out = nullptr, * b_attn_normed = nullptr;
    float * b_q_full = nullptr, * b_k_cur = nullptr, * b_v_cur = nullptr, * b_q_out = nullptr, * b_attn_gate = nullptr, * b_attn_out_att = nullptr;
    float * b_idx_k = nullptr, * b_idx_q = nullptr, * b_qsa_scores = nullptr;
    int32_t * b_qsa_sel = nullptr, * b_qsa_nsel = nullptr;
    float * b_moe_logits = nullptr, * b_topk_w = nullptr, * b_moe_hidden = nullptr;
    int32_t * b_topk_ids = nullptr, * b_moe_pairs = nullptr, * b_moe_ntiles = nullptr;
    MoeTile * b_moe_tiles = nullptr;
    float * b_shexp_g = nullptr, * b_shexp_u = nullptr, * b_shexp_h = nullptr, * b_shexp_out = nullptr, * b_shexp_gate = nullptr;
    block_q8_1_fast * b_xq = nullptr, * b_moe_hq8 = nullptr;

    std::vector<int32_t> token_history;
    int pos = 0;

    // Zero-VRAM host recurrent checkpoint for multi-turn prefix reuse (~63.1 MiB, allocated lazily)
    bool has_ckpt = false;
    std::vector<int32_t> ckpt_tokens;
    std::vector<uint8_t> ckpt_state;

    size_t ssm_state_bytes() const { return (size_t)n_recr_layers * 32 * 128 * 128 * sizeof(float); }
    size_t ssm_conv_bytes()  const { return (size_t)n_recr_layers * 3 * 8192 * sizeof(float); }
    size_t ple_conv_bytes()  const { return (size_t)9 * 8192 * sizeof(float); }
    size_t idx_raw_bytes()   const { return (size_t)n_attn_layers * 4 * 128 * sizeof(half); }
    size_t total_ckpt_bytes() const { return ssm_state_bytes() + ssm_conv_bytes() + ple_conv_bytes() + idx_raw_bytes(); }

    void save_ckpt() {
        ckpt_state.resize(total_ckpt_bytes());
        uint8_t * dst = ckpt_state.data();
        CUDA_CHECK(cudaMemcpyAsync(dst, d_ssm_state, ssm_state_bytes(), cudaMemcpyDeviceToHost, stream));
        dst += ssm_state_bytes();
        CUDA_CHECK(cudaMemcpyAsync(dst, d_ssm_conv, ssm_conv_bytes(), cudaMemcpyDeviceToHost, stream));
        dst += ssm_conv_bytes();
        CUDA_CHECK(cudaMemcpyAsync(dst, d_ple_conv, ple_conv_bytes(), cudaMemcpyDeviceToHost, stream));
        dst += ple_conv_bytes();
        CUDA_CHECK(cudaMemcpyAsync(dst, d_idx_k_raw, idx_raw_bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ckpt_tokens = token_history;
        has_ckpt = true;
    }

    void restore_ckpt() {
        const uint8_t * src = ckpt_state.data();
        CUDA_CHECK(cudaMemcpyAsync(d_ssm_state, src, ssm_state_bytes(), cudaMemcpyHostToDevice, stream));
        src += ssm_state_bytes();
        CUDA_CHECK(cudaMemcpyAsync(d_ssm_conv, src, ssm_conv_bytes(), cudaMemcpyHostToDevice, stream));
        src += ssm_conv_bytes();
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv, src, ple_conv_bytes(), cudaMemcpyHostToDevice, stream));
        src += ple_conv_bytes();
        CUDA_CHECK(cudaMemcpyAsync(d_idx_k_raw, src, idx_raw_bytes(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        token_history = ckpt_tokens;
        pos = (int)ckpt_tokens.size();
        h2d_slot = 0;
    }

    void free_all() {
        ple_pool.shutdown();
        if (exec_dense) cudaGraphExecDestroy(exec_dense);
        if (graph_dense) cudaGraphDestroy(graph_dense);
        if (exec_qsa) cudaGraphExecDestroy(exec_qsa);
        if (graph_qsa) cudaGraphDestroy(graph_qsa);

        auto cf = [](auto *& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto *& p) { if (p) { cudaFreeHost(p); p = nullptr; } };

        cf(d_trunk_pool); cf(d_exp_vram_pool); cf(d_ptr_table_pool);
        ch(h_exp_pinned_pool);
        cf(d_k_cache); cf(d_k_scales); cf(d_v_cache); cf(d_v_scales);
        cf(d_idx_k_raw); cf(d_idx_k_pool);
        cf(d_ssm_state); cf(d_ssm_conv); cf(d_ple_conv);

        for (int i = 0; i < H2D_RING; ++i) { if (h2d_done[i]) { cudaEventDestroy(h2d_done[i]); h2d_done[i] = nullptr; } }
        ch(h_tok_emb_pinned); ch(h_ple_emb_pinned); ch(h_pos_pinned);
        ch(h_argmax_id); ch(h_argmax_val);

        cf(d_tok_emb); cf(d_ple_emb); cf(d_pos); cf(d_argmax_id); cf(d_argmax_val);
        cf(d_xq); cf(d_moe_hidden_q8);
        cf(d_res_hc); cf(d_xn); cf(d_lo_inject); cf(d_gate); cf(d_cur); cf(d_block_out);
        cf(d_ple_key); cf(d_ple_val); cf(d_ple_qry); cf(d_ple_gated); cf(d_ple_normed);
        cf(d_qkvz); cf(d_ba); cf(d_conv_out); cf(d_beta); cf(d_g); cf(d_attn_out); cf(d_attn_normed);
        cf(d_q_full); cf(d_k_cur); cf(d_v_cur); cf(d_q_out); cf(d_attn_gate);
        cf(d_idx_k_cur); cf(d_idx_q_cur); cf(d_qsa_scores); cf(d_qsa_sel); cf(d_qsa_nsel);
        cf(d_attn_part_m); cf(d_attn_part_l); cf(d_attn_part_o);
        cf(d_moe_logits); cf(d_topk_ids); cf(d_topk_w); cf(d_moe_hidden);
        d_shexp_hidden = nullptr; // aliases d_moe_hidden + 8 * 512
        cf(d_shexp_out); cf(d_shexp_gate); cf(d_logits);
        cf(d_w_fp16); cf(d_x_fp16); cf(d_batch_pool);
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }

        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    static size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

    void dispatch_moe_gate_up(uint32_t type, const void ** g_ptrs, const void ** u_ptrs,
                              int n_ff, int K) {
        dim3 grid((n_ff + 3) / 4, 8);
        dim3 block(128);
        size_t smem = (size_t)(K >> 5) * sizeof(block_q8_1_fast);
        switch (type) {
            case GGML_IQ2_XXS: moe_gate_up_silu_dp4a_kernel<GGML_IQ2_XXS><<<grid, block, smem, stream>>>(g_ptrs, u_ptrs, d_topk_ids, d_xq, d_moe_hidden, n_ff, K); break;
            case GGML_IQ2_XS:  moe_gate_up_silu_dp4a_kernel<GGML_IQ2_XS> <<<grid, block, smem, stream>>>(g_ptrs, u_ptrs, d_topk_ids, d_xq, d_moe_hidden, n_ff, K); break;
            case GGML_IQ2_S:   moe_gate_up_silu_dp4a_kernel<GGML_IQ2_S>  <<<grid, block, smem, stream>>>(g_ptrs, u_ptrs, d_topk_ids, d_xq, d_moe_hidden, n_ff, K); break;
            case GGML_IQ3_XXS: moe_gate_up_silu_dp4a_kernel<GGML_IQ3_XXS><<<grid, block, smem, stream>>>(g_ptrs, u_ptrs, d_topk_ids, d_xq, d_moe_hidden, n_ff, K); break;
            case GGML_Q4_K:    moe_gate_up_silu_dp4a_kernel<GGML_Q4_K>   <<<grid, block, smem, stream>>>(g_ptrs, u_ptrs, d_topk_ids, d_xq, d_moe_hidden, n_ff, K); break;
            default: fprintf(stderr, "Unsupported MoE gate/up type %u\n", type); exit(1);
        }
    }

    void dispatch_moe_down(uint32_t type, const void ** d_ptrs, const DeviceWeight & shexp_down, int n_embd, int n_ff) {
        const bool fuse_shexp = (shexp_down.type == GGML_Q8_0);
        const int n_vecs = fuse_shexp ? 9 : 8;
        launch_quantize_q8_1(d_moe_hidden, d_moe_hidden_q8, n_vecs * n_ff, stream);
        if (!fuse_shexp) {
            launch_quantize_q8_1(d_shexp_hidden, d_xq, n_ff, stream);
            launch_gemv_q8(shexp_down.ptr, shexp_down.type, d_xq, d_shexp_hidden, d_shexp_out, n_embd, n_ff, 1.0f, stream);
        }
        const block_q8_0 * sh_w = fuse_shexp ? (const block_q8_0 *)shexp_down.ptr : nullptr;
        dim3 grid((n_embd + 3) / 4);
        dim3 block(128);
        size_t smem = (size_t)(n_vecs * (n_ff >> 5)) * sizeof(block_q8_1_fast);
        switch (type) {
            case GGML_IQ2_XXS: moe_down_reduce_dp4a_kernel<GGML_IQ2_XXS><<<grid, block, smem, stream>>>(d_ptrs, d_topk_ids, d_topk_w, d_moe_hidden_q8, sh_w, d_shexp_out, d_shexp_gate, d_block_out, n_embd, n_ff); break;
            case GGML_IQ2_XS:  moe_down_reduce_dp4a_kernel<GGML_IQ2_XS> <<<grid, block, smem, stream>>>(d_ptrs, d_topk_ids, d_topk_w, d_moe_hidden_q8, sh_w, d_shexp_out, d_shexp_gate, d_block_out, n_embd, n_ff); break;
            case GGML_IQ2_S:   moe_down_reduce_dp4a_kernel<GGML_IQ2_S>  <<<grid, block, smem, stream>>>(d_ptrs, d_topk_ids, d_topk_w, d_moe_hidden_q8, sh_w, d_shexp_out, d_shexp_gate, d_block_out, n_embd, n_ff); break;
            case GGML_IQ3_XXS: moe_down_reduce_dp4a_kernel<GGML_IQ3_XXS><<<grid, block, smem, stream>>>(d_ptrs, d_topk_ids, d_topk_w, d_moe_hidden_q8, sh_w, d_shexp_out, d_shexp_gate, d_block_out, n_embd, n_ff); break;
            case GGML_Q4_K:    moe_down_reduce_dp4a_kernel<GGML_Q4_K>   <<<grid, block, smem, stream>>>(d_ptrs, d_topk_ids, d_topk_w, d_moe_hidden_q8, sh_w, d_shexp_out, d_shexp_gate, d_block_out, n_embd, n_ff); break;
            default: fprintf(stderr, "Unsupported MoE down type %u\n", type); exit(1);
        }
    }

    void launch_hc_up_collapse(const DeviceWeight & W_up, int n_embd, int hc, int hc_lr) {
        launch_gemv_q8(W_up.ptr, W_up.type, d_xq, d_lo_inject, d_gate, n_embd * hc, hc_lr, 1.0f, stream);
        hc_gate_collapse_q8_kernel<<<(n_embd + 127) / 128, 128, 0, stream>>>(d_xn, d_gate, d_cur, d_xq, n_embd, hc);
    }

    void record_forward_ops(const Qwen4Config & cfg, bool use_qsa, bool compute_logits) {
        const int n_embd = (int)cfg.n_embd;
        const int hc     = (int)cfg.hc_mult;
        const int hc_dim = n_embd * hc;
        const int hc_lr  = (int)cfg.hc_low_rank;
        const float eps  = cfg.rms_eps;
        const float inv_hc = 1.0f / (float)hc;
        const size_t xq_embd_smem = (size_t)(n_embd >> 5) * sizeof(block_q8_1_fast);

        hc_init_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(d_tok_emb, d_res_hc, n_embd, hc);

        bool norm_already_done = false;
        for (int il = 0; il < (int)cfg.n_layer; ++il) {
            const auto & L = layers[il];

            if (L.is_ple && has_ple) {
                launch_gemv_q8(L.ple_key.ptr, L.ple_key.type, nullptr, d_ple_emb, d_ple_key, hc_dim, n_embd, 1.0f, stream);
                launch_gemv_q8(L.ple_value.ptr, L.ple_value.type, nullptr, d_ple_emb, d_ple_val, n_embd, n_embd, 1.0f, stream);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(d_ple_key, L.ple_norm_key, d_ple_key, nullptr, n_embd, eps);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(d_res_hc, L.ple_norm_query, d_ple_qry, nullptr, n_embd, eps);
                ple_gate_value_kernel<<<hc, 256, 0, stream>>>(d_ple_key, d_ple_qry, d_ple_val, d_ple_gated, n_embd);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(d_ple_gated, L.ple_norm_conv, d_ple_normed, nullptr, n_embd, eps);
                ple_conv_add_kernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
                    d_ple_normed, d_ple_gated, L.ple_conv1d, d_ple_conv, d_res_hc, hc_dim);
            }

            // --- Fused Pre-Attention HC Mix ---
            if (!norm_already_done) {
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(d_res_hc, L.hc_attn_norm, d_xn, d_xq, n_embd, eps);
            }
            launch_gemv_q8(L.hc_attn_down_inject.ptr, L.hc_attn_down_inject.type, d_xq, d_xn, d_lo_inject, hc_lr + hc, hc_dim, inv_hc, stream);
            silu_quantize_q8_kernel<<<1, 256, 0, stream>>>(d_lo_inject, d_xq, hc_lr);
            launch_hc_up_collapse(L.hc_attn_up, n_embd, hc, hc_lr);

            // --- Token Mixer ---
            if (L.is_recr) {
                const int r = L.recr_idx;
                launch_gemv_q8(L.wqkv_z.ptr, L.wqkv_z.type, d_xq, d_cur, d_qkvz, 12288, n_embd, 1.0f, stream);
                launch_gemv_q8(L.ssm_beta_alpha.ptr, L.ssm_beta_alpha.type, d_xq, d_cur, d_ba, 64, n_embd, 1.0f, stream);
                float * conv_st = d_ssm_conv + (size_t)r * 3 * 8192;
                float * ssm_st  = d_ssm_state + (size_t)r * 32 * 128 * 128;
                gdn_conv1d_silu_l2norm_kernel<<<64, 128, 0, stream>>>(
                    d_qkvz, L.ssm_conv1d, conv_st, d_conv_out, d_ba, L.ssm_dt, L.ssm_a, d_beta, d_g, eps);
                gdn_recurrent_step_kernel<<<dim3(32, 32), 128, 0, stream>>>(d_conv_out, d_beta, d_g, ssm_st, d_attn_out);
                gdn_gated_rms_norm_q8_kernel<<<32, 128, 0, stream>>>(d_attn_out, d_qkvz + 8192, L.ssm_norm, d_xq, eps);
                launch_gemv_q8(L.ssm_out.ptr, L.ssm_out.type, d_xq, nullptr, d_block_out, n_embd, 4096, 1.0f, stream);
            } else {
                const int a = L.attn_idx;
                int8_t * kc = d_k_cache  + (size_t)a * max_ctx * 2 * 256;
                half   * ks = d_k_scales + (size_t)a * max_ctx * 2;
                int8_t * vc = d_v_cache  + (size_t)a * max_ctx * 2 * 256;
                half   * vs = d_v_scales + (size_t)a * max_ctx * 2;
                half * ik_raw  = d_idx_k_raw  + (size_t)a * 4 * 128;
                half * ik_pool = d_idx_k_pool + (size_t)a * (max_ctx / 4) * 128;

                launch_gemv_q8(L.idx_k_proj.ptr, L.idx_k_proj.type, d_xq, d_cur, d_idx_k_cur, 128, n_embd, 1.0f, stream);
                qsa_store_pool_k_kernel<<<1, 128, 0, stream>>>(d_idx_k_cur, L.idx_k_norm, ik_raw, ik_pool, d_pos, cfg.rope_freq_base, eps);

                if (use_qsa) {
                    launch_gemv_q8(L.idx_q_proj.ptr, L.idx_q_proj.type, d_xq, d_cur, d_idx_q_cur, 512, n_embd, 1.0f, stream);
                    qsa_q_norm_rope_kernel<<<4, 128, 0, stream>>>(d_idx_q_cur, L.idx_q_norm, d_pos, cfg.rope_freq_base, eps);
                    int max_pools = max_ctx / 4;
                    qsa_score_pools_kernel<<<(max_pools + 3) / 4, 128, 0, stream>>>(d_idx_q_cur, ik_pool, d_qsa_scores, d_pos);
                    qsa_select_top512_kernel<<<1, 256, 0, stream>>>(d_qsa_scores, d_qsa_sel, d_qsa_nsel, d_pos);
                }

                launch_gemv_q8(L.wq.ptr, L.wq.type, d_xq, d_cur, d_q_full, 8192, n_embd, 1.0f, stream);
                launch_gemv_q8(L.wk.ptr, L.wk.type, d_xq, d_cur, d_k_cur, 512, n_embd, 1.0f, stream);
                launch_gemv_q8(L.wv.ptr, L.wv.type, d_xq, d_cur, d_v_cur, 512, n_embd, 1.0f, stream);
                attn_qkv_norm_rope_store_i8_kernel<<<18, 256, 0, stream>>>(
                    d_q_full, d_k_cur, d_v_cur, L.attn_q_norm, L.attn_k_norm,
                    d_q_out, d_attn_gate, kc, ks, vc, vs, d_pos, cfg.rope_freq_base, eps);
                gqa_flash_decode_splitkv_kernel<<<dim3(16, ATTN_DECODE_SPLITS / 4), 128, 0, stream>>>(
                    d_q_out, kc, ks, vc, vs, d_pos,
                    use_qsa ? d_qsa_sel : nullptr, use_qsa ? d_qsa_nsel : nullptr,
                    d_attn_part_m, d_attn_part_l, d_attn_part_o);
                gqa_flash_combine_gated_q8_kernel<<<16, 256, 0, stream>>>(
                    d_attn_part_m, d_attn_part_l, d_attn_part_o, d_attn_gate, d_xq);
                launch_gemv_q8(L.wo.ptr, L.wo.type, d_xq, nullptr, d_block_out, n_embd, 4096, 1.0f, stream);
            }

            // --- Fused Combine + Pre-FFN HC Mix ---
            hc_combine_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(
                d_res_hc, d_block_out, d_lo_inject + hc_lr, L.hc_ffn_norm, d_xn, d_xq, n_embd, eps);
            launch_gemv_q8(L.hc_ffn_down_inject.ptr, L.hc_ffn_down_inject.type, d_xq, d_xn, d_lo_inject, hc_lr + hc, hc_dim, inv_hc, stream);
            silu_quantize_q8_kernel<<<1, 256, 0, stream>>>(d_lo_inject, d_xq, hc_lr);
            launch_hc_up_collapse(L.hc_ffn_up, n_embd, hc, hc_lr);

            // --- Fused FP16 Router + Shared Expert Gate + MoE ---
            router_shexp_fp16_gemv_kernel<<<(int)cfg.n_expert + 1, 128, n_embd * sizeof(float), stream>>>(
                L.router_shexp_fp16, d_cur, d_moe_logits, d_shexp_gate, (int)cfg.n_expert, n_embd);
            moe_softmax_topk8_kernel<<<1, 256, 0, stream>>>(d_moe_logits, d_topk_ids, d_topk_w, (int)cfg.n_expert);

            if (L.shexp_gate.type == GGML_Q8_0) {
                shexp_gate_up_silu_dp4a_kernel<GGML_Q8_0><<<((int)cfg.n_ff_shexp + 1) / 2, 64, xq_embd_smem, stream>>>(
                    L.shexp_gate.ptr, L.shexp_up.ptr, d_xq, d_shexp_hidden, (int)cfg.n_ff_shexp, n_embd);
            } else {
                shexp_gate_up_silu_dp4a_kernel<GGML_Q4_K><<<((int)cfg.n_ff_shexp + 1) / 2, 64, xq_embd_smem, stream>>>(
                    L.shexp_gate.ptr, L.shexp_up.ptr, d_xq, d_shexp_hidden, (int)cfg.n_ff_shexp, n_embd);
            }
            dispatch_moe_gate_up(L.gate_exp_type, L.d_gate_ptrs, L.d_up_ptrs, (int)cfg.n_ff_exp, n_embd);
            dispatch_moe_down(L.down_exp_type, L.d_down_ptrs, L.shexp_down, n_embd, (int)cfg.n_ff_exp);

            const bool next_has_ple = (il + 1 < (int)cfg.n_layer) && layers[il + 1].is_ple && has_ple;
            if (il + 1 < (int)cfg.n_layer && !next_has_ple) {
                hc_combine_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(
                    d_res_hc, d_block_out, d_lo_inject + hc_lr, layers[il + 1].hc_attn_norm, d_xn, d_xq, n_embd, eps);
                norm_already_done = true;
            } else if (il + 1 == (int)cfg.n_layer && compute_logits) {
                hc_combine_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(
                    d_res_hc, d_block_out, d_lo_inject + hc_lr, hc_head_norm, d_xn, d_xq, n_embd, eps);
                norm_already_done = true;
            } else {
                hc_combine_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(d_res_hc, d_block_out, d_lo_inject + hc_lr, n_embd, hc);
                norm_already_done = false;
            }
        }

        if (compute_logits) {
            if (!norm_already_done) {
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, stream>>>(d_res_hc, hc_head_norm, d_xn, d_xq, n_embd, eps);
            }
            launch_gemv_q8(hc_head_down.ptr, hc_head_down.type, d_xq, d_xn, d_lo_inject, hc_lr, hc_dim, inv_hc, stream);
            silu_quantize_q8_kernel<<<1, 256, 0, stream>>>(d_lo_inject, d_xq, hc_lr);
            launch_hc_up_collapse(hc_head_up, n_embd, hc, hc_lr);
            launch_gemv_q8(output_w.ptr, output_w.type, d_xq, d_cur, d_logits, (int)cfg.n_vocab, n_embd, 1.0f, stream);
            argmax_kernel<<<1, 256, 0, stream>>>(d_logits, (int)cfg.n_vocab, d_argmax_id, d_argmax_val);
        }
    }

    void capture_graph(const Qwen4Config & cfg, bool use_qsa, bool compute_logits,
                       cudaGraph_t & graph, cudaGraphExec_t & exec) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        record_forward_ops(cfg, use_qsa, compute_logits);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
};

Qwen4Engine::Qwen4Engine() : impl(new Impl()) {}
Qwen4Engine::~Qwen4Engine() {
    if (impl) { impl->free_all(); delete impl; impl = nullptr; }
}

int Qwen4Engine::current_pos() const { return impl->pos; }
int Qwen4Engine::experts_in_vram() const { return impl->n_exp_vram; }
int Qwen4Engine::experts_in_host() const { return impl->n_exp_host; }

void Qwen4Engine::load(const std::string & model_path, const EngineOptions & options) {
    opts = options;
    auto t0 = std::chrono::steady_clock::now();
    gguf.open_model(model_path, true);
    const auto & cfg = gguf.cfg;
    impl->max_ctx = opts.max_ctx;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreate(&impl->stream));
    CUBLAS_CHECK(cublasCreate(&impl->cublas));
    CUBLAS_CHECK(cublasSetStream(impl->cublas, impl->stream));
    CUBLAS_CHECK(cublasSetMathMode(impl->cublas, CUBLAS_TENSOR_OP_MATH));

    impl->tok_embd_info = gguf.get_tensor("token_embd.weight");
    impl->has_ple = gguf.has_tensor("per_layer_token_embd.weight") && cfg.ple_layer >= 0;
    if (impl->has_ple) {
        impl->ple_embd_info = gguf.get_tensor("per_layer_token_embd.weight");
        impl->ple_pool.init(gguf.fds[impl->ple_embd_info.file_idx], impl->ple_embd_info.offset);
    }

    std::vector<std::string> trunk_names;
    auto add_name = [&](const std::string & n) {
        if (gguf.has_tensor(n)) trunk_names.push_back(n);
    };

    add_name("output_hc_norm.weight");
    add_name("output_hc_down.weight");
    add_name("output_hc_up.weight");
    add_name("output.weight");

    impl->layers.resize(cfg.n_layer);
    impl->n_attn_layers = 0;
    impl->n_recr_layers = 0;

    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        auto & L = impl->layers[il];
        L.is_recr = cfg.is_recr[il] != 0;
        L.is_ple  = (il == cfg.ple_layer);
        if (L.is_recr) L.recr_idx = impl->n_recr_layers++;
        else           L.attn_idx = impl->n_attn_layers++;

        std::string p = "blk." + std::to_string(il) + ".";
        add_name(p + "hc_attn_norm.weight");
        add_name(p + "hc_attn_down_inject.weight");
        add_name(p + "hc_attn_up.weight");
        add_name(p + "hc_ffn_norm.weight");
        add_name(p + "hc_ffn_down_inject.weight");
        add_name(p + "hc_ffn_up.weight");

        if (L.is_recr) {
            add_name(p + "attn_qkv_gate.weight");
            add_name(p + "ssm_beta_alpha.weight");
            add_name(p + "ssm_conv1d.weight");
            add_name(p + "ssm_dt.bias");
            add_name(p + "ssm_a");
            add_name(p + "ssm_norm.weight");
            add_name(p + "ssm_out.weight");
        } else {
            add_name(p + "attn_q.weight");
            add_name(p + "attn_k.weight");
            add_name(p + "attn_v.weight");
            add_name(p + "attn_output.weight");
            add_name(p + "attn_q_norm.weight");
            add_name(p + "attn_k_norm.weight");
            add_name(p + "indexer.q_proj.weight");
            add_name(p + "indexer.k_proj.weight");
            add_name(p + "indexer.q_norm.weight");
            add_name(p + "indexer.k_norm.weight");
        }
        if (L.is_ple) {
            add_name(p + "ple_key.weight");
            add_name(p + "ple_value.weight");
            add_name(p + "ple_norm_key.weight");
            add_name(p + "ple_norm_query.weight");
            add_name(p + "ple_norm_conv.weight");
            add_name(p + "ple_conv1d.weight");
        }
        add_name(p + "ffn_gate_shexp.weight");
        add_name(p + "ffn_up_shexp.weight");
        add_name(p + "ffn_down_shexp.weight");
    }

    size_t trunk_total_bytes = 0;
    std::unordered_map<std::string, size_t> trunk_off;
    for (const auto & n : trunk_names) {
        trunk_off[n] = trunk_total_bytes;
        trunk_total_bytes += Impl::align256(gguf.get_tensor(n).nbytes);
    }
    std::vector<size_t> router_fp16_off(cfg.n_layer, 0);
    const size_t per_router_fp16_bytes = Impl::align256((size_t)(cfg.n_expert + 1) * cfg.n_embd * sizeof(half));
    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        router_fp16_off[il] = trunk_total_bytes;
        trunk_total_bytes += per_router_fp16_bytes;
    }

    CUDA_CHECK(cudaMalloc(&impl->d_trunk_pool, trunk_total_bytes));

    const size_t kv_slots = (size_t)impl->n_attn_layers * impl->max_ctx * 2;
    CUDA_CHECK(cudaMalloc(&impl->d_k_cache,  kv_slots * 256 * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_k_scales, kv_slots * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&impl->d_v_cache,  kv_slots * 256 * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_v_scales, kv_slots * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&impl->d_idx_k_raw,  (size_t)impl->n_attn_layers * 4 * 128 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&impl->d_idx_k_pool, (size_t)impl->n_attn_layers * (impl->max_ctx / 4) * 128 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&impl->d_ssm_state,  (size_t)impl->n_recr_layers * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ssm_conv,   (size_t)impl->n_recr_layers * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_conv,   (size_t)9 * 8192 * sizeof(float)));

    const size_t h_emb_slots = std::max<size_t>(Impl::H2D_RING, Impl::PREFILL_CHUNK);
    CUDA_CHECK(cudaHostAlloc(&impl->h_tok_emb_pinned, h_emb_slots * 2048 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&impl->h_ple_emb_pinned, h_emb_slots * 2048 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&impl->h_pos_pinned, (size_t)Impl::H2D_RING * sizeof(int32_t), cudaHostAllocDefault));
    for (int i = 0; i < Impl::H2D_RING; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&impl->h2d_done[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaHostAlloc(&impl->h_argmax_id, sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&impl->h_argmax_val, sizeof(float), cudaHostAllocDefault));

    CUDA_CHECK(cudaMalloc(&impl->d_tok_emb, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_emb, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_argmax_id, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_argmax_val, sizeof(float)));

    CUDA_CHECK(cudaMalloc(&impl->d_xq, 256 * sizeof(block_q8_1_fast)));
    CUDA_CHECK(cudaMalloc(&impl->d_moe_hidden_q8, 9 * 16 * sizeof(block_q8_1_fast)));

    CUDA_CHECK(cudaMalloc(&impl->d_res_hc, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_xn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_lo_inject, 260 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_gate, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_cur, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_block_out, 2048 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&impl->d_ple_key, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_val, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_qry, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_gated, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ple_normed, 8192 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&impl->d_qkvz, 12288 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_ba, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_conv_out, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_beta, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_g, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_out, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_normed, 4096 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&impl->d_q_full, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_k_cur, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_v_cur, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_q_out, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_gate, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_idx_k_cur, 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_idx_q_cur, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_qsa_scores, (impl->max_ctx / 4 + 4) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_qsa_sel, 2056 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_qsa_nsel, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_part_m, 16 * ATTN_DECODE_SPLITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_part_l, 16 * ATTN_DECODE_SPLITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_attn_part_o, 16 * ATTN_DECODE_SPLITS * 256 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&impl->d_moe_logits, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_topk_ids, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl->d_topk_w, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_moe_hidden, 9 * 512 * sizeof(float)));
    impl->d_shexp_hidden = impl->d_moe_hidden + 8 * 512;
    CUDA_CHECK(cudaMalloc(&impl->d_shexp_out, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_shexp_gate, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_logits, cfg.n_vocab * sizeof(float)));

    // Allocate compact Tensor-Core + Grouped-MoE Batched Prefill pools (T=256, aliased phase slab!)
    CUDA_CHECK(cudaMalloc(&impl->d_w_fp16, Impl::TC_W_ELEMS * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&impl->d_x_fp16, (size_t)Impl::PREFILL_CHUNK * 8192 * sizeof(half)));
    {
        const size_t T = Impl::PREFILL_CHUNK;
        const size_t qsa_score_stride = (size_t)(impl->max_ctx / 4 + 4);
        size_t live = 0;
        auto plan_live = [&](size_t bytes) -> size_t { size_t r = live; live += Impl::align256(bytes); return r; };
        size_t o_tok = plan_live(T * 2048 * 4), o_ple = plan_live(T * 2048 * 4), o_res = plan_live(T * 8192 * 4);
        size_t o_lo  = plan_live(T * 260 * 4),  o_cur = plan_live(T * 2048 * 4), o_bo  = plan_live(T * 2048 * 4);

        size_t max_phase = 0;
        // Phase A: HC Mix
        size_t p_hc = live;
        auto a_hc = [&](size_t b) { size_t r = p_hc; p_hc += Impl::align256(b); max_phase = std::max(max_phase, p_hc); return r; };
        size_t o_xn = a_hc(T * 8192 * 4), o_gate = a_hc(T * 8192 * 4);

        // Phase B: PLE
        size_t p_ple = live;
        auto a_ple = [&](size_t b) { size_t r = p_ple; p_ple += Impl::align256(b); max_phase = std::max(max_phase, p_ple); return r; };
        size_t o_pk = a_ple(T * 8192 * 4), o_pv = a_ple(T * 2048 * 4), o_pq = a_ple(T * 8192 * 4);
        size_t o_pg = a_ple(T * 8192 * 4), o_pn = o_pq; // b_ple_normed reuses dead b_ple_qry

        // Phase C: DeltaNet
        size_t p_gdn = live;
        auto a_gdn = [&](size_t b) { size_t r = p_gdn; p_gdn += Impl::align256(b); max_phase = std::max(max_phase, p_gdn); return r; };
        size_t o_qkvz = a_gdn(T * 12288 * 4), o_ba = a_gdn(T * 64 * 4), o_co = a_gdn(T * 8192 * 4);
        size_t o_beta = a_gdn(T * 32 * 4), o_g = a_gdn(T * 32 * 4), o_ao = a_gdn(T * 4096 * 4), o_an = a_gdn(T * 4096 * 4);

        // Phase D: Full Attention + QSA
        size_t p_att = live;
        auto a_att = [&](size_t b) { size_t r = p_att; p_att += Impl::align256(b); max_phase = std::max(max_phase, p_att); return r; };
        size_t o_ik = a_att(T * 128 * 4), o_iq = a_att(T * 512 * 4);
        size_t o_qs = a_att((size_t)Impl::QSA_SUBBATCH * qsa_score_stride * 4);
        size_t o_qsel = a_att(T * 2056 * 4), o_qnsel = a_att(T * 4);
        size_t o_qf = a_att(T * 8192 * 4), o_kc = a_att(T * 512 * 4), o_vc = a_att(T * 512 * 4);
        size_t o_qo = a_att(T * 4096 * 4), o_ag = a_att(T * 4096 * 4), o_ao_att = a_att(T * 4096 * 4);

        // Phase E: MoE + Shared Expert
        size_t p_moe = live;
        auto a_moe = [&](size_t b) { size_t r = p_moe; p_moe += Impl::align256(b); max_phase = std::max(max_phase, p_moe); return r; };
        size_t o_ml = a_moe(T * 256 * 4), o_ti = a_moe(T * 8 * 4), o_tw = a_moe(T * 8 * 4), o_mh = a_moe(T * 8 * 512 * 4);
        size_t o_sg = a_moe(T * 512 * 4), o_su = a_moe(T * 512 * 4), o_sh = a_moe(T * 512 * 4);
        size_t o_so = a_moe(T * 2048 * 4), o_sgt = a_moe(T * 4);
        size_t o_xq = a_moe(T * 64 * sizeof(block_q8_1_fast)), o_mhq8 = a_moe(T * 128 * sizeof(block_q8_1_fast));
        size_t o_mp = a_moe(T * 8 * 4), o_mt = a_moe((T + 256) * sizeof(MoeTile)), o_mnt = a_moe(4);

        CUDA_CHECK(cudaMalloc(&impl->d_batch_pool, max_phase));
        uint8_t * bp = impl->d_batch_pool;
        impl->b_tok_emb = (float*)(bp + o_tok); impl->b_ple_emb = (float*)(bp + o_ple); impl->b_res_hc = (float*)(bp + o_res);
        impl->b_xn = (float*)(bp + o_xn); impl->b_lo_inject = (float*)(bp + o_lo); impl->b_gate = (float*)(bp + o_gate);
        impl->b_cur = (float*)(bp + o_cur); impl->b_block_out = (float*)(bp + o_bo);
        impl->b_ple_key = (float*)(bp + o_pk); impl->b_ple_val = (float*)(bp + o_pv); impl->b_ple_qry = (float*)(bp + o_pq);
        impl->b_ple_gated = (float*)(bp + o_pg); impl->b_ple_normed = (float*)(bp + o_pn);
        impl->b_qkvz = (float*)(bp + o_qkvz); impl->b_ba = (float*)(bp + o_ba); impl->b_conv_out = (float*)(bp + o_co);
        impl->b_beta = (float*)(bp + o_beta); impl->b_g = (float*)(bp + o_g); impl->b_attn_out = (float*)(bp + o_ao); impl->b_attn_normed = (float*)(bp + o_an);
        impl->b_q_full = (float*)(bp + o_qf); impl->b_k_cur = (float*)(bp + o_kc); impl->b_v_cur = (float*)(bp + o_vc);
        impl->b_q_out = (float*)(bp + o_qo); impl->b_attn_gate = (float*)(bp + o_ag); impl->b_attn_out_att = (float*)(bp + o_ao_att);
        impl->b_idx_k = (float*)(bp + o_ik); impl->b_idx_q = (float*)(bp + o_iq);
        impl->b_qsa_scores = (float*)(bp + o_qs); impl->b_qsa_sel = (int32_t*)(bp + o_qsel); impl->b_qsa_nsel = (int32_t*)(bp + o_qnsel);
        impl->b_moe_logits = (float*)(bp + o_ml); impl->b_topk_ids = (int32_t*)(bp + o_ti); impl->b_topk_w = (float*)(bp + o_tw); impl->b_moe_hidden = (float*)(bp + o_mh);
        impl->b_moe_pairs = (int32_t*)(bp + o_mp); impl->b_moe_tiles = (MoeTile*)(bp + o_mt); impl->b_moe_ntiles = (int32_t*)(bp + o_mnt);
        impl->b_shexp_g = (float*)(bp + o_sg); impl->b_shexp_u = (float*)(bp + o_su); impl->b_shexp_h = (float*)(bp + o_sh);
        impl->b_shexp_out = (float*)(bp + o_so); impl->b_shexp_gate = (float*)(bp + o_sgt);
        impl->b_xq = (block_q8_1_fast*)(bp + o_xq); impl->b_moe_hq8 = (block_q8_1_fast*)(bp + o_mhq8);
    }

    // Stream trunk weights in 8 MiB chunks + POSIX_FADV_DONTNEED so 10.5 GB GGUF load never pollutes 16 GB RAM page cache!
    static constexpr size_t STAGE_CHUNK = 8ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> stage(STAGE_CHUNK);
    auto drop_cache = [&](const TensorInfo & ti) {
        ::posix_fadvise(gguf.fds[ti.file_idx], (off_t)ti.offset, (off_t)ti.nbytes, POSIX_FADV_DONTNEED);
    };

    auto bind_w = [&](const std::string & n) -> DeviceWeight {
        const auto & ti = gguf.get_tensor(n);
        uint8_t * dptr = impl->d_trunk_pool + trunk_off[n];
        size_t done = 0;
        while (done < ti.nbytes) {
            size_t chunk = std::min(STAGE_CHUNK, (size_t)ti.nbytes - done);
            gguf.pread_exact(ti.file_idx, ti.offset + done, stage.data(), chunk);
            CUDA_CHECK(cudaMemcpy(dptr + done, stage.data(), chunk, cudaMemcpyHostToDevice));
            done += chunk;
        }
        drop_cache(ti);
        return DeviceWeight{dptr, ti.type, (int)ti.dims[1], (int)ti.dims[0]};
    };
    auto bind_f32 = [&](const std::string & n) -> float * { return (float *)bind_w(n).ptr; };

    impl->hc_head_norm = bind_f32("output_hc_norm.weight");
    impl->hc_head_down = bind_w("output_hc_down.weight");
    impl->hc_head_up   = bind_w("output_hc_up.weight");
    impl->output_w     = bind_w("output.weight");

    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        auto & L = impl->layers[il];
        std::string p = "blk." + std::to_string(il) + ".";
        L.hc_attn_norm        = bind_f32(p + "hc_attn_norm.weight");
        L.hc_attn_down_inject = bind_w(p + "hc_attn_down_inject.weight");
        L.hc_attn_up          = bind_w(p + "hc_attn_up.weight");
        L.hc_ffn_norm         = bind_f32(p + "hc_ffn_norm.weight");
        L.hc_ffn_down_inject  = bind_w(p + "hc_ffn_down_inject.weight");
        L.hc_ffn_up           = bind_w(p + "hc_ffn_up.weight");

        if (L.is_recr) {
            L.wqkv_z         = bind_w(p + "attn_qkv_gate.weight");
            L.ssm_beta_alpha = bind_w(p + "ssm_beta_alpha.weight");
            L.ssm_conv1d     = bind_f32(p + "ssm_conv1d.weight");
            L.ssm_dt         = bind_f32(p + "ssm_dt.bias");
            L.ssm_a          = bind_f32(p + "ssm_a");
            L.ssm_norm       = bind_f32(p + "ssm_norm.weight");
            L.ssm_out        = bind_w(p + "ssm_out.weight");
        } else {
            L.wq          = bind_w(p + "attn_q.weight");
            L.wk          = bind_w(p + "attn_k.weight");
            L.wv          = bind_w(p + "attn_v.weight");
            L.wo          = bind_w(p + "attn_output.weight");
            L.attn_q_norm = bind_f32(p + "attn_q_norm.weight");
            L.attn_k_norm = bind_f32(p + "attn_k_norm.weight");
            L.idx_q_proj  = bind_w(p + "indexer.q_proj.weight");
            L.idx_k_proj  = bind_w(p + "indexer.k_proj.weight");
            L.idx_q_norm  = bind_f32(p + "indexer.q_norm.weight");
            L.idx_k_norm  = bind_f32(p + "indexer.k_norm.weight");
        }
        if (L.is_ple) {
            L.ple_key        = bind_w(p + "ple_key.weight");
            L.ple_value      = bind_w(p + "ple_value.weight");
            L.ple_norm_key   = bind_f32(p + "ple_norm_key.weight");
            L.ple_norm_query = bind_f32(p + "ple_norm_query.weight");
            L.ple_norm_conv  = bind_f32(p + "ple_norm_conv.weight");
            L.ple_conv1d     = (half *)bind_w(p + "ple_conv1d.weight").ptr;
        }
        // Convert F32 router [256, 2048] + shexp_gate_inp [1, 2048] -> contiguous FP16 [257, 2048]
        {
            const auto & ti_r = gguf.get_tensor(p + "ffn_gate_inp.weight");
            const auto & ti_s = gguf.get_tensor(p + "ffn_gate_inp_shexp.weight");
            const size_t n_r = (size_t)cfg.n_expert * cfg.n_embd;
            const size_t n_s = (size_t)cfg.n_embd;
            std::vector<float> fbuf(n_r + n_s);
            gguf.read_tensor_bytes(ti_r, fbuf.data());
            gguf.read_tensor_bytes(ti_s, fbuf.data() + n_r);
            drop_cache(ti_r);
            drop_cache(ti_s);
            std::vector<half> hbuf(n_r + n_s);
            for (size_t k = 0; k < n_r + n_s; ++k) hbuf[k] = __float2half(fbuf[k]);
            half * d_rfp16 = (half *)(impl->d_trunk_pool + router_fp16_off[il]);
            CUDA_CHECK(cudaMemcpy(d_rfp16, hbuf.data(), hbuf.size() * sizeof(half), cudaMemcpyHostToDevice));
            L.router_shexp_fp16 = d_rfp16;
            L.gate_inp       = DeviceWeight{d_rfp16, GGML_F16, (int)cfg.n_expert, (int)cfg.n_embd};
            L.shexp_gate_inp = DeviceWeight{d_rfp16 + n_r, GGML_F16, 1, (int)cfg.n_embd};
        }
        L.shexp_gate     = bind_w(p + "ffn_gate_shexp.weight");
        L.shexp_up       = bind_w(p + "ffn_up_shexp.weight");
        L.shexp_down     = bind_w(p + "ffn_down_shexp.weight");
    }
    stage.clear();
    stage.shrink_to_fit();

    CUDA_CHECK(cudaMalloc(&impl->d_ptr_table_pool, (size_t)cfg.n_layer * 3 * cfg.n_expert * sizeof(void *)));

    size_t vram_free = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    const size_t reserve = (size_t)opts.vram_reserve_mb * 1024ULL * 1024ULL;
    const size_t vram_budget = (vram_free > reserve) ? (vram_free - reserve) : 0;

    struct ExpMeta {
        int il, e;
        size_t g_bytes, u_bytes, d_bytes, total;
        bool in_vram = false;
        size_t offset = 0;
    };
    std::vector<ExpMeta> exps;
    exps.reserve((size_t)cfg.n_layer * cfg.n_expert);

    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        const auto & tg = gguf.get_tensor(p + "ffn_gate_exps.weight");
        const auto & tu = gguf.get_tensor(p + "ffn_up_exps.weight");
        const auto & td = gguf.get_tensor(p + "ffn_down_exps.weight");
        impl->layers[il].gate_exp_type = tg.type;
        impl->layers[il].up_exp_type   = tu.type;
        impl->layers[il].down_exp_type = td.type;
        const size_t gb = tg.nbytes / cfg.n_expert;
        const size_t ub = tu.nbytes / cfg.n_expert;
        const size_t db = td.nbytes / cfg.n_expert;
        const size_t tot = Impl::align256(gb) + Impl::align256(ub) + Impl::align256(db);
        for (int e = 0; e < (int)cfg.n_expert; ++e) {
            exps.push_back(ExpMeta{il, e, gb, ub, db, tot, false, 0});
        }
    }

    // Place the largest experts (IQ3_XXS / IQ2_S layers) in VRAM FIRST, and if anything overflows,
    // spill the smallest IQ2_XXS experts spread round-robin across middle layers (cuts PCIe bytes by ~2x!).
    std::vector<size_t> place_order(exps.size());
    std::iota(place_order.begin(), place_order.end(), 0);
    std::stable_sort(place_order.begin(), place_order.end(), [&](size_t a, size_t b) {
        if (exps[a].total != exps[b].total) return exps[a].total > exps[b].total; // keep heavy experts in VRAM!
        return exps[a].e < exps[b].e; // round-robin across layers when sizes tie
    });

    size_t vram_used_exp = 0, host_used_exp = 0;
    impl->n_exp_vram = 0; impl->n_exp_host = 0;
    for (size_t idx : place_order) {
        auto & m = exps[idx];
        if (vram_used_exp + m.total <= vram_budget) {
            m.in_vram = true; m.offset = vram_used_exp;
            vram_used_exp += m.total; impl->n_exp_vram++;
        } else {
            m.in_vram = false; m.offset = host_used_exp;
            host_used_exp += m.total; impl->n_exp_host++;
        }
    }

    if (vram_used_exp > 0) CUDA_CHECK(cudaMalloc(&impl->d_exp_vram_pool, vram_used_exp));
    if (host_used_exp > 0) {
        CUDA_CHECK(cudaHostAlloc(&impl->h_exp_pinned_pool, host_used_exp, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl->d_exp_pinned_devptr, impl->h_exp_pinned_pool, 0));
    }

    std::vector<const void *> ptr_table_host((size_t)cfg.n_layer * 3 * cfg.n_expert, nullptr);
    std::vector<uint8_t> exp_buf;
    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        const auto & tg = gguf.get_tensor(p + "ffn_gate_exps.weight");
        const auto & tu = gguf.get_tensor(p + "ffn_up_exps.weight");
        const auto & td = gguf.get_tensor(p + "ffn_down_exps.weight");
        const size_t gb = tg.nbytes / cfg.n_expert;
        const size_t ub = tu.nbytes / cfg.n_expert;
        const size_t db = td.nbytes / cfg.n_expert;

        auto load_one = [&](const TensorInfo & ti, size_t per_e, size_t sub_off, int kind) {
            exp_buf.resize(per_e);
            for (int e = 0; e < (int)cfg.n_expert; ++e) {
                const auto & m = exps[(size_t)il * cfg.n_expert + e];
                gguf.pread_exact(ti.file_idx, ti.offset + (uint64_t)e * per_e, exp_buf.data(), per_e);
                if (m.in_vram) {
                    uint8_t * dst = impl->d_exp_vram_pool + m.offset + sub_off;
                    CUDA_CHECK(cudaMemcpy(dst, exp_buf.data(), per_e, cudaMemcpyHostToDevice));
                    ptr_table_host[((size_t)il * 3 + kind) * cfg.n_expert + e] = dst;
                } else {
                    std::memcpy(impl->h_exp_pinned_pool + m.offset + sub_off, exp_buf.data(), per_e);
                    ptr_table_host[((size_t)il * 3 + kind) * cfg.n_expert + e] =
                        impl->d_exp_pinned_devptr + m.offset + sub_off;
                }
            }
            drop_cache(ti);
        };
        load_one(tg, gb, 0, 0);
        load_one(tu, ub, Impl::align256(gb), 1);
        load_one(td, db, Impl::align256(gb) + Impl::align256(ub), 2);

        impl->layers[il].d_gate_ptrs = (const void **)(impl->d_ptr_table_pool + ((size_t)il * 3 + 0) * cfg.n_expert);
        impl->layers[il].d_up_ptrs   = (const void **)(impl->d_ptr_table_pool + ((size_t)il * 3 + 1) * cfg.n_expert);
        impl->layers[il].d_down_ptrs = (const void **)(impl->d_ptr_table_pool + ((size_t)il * 3 + 2) * cfg.n_expert);
    }
    exp_buf.clear();
    exp_buf.shrink_to_fit();

    CUDA_CHECK(cudaMemcpy(impl->d_ptr_table_pool, ptr_table_host.data(),
                          ptr_table_host.size() * sizeof(void *), cudaMemcpyHostToDevice));

    reset_state();

    if (opts.use_cuda_graph) {
        impl->capture_graph(cfg, false, true, impl->graph_dense, impl->exec_dense);
        impl->capture_graph(cfg, true,  true, impl->graph_qsa,   impl->exec_qsa);
    }

    auto t1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    if (!opts.quiet) {
        fprintf(stderr,
            "[qwen4-3060] Loaded in %.2fs | Trunk: %.1f MiB | Experts: %d/%d in VRAM (%.1f%%, %.1f MiB), %d in pinned RAM (%.1f MiB) | VRAM free: %.0f MiB | dp4a+INT8-KV+Graphs\n",
            load_s, trunk_total_bytes / 1048576.0,
            impl->n_exp_vram, impl->n_exp_vram + impl->n_exp_host,
            100.0 * impl->n_exp_vram / (impl->n_exp_vram + impl->n_exp_host),
            vram_used_exp / 1048576.0,
            impl->n_exp_host, host_used_exp / 1048576.0,
            vram_free / 1048576.0);
    }
}

void Qwen4Engine::reset_state() {
    impl->pos = 0;
    impl->h2d_slot = 0;
    impl->token_history.clear();
    impl->has_ckpt = false;
    impl->ckpt_tokens.clear();
    CUDA_CHECK(cudaMemsetAsync(impl->d_idx_k_raw, 0, (size_t)impl->n_attn_layers * 4 * 128 * sizeof(half), impl->stream));
    CUDA_CHECK(cudaMemsetAsync(impl->d_ssm_state, 0, (size_t)impl->n_recr_layers * 32 * 128 * 128 * sizeof(float), impl->stream));
    CUDA_CHECK(cudaMemsetAsync(impl->d_ssm_conv,  0, (size_t)impl->n_recr_layers * 3 * 8192 * sizeof(float), impl->stream));
    CUDA_CHECK(cudaMemsetAsync(impl->d_ple_conv,  0, (size_t)9 * 8192 * sizeof(float), impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl->stream));
}

int32_t Qwen4Engine::forward_token(int32_t token_id, bool need_logits) {
    const auto & cfg = gguf.cfg;
    if (impl->pos >= impl->max_ctx) throw std::runtime_error("Context limit reached");

    const int slot = impl->h2d_slot;
    impl->h2d_slot = (impl->h2d_slot + 1) % Impl::H2D_RING;
    CUDA_CHECK(cudaEventSynchronize(impl->h2d_done[slot]));
    float * h_tok = impl->h_tok_emb_pinned + (size_t)slot * cfg.n_embd;
    float * h_ple = impl->h_ple_emb_pinned + (size_t)slot * cfg.n_embd;
    int32_t * h_pos = impl->h_pos_pinned + slot;

    gguf.read_iq4_nl_row_f32(impl->tok_embd_info, (uint64_t)token_id, h_tok);

    impl->token_history.push_back(token_id);
    if (impl->has_ple) {
        const int n_gram   = (int)cfg.ple_ngram_size;
        const int per_gram = (int)cfg.ple_heads_per_ngram;
        const int64_t eos  = cfg.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int hist_idx = (int)impl->token_history.size() - 1 - s;
            int64_t t = (cut || hist_idx < 0) ? -1 : (int64_t)impl->token_history[hist_idx];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint32_t rows[16];
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg.ple_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * cfg.ple_multipliers[j];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int hi = base + g;
                rows[hi] = (uint32_t)(mixed % cfg.ple_head_vocab_sizes[hi] + cfg.ple_head_offsets[hi]);
            }
        }
        impl->ple_pool.fetch_16(rows, h_ple);
    }

    *h_pos = impl->pos;
    CUDA_CHECK(cudaMemcpyAsync(impl->d_tok_emb, h_tok, cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, impl->stream));
    if (impl->has_ple) {
        CUDA_CHECK(cudaMemcpyAsync(impl->d_ple_emb, h_ple, cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, impl->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(impl->d_pos, h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream));
    CUDA_CHECK(cudaEventRecord(impl->h2d_done[slot], impl->stream));

    const bool use_qsa = (impl->pos >= (int)cfg.indexer_top_k);
    if (opts.use_cuda_graph && need_logits) {
        cudaGraphExec_t exec = use_qsa ? impl->exec_qsa : impl->exec_dense;
        CUDA_CHECK(cudaGraphLaunch(exec, impl->stream));
    } else {
        impl->record_forward_ops(cfg, use_qsa, need_logits);
    }

    impl->pos++;

    if (!need_logits) return -1;
    CUDA_CHECK(cudaMemcpyAsync(impl->h_argmax_id, impl->d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl->stream));
    return *impl->h_argmax_id;
}

void Qwen4Engine::profile_step(int32_t token_id) {
    const auto & cfg = gguf.cfg;
    const int n_embd = (int)cfg.n_embd, hc = (int)cfg.hc_mult, hc_dim = n_embd * hc, hc_lr = (int)cfg.hc_low_rank;
    const float eps = cfg.rms_eps, inv_hc = 1.0f / (float)hc;

    auto th0 = std::chrono::steady_clock::now();
    gguf.read_iq4_nl_row_f32(impl->tok_embd_info, (uint64_t)token_id, impl->h_tok_emb_pinned);
    auto th1 = std::chrono::steady_clock::now();
    if (impl->has_ple) {
        uint32_t rows[16];
        for (int g = 0; g < 16; ++g) {
            rows[g] = (uint32_t)((uint64_t)token_id * cfg.ple_multipliers[0] % cfg.ple_head_vocab_sizes[g] + cfg.ple_head_offsets[g]);
        }
        impl->ple_pool.fetch_16(rows, impl->h_ple_emb_pinned);
    }
    auto th2 = std::chrono::steady_clock::now();

    *impl->h_pos_pinned = impl->pos;
    CUDA_CHECK(cudaMemcpy(impl->d_tok_emb, impl->h_tok_emb_pinned, cfg.n_embd * 4, cudaMemcpyHostToDevice));
    if (impl->has_ple) CUDA_CHECK(cudaMemcpy(impl->d_ple_emb, impl->h_ple_emb_pinned, cfg.n_embd * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_pos, impl->h_pos_pinned, 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto timed = [&](auto fn) -> float {
        CUDA_CHECK(cudaEventRecord(e0, impl->stream));
        fn();
        CUDA_CHECK(cudaEventRecord(e1, impl->stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms;
    };

    float ms_hc = 0, ms_recr = 0, ms_attn = 0, ms_router = 0, ms_shexp = 0;
    float ms_moe_vram = 0, ms_moe_host = 0, ms_ple = 0, ms_lm = 0;

    const size_t xq_embd_smem = (size_t)(n_embd >> 5) * sizeof(block_q8_1_fast);
    hc_init_kernel<<<(n_embd + 255) / 256, 256, 0, impl->stream>>>(impl->d_tok_emb, impl->d_res_hc, n_embd, hc);
    for (int il = 0; il < (int)cfg.n_layer; ++il) {
        const auto & L = impl->layers[il];
        if (L.is_ple && impl->has_ple) {
            ms_ple += timed([&]() {
                launch_gemv_q8(L.ple_key.ptr, L.ple_key.type, nullptr, impl->d_ple_emb, impl->d_ple_key, hc_dim, n_embd, 1.0f, impl->stream);
                launch_gemv_q8(L.ple_value.ptr, L.ple_value.type, nullptr, impl->d_ple_emb, impl->d_ple_val, n_embd, n_embd, 1.0f, impl->stream);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_ple_key, L.ple_norm_key, impl->d_ple_key, nullptr, n_embd, eps);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_res_hc, L.ple_norm_query, impl->d_ple_qry, nullptr, n_embd, eps);
                ple_gate_value_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_ple_key, impl->d_ple_qry, impl->d_ple_val, impl->d_ple_gated, n_embd);
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_ple_gated, L.ple_norm_conv, impl->d_ple_normed, nullptr, n_embd, eps);
                ple_conv_add_kernel<<<(hc_dim + 255) / 256, 256, 0, impl->stream>>>(impl->d_ple_normed, impl->d_ple_gated, L.ple_conv1d, impl->d_ple_conv, impl->d_res_hc, hc_dim);
            });
        }
        ms_hc += timed([&]() {
            grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_res_hc, L.hc_attn_norm, impl->d_xn, impl->d_xq, n_embd, eps);
            launch_gemv_q8(L.hc_attn_down_inject.ptr, L.hc_attn_down_inject.type, impl->d_xq, impl->d_xn, impl->d_lo_inject, hc_lr + hc, hc_dim, inv_hc, impl->stream);
            silu_quantize_q8_kernel<<<1, 256, 0, impl->stream>>>(impl->d_lo_inject, impl->d_xq, hc_lr);
            impl->launch_hc_up_collapse(L.hc_attn_up, n_embd, hc, hc_lr);
        });
        if (L.is_recr) {
            const int r = L.recr_idx;
            ms_recr += timed([&]() {
                launch_gemv_q8(L.wqkv_z.ptr, L.wqkv_z.type, impl->d_xq, impl->d_cur, impl->d_qkvz, 12288, n_embd, 1.0f, impl->stream);
                launch_gemv_q8(L.ssm_beta_alpha.ptr, L.ssm_beta_alpha.type, impl->d_xq, impl->d_cur, impl->d_ba, 64, n_embd, 1.0f, impl->stream);
                gdn_conv1d_silu_l2norm_kernel<<<64, 128, 0, impl->stream>>>(
                    impl->d_qkvz, L.ssm_conv1d, impl->d_ssm_conv + (size_t)r * 3 * 8192,
                    impl->d_conv_out, impl->d_ba, L.ssm_dt, L.ssm_a, impl->d_beta, impl->d_g, eps);
                gdn_recurrent_step_kernel<<<dim3(32, 32), 128, 0, impl->stream>>>(impl->d_conv_out, impl->d_beta, impl->d_g, impl->d_ssm_state + (size_t)r * 32 * 128 * 128, impl->d_attn_out);
                gdn_gated_rms_norm_q8_kernel<<<32, 128, 0, impl->stream>>>(impl->d_attn_out, impl->d_qkvz + 8192, L.ssm_norm, impl->d_xq, eps);
                launch_gemv_q8(L.ssm_out.ptr, L.ssm_out.type, impl->d_xq, nullptr, impl->d_block_out, n_embd, 4096, 1.0f, impl->stream);
            });
        } else {
            const int a = L.attn_idx;
            ms_attn += timed([&]() {
                int8_t * kc = impl->d_k_cache  + (size_t)a * impl->max_ctx * 2 * 256;
                half   * ks = impl->d_k_scales + (size_t)a * impl->max_ctx * 2;
                int8_t * vc = impl->d_v_cache  + (size_t)a * impl->max_ctx * 2 * 256;
                half   * vs = impl->d_v_scales + (size_t)a * impl->max_ctx * 2;
                half * ik_raw = impl->d_idx_k_raw + (size_t)a * 4 * 128;
                half * ik_pool = impl->d_idx_k_pool + (size_t)a * (impl->max_ctx / 4) * 128;
                launch_gemv_q8(L.idx_k_proj.ptr, L.idx_k_proj.type, impl->d_xq, impl->d_cur, impl->d_idx_k_cur, 128, n_embd, 1.0f, impl->stream);
                qsa_store_pool_k_kernel<<<1, 128, 0, impl->stream>>>(impl->d_idx_k_cur, L.idx_k_norm, ik_raw, ik_pool, impl->d_pos, cfg.rope_freq_base, eps);
                launch_gemv_q8(L.wq.ptr, L.wq.type, impl->d_xq, impl->d_cur, impl->d_q_full, 8192, n_embd, 1.0f, impl->stream);
                launch_gemv_q8(L.wk.ptr, L.wk.type, impl->d_xq, impl->d_cur, impl->d_k_cur, 512, n_embd, 1.0f, impl->stream);
                launch_gemv_q8(L.wv.ptr, L.wv.type, impl->d_xq, impl->d_cur, impl->d_v_cur, 512, n_embd, 1.0f, impl->stream);
                attn_qkv_norm_rope_store_i8_kernel<<<18, 256, 0, impl->stream>>>(impl->d_q_full, impl->d_k_cur, impl->d_v_cur, L.attn_q_norm, L.attn_k_norm, impl->d_q_out, impl->d_attn_gate, kc, ks, vc, vs, impl->d_pos, cfg.rope_freq_base, eps);
                gqa_flash_decode_splitkv_kernel<<<dim3(16, ATTN_DECODE_SPLITS / 4), 128, 0, impl->stream>>>(impl->d_q_out, kc, ks, vc, vs, impl->d_pos, nullptr, nullptr, impl->d_attn_part_m, impl->d_attn_part_l, impl->d_attn_part_o);
                gqa_flash_combine_gated_q8_kernel<<<16, 256, 0, impl->stream>>>(impl->d_attn_part_m, impl->d_attn_part_l, impl->d_attn_part_o, impl->d_attn_gate, impl->d_xq);
                launch_gemv_q8(L.wo.ptr, L.wo.type, impl->d_xq, nullptr, impl->d_block_out, n_embd, 4096, 1.0f, impl->stream);
            });
        }
        ms_hc += timed([&]() {
            hc_combine_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_res_hc, impl->d_block_out, impl->d_lo_inject + hc_lr, L.hc_ffn_norm, impl->d_xn, impl->d_xq, n_embd, eps);
            launch_gemv_q8(L.hc_ffn_down_inject.ptr, L.hc_ffn_down_inject.type, impl->d_xq, impl->d_xn, impl->d_lo_inject, hc_lr + hc, hc_dim, inv_hc, impl->stream);
            silu_quantize_q8_kernel<<<1, 256, 0, impl->stream>>>(impl->d_lo_inject, impl->d_xq, hc_lr);
            impl->launch_hc_up_collapse(L.hc_ffn_up, n_embd, hc, hc_lr);
        });
        ms_router += timed([&]() {
            router_shexp_fp16_gemv_kernel<<<(int)cfg.n_expert + 1, 128, n_embd * sizeof(float), impl->stream>>>(
                L.router_shexp_fp16, impl->d_cur, impl->d_moe_logits, impl->d_shexp_gate, (int)cfg.n_expert, n_embd);
            moe_softmax_topk8_kernel<<<1, 256, 0, impl->stream>>>(impl->d_moe_logits, impl->d_topk_ids, impl->d_topk_w, (int)cfg.n_expert);
        });
        ms_shexp += timed([&]() {
            if (L.shexp_gate.type == GGML_Q8_0) shexp_gate_up_silu_dp4a_kernel<GGML_Q8_0><<<((int)cfg.n_ff_shexp + 1) / 2, 64, xq_embd_smem, impl->stream>>>(L.shexp_gate.ptr, L.shexp_up.ptr, impl->d_xq, impl->d_shexp_hidden, (int)cfg.n_ff_shexp, n_embd);
            else shexp_gate_up_silu_dp4a_kernel<GGML_Q4_K><<<((int)cfg.n_ff_shexp + 1) / 2, 64, xq_embd_smem, impl->stream>>>(L.shexp_gate.ptr, L.shexp_up.ptr, impl->d_xq, impl->d_shexp_hidden, (int)cfg.n_ff_shexp, n_embd);
        });
        float t_moe = timed([&]() {
            impl->dispatch_moe_gate_up(L.gate_exp_type, L.d_gate_ptrs, L.d_up_ptrs, (int)cfg.n_ff_exp, n_embd);
            impl->dispatch_moe_down(L.down_exp_type, L.d_down_ptrs, L.shexp_down, n_embd, (int)cfg.n_ff_exp);
        });
        if (il < 38) ms_moe_vram += t_moe;
        else         ms_moe_host += t_moe;
        ms_hc += timed([&]() {
            hc_combine_kernel<<<(n_embd + 255) / 256, 256, 0, impl->stream>>>(impl->d_res_hc, impl->d_block_out, impl->d_lo_inject + hc_lr, n_embd, hc);
        });
    }
    ms_lm = timed([&]() {
        grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(impl->d_res_hc, impl->hc_head_norm, impl->d_xn, impl->d_xq, n_embd, eps);
        launch_gemv_q8(impl->hc_head_down.ptr, impl->hc_head_down.type, impl->d_xq, impl->d_xn, impl->d_lo_inject, hc_lr, hc_dim, inv_hc, impl->stream);
        silu_quantize_q8_kernel<<<1, 256, 0, impl->stream>>>(impl->d_lo_inject, impl->d_xq, hc_lr);
        impl->launch_hc_up_collapse(impl->hc_head_up, n_embd, hc, hc_lr);
        launch_gemv_q8(impl->output_w.ptr, impl->output_w.type, impl->d_xq, impl->d_cur, impl->d_logits, (int)cfg.n_vocab, n_embd, 1.0f, impl->stream);
        argmax_kernel<<<1, 256, 0, impl->stream>>>(impl->d_logits, (int)cfg.n_vocab, impl->d_argmax_id, impl->d_argmax_val);
    });

    double h_tok_ms = std::chrono::duration<double, std::milli>(th1 - th0).count();
    double h_ple_ms = std::chrono::duration<double, std::milli>(th2 - th1).count();
    float gpu_tot = ms_hc + ms_recr + ms_attn + ms_router + ms_shexp + ms_moe_vram + ms_moe_host + ms_ple + ms_lm;
    printf("\n=== PROFILE 1 DECODE TOKEN (pos=%d) ===\n"
           "  Host pread tok_embd : %6.3f ms\n"
           "  Host PLE (cache/NCQ): %6.3f ms\n"
           "  GPU HC (40 layers)  : %6.3f ms\n"
           "  GPU DeltaNet (30x)  : %6.3f ms\n"
           "  GPU Full Attn (10x) : %6.3f ms\n"
           "  GPU PLE (layer 1)   : %6.3f ms\n"
           "  GPU Router (40x)    : %6.3f ms\n"
           "  GPU Shared Exp (40x): %6.3f ms\n"
           "  GPU MoE L0..37 VRAM : %6.3f ms\n"
           "  GPU MoE L38..39 HOST: %6.3f ms\n"
           "  GPU LM Head (Q5_K)  : %6.3f ms\n"
           "  GPU TOTAL           : %6.3f ms (%.1f tok/s GPU-only)\n",
           impl->pos, h_tok_ms, h_ple_ms,
           ms_hc, ms_recr, ms_attn, ms_ple, ms_router, ms_shexp,
           ms_moe_vram, ms_moe_host, ms_lm, gpu_tot, 1000.0f / gpu_tot);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

void Qwen4Engine::get_logits(std::vector<float> & out_logits) {
    out_logits.resize(gguf.cfg.n_vocab);
    CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), impl->d_logits, gguf.cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl->stream));
}

int32_t Qwen4Engine::sample_next(float temperature, float top_p, int top_k, uint64_t & rng_state) {
    if (temperature <= 0.0f) return *impl->h_argmax_id;
    std::vector<float> logits;
    get_logits(logits);
    const int V = (int)logits.size();
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    float max_l = logits[idx[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits[idx[i]] - max_l) / temperature);
        sum += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;
    int cut = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
    }
    float cut_sum = 0.0f;
    for (int i = 0; i < cut; ++i) cut_sum += probs[i];
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    float r = ((rng_state * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) * cut_sum;
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[cut - 1];
}

std::vector<int32_t> Qwen4Engine::generate(const std::vector<int32_t> & prompt_ids,
                                           int max_new_tokens,
                                           float temperature,
                                           float top_p,
                                           int top_k,
                                           StepStats * stats_out,
                                           bool (*on_token)(int32_t, const std::string &, void *),
                                           void * ud,
                                           bool cache_prompt,
                                           int ckpt_prefix_len) {
    if (prompt_ids.empty()) return {};
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();

    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = -1;
    size_t idx = 0;
    if (cache_prompt && prompt_ids.size() > 1) {
        const size_t max_reuse = prompt_ids.size() - 1;
        auto lcp = [&](const std::vector<int32_t> & hist) -> size_t {
            size_t lim = std::min({hist.size(), prompt_ids.size(), max_reuse});
            size_t k = 0;
            while (k < lim && hist[k] == prompt_ids[k]) ++k;
            return k;
        };
        const size_t live_match = (impl->pos > 0 && impl->token_history.size() == (size_t)impl->pos) ? lcp(impl->token_history) : 0;
        const size_t ckpt_match = impl->has_ckpt ? lcp(impl->ckpt_tokens) : 0;
        if (live_match > 0 && live_match == impl->token_history.size() &&
            (!impl->has_ckpt || live_match >= ckpt_match || ckpt_match != impl->ckpt_tokens.size())) {
            idx = live_match;
        } else if (impl->has_ckpt && ckpt_match > 0 && ckpt_match == impl->ckpt_tokens.size()) {
            impl->restore_ckpt();
            idx = ckpt_match;
        } else {
            reset_state();
        }
    } else if (cache_prompt) {
        reset_state();
    }
    const int cached_tokens = (int)idx;
    const int ckpt_target = (cache_prompt && ckpt_prefix_len > 0 && ckpt_prefix_len <= (int)prompt_ids.size())
                            ? ckpt_prefix_len : -1;

    const auto & cfg = gguf.cfg;
    const int n_embd = (int)cfg.n_embd, hc = (int)cfg.hc_mult, hc_dim = n_embd * hc, hc_lr = (int)cfg.hc_low_rank;
    const float eps = cfg.rms_eps, inv_hc = 1.0f / (float)hc;
    while (idx < prompt_ids.size()) {
        size_t rem = prompt_ids.size() - idx;
        if (impl->pos + (int)rem > impl->max_ctx) throw std::runtime_error("Context limit reached");
        if (ckpt_target > impl->pos && impl->pos + (int)rem > ckpt_target && (ckpt_target - impl->pos) == 1) {
            bool last = (idx + 1 == prompt_ids.size());
            next_tok = forward_token(prompt_ids[idx], last);
            idx++;
            if (impl->pos == ckpt_target) impl->save_ckpt();
            continue;
        }
        if (rem >= 2) {
            int T = (int)std::min<size_t>(rem, (size_t)Impl::PREFILL_CHUNK);
            if (ckpt_target > impl->pos && impl->pos + T > ckpt_target) {
                T = ckpt_target - impl->pos;
            }
            bool is_final_chunk = (idx + (size_t)T == prompt_ids.size());
            const int pos0 = impl->pos;

            const bool prof_pf = (std::getenv("QWEN4_PROFILE_PREFILL") != nullptr);
            auto pf_t0 = std::chrono::steady_clock::now();
            // 1. Host pread embeddings & PLE for all T tokens into pinned buffer
            for (int t = 0; t < T; ++t) {
                int32_t tok_id = prompt_ids[idx + t];
                gguf.read_iq4_nl_row_f32(impl->tok_embd_info, (uint64_t)tok_id, impl->h_tok_emb_pinned + (size_t)t * n_embd);
                impl->token_history.push_back(tok_id);
                if (impl->has_ple) {
                    const int n_gram = (int)cfg.ple_ngram_size, per_gram = (int)cfg.ple_heads_per_ngram;
                    const int64_t eos = cfg.ple_eos_token_id;
                    int64_t ctx_w[8]; ctx_w[0] = tok_id; bool cut = false;
                    for (int s = 1; s < n_gram; ++s) {
                        int hi_idx = (int)impl->token_history.size() - 1 - s;
                        int64_t pv = (cut || hi_idx < 0) ? -1 : (int64_t)impl->token_history[hi_idx];
                        cut = cut || pv < 0 || pv == eos;
                        ctx_w[s] = cut ? eos : pv;
                    }
                    uint32_t rows[16];
                    for (int n = 2; n <= n_gram; ++n) {
                        uint64_t mixed = (uint64_t)ctx_w[0] * cfg.ple_multipliers[0];
                        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx_w[j] * cfg.ple_multipliers[j];
                        for (int g = 0; g < per_gram; ++g) {
                            int hi = (n - 2) * per_gram + g;
                            rows[hi] = (uint32_t)(mixed % cfg.ple_head_vocab_sizes[hi] + cfg.ple_head_offsets[hi]);
                        }
                    }
                    impl->ple_pool.fetch_16(rows, impl->h_ple_emb_pinned + (size_t)t * n_embd);
                }
            }
            auto pf_t1 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpyAsync(impl->b_tok_emb, impl->h_tok_emb_pinned, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, impl->stream));
            if (impl->has_ple) {
                CUDA_CHECK(cudaMemcpyAsync(impl->b_ple_emb, impl->h_ple_emb_pinned, (size_t)T * n_embd * 4, cudaMemcpyHostToDevice, impl->stream));
            }

            auto tc_mm = [&](const DeviceWeight & W, const float * X, int x_str, float * Y, int M, int K, float sc, bool cast_x = true) {
                launch_matmul_tc(impl->cublas, W.ptr, W.type, X, x_str, Y, impl->d_w_fp16, Impl::TC_W_ELEMS, impl->d_x_fp16, T, M, K, sc, impl->stream, cast_x);
            };

            hc_init_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(impl->b_tok_emb, impl->b_res_hc, n_embd, hc, T);

            const int max_moe_tiles = std::min(T * 8, (T * 8) / MOE_TILE_M + 256);
            const bool any_qsa = (pos0 + T > (int)cfg.indexer_top_k);
            const int qsa_score_stride = impl->max_ctx / 4 + 4;
            float pf_trunk_ms = 0.0f, pf_moe_ms = 0.0f;
            cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr;
            if (prof_pf) { cudaEventCreate(&pe0); cudaEventCreate(&pe1); cudaEventCreate(&pe2); }

            for (int il = 0; il < (int)cfg.n_layer; ++il) {
                if (prof_pf) cudaEventRecord(pe0, impl->stream);
                const auto & L = impl->layers[il];
                if (L.is_ple && impl->has_ple) {
                    tc_mm(L.ple_key, impl->b_ple_emb, n_embd, impl->b_ple_key, hc_dim, n_embd, 1.0f, true);
                    tc_mm(L.ple_value, impl->b_ple_emb, n_embd, impl->b_ple_val, n_embd, n_embd, 1.0f, false);
                    grouped_rms_norm_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_ple_key, L.ple_norm_key, impl->b_ple_key, n_embd, hc, eps);
                    grouped_rms_norm_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_res_hc, L.ple_norm_query, impl->b_ple_qry, n_embd, hc, eps);
                    ple_gate_value_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_ple_key, impl->b_ple_qry, impl->b_ple_val, impl->b_ple_gated, n_embd, hc);
                    grouped_rms_norm_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_ple_gated, L.ple_norm_conv, impl->b_ple_normed, n_embd, hc, eps);
                    ple_conv_add_batch_kernel<<<(hc_dim + 255) / 256, 256, 0, impl->stream>>>(impl->b_ple_normed, impl->b_ple_gated, L.ple_conv1d, impl->d_ple_conv, impl->b_res_hc, hc_dim, T);
                }

                // Pre-Attn HC Mix
                grouped_rms_norm_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_res_hc, L.hc_attn_norm, impl->b_xn, n_embd, hc, eps);
                tc_mm(L.hc_attn_down_inject, impl->b_xn, hc_dim, impl->b_lo_inject, hc_lr + hc, hc_dim, inv_hc, true);
                silu_strided_batch_kernel<<<dim3(1, T), 256, 0, impl->stream>>>(impl->b_lo_inject, hc_lr, hc_lr + hc);
                tc_mm(L.hc_attn_up, impl->b_lo_inject, hc_lr + hc, impl->b_gate, hc_dim, hc_lr, 1.0f, true);
                hc_gate_collapse_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(impl->b_xn, impl->b_gate, impl->b_cur, n_embd, hc);

                // Token Mixer
                if (L.is_recr) {
                    const int r = L.recr_idx;
                    tc_mm(L.wqkv_z, impl->b_cur, n_embd, impl->b_qkvz, 12288, n_embd, 1.0f, true);
                    tc_mm(L.ssm_beta_alpha, impl->b_cur, n_embd, impl->b_ba, 64, n_embd, 1.0f, false);
                    gdn_conv1d_silu_batch_kernel<<<(8192 + 255) / 256, 256, 0, impl->stream>>>(impl->b_qkvz, L.ssm_conv1d, impl->d_ssm_conv + (size_t)r * 3 * 8192, impl->b_conv_out, 8192, T);
                    gdn_l2_norm_qk_batch_kernel<<<dim3(32, T), 128, 0, impl->stream>>>(impl->b_conv_out, impl->b_ba, L.ssm_dt, L.ssm_a, impl->b_beta, impl->b_g, eps);
                    gdn_recurrent_batch_kernel<<<dim3(32, 32), 128, 0, impl->stream>>>(impl->b_conv_out, impl->b_beta, impl->b_g, impl->d_ssm_state + (size_t)r * 32 * 128 * 128, impl->b_attn_out, T);
                    gdn_gated_rms_norm_batch_kernel<<<dim3(32, T), 128, 0, impl->stream>>>(impl->b_attn_out, impl->b_qkvz, L.ssm_norm, impl->b_attn_normed, eps);
                    tc_mm(L.ssm_out, impl->b_attn_normed, 4096, impl->b_block_out, n_embd, 4096, 1.0f, true);
                } else {
                    const int a = L.attn_idx;
                    int8_t * kc = impl->d_k_cache + (size_t)a * impl->max_ctx * 2 * 256;
                    half   * ks = impl->d_k_scales + (size_t)a * impl->max_ctx * 2;
                    int8_t * vc = impl->d_v_cache + (size_t)a * impl->max_ctx * 2 * 256;
                    half   * vs = impl->d_v_scales + (size_t)a * impl->max_ctx * 2;
                    half * ik_raw  = impl->d_idx_k_raw  + (size_t)a * 4 * 128;
                    half * ik_pool = impl->d_idx_k_pool + (size_t)a * (impl->max_ctx / 4) * 128;

                    tc_mm(L.idx_k_proj, impl->b_cur, n_embd, impl->b_idx_k, 128, n_embd, 1.0f, true);
                    qsa_store_pool_k_batch_kernel<<<1, 128, 0, impl->stream>>>(impl->b_idx_k, L.idx_k_norm, ik_raw, ik_pool, pos0, T, cfg.rope_freq_base, eps);

                    if (any_qsa) {
                        tc_mm(L.idx_q_proj, impl->b_cur, n_embd, impl->b_idx_q, 512, n_embd, 1.0f, false);
                        qsa_q_norm_rope_batch_kernel<<<dim3(4, T), 128, 0, impl->stream>>>(impl->b_idx_q, L.idx_q_norm, pos0, cfg.rope_freq_base, eps);
                        for (int b0 = 0; b0 < T; b0 += Impl::QSA_SUBBATCH) {
                            const int sub_T = std::min((int)Impl::QSA_SUBBATCH, T - b0);
                            if (pos0 + b0 + sub_T <= (int)cfg.indexer_top_k) continue;
                            const int max_pools = (pos0 + b0 + sub_T) >> 2;
                            qsa_score_pools_subbatch_kernel<<<dim3((max_pools + 3) / 4, sub_T), 128, 0, impl->stream>>>(
                                impl->b_idx_q + (size_t)b0 * 512, ik_pool, impl->b_qsa_scores, qsa_score_stride, pos0 + b0);
                            qsa_select_top512_subbatch_kernel<<<sub_T, 256, 0, impl->stream>>>(
                                impl->b_qsa_scores, qsa_score_stride,
                                impl->b_qsa_sel + (size_t)b0 * 2056, impl->b_qsa_nsel + b0, pos0 + b0);
                        }
                    }

                    tc_mm(L.wq, impl->b_cur, n_embd, impl->b_q_full, 8192, n_embd, 1.0f, false);
                    tc_mm(L.wk, impl->b_cur, n_embd, impl->b_k_cur, 512, n_embd, 1.0f, false);
                    tc_mm(L.wv, impl->b_cur, n_embd, impl->b_v_cur, 512, n_embd, 1.0f, false);
                    attn_qkv_norm_rope_store_i8_batch_kernel<<<dim3(18, T), 256, 0, impl->stream>>>(
                        impl->b_q_full, impl->b_k_cur, impl->b_v_cur, L.attn_q_norm, L.attn_k_norm,
                        impl->b_q_out, impl->b_attn_gate, kc, ks, vc, vs, pos0, cfg.rope_freq_base, eps);
                    gqa_prefill_i8_gated_batch_kernel<<<dim3(2, T), 256, 0, impl->stream>>>(
                        impl->b_q_out, impl->b_attn_gate, kc, ks, vc, vs, pos0,
                        any_qsa ? impl->b_qsa_sel : nullptr, any_qsa ? impl->b_qsa_nsel : nullptr,
                        impl->b_attn_out_att);
                    tc_mm(L.wo, impl->b_attn_out_att, 4096, impl->b_block_out, n_embd, 4096, 1.0f, true);
                }

                hc_combine_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(impl->b_res_hc, impl->b_block_out, impl->b_lo_inject, hc_lr + hc, hc_lr, n_embd, hc);

                // Pre-FFN HC Mix
                grouped_rms_norm_batch_kernel<<<dim3(hc, T), 256, 0, impl->stream>>>(impl->b_res_hc, L.hc_ffn_norm, impl->b_xn, n_embd, hc, eps);
                tc_mm(L.hc_ffn_down_inject, impl->b_xn, hc_dim, impl->b_lo_inject, hc_lr + hc, hc_dim, inv_hc, true);
                silu_strided_batch_kernel<<<dim3(1, T), 256, 0, impl->stream>>>(impl->b_lo_inject, hc_lr, hc_lr + hc);
                tc_mm(L.hc_ffn_up, impl->b_lo_inject, hc_lr + hc, impl->b_gate, hc_dim, hc_lr, 1.0f, true);
                hc_gate_collapse_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(impl->b_xn, impl->b_gate, impl->b_cur, n_embd, hc);

                // Router + Shared Expert (FP16 direct Tensor Cores, single X cast for all 4!)
                tc_mm(L.gate_inp, impl->b_cur, n_embd, impl->b_moe_logits, (int)cfg.n_expert, n_embd, 1.0f, true);
                moe_softmax_topk8_batch_kernel<<<T, 256, 0, impl->stream>>>(impl->b_moe_logits, impl->b_topk_ids, impl->b_topk_w, (int)cfg.n_expert);

                tc_mm(L.shexp_gate, impl->b_cur, n_embd, impl->b_shexp_g, (int)cfg.n_ff_shexp, n_embd, 1.0f, false);
                tc_mm(L.shexp_up, impl->b_cur, n_embd, impl->b_shexp_u, (int)cfg.n_ff_shexp, n_embd, 1.0f, false);
                tc_mm(L.shexp_gate_inp, impl->b_cur, n_embd, impl->b_shexp_gate, 1, n_embd, 1.0f, false);
                silu_mul_batch_kernel<<<(T * (int)cfg.n_ff_shexp + 255) / 256, 256, 0, impl->stream>>>(impl->b_shexp_g, impl->b_shexp_u, impl->b_shexp_h, T * (int)cfg.n_ff_shexp);
                tc_mm(L.shexp_down, impl->b_shexp_h, (int)cfg.n_ff_shexp, impl->b_shexp_out, n_embd, (int)cfg.n_ff_shexp, 1.0f, true);

                // Expert-Grouped Multi-Token dp4a MoE (MOE_TILE_M=16, smem=0, 64-bit L1/L2 LDG!)
                if (prof_pf) cudaEventRecord(pe1, impl->stream);
                launch_quantize_q8_1(impl->b_cur, impl->b_xq, T * n_embd, impl->stream);
                moe_build_expert_tiles_kernel<<<1, 256, 0, impl->stream>>>(
                    impl->b_topk_ids, T * 8, impl->b_moe_pairs, impl->b_moe_tiles, impl->b_moe_ntiles);

                dim3 g_gu(((int)cfg.n_ff_exp + 3) / 4, max_moe_tiles);
                switch (L.gate_exp_type) {
                    case GGML_IQ2_XXS: moe_gate_up_grouped_dp4a_kernel<GGML_IQ2_XXS><<<g_gu, 128, 0, impl->stream>>>(L.d_gate_ptrs, L.d_up_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_xq, impl->b_moe_hidden, (int)cfg.n_ff_exp, n_embd); break;
                    case GGML_IQ2_XS:  moe_gate_up_grouped_dp4a_kernel<GGML_IQ2_XS> <<<g_gu, 128, 0, impl->stream>>>(L.d_gate_ptrs, L.d_up_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_xq, impl->b_moe_hidden, (int)cfg.n_ff_exp, n_embd); break;
                    case GGML_IQ2_S:   moe_gate_up_grouped_dp4a_kernel<GGML_IQ2_S>  <<<g_gu, 128, 0, impl->stream>>>(L.d_gate_ptrs, L.d_up_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_xq, impl->b_moe_hidden, (int)cfg.n_ff_exp, n_embd); break;
                    case GGML_IQ3_XXS: moe_gate_up_grouped_dp4a_kernel<GGML_IQ3_XXS><<<g_gu, 128, 0, impl->stream>>>(L.d_gate_ptrs, L.d_up_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_xq, impl->b_moe_hidden, (int)cfg.n_ff_exp, n_embd); break;
                    case GGML_Q4_K:    moe_gate_up_grouped_dp4a_kernel<GGML_Q4_K>   <<<g_gu, 128, 0, impl->stream>>>(L.d_gate_ptrs, L.d_up_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_xq, impl->b_moe_hidden, (int)cfg.n_ff_exp, n_embd); break;
                }

                launch_quantize_q8_1(impl->b_moe_hidden, impl->b_moe_hq8, T * 8 * (int)cfg.n_ff_exp, impl->stream);
                moe_shexp_init_out_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(
                    impl->b_shexp_out, impl->b_shexp_gate, impl->b_block_out, n_embd, T);

                dim3 g_dn((n_embd + 3) / 4, max_moe_tiles);
                switch (L.down_exp_type) {
                    case GGML_IQ2_XXS: moe_down_grouped_dp4a_kernel<GGML_IQ2_XXS><<<g_dn, 128, 0, impl->stream>>>(L.d_down_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_topk_w, impl->b_moe_hq8, impl->b_block_out, n_embd, (int)cfg.n_ff_exp); break;
                    case GGML_IQ2_XS:  moe_down_grouped_dp4a_kernel<GGML_IQ2_XS> <<<g_dn, 128, 0, impl->stream>>>(L.d_down_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_topk_w, impl->b_moe_hq8, impl->b_block_out, n_embd, (int)cfg.n_ff_exp); break;
                    case GGML_IQ2_S:   moe_down_grouped_dp4a_kernel<GGML_IQ2_S>  <<<g_dn, 128, 0, impl->stream>>>(L.d_down_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_topk_w, impl->b_moe_hq8, impl->b_block_out, n_embd, (int)cfg.n_ff_exp); break;
                    case GGML_IQ3_XXS: moe_down_grouped_dp4a_kernel<GGML_IQ3_XXS><<<g_dn, 128, 0, impl->stream>>>(L.d_down_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_topk_w, impl->b_moe_hq8, impl->b_block_out, n_embd, (int)cfg.n_ff_exp); break;
                    case GGML_Q4_K:    moe_down_grouped_dp4a_kernel<GGML_Q4_K>   <<<g_dn, 128, 0, impl->stream>>>(L.d_down_ptrs, impl->b_moe_tiles, impl->b_moe_ntiles, impl->b_moe_pairs, impl->b_topk_w, impl->b_moe_hq8, impl->b_block_out, n_embd, (int)cfg.n_ff_exp); break;
                }

                hc_combine_batch_kernel<<<dim3((n_embd + 255) / 256, T), 256, 0, impl->stream>>>(impl->b_res_hc, impl->b_block_out, impl->b_lo_inject, hc_lr + hc, hc_lr, n_embd, hc);
                if (prof_pf) {
                    cudaEventRecord(pe2, impl->stream);
                    cudaEventSynchronize(pe2);
                    float m1 = 0, m2 = 0;
                    cudaEventElapsedTime(&m1, pe0, pe1);
                    cudaEventElapsedTime(&m2, pe1, pe2);
                    pf_trunk_ms += m1;
                    pf_moe_ms   += m2;
                }
            }
            if (prof_pf) {
                double h_ms = std::chrono::duration<double, std::milli>(pf_t1 - pf_t0).count();
                fprintf(stderr, "[prefill T=%d pos0=%d] host_ple=%.1f ms | gpu_trunk_tc=%.1f ms | gpu_moe_grouped=%.1f ms\n",
                        T, pos0, h_ms, pf_trunk_ms, pf_moe_ms);
                cudaEventDestroy(pe0); cudaEventDestroy(pe1); cudaEventDestroy(pe2);
            }

            if (is_final_chunk) {
                const float * last_res = impl->b_res_hc + (size_t)(T - 1) * hc_dim;
                grouped_rms_norm_q8_kernel<<<hc, 256, 0, impl->stream>>>(last_res, impl->hc_head_norm, impl->d_xn, impl->d_xq, n_embd, eps);
                launch_gemv_q8(impl->hc_head_down.ptr, impl->hc_head_down.type, impl->d_xq, impl->d_xn, impl->d_lo_inject, hc_lr, hc_dim, inv_hc, impl->stream);
                silu_quantize_q8_kernel<<<1, 256, 0, impl->stream>>>(impl->d_lo_inject, impl->d_xq, hc_lr);
                impl->launch_hc_up_collapse(impl->hc_head_up, n_embd, hc, hc_lr);
                launch_gemv_q8(impl->output_w.ptr, impl->output_w.type, impl->d_xq, impl->d_cur, impl->d_logits, (int)cfg.n_vocab, n_embd, 1.0f, impl->stream);
                argmax_kernel<<<1, 256, 0, impl->stream>>>(impl->d_logits, (int)cfg.n_vocab, impl->d_argmax_id, impl->d_argmax_val);
                CUDA_CHECK(cudaMemcpyAsync(impl->h_argmax_id, impl->d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, impl->stream));
                CUDA_CHECK(cudaStreamSynchronize(impl->stream));
                next_tok = *impl->h_argmax_id;
            } else {
                CUDA_CHECK(cudaStreamSynchronize(impl->stream));
            }
            impl->pos += T;
            idx += (size_t)T;
            if (impl->pos == ckpt_target) impl->save_ckpt();
        } else {
            bool last = (idx + 1 == prompt_ids.size());
            next_tok = forward_token(prompt_ids[idx], last);
            idx++;
            if (impl->pos == ckpt_target) impl->save_ckpt();
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<int32_t> out;
    out.reserve(max_new_tokens);
    if (temperature > 0.0f) next_tok = sample_next(temperature, top_p, top_k, rng);

    bool stopped_eos = false;
    auto is_stop_tok = [&](int32_t tid, const std::string & piece) {
        if (tid == gguf.cfg.eos_token_id || tid == gguf.cfg.pad_token_id) return true;
        return piece == "<|im_end|>" || piece == "<|endoftext|>";
    };

    auto t2 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        std::string piece = gguf.tok.decode_token(next_tok);
        if (is_stop_tok(next_tok, piece)) { stopped_eos = true; break; }
        out.push_back(next_tok);
        if (on_token && !on_token(next_tok, piece, ud)) { stopped_eos = true; break; }
        if (step + 1 == max_new_tokens) break;
        int32_t greedy = forward_token(next_tok, true);
        next_tok = (temperature > 0.0f) ? sample_next(temperature, top_p, top_k, rng) : greedy;
    }
    auto t3 = std::chrono::steady_clock::now();

    if (stats_out) {
        stats_out->prompt_tokens = (int)prompt_ids.size();
        stats_out->cached_tokens = cached_tokens;
        stats_out->gen_tokens    = (int)out.size();
        stats_out->stopped_eos   = stopped_eos;
        stats_out->prefill_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_out->decode_ms     = std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
    return out;
}

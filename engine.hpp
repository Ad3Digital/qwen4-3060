#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "gguf.hpp"

struct EngineOptions {
    int max_ctx = 8192;
    int vram_reserve_mb = 768; // leaves ~550+ MiB free after CUDA Graphs so desktop/Wayland/DWM never starves
    bool use_cuda_graph = true;
    bool quiet = false;
};

struct StepStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int gen_tokens = 0;
    bool stopped_eos = false;
};

class Qwen4Engine {
public:
    GgufModelFiles gguf;
    EngineOptions opts;

    Qwen4Engine();
    ~Qwen4Engine();

    void load(const std::string & model_path, const EngineOptions & options = {});
    void reset_state();

    // Advance one token at current position; returns greedy argmax token ID (fast path, GPU argmax)
    int32_t forward_token(int32_t token_id, bool need_logits = true);

    // Fetch full logits [n_vocab] to host after forward_token(..., true)
    void get_logits(std::vector<float> & out_logits);

    // Sample from current GPU logits (temp=0 -> greedy argmax on GPU)
    int32_t sample_next(float temperature, float top_p, int top_k, uint64_t & rng_state);

    // Convenience: generate text from token IDs, streaming tokens via callback (return false to stop early)
    std::vector<int32_t> generate(const std::vector<int32_t> & prompt_ids,
                                  int max_new_tokens,
                                  float temperature,
                                  float top_p,
                                  int top_k,
                                  StepStats * stats_out,
                                  bool (*on_token)(int32_t id, const std::string & piece, void * ud) = nullptr,
                                  void * ud = nullptr,
                                  bool cache_prompt = false,
                                  int ckpt_prefix_len = -1);

    // Profile breakdown of 1 decode step (ms per category)
    void profile_step(int32_t token_id);

    int current_pos() const;
    int experts_in_vram() const;
    int experts_in_host() const;

private:
    struct Impl;
    Impl * impl = nullptr;
};

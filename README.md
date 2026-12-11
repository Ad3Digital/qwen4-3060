# qwen4-3060

Custom C++17 / CUDA (`sm_86`) inference engine built specifically to run **Qwen4-35B-A3B (`UD-IQ2_XXS`)** on a **12 GB NVIDIA RTX 3060 + 16 GB system RAM** desktop PC — with zero external dependencies beyond the CUDA Toolkit (`nvcc` + `cuBLAS`).

## Why?

`Qwen4-35B-A3B` is a hybrid **40-layer MoE** (30 Gated DeltaNet recurrent layers + 10 QSA sparse-attention GQA layers + 256 routed experts/layer + a ~10.7 GB per-layer n-gram embedding table). On a 12 GB GPU + 16 GB RAM PC, generic runtimes offload many layers to CPU/RAM (`~37 tok/s` decode and `~3.5–4 GB` host RAM usage).

`qwen4-3060` squeezes **90–99% of all 10,240 experts directly into 12 GB VRAM** while keeping host RAM usage under **~500–800 MiB**, delivering **64–80 tok/s decode** and **500–572 tok/s cold prefill** (plus **9.5x–53x faster multi-turn TTFT** via zero-VRAM prefix caching) even with a full desktop session running.

## Key Engineering Highlights

- **Single-Pass SM 8.6 `dp4a` MoE Kernels:** Native `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` hardware `__dp4a` kernels with zero register spills (`ptxas -v` verified).
- **Fine-Grained Expert Placement:** Packs the largest experts (`IQ3_XXS` / `IQ2_S`) into VRAM first and spills only the smallest `IQ2_XXS` experts round-robin into zero-copy pinned RAM (`cudaHostAllocMapped`) — saturating PCIe 3.0 x16 when needed.
- **On-Demand SSD PLE Pool:** Streams the 10.7 GB `per_layer_token_embd.weight` (`IQ4_NL`) directly from SSD via an 8-thread parallel `pread` pool + fixed 40 MB direct-mapped cache.
- **Zero Page-Cache Pollution:** Streams weights in 8 MiB chunks with `POSIX_FADV_DONTNEED`, preventing OS page-cache bloat on 16 GB RAM machines.
- **Batched FP16 Tensor Core Prefill (`PREFILL_CHUNK=512`):** 8-warp/CTA FP16 dequantization -> `cublasGemmEx` Tensor Cores + expert-grouped `MOE_TILE_M=32` `dp4a` (zero shared-memory copy, 64-bit `uint2` L1/L2 loads) + 8-warp/CTA GQA with single-`__expf` online softmax.
- **Long-Context FlashDecoding + QSA:** 32-split INT8 KV FlashDecoding with compact `[10, 4, 128]` ring-buffered QSA indexer (`>2048` sparse top-512 pool selection) and CUDA Graphs (`~14.3 ms/tok` GPU-only).
- **OpenAI-Compatible HTTP Server:** `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions` with SSE streaming (`"stream": true`), stop sequences, exact Qwen4 `qwen4` (`ignore_merges=true`) UTF-8 BPE tokenizer, official Qwen4 `<tools>` / `<tool_call>` / `reasoning_content` support, and zero-VRAM multi-turn KV+SSM prefix caching (`cache_prompt`).
- **Desktop-Safe VRAM Reserve:** Keeps `768 MiB` headroom by default (`--vram-reserve 768`) with only 2 CUDA Graphs (`dense` + `qsa`), leaving `~650–750 MiB` free for Wayland/X11/Windows compositors.

## Benchmarks (RTX 3060 12 GB + Ryzen 5 3600 + 16 GB DDR4 + SATA SSD)

Measured on Linux (full desktop running, `~0.7–1.1 GiB` VRAM used by desktop apps) with `Qwen4-35B-A3B-UD-IQ2_XXS`:

| Workload | Prefill (cold) | Decode | Notes |
|---|---:|---:|---|
| 68 tok prompt (`--ctx 16384`) | 305.7 tok/s | **78.2 tok/s** | Wall `0.9 s` |
| 806 tok prompt (`--ctx 16384`) | **572.4 tok/s** | **79.3 tok/s** | **2.14x** `llama.cpp` (`37 tok/s` decode); beats `Strata Compact` (`56.5 tok/s` decode, `436 tok/s` prefill) |
| 6,464 tok prompt (`--ctx 16384`) | **545.9 tok/s** | **74.5 tok/s** | QSA sparse attention active (`>2048`) |
| 12,942 tok prompt (`--ctx 16384`) | **503.4 tok/s** | **64.4 tok/s** | Wall `26.6 s` |
| Multi-turn chat (`1,674` tok cached) | **18x faster TTFT** (`3.1 s -> 0.17 s`) | **75.5 tok/s** | Zero extra VRAM (63 MiB host SSM checkpoint) |
| **33-case multi-turn agentic tool-calling eval** (`--ctx 24576 --reasoning high`) | — | **32 / 33 passed** (`23.8 min`) | Suite A: **15/15 (100%)**, Suite B: **17/18** (`16/18` first-pass, `18/18` safety) — matching/exceeding `llama.cpp` (`31/33` in `27 min`) using only **~0.5–0.75 GB host RAM** vs `~3.5–4.0 GB` |

## Build

Requires Linux + CUDA Toolkit (`nvcc` + `cublas`, targeting `sm_86`; adjust `-arch=sm_86` in `Makefile` for other Ampere/Ada/Blackwell GPUs).

```bash
make
```

## Usage

### OpenAI-Compatible Server

```bash
./qwen4-3060 \
  -m /path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --ctx 16384 \
  --vram-reserve 768 \
  --serve 18455
```

- Pass `--reasoning high` (or `--thinking`) to enable Qwen4 `<think>` reasoning by default (useful for agentic tool-calling workflows).
- On 16 GB RAM Linux systems with `zram`, running inside a memory-capped scope avoids OOM killer interference:
  ```bash
  systemd-run --user --scope -p MemoryMax=1600M -p MemorySwapMax=0 \
    ./qwen4-3060 -m /path/to/model.gguf --ctx 16384 --vram-reserve 768 --serve 18455
  ```

### CLI Chat, Benchmark & Verification

```bash
# Direct CLI chat
./qwen4-3060 -m /path/to/model.gguf --chat -p "Explain how FlashDecoding works."

# Single-token GPU layer-by-layer profiler
./qwen4-3060 -m /path/to/model.gguf --profile

# End-to-end server verification (SSE streaming, stop sequences, prefix cache, tool calling)
python3 verify.py 18455
```

## License

MIT

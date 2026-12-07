# Qwen4-35B-A3B on Colab G4 (RTX PRO 6000 Blackwell 96 GB, SM120) — Optimization Plan

## Target Hardware
- **GPU**: NVIDIA RTX PRO 6000 Blackwell Server Edition (G4) — ~96 GB GDDR7, ~1,792 GB/s, **188 SMs**, **128 MB L2**, native **SM120 FP4/FP8 Tensor Cores** (`tcgen05` / Blackwell MMA)
- **Goals**:
  - Maximize programming-exercise speed for **CONC 1** (target **+1,000 tok/s**), **CONC 4**, **CONC 8**, and **CONC 16**
  - Fixed, unmodified benchmark harness (`bench/bench_coding.py`) across 4 coding categories (`novel_algo`, `file_edit`, `repo_debug`, `multi_tool`)
  - 100% lossless exact sampling (`temp=1.0, top_p=0.95, top_k=20`) + deterministic greedy parity (`bench/verify_parity.py`) + `test-backend-ops` pass

## Pre-Audited Optimization Queue (Ready on G4 Attach)

### Track A: `josusanmartin/qwen4-rtx3090` `llama.cpp` SM120 Fork
1. **VRAM-resident 20.5B Engram (`per_layer_token_embd`)**: Drop `-ot per_layer_token_embd=CPU`. Keeps 11 GiB Engram table in 1.8 TB/s GDDR7 (total weights + Engram + DFlash2 ≈ 32 GiB out of 96 GiB -> ~64 GiB free for multi-agent KV). Eliminates H2D copy + CPU-GPU syncs.
2. **SM120 Native Build & Hardcoded-82-SM Fixes**:
   - `mmq-stream.cu:1729`: `STREAM_TOPK_CHUNKS_3W=246` / `2W=164` hardcoded for 82 SMs (164 leaves 24 SMs idle on 188-SM Blackwell!). Dynamically size from `device.nsm` (`2*nsm` / `3*nsm`) and generalize `k_stream_topk16_merge`.
   - `mmq-stream.cu:1177,1652`: Expand `can_splitk_cta` (`ntiles <= 32 -> <= 64`, `bk = 4..8`) so narrow projections fill all 188 SMs.
   - `mmq-stream.cu:1290`: Tune MoE `MUL_MAT_ID` `use_ks4` threshold (`npairs_max <= 12` -> SM-scaled) for 188 SMs.
   - `fattn-gqaq.cu:443`: Generalize `short_verify` guard (`device.cc == GGML_CUDA_CC_AMPERE_GA10X && device.nsm == 82`) for SM120 wave sizing.
   - `mmq-few.cu:789`: Review RTX 3090 `nsm == 82` warp-count override for SM120.
3. **CONC 1 > 1,000 tok/s Speculative & Kernel Push**:
   - Sweep `SPEC_TREE` (7 → 8, 10, 12, 16) + `NDRAFT` (5 → 7, 8, 10, 12) + `NGRAM_N/M/COOLDOWN` — 188 SMs + 1.8 TB/s makes verifying wider trees nearly free in memory bandwidth!
   - Fuse `build_dflash2_conv` (`src/models/dflash2.cpp:53-116`) into a single CUDA kernel (eliminates ~150+ small kernel launches per draft step).
   - Profile with `nsys` on G4 to hunt down every remaining micro-stall in the step anatomy (HC, GDN, QSA, DFlash2 selector, MoE routing).
4. **CONC 4 / CONC 8 / CONC 16 Multi-Agent Scaling**:
   - Increase `--spec-draft-n-ubatch` from `16` to `128`/`256` so batched DFlash2 runs at CONC 4/8/16 without skipping `common_speculative_process`.
   - Profile `mmq-stream` vs `mmq-few` vs `mmq` (Blackwell MMA) for `n_tokens = 24..128` (`CONC 4/8/16`), and tune `MMQ_FEW_MAX_NCG` / `mmq-config-blackwell.cuh` + KV prefix caching (`--cache-ram`) + slot sizing.
   - Evaluate `UD-IQ4_XS` vs `MXFP4` / `NVFP4` GGUF (`GGML_TYPE_NVFP4` native Blackwell W4A4 in `mmq-config-blackwell.cuh`)!

### Track B: Native Blackwell NVFP4 / FP8 Engine (`SGLang` / `vLLM`)
- Benchmark `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (and `Qwen/Qwen4-35B-A3B-FP8`) on the exact same frozen `bench/bench_coding.py` harness at CONC 1, 4, 8, 16 to compare native Blackwell FP4 Tensor Cores + RadixAttention prefix caching + batched DFlash2 against our tuned `llama.cpp` SM120 fork!

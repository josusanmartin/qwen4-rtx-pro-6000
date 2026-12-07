<div align="center">

# Qwen4-35B-A3B on a Single RTX PRO 6000 Blackwell (96 GB / Colab G4)

### **1,709 tok/s IDE File Edits · 311 tok/s Thinking Decode (CONC 1) · 790 tok/s (CONC 4) · 1,212 tok/s (CONC 8) · 1,498 tok/s (1,976 Peak, CONC 16)**

<p>
  <img src="https://img.shields.io/badge/GPU-RTX_PRO_6000_Blackwell_96GB_(SM120)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="RTX PRO 6000 96GB" />
  <img src="https://img.shields.io/badge/CONC_1_IDE_Edit-1,709.5_tok%2Fs-2563EB?style=for-the-badge" alt="1709.5 tok/s IDE Edit" />
  <img src="https://img.shields.io/badge/CONC_4_Swarm-790.0_tok%2Fs-7C3AED?style=for-the-badge" alt="790 tok/s CONC 4" />
  <img src="https://img.shields.io/badge/CONC_8_Swarm-1,212.2_tok%2Fs-0891B2?style=for-the-badge" alt="1212 tok/s CONC 8" />
  <img src="https://img.shields.io/badge/CONC_16_Peak-1,976_tok%2Fs-10B981?style=for-the-badge" alt="1976 tok/s CONC 16" />
  <img src="https://img.shields.io/badge/Custom_GEMV-1,514_GB%2Fs_(SM120a)-0F172A?style=for-the-badge" alt="1514 GB/s" />
</p>

**Custom Blackwell SM120a CUDA & Triton optimizations for serving Qwen4-35B-A3B on a single NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, Google Colab G4)** across **CONC 1, 4, 8, and 16** coding workloads — covering **both**:

1. **Track B — Custom SM120 SGLang Extensions** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` on SGLang PR #55182): best overall for **CONC 1 thinking/novel code** and **CONC 4 / 8 / 16 multi-agent swarms** (**+9.7% to +32.1%** over the official SGLang RTX PRO 6000 cookbook, **15× faster cold boot** `555s → 37s`).
2. **Track A — Custom SM120a `llama.cpp` Fork** (built on [`josusanmartin/qwen4-rtx3090`](README.rtx3090.md), `UD-IQ4_XS` + `DFlash2 Q8_0` + hybrid LZ77 N-gram): native CUDA `IQ4_NL` `GET_ROWS` keeping the 11.5 GiB Engram table 100% in VRAM + 188-SM `mmq-stream` scaling — hitting **`1,709.5 tok/s` (`temp=1.0` exact) / `1,817.8 tok/s` (`temp=0`)** end-to-end on verbatim IDE file edits.

[Full Engineering Report (`g4/RESULTS.md`)](g4/RESULTS.md) · [Frozen Coding Harness (`bench/bench_coding.py`)](bench/bench_coding.py) · [Custom SM120 CUDA Kernels (`g4/sm120_fp8_gemv.cu`)](g4/sm120_fp8_gemv.cu) · [Fused Triton FP8 `hc_mix` (`g4/hc_mix_fp8_triton.py`)](g4/hc_mix_fp8_triton.py)

</div>

---

## Headline Benchmarks

### 1. Frozen Coding Benchmark Harness (`bench/bench_coding.py`)
Fixed, unmodified 16-exercise programming suite (`novel_algo`, `file_edit`, `repo_debug` w/ ~17K-token shared repo context, `multi_tool`), default Qwen4 thinking mode ON, exact lossless sampling (`temperature=1.0, top_p=0.95, top_k=20`):

| Engine / Configuration | CONC 1 Wall / Dec (Peak) | CONC 4 Wall Agg (Per-Agent) | CONC 8 Wall Agg (Per-Agent) | CONC 16 Wall Agg (Per-Agent / Srv Peak) |
|---|---:|---:|---:|---:|
| `llama.cpp` G4 baseline (`UD-IQ4_XS` + DFlash2, CPU Engram) | `240.1` / `267.2` (`315.6`) | `493.3` (`139.2`) | `539.3` (`78.1`) | `359.8` (`29.6`) |
| `llama.cpp` G4 SM120 optimized (VRAM Engram + 188-SM + conc-spec) | `245.9` / `273.0` (`321.1`) | `552.6` (`154.5`) | `696.3` (`98.4`) | `504.9` (`44.5`; `945.9` w/o 4× 17K prefill) |
| SGLang PR #55182 `NVFP4` None (no spec) | `158.5` / `165.3` (`166.8`) | `538.3` (`138.0`) | `867.0` (`120.7`) | `1,205.2` (`100.2` / `1,545`) |
| SGLang `NVFP4` None + Our Custom SM120 FP8 GEMV/Dense | `177.1` / `187.8` (`191.4`) | `526.8` (`143.2`) | `884.6` (`123.9`) | `1,175.6` (`99.5` / `1,560`) |
| SGLang `NVFP4` NEXTN (MTP 3/1/4) | `201.7` / `215.1` (`239.9`) | `484.6` (`140.2`) | `893.2` (`128.3`) | `1,132.0` (`100.1` / `1,741`) |
| SGLang `NVFP4` + DFlash2 (Stock Cookbook, 555s boot) | `209.2` / `264.4` (`326.5`) | `613.8` (`178.9`) | `1,104.7` (`154.3`) | `1,241.1` (`110.8` / `1,741`) |
| **Our Custom SM120 SGLang Champion** (37s boot, **15× faster**) | **`276.3` / `311.4` (`378.4`–`430.2`)** | **`790.0` (`217.6`, `257.7` pk)** | **`1,212.2` (`172.5`, `199.8` pk)** | **`1,498.2` (`125.6`, `1,976` srv pk)** |
| **Speedup vs Stock SGLang Cookbook** | **+32.1% wall / +17.8% dec** | **+28.7%** | **+9.7%** | **+20.7%** |
| **Speedup vs Baseline `llama.cpp` on G4** | **+15.1% wall / +16.5% dec** | **+60.1%** | **+124.8% (2.25×)** | **+316.4% (4.16×)** |

### 2. Non-Thinking IDE Code-Gen & Verbatim File-Edit Throughput (`bench/bench_ide_nonthink.py`, CONC 1, End-to-End incl. TTFT)

| Engine / Preset | Novel Algo (`temp=1.0`) | Verbatim File Edit (`temp=1.0`, exact) | Novel Algo (`temp=0.0`) | Verbatim File Edit (`temp=0.0`) |
|---|---:|---:|---:|---:|
| **Our SM120 SGLang (`DFLASH_BLOCK_SIZE=8`)** | **`488.9 tok/s`** | `682.4 tok/s` | **`652.3 tok/s`** | `723.5 tok/s` |
| **Our SM120 SGLang (`DFLASH_BLOCK_SIZE=16`)** | `217.3 tok/s` | `746.5 tok/s` | `614.5 tok/s` | `834.6 tok/s` |
| **Our SM120 `llama.cpp` (`NGRAM_M=23`, `mmq-stream` fast path)** | `301.2 tok/s` | **`1,074.0 tok/s`** | `299.7 tok/s` | **`1,144.9 tok/s`** |
| **Our SM120 `llama.cpp` (`NGRAM_M=48`, `DRAFT_UB=64`)** | `320.2 tok/s` | **`1,155.1 tok/s`** | `287.2 tok/s` | **`1,221.3 tok/s`** |
| **Our SM120 `llama.cpp` (`NGRAM_M=64`, `DRAFT_UB=128`)** | `295.6 tok/s` | **`1,530.1 tok/s`** | `290.2 tok/s` | **`1,641.3 tok/s`** |
| **Our SM120 `llama.cpp` (`NGRAM_M=96`, `DRAFT_UB=128`)** | `309.5 tok/s` | **`1,709.5 tok/s`** | `289.2 tok/s` | **`1,817.8 tok/s`** |

---

## What We Built & Optimized

### Track B — Custom SM120 SGLang Stack (`g4/`)
- **Eliminated `2.08 ms/step` CPU-GPU Draft Prep Bubble**: Profiling revealed FlashInfer's draft attention triggered two CPU `create_flashinfer_kv_indices_triton` syncs per step (`Draft metadata glue graph off`). Switching to `--speculative-draft-attention-backend triton --linear-attn-verify-backend flashinfer` drove GPU utilization across 19 consecutive steps to `>99%` with zero `>500 us` idle gaps.
- **Standalone Marlin NVFP4 Draft `lm_head` + FP8 Draft Layers** ([`g4/sglang_g4_opt.py`](g4/sglang_g4_opt.py), [`g4/sglang_g4_hooks.patch`](g4/sglang_g4_hooks.patch)): `RadixArk/Qwen4-35B-A3B-NVFP4` left `lm_head` (`1.02 GB`) and the 5-layer DFlash2 draft model (`0.79 GB`) in BF16, running BF16 `lm_head` twice per step (`678 us + 674 us = 1.35 ms`). Our standalone Marlin NVFP4 draft `lm_head` runs in **`209 us` (3.22× faster, 100% mathematically lossless)** alongside FP8 draft layers (`8.4 us` `torch._scaled_mm`).
- **Custom SM120a CUDA W8A16/W4A16 GEMV & Multi-CTA FP8 Quantizer** ([`g4/sm120_fp8_gemv.cu`](g4/sm120_fp8_gemv.cu)): Uses CUDA 13 `<cuda_fp4.h>` hardware `cvt.rn.f16x2.e2m1x2`, zero-SMEM L1 caching, and `bf16x2` `__hfma2` — saturating **`1,514 GB/s`** (`M=1` FP8 `lm_head` `335.8 us`, `M=1` NVFP4 `lm_head` `190.7 us`, `M=1` `6144×2048` `9.6 us` vs `20.5 us` BF16; lifting raw no-spec CONC 1 from `165.3 → 187.8 tok/s`). Target FP8 `lm_head` runs at **`351.8 us`** (1.93× faster, **1.00** top-1 logit match).
- **Fused Persistent Triton FP8 Hyper-Connections (`hc_mix`) Extended to `M <= 128`** ([`g4/hc_mix_fp8_triton.py`](g4/hc_mix_fp8_triton.py)): SGLang's stock persistent `hc_mix` capped at `_FUSED_MIX_MAX_ROWS = 16`, falling back to 5 eager BF16 ops (`37.4 us × 81 = 3.03 ms/step`) for CONC 4/8/16. Our FP8 persistent kernel (`num_ctas=128`, `0.26%` rel error) cuts `hc_mix` **3.0× at CONC 4** (`37.1 → 12.3 us`), **2.25× at CONC 8** (`37.6 → 16.7 us`), and **1.81× at CONC 16** (`37.2 → 20.5 us`).
- **DFlash2 Block-Size & L2 Prefetch Tuning**: `DFLASH_BLOCK_SIZE=5/6` + `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1` cuts unique routed MoE experts per verify step by ~35% while retaining `AL ≈ 2.6–2.8`.

### Track A — Custom SM120a `llama.cpp` Fork (`ggml/src/ggml-cuda/`)
- **Native CUDA `IQ4_NL` `GET_ROWS` for `ne[0] % 32 == 0`** ([`dequantize.cuh`](ggml/src/ggml-cuda/dequantize.cuh), [`getrows.cu`](ggml/src/ggml-cuda/getrows.cu), [`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu)): Keeps the 11.5 GiB `per_layer_token_embd` Engram table 100% in VRAM (`test-backend-ops -o GET_ROWS` PASS, 3/3 greedy parity exact match).
- **SM120 188-SM Kernel Scaling** ([`mmq-stream.cu`](ggml/src/ggml-cuda/mmq-stream.cu), [`fattn-gqaq.cu`](ggml/src/ggml-cuda/fattn-gqaq.cu)): Expanded split-K tiles, dynamic top-k chunks (`564/376`), and `short_verify` for `nsm >= 128` (`4,430/4,430` `test-backend-ops` PASS).
- **Multi-Concurrency Speculation & LZ77 N-gram Tuning** ([`g4/serve_g4.sh`](g4/serve_g4.sh)): Eliminated 263 CUDA graph reallocs at CONC 8/16 and tuned LZ77 `NGRAM_M=96` + DFlash2 tree for **`1,709.5–1,817.8 tok/s`** CONC 1 verbatim IDE file edits.

---

## Quick Start (Colab G4 / RTX PRO 6000 96 GB)

### Track B: Optimized SM120 SGLang Server
```bash
# One-shot bootstrap (installs Python 3.12 + SGLang PR #55182 + applies g4/sglang_g4_hooks.patch + downloads NVFP4 & DFlash2)
bash g4/bootstrap_swarm_g4.sh

# Launch balanced champion (CONC 1/4/8/16):
PROFILE=balanced bash g4/serve_sglang_g4.sh
# Or specialized presets: PROFILE=conc1 | conc4 | conc8 | conc16 | ide_edit
```

### Track A: Optimized SM120a `llama.cpp` Server
```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server -j$(nproc)

CONC=1 bash g4/serve_g4.sh    # 100% VRAM Engram + LZ77 NGRAM_M=96 + DFlash2 tree
CONC=4 bash g4/serve_g4.sh    # NDRAFT=2
CONC=8 bash g4/serve_g4.sh    # NO_SPEC=1
```

All 61 raw benchmark JSON receipts are included in [`results/`](results/). Full per-round breakdown in [`g4/RESULTS.md`](g4/RESULTS.md).

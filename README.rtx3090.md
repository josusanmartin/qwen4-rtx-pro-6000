<div align="center">

<img src="assets/twitter-card.png" alt="Qwen4-35B-A3B on a Single RTX 3090 — 216.6 tok/s Coding Engine" width="100%" />

<br />
<br />

# Qwen4-35B-A3B on a Single RTX 3090

### **216+ tok/s Coding · 233.6 tok/s @ 170K Context · 887 tok/s Peak · Up to 1M Context · 100% Lossless**

<p>
  <img src="https://img.shields.io/badge/GPU-Single_RTX_3090_24GB_(SM86)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="RTX 3090 24GB" />
  <img src="https://img.shields.io/badge/Live_Coding_Avg-216.6_tok%2Fs-2563EB?style=for-the-badge" alt="216.6 tok/s" />
  <img src="https://img.shields.io/badge/Max_Context-1,048,576_(1M_Hybrid_KV)-7C3AED?style=for-the-badge" alt="1M Context" />
  <img src="https://img.shields.io/badge/170K_Context-233.6_tok%2Fs_(+71%25)-C6EC0A?style=for-the-badge&labelColor=0B0F19" alt="233.6 tok/s @ 170K" />
  <img src="https://img.shields.io/badge/GDDR6X_Wall-926_GB%2Fs_(99%25)-0F172A?style=for-the-badge" alt="926 GB/s" />
  <img src="https://img.shields.io/badge/Sampling-100%25_Lossless_Exact-10B981?style=for-the-badge" alt="100% Lossless" />
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge" alt="MIT License" />
</p>

**A single 5-year-old RTX 3090 (24 GB)** running **Qwen4-35B-A3B (`UD-IQ4_XS`)** with **256K all-VRAM context** or **1,048,576 (1M) hybrid context** (GPU QSA indexer + pinned host-RAM KV), **RAM-resident 20.5B Engram embeddings**, and **exact `temp=1.0, top-p=0.95, top-k=20` sampling** — hitting **99% of GDDR6X memory bandwidth** via custom Ampere SM86 CUDA kernels on top of [`llama.cpp`](README.llama.cpp.md).

[Quick Start (5 min)](#-quick-start-rtx-3090) · [1M Context Mode](#-1m-context-on-a-single-rtx-3090-hybrid-gpu-indexer--pinned-host-kv) · [Live Telemetry](#-live-production-proof-119m-coding-tokens) · [Benchmarks](#-rtx-3090-benchmarks) · [How It Works](#-under-the-hood-ampere-sm86-engineering) · [Verification](#-verification--100-lossless-parity)

</div>

---

<div align="center">

<table>
  <tr>
    <td align="center" width="20%">
      <h2>216.6 tok/s</h2>
      <sub><b>Coding Session Avg</b><br/>12K → 170K ctx · exact temp=1.0</sub>
    </td>
    <td align="center" width="20%">
      <h2>233.6 tok/s</h2>
      <sub><b>At 170K Context</b><br/>+71% vs baseline (136.3 t/s)</sub>
    </td>
    <td align="center" width="20%">
      <h2>887.2 tok/s</h2>
      <sub><b>Live Burst Peak</b><br/>630.6 t/s full C++ file edits</sub>
    </td>
    <td align="center" width="20%">
      <h2>11.5 ms</h2>
      <sub><b>7-Token Spec Step</b><br/>9.79 ms GPU · -41% vs base</sub>
    </td>
    <td align="center" width="20%">
      <h2>926 GB/s</h2>
      <sub><b>GDDR6X Wall Hit</b><br/>99% of 3090 HW bandwidth</sub>
    </td>
  </tr>
</table>

</div>

---

## Live Production Proof: 1.19M Coding Tokens

Not cherry-picked synthetic prompts — here is a real live capture from **489 continuous OpenCode coding turns (1,189,381 tokens generated)** on a single RTX 3090 24 GB at exact `temp=1.0, top-p=0.95, top-k=20`:

<div align="center">
  <img src="assets/dashboard-live.png" alt="Live RTX 3090 Telemetry Dashboard — 1.19M tokens across 489 real coding turns at 203.5 tok/s sustained and 887.2 tok/s peak" width="100%" />
  <br />
  <sub><i>Live telemetry on a single RTX 3090 24 GB: <b>1,189,381 tokens</b> generated across <b>489 turns</b> · <b>203.5 tok/s</b> full-day sustained avg (<b>250.1 t/s</b> on context bursts, <b>185.5 t/s</b> on code/tool turns) · <b>887.2 tok/s</b> peak · <b>97.7%</b> CUDA graph reuse.</i></sub>
</div>

---

## RTX 3090 Benchmarks

<div align="center">
  <img src="assets/benchmark-chart.png" alt="RTX 3090 Optimization Journey & 11.66ms Step Anatomy" width="100%" />
</div>

### Real Multi-Turn Coding Replay (`12K → 23K → 80K → 170K` Context)

Same GPU (**single RTX 3090 24 GB**), same weights (**`UD-IQ4_XS` + `DFlash2 Q8_0`**), same lossless sampling (**`temp=1.0, top-p=0.95, top-k=20`**), `+90 MHz core / +1400 MHz mem` offset:

| Stage | What Changed | Coding Avg (`temp=1.0`) | 23K Step Time | 170K ctx Speed / Step | Kernels / Step | `cudaStreamSync` / Step |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Dense `fattn`, `tree=6, n=4` | `151.0 tok/s` | — | `136.3 t/s` (`19.67 ms`) | `~3,150` | `~45+` |
| **Rounds 1–2** | Sparse QSA + 64-blk compact + `Q8_0 RP=64` | `187.9 tok/s` | `14.67 ms` | `203.5 t/s` (`15.20 ms`) | `3,059` | `43` |
| **Rounds 3–5** | Repacked SM86 PTX stream + prequant + 11-bit Top-K + GDN/shexp fusions | `211.2 tok/s` | `12.70 ms` | `197.3 t/s` (`14.09 ms`) | `2,255` | `43` |
| **Round 6** | `Q8_0` unroll fix + `k_mmvf_f32_row4w` + Direct QSA L2 Sparse Mask | `209.1 tok/s` | `12.12 ms` | `204.4 t/s` (`13.31 ms`) | `2,120` | `43` |
| **Round 7 (Final)** | **1-shot pinned H2D scatter + 2-kernel 248K Top-K + `BF16` 4w** | **`211.5 tok/s`** *(12.4K tok)* | **`11.81 ms`** *(`11.51 ms` w/ `tree=6`)* | **`233.6 t/s`** *(**+71%**)* | **`2,004`** *(-36%)* | **`9.9`** *(-77%)* |

### Full Workload Spectrum (Single RTX 3090 24 GB)

| Workload | Throughput | Details |
|---|---:|---|
| **Live OpenCode session** *(50 turns, 88.8K tok)* | **`216.6 tok/s`** | `13.24 ms/step`, `2.87 tok/step`, `362.7 t/s` peak 3s burst |
| **Full-day OpenCode session** *(489 turns, 1.19M tok)* | **`203.5 tok/s`** | `2.88 tok/step`, **`887.2 tok/s`** peak 3s burst, `591.7 t/s` peak turn |
| **170K Deep Context coding** *(4,096 tok, `temp=1.0`)* | **`233.6 tok/s`** | Direct QSA L2 Sparse Mask eliminates `600 MB/step` of dense mask traffic |
| **Deterministic coding replay** *(`temp=0.0`, `tree=7, n=5`)* | **`216.0 tok/s`** | **`244.2 tok/s`** @ 80K ctx · `215.1 tok/s` @ 170K ctx |
| **Full C++ file edit** *(1,024 tok)* | **`630.6 tok/s`** | `mean_len = 12.04` (hybrid DFlash2 + LZ77) |
| **Verbatim code / doc burst** *(1,024 tok)* | **`816.3 tok/s`** | `mean_len = 14.83` |
| **Prompt Prefill** *(12K / 80K / 170K ctx, VRAM KV)* | **`3,537 – 4,110 tok/s`** | Fast TTFT even on giant codebases |
| **1M Context Mode** *(`--preset 1m`, `Q4_0` host KV)* | **`233.1 / 177.5 tok/s`** | Short / 126K ctx decode · **`1,249–1,348 tok/s`** prefill · **`22.5 GiB` VRAM** |

---

## 1M Context on a Single RTX 3090 (Hybrid GPU-Indexer + Pinned Host KV)

Qwen4-35B-A3B's **Query-Sparse Attention (QSA)** selects a fixed **`top_k = 2,048`** KV cells per layer regardless of context length — only **`11.25 MiB` total** across all 10 QSA layers in `Q4_0` (`21.25 MiB` in lossless `Q8_0`).

With `LLAMA_KV_HOST_PINNED=1` (enabled automatically by `--preset 512k`, `--preset 1m`, and `--preset 1m-q8`), we exploit this directly:
- **RTX 3090 VRAM** holds all 40 weight layers, `DFlash2 Q8_0`, and the **QSA Indexer cache** (`1.41 GiB` @ 1M `q4_0`).
- **CUDA Mapped Pinned Host RAM (`CUDA0_MappedHost`)** holds the **main attention KV cache** (`5.63 GiB` @ 1M `q4_0`, or `10.63 GiB` @ 1M lossless `q8_0`) with **zero graph splits** and full CUDA Graph + DFlash2 tree-compaction support.
- Before each `fattn-gqaq` launch, a coalesced `int4` GPU gather kernel (`k_qsa_gather_kv_host_to_vram`) streams **only the QSA-selected 2,048 cells** over PCIe 3.0 ×16 (`~1 ms/step`, constant all the way to 1M) into reusable VRAM scratch.

### Single RTX 3090 Context Mode Comparison (Qwen4-35B-A3B `UD-IQ4_XS` + `DFlash2 Q8_0` + Tree-7)

| Preset (`./rtx3090/serve_qwen4.sh`) | Context | RTX 3090 VRAM | Host KV RAM | Short Decode (`pp=38`) | 65K Prefill / Decode | 126K Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`--preset 256k`** *(default, all-VRAM)* | 262,144 | 23.4 GiB | 0 MiB | **233.5 tok/s** | **4,026 / 212.7 tok/s** | — |
| **`--preset 1m`** *(Hybrid `Q4_0` KV)* | **1,048,576** | **22.5 GiB** | 5.6 GiB | **233.1 tok/s** | **1,348 / 167.7 tok/s** | **1,249 / 177.5 tok/s** |
| **`--preset 1m-q8`** *(Hybrid `Q8_0` KV + `Q4_0` Idx)* | **1,048,576** | **22.5 GiB** | 10.6 GiB | **209.1 tok/s** | **993 / 131.5 tok/s** | — |

> **Zero overhead when off:** The default `--preset 256k` (`LLAMA_KV_HOST_PINNED=0`) keeps 100% of KV in VRAM for maximum prefill (`4,000+ tok/s`) and coding throughput (`216+ tok/s`). Switch to `--preset 512k`, `--preset 1m`, or `--preset 1m-q8` whenever you need massive context windows — with **more VRAM headroom** (`22.5 GiB` vs `23.4 GiB`) than 256K all-VRAM!

---

## Quick Start (RTX 3090)

### Requirements
- **GPU:** Single **NVIDIA GeForce RTX 3090 (24 GB VRAM, SM86)**
- **System RAM:** **32 GB minimum** (64 GB recommended — shard 2 keeps the 11 GiB 20.5B Engram `per_layer_token_embd` table in CPU RAM via `-ot per_layer_token_embd=CPU`)
- **Software:** Linux, CUDA Toolkit 12.x (`nvcc`), CMake 3.18+, Python 3.8+ (stdlib only)
- **GGUF Files** (place in `./models/qwen4-35b-a3b/` or set `MODEL_DIR`):
  - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (~20 GiB — GPU weights)
  - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (~11 GiB — CPU RAM Engram table)
  - `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (~412 MiB — DFlash2 draft model)

### Step 1 — Clone & Build for SM86

```bash
git clone https://github.com/josusanmartin/qwen4-rtx3090.git
cd qwen4-rtx3090

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16"

cmake --build build --target llama-server test-backend-ops -j"$(nproc)"
```

### Step 2 — Losslessly Fuse Shard 1 (~15 seconds, 100% bit-identical)

[`rtx3090/merge_qwen4.py`](rtx3090/merge_qwen4.py) fuses `40×` MoE `gate+up`, `40×` shared-expert `gate+up`, and `10×` QSA `q+k+v` tensors byte-for-byte so each runs in a single GEMM with one activation quantization:

```bash
MODEL_DIR=./models/qwen4-35b-a3b

python3 rtx3090/merge_qwen4.py \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf"

ln -sf \
  "$(realpath "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")" \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00002-of-00002.gguf"
```

### Step 3 — Launch `llama-server` (Pick Your Context Preset)

[`rtx3090/serve_qwen4.sh`](rtx3090/serve_qwen4.sh) starts an OpenAI-compatible server (`/v1/chat/completions`, `/v1/responses`) on `http://127.0.0.1:8081` with one-flag context presets:

```bash
# Default: 256K all-VRAM Q4_0 KV (~23.3 GiB VRAM, 4,000+ t/s prefill, 216+ t/s coding)
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh

# 1M context (1,048,576) — Hybrid GPU-Indexer + Pinned Host Q4_0 KV (~22.5 GiB VRAM, +5.6 GiB RAM)
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh --preset 1m

# 1M context with lossless Q8_0 main KV (~22.5 GiB VRAM, +10.6 GiB RAM, Q4_0 GPU indexer)
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh --preset 1m-q8

# 512K hybrid context (great for 32 GB RAM hosts — ~22.0 GiB VRAM, +2.8 GiB RAM)
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh --preset 512k

# 192K all-VRAM lossless Q8_0 KV (~23.1 GiB VRAM)
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh --preset 192k-q8
```

> Multi-GPU machine where your RTX 3090 isn't GPU 0? Pass `GPU_ID=1`. Run `./rtx3090/serve_qwen4.sh --help` to see all presets and env overrides (`CTX`, `KV`, `IDX_KV`, `KV_HOST_PINNED`, `UB`).

### Step 4 — Connect OpenCode (or Any OpenAI Client)

Drop [`rtx3090/opencode.example.json`](rtx3090/opencode.example.json) into `~/.config/opencode/opencode.json`.

> **Tip for coding agents:** Set your client's `"context"` limit **~16K–48K below** `llama-server`'s `-c` (`245760` for `256k`, `500000` for `512k`, or `1000000` for `1m` / `1m-q8`) so auto-compaction always triggers with comfortable headroom for thinking + summary generation.

---

## Under the Hood: Ampere SM86 Engineering

Why did a 35B MoE + 20.5B Engram + 5-layer DFlash2 draft model jump **+40% overall** and **+71% at 170K context** on the exact same RTX 3090? Because we systematically hunted down every bottleneck in Nsight Systems until the GPU hit its physical GDDR6X bandwidth wall (**926 GB/s** on `lm_head`, **~860 GB/s** on MoE experts):

1. **In-Place Repacked SM86 PTX Streaming GEMMs** ([`mmq-stream.cu`](ggml/src/ggml-cuda/mmq-stream.cu)) — Repacks `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` weights on GPU at load time into 16-row coalesced `int4` tiles for `mma.sync.aligned.m16n8k32`, with multi-CTA Split-K for narrow projections and zero register spills (`Q8_0`: `2.32 → 1.61 ms/step`, `Q6_K lm_head`: **926 GB/s**).
2. **Direct QSA L2 Sparse Mask Fusion** ([`fattn-gqaq.cuh`](ggml/src/ggml-cuda/fattn-gqaq.cuh), [`fattn-gqaq.cu`](ggml/src/ggml-cuda/fattn-gqaq.cu), [`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu)) — Replaces `600 MB/step` of dense F16 `-inf` mask writes/reads at 170K ctx with a `170 KB` L2 bitset compacted directly in-place into `sel->data` (`-0.78 ms/step` at 170K, **100% bit-identical**).
3. **1-Shot Pinned Staging Host→GPU Scatter** ([`ggml-backend.cpp`](ggml/src/ggml-backend.cpp), [`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu)) — Batches all user inputs + CPU Engram split outputs into one 256 KiB pinned H2D `cudaMemcpyAsync` + one vectorized `k_scatter_staged_tensors` kernel, cutting `cudaStreamSynchronize` from **`43 → 9.9`/step** and upload latency from **`512 µs → 35 µs` (14.7× faster)**.
4. **11-Bit Early-Exit & 2-Kernel Exact 248K Top-K** ([`top-k.cu`](ggml/src/ggml-cuda/top-k.cu)) — Fused single-CTA 11-bit radix select for QSA pool selection (**7.4× faster**) + 2-kernel block-select/merge for the 248K-vocab sampler (`70 → 14` launches/step, exact lowest-index tie-breaking).
5. **Sparse `Q8_0 RP=64` Flash Attention & Tile-Shared Indexer** ([`fattn-gqaq.cuh`](ggml/src/ggml-cuda/fattn-gqaq.cuh), [`lightning-indexer.cu`](ggml/src/ggml-cuda/lightning-indexer.cu)) — Fits `Q8_0` KV `RP=64` inside SM86's 99 KiB smem limit (`MT_SLOT=8`), unlocking `tree=7/8` speculative verification on `Q8_0` KV alongside O(1) contiguous kpool indexing.
6. **Inline Prequantization & Hyper-Connection / LM-Head Fusions** ([`dsv4-hc.cu`](ggml/src/ggml-cuda/dsv4-hc.cu), [`mmq-stream.cu`](ggml/src/ggml-cuda/mmq-stream.cu), [`norm.cu`](ggml/src/ggml-cuda/norm.cu), [`unary.cu`](ggml/src/ggml-cuda/unary.cu), [`ssm-conv.cu`](ggml/src/ggml-cuda/ssm-conv.cu), [`gated_delta_net.cu`](ggml/src/ggml-cuda/gated_delta_net.cu), [`tree-verify.cu`](ggml/src/ggml-cuda/tree-verify.cu), [`dflash2.cpp`](src/models/dflash2.cpp)) — Fuses `Q8_1` prequant into `dsv4_hc_pre`, `rms_norm_mul`, `silu`, and `swiglu` (`375 → 42` quant calls/step); fuses `{SIGMOID, SCALE, DSV4_HC_POST} -> RMS_NORM -> MUL (+ Q8_1)` (`HC_POST_NORM`), `MUL_MAT(Q6_K) -> DSV4_HC_PRE_GATED (+ Q8_1)` (`HC_UP_MIX`), and DFlash2 `Q6_K` LM-head + warp-register Top-16 + unary gather (`LMHEAD_TOPK`, eliminating full 16 MB logit writeback); plus GDN sigmoid gates, `shexp_gate_mul_add`, and lazy tree-state commit/rollback.
7. **4-Warp Vectorized `F32` & `BF16` Narrow GEMMs** ([`mmvf.cu`](ggml/src/ggml-cuda/mmvf.cu)) — `k_mmvf_f32_row4w` and `k_mmvf_bf16_row4w` saturate all 82 SMs on MoE routers (`256` rows), shared-expert gates (`1` row), and QSA `BF16` indexer projections (`128` & `512` rows).
8. **Hybrid DFlash2 Tree + LZ77 Speculative Decoding** ([`common/speculative.cpp`](common/speculative.cpp)) — `DFlash2 Q8_0` (`tree=7, n=5`) drafts novel reasoning while O(1) LZ77 (`n=10, m=15, cooldown=2`) bursts up to **887 tok/s** on edits and verbatim code — 100% lossless exact rejection sampling.
9. **Hybrid GPU-Indexer + Pinned Host-RAM QSA KV (1M Context)** ([`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu), [`fattn-gqaq.cu`](ggml/src/ggml-cuda/fattn-gqaq.cu), [`fattn.cu`](ggml/src/ggml-cuda/fattn.cu), [`llama-kv-cache.cpp`](src/llama-kv-cache.cpp), [`llama-memory-hybrid-idx.cpp`](src/llama-memory-hybrid-idx.cpp)) — Adds a UVA-mapped pinned host buffer type (`CUDA0_MappedHost`) with zero graph splits, keeps the QSA indexer in RTX 3090 VRAM (`LLAMA_IDX_TYPE_K`), and streams only the QSA-selected `top_k = 2,048` cells per layer over PCIe via coalesced `int4` gather (`k_qsa_gather_kv_host_to_vram`) with 8-token prefill slicing and zero `f16_extra` VRAM blowup.

---

## Verification & 100% Lossless Parity

Every custom CUDA kernel is verified against `llama.cpp`'s CPU FP32 reference and end-to-end 170K parity tests:

| Suite | Result | Coverage |
|---|---:|---|
| `test-backend-ops -o MUL_MAT -p "type_a=(f32\|q8_0)"` | **412 / 412 OK** | `k_stream_q8_0`, `k_mmvf_f32_row4w`, Split-K & tail rows |
| `test-backend-ops -o MUL_MAT -p "type_a=bf16"` | **239 / 239 OK** | `k_mmvf_bf16_row4w` (`k_proj`, `q_proj`) |
| `test-backend-ops -o MUL_MAT_ID -p "type_a=q8_0"` | **83 / 83 OK** | MoE indexed streaming |
| `test-backend-ops -o TOP_K` | **534 / 534 OK** | `ncols=248320`, `inf=1`, `ties=1` deterministic tiebreak |
| `test-backend-ops -o FLASH_ATTN_EXT` (`hsk=256`) | **16 / 16 OK** | `Q8_0` & `Q4_0` KV, `n_kv_max=2048` |
| `test-backend-ops -o DSV4_HC_PRE / DSV4_HC_POST` | **29 / 29 OK** | Fused prequant & `{SIGMOID, SCALE, HC_POST}` |
| **170K Context Direct-Mask Parity (`temp=0.0`)** | **100% Bit-Identical** | Exact same tokens, tool calls, and draft acceptance (`72/319`) |
| **Pinned Host KV vs VRAM KV Parity (`temp=0.0`, `ub=8`)** | **100% Bit-Identical** | Dense (`<4K`) & sparse (`>4K`, `direct_qsa_mask`, `tree=7`) |
| **`compute-sanitizer` (`memcheck` + `racecheck`)** | **0 Errors / 0 Hazards** | `HC_POST_NORM`, `HC_UP_MIX`, `LMHEAD_TOPK` fused kernels |

<details>
<summary><b>Tuning Presets, Optional OC & A/B Debug Toggles</b></summary>

### RTX 3090 Context & Tree Presets

| Preset | Command | VRAM | Host KV RAM | Notes |
|---|---|---:|---:|---|
| **256K `Q4_0` KV** *(default)* | `./rtx3090/serve_qwen4.sh` | `~23.3 GiB` | `0` | Max prefill (`4,000+ t/s`) & coding speed (`216+ t/s`) |
| **192K `Q8_0` KV** | `./rtx3090/serve_qwen4.sh --preset 192k-q8` | `~23.1 GiB` | `0` | Lossless all-VRAM KV precision |
| **512K Hybrid `Q4_0` KV** | `./rtx3090/serve_qwen4.sh --preset 512k` | `~22.0 GiB` | `2.8 GiB` | GPU indexer + pinned host KV (`-ub 512`, fits 32 GB RAM) |
| **1M Hybrid `Q4_0` KV** | `./rtx3090/serve_qwen4.sh --preset 1m` | `~22.5 GiB` | `5.6 GiB` | Full `1,048,576` ctx (`233 t/s` short, `168–178 t/s` @ 65–126K) |
| **1M Hybrid `Q8_0` KV** | `./rtx3090/serve_qwen4.sh --preset 1m-q8` | `~22.5 GiB` | `10.6 GiB` | Lossless `Q8_0` 1M host KV + `Q4_0` GPU indexer (`131 t/s` @ 65K) |
| **Lowest Latency Tree** | `SPEC_TREE=6 NDRAFT=4 ./rtx3090/serve_qwen4.sh` | `~23.3 GiB` | `0` | `11.51 ms/step` @ 23K ctx |

### Optional RTX 3090 Clock Offset
Because decode is 99% GDDR6X memory-bandwidth-bound, our benchmarks used a stable **`+90 MHz core / +1400 MHz memory`** offset (+6–7% decode throughput). Stock clocks work out of the box at `~198–205 tok/s`.

### Runtime A/B Debug Toggles
- `LLAMA_KV_HOST_PINNED=1` — place main QSA KV in `CUDA0_MappedHost` pinned host RAM (keep indexer in VRAM)
- `LLAMA_IDX_TYPE_K=q4_0|q8_0|f16` — override QSA indexer KV cache quant independently of main KV (`-ctk`)
- `GGML_CUDA_NO_QSA_DIRECT_MASK=1` — disable Direct QSA L2 Sparse Mask Fusion
- `GGML_CUDA_NO_STAGED_SET=1` — disable 1-shot pinned staging H2D scatter
- `GGML_CUDA_NO_FUSED_TOPK=1` — disable 11-bit & 2-kernel Top-K kernels
- `GGML_CUDA_NO_HC_POST_NORM_FUSION=1` — disable fused `HC_POST -> RMS_NORM -> MUL`
- `GGML_CUDA_NO_HC_UP_MIX_FUSION=1` — disable fused `MUL_MAT(w_up) -> DSV4_HC_PRE_GATED`
- `GGML_CUDA_NO_LMHEAD_TOPK_FUSION=1` — disable fused DFlash2 `Q6_K` LM-head + Top-16 + gather
- `GGML_CUDA_HC_DOWN_SILU_FUSION=1` — opt-in fused `MUL_MAT(w_down) -> SCALE -> SILU`
- `GGML_CUDA_NO_GQAQ=1` / `GGML_CUDA_NO_GQAQ_SPARSE=1` — disable `fattn-gqaq` / sparse path

</details>

---

## Credits & License

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (base commit `ad9d9e8`; upstream docs preserved in [`README.llama.cpp.md`](README.llama.cpp.md)). Licensed under the [MIT License](LICENSE).

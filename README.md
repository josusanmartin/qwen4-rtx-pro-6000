<div align="center">

<img src="assets/twitter-card.png" alt="Qwen4-35B-A3B on a Single RTX 3090 — 216.6 tok/s Coding Engine" width="100%" />

<br />
<br />

# Qwen4-35B-A3B on a Single RTX 3090

### **216+ tok/s Coding · 233.6 tok/s @ 170K Context · 887 tok/s Peak · 256K Window · 100% Lossless**

<p>
  <img src="https://img.shields.io/badge/GPU-Single_RTX_3090_24GB_(SM86)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="RTX 3090 24GB" />
  <img src="https://img.shields.io/badge/Live_Coding_Avg-216.6_tok%2Fs-2563EB?style=for-the-badge" alt="216.6 tok/s" />
  <img src="https://img.shields.io/badge/170K_Context-233.6_tok%2Fs_(+71%25)-C6EC0A?style=for-the-badge&labelColor=0B0F19" alt="233.6 tok/s @ 170K" />
  <img src="https://img.shields.io/badge/GDDR6X_Wall-926_GB%2Fs_(99%25)-0F172A?style=for-the-badge" alt="926 GB/s" />
  <img src="https://img.shields.io/badge/Sampling-100%25_Lossless_Exact-10B981?style=for-the-badge" alt="100% Lossless" />
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge" alt="MIT License" />
</p>

**A single 5-year-old RTX 3090 (24 GB)** running **Qwen4-35B-A3B (`UD-IQ4_XS`)** with **256K context**, **RAM-resident 20.5B Engram embeddings**, and **exact `temp=1.0, top-p=0.95, top-k=20` sampling** — hitting **99% of GDDR6X memory bandwidth** via custom Ampere SM86 CUDA kernels on top of [`llama.cpp`](README.llama.cpp.md).

[Quick Start (5 min)](#-quick-start-rtx-3090) · [Live Telemetry](#-live-production-proof-119m-coding-tokens) · [Benchmarks](#-rtx-3090-benchmarks) · [How It Works](#-under-the-hood-ampere-sm86-engineering) · [Verification](#-verification--100-lossless-parity)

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
| **Prompt Prefill** *(12K / 80K / 170K ctx)* | **`3,537 – 3,972 tok/s`** | Fast TTFT even on giant codebases |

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

### Step 3 — Launch `llama-server`

[`rtx3090/serve_qwen4.sh`](rtx3090/serve_qwen4.sh) starts an OpenAI-compatible server (`/v1/chat/completions`, `/v1/responses`) on `http://127.0.0.1:8081`:

```bash
# Default: 256K context (262,144) in Q4_0 KV — ~21.8 GB VRAM, ideal for long coding sessions
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh

# Optional: 192K context (196,608) in lossless Q8_0 KV — ~23.1 GB VRAM
MODEL_DIR=./models/qwen4-35b-a3b CTX=196608 KV=q8_0 ./rtx3090/serve_qwen4.sh
```

> Multi-GPU machine where your RTX 3090 isn't GPU 0? Pass `GPU_ID=1`.

### Step 4 — Connect OpenCode (or Any OpenAI Client)

Drop [`rtx3090/opencode.example.json`](rtx3090/opencode.example.json) into `~/.config/opencode/opencode.json`.

> **Tip for coding agents:** Set your client's `"context"` limit **~16K below** `llama-server`'s `-c` (`245760` for `-c 262144`, or `180000` for `-c 196608`) so auto-compaction always triggers with `50K+` tokens of headroom for thinking + summary generation.

---

## Under the Hood: Ampere SM86 Engineering

Why did a 35B MoE + 20.5B Engram + 5-layer DFlash2 draft model jump **+40% overall** and **+71% at 170K context** on the exact same RTX 3090? Because we systematically hunted down every bottleneck in Nsight Systems until the GPU hit its physical GDDR6X bandwidth wall (**926 GB/s** on `lm_head`, **~860 GB/s** on MoE experts):

1. **In-Place Repacked SM86 PTX Streaming GEMMs** ([`mmq-stream.cu`](ggml/src/ggml-cuda/mmq-stream.cu)) — Repacks `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` weights on GPU at load time into 16-row coalesced `int4` tiles for `mma.sync.aligned.m16n8k32`, with multi-CTA Split-K for narrow projections and zero register spills (`Q8_0`: `2.32 → 1.61 ms/step`, `Q6_K lm_head`: **926 GB/s**).
2. **Direct QSA L2 Sparse Mask Fusion** ([`fattn-gqaq.cuh`](ggml/src/ggml-cuda/fattn-gqaq.cuh), [`fattn-gqaq.cu`](ggml/src/ggml-cuda/fattn-gqaq.cu), [`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu)) — Replaces `600 MB/step` of dense F16 `-inf` mask writes/reads at 170K ctx with a `170 KB` L2 bitset compacted directly in-place into `sel->data` (`-0.78 ms/step` at 170K, **100% bit-identical**).
3. **1-Shot Pinned Staging Host→GPU Scatter** ([`ggml-backend.cpp`](ggml/src/ggml-backend.cpp), [`ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu)) — Batches all user inputs + CPU Engram split outputs into one 256 KiB pinned H2D `cudaMemcpyAsync` + one vectorized `k_scatter_staged_tensors` kernel, cutting `cudaStreamSynchronize` from **`43 → 9.9`/step** and upload latency from **`512 µs → 35 µs` (14.7× faster)**.
4. **11-Bit Early-Exit & 2-Kernel Exact 248K Top-K** ([`top-k.cu`](ggml/src/ggml-cuda/top-k.cu)) — Fused single-CTA 11-bit radix select for QSA pool selection (**7.4× faster**) + 2-kernel block-select/merge for the 248K-vocab sampler (`70 → 14` launches/step, exact lowest-index tie-breaking).
5. **Sparse `Q8_0 RP=64` Flash Attention & Tile-Shared Indexer** ([`fattn-gqaq.cuh`](ggml/src/ggml-cuda/fattn-gqaq.cuh), [`lightning-indexer.cu`](ggml/src/ggml-cuda/lightning-indexer.cu)) — Fits `Q8_0` KV `RP=64` inside SM86's 99 KiB smem limit (`MT_SLOT=8`), unlocking `tree=7/8` speculative verification on `Q8_0` KV alongside O(1) contiguous kpool indexing.
6. **Inline Prequantization & Epilogue Fusions** ([`dsv4-hc.cu`](ggml/src/ggml-cuda/dsv4-hc.cu), [`norm.cu`](ggml/src/ggml-cuda/norm.cu), [`unary.cu`](ggml/src/ggml-cuda/unary.cu), [`ssm-conv.cu`](ggml/src/ggml-cuda/ssm-conv.cu), [`gated_delta_net.cu`](ggml/src/ggml-cuda/gated_delta_net.cu), [`tree-verify.cu`](ggml/src/ggml-cuda/tree-verify.cu)) — Fuses `Q8_1` prequant into `dsv4_hc_pre`, `rms_norm_mul`, `silu`, and `swiglu` (`375 → 42` quant calls/step), fuses `{SIGMOID, SCALE, DSV4_HC_POST}`, GDN sigmoid gates, `shexp_gate_mul_add`, and lazy tree-state commit/rollback.
7. **4-Warp Vectorized `F32` & `BF16` Narrow GEMMs** ([`mmvf.cu`](ggml/src/ggml-cuda/mmvf.cu)) — `k_mmvf_f32_row4w` and `k_mmvf_bf16_row4w` saturate all 82 SMs on MoE routers (`256` rows), shared-expert gates (`1` row), and QSA `BF16` indexer projections (`128` & `512` rows).
8. **Hybrid DFlash2 Tree + LZ77 Speculative Decoding** ([`common/speculative.cpp`](common/speculative.cpp)) — `DFlash2 Q8_0` (`tree=7, n=5`) drafts novel reasoning while O(1) LZ77 (`n=10, m=15, cooldown=2`) bursts up to **887 tok/s** on edits and verbatim code — 100% lossless exact rejection sampling.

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

<details>
<summary><b>Tuning Presets, Optional OC & A/B Debug Toggles</b></summary>

### RTX 3090 Context & Tree Presets

| Preset | Command | VRAM | Notes |
|---|---|---:|---|
| **256K `Q4_0` KV** *(default)* | `./rtx3090/serve_qwen4.sh` | `~21.8 GB` | Best for long agent sessions & compaction headroom |
| **192K `Q8_0` KV** | `CTX=196608 KV=q8_0 ./rtx3090/serve_qwen4.sh` | `~23.1 GB` | Maximum lossless KV precision |
| **Lowest Latency Tree** | `SPEC_TREE=6 NDRAFT=4 ./rtx3090/serve_qwen4.sh` | `~21.8 GB` | `11.51 ms/step` @ 23K ctx |

### Optional RTX 3090 Clock Offset
Because decode is 99% GDDR6X memory-bandwidth-bound, our benchmarks used a stable **`+90 MHz core / +1400 MHz memory`** offset (+6–7% decode throughput). Stock clocks work out of the box at `~198–205 tok/s`.

### Runtime A/B Debug Toggles
- `GGML_CUDA_NO_QSA_DIRECT_MASK=1` — disable Direct QSA L2 Sparse Mask Fusion
- `GGML_CUDA_NO_STAGED_SET=1` — disable 1-shot pinned staging H2D scatter
- `GGML_CUDA_NO_FUSED_TOPK=1` — disable 11-bit & 2-kernel Top-K kernels
- `GGML_CUDA_NO_GQAQ=1` / `GGML_CUDA_NO_GQAQ_SPARSE=1` — disable `fattn-gqaq` / sparse path

</details>

---

## Credits & License

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (base commit `ad9d9e8`; upstream docs preserved in [`README.llama.cpp.md`](README.llama.cpp.md)). Licensed under the [MIT License](LICENSE).

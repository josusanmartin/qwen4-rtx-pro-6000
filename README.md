# Qwen4-35B-A3B on a Single RTX 3090 — 210+ tok/s Coding Engine

High-throughput **RTX 3090 (24 GB, Ampere SM86)** fork of [`llama.cpp`](README.llama.cpp.md) engineered specifically to run **Qwen4-35B-A3B (`UD-IQ4_XS`)** with **up to 256K context**, **RAM-resident 20.5B Engram embeddings**, and **100% lossless exact sampling** (`temp=1.0, top-p=0.95, top-k=20`) at **210+ tok/s** on real multi-turn coding sessions — hitting **860–926 GB/s** on the 3090's GDDR6X memory bus.

- **211.5–216.6 tok/s** sustained average on real coding sessions (`12K → 170K` context, `temp=1.0` exact)
- **233.6 tok/s** at **170K context** (`temp=1.0`), **244.2 tok/s** at **80K context** (`temp=0.0`)
- **630.6 tok/s** on full C++ file edits · **816.3 tok/s** on verbatim code/doc bursts
- **11.5–11.8 ms/step** end-to-end wall time (`9.79 ms` GPU compute for 40 target layers + 5 DFlash2 layers + 248K vocab + sampler verifying a 7-token speculative tree)
- **3,500–4,000 tok/s** prompt prefill even at 80K–170K context
- **100% lossless** exact tree rejection sampling — zero quality degradation, zero approximation hacks

> **Scope:** Every kernel, launch geometry, shared-memory layout, and tuning preset in this repository is built and profiled specifically for a **single NVIDIA GeForce RTX 3090 24 GB (SM86, 82 SMs, 99 KiB smem/SM, 936 GB/s GDDR6X)**.

---

## Real-World RTX 3090 Benchmarks

All coding replay numbers below were measured on a **single RTX 3090 24 GB** (`UD-IQ4_XS` merged shard 1 + `Q8_0` DFlash2 draft, `196K Q8_0` KV cache, exact sampling `temp=1.0, top-p=0.95, top-k=20`, `+90 MHz core / +1400 MHz mem` offset) replaying real multi-turn coding agent calls spanning **12K, 23K, 80K, and 170K context**:

| Optimization Stage | Coding Replay Avg (`temp=1.0`) | 23K ctx Step Time | 170K ctx Speed / Step | GPU Kernels / Step | `cudaStreamSync` / Step |
|---|---:|---:|---:|---:|---:|
| Baseline (`dense fattn`, `tree=6, n=4`) | `151.0 tok/s` | — | `136.3 tok/s` (`19.67 ms`) | `~3,150` | `~45+` |
| Round 1–2 (Sparse QSA + 64-blk compact + `Q8_0 RP=64`) | `187.9 tok/s` | `14.67 ms` | `203.5 tok/s` (`15.2 ms`) | `3,059` | `43` |
| Round 3–5 (Repacked `Q8_0` stream + prequant + 11-bit Top-K + GDN/shexp fusions) | `211.2 tok/s` | `12.70 ms` | `197.3 tok/s` (`14.09 ms`) | `2,255` | `43` |
| Round 6 (`Q8_0` unroll fix + `k_mmvf_f32_row4w` + Direct QSA Sparse Mask) | `209.1 tok/s` | `12.12 ms` | `204.4 tok/s` (`13.31 ms`) | `2,120` | `43` |
| **Round 7 (`tree=7, n=5`, Final)** (1-shot pinned H2D scatter + 2-kernel 248K Top-K + `BF16` row4w) | **`211.5 tok/s`** *(12.4K tok)* | **`11.81 ms`** (`11.51 ms` w/ `tree=6`) | **`233.6 tok/s`** (`+71%` vs base) | **`~2,004`** | **`9.9`** |

### Additional Verified Workloads (Same RTX 3090)

| Workload | Throughput | Notes |
|---|---:|---|
| Live OpenCode coding session (50 turns, 88.8K tok, up to 160K+ ctx) | **`216.6 tok/s`** | `13.24 ms/step` avg, `2.87 tok/step`, `362.7 tok/s` peak 3s burst |
| Full C++ file edit (1,024 tok) | **`630.6 tok/s`** | `mean_len = 12.04` via hybrid LZ77 + DFlash2 |
| Verbatim code / doc block (1,024 tok) | **`816.3 tok/s`** | `mean_len = 14.83` |
| Deterministic coding replay (`temp=0.0`, `tree=7, n=5`) | **`216.0 tok/s` avg** | `244.2 tok/s` @ 80K ctx, `215.1 tok/s` @ 170K ctx |
| Prompt Prefill (`12K → 80K → 170K` ctx) | **`3,537 – 3,972 tok/s`** | `Q8_0` / `Q4_0` KV |

---

## Hardware & Model Requirements

- **GPU:** Single **NVIDIA GeForce RTX 3090 (24 GB VRAM)**
- **System RAM:** **32 GB minimum** (64 GB recommended — shard 2 holds the 11 GiB 20.5B Engram `per_layer_token_embd` table in CPU RAM via `-ot per_layer_token_embd=CPU`, plus `--cache-ram 16384` for fast prefix cache reuse)
- **Software:** Linux, CUDA Toolkit 12.x (`nvcc`), CMake 3.18+, Ninja or Make, Python 3.8+ (stdlib only for the merger)
- **Model Files** (place in `./models/qwen4-35b-a3b/` or point `MODEL_DIR` at your folder):
  - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (~20 GiB — GPU weights)
  - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (~11 GiB — CPU RAM Engram table)
  - `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (~412 MiB — DFlash2 speculative draft model)

---

## Quick Start (RTX 3090)

### 1. Clone & Build for SM86 (RTX 3090)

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

### 2. Losslessly Fuse Shard 1 Weights (One-Time, ~15 Seconds)

[`rtx3090/merge_qwen4.py`](rtx3090/merge_qwen4.py) losslessly concatenates three pairs/triples of weights in shard 1 so each pair executes in a single GEMM with one input quantization instead of two or three:

- `40×` `ffn_gate_exps + ffn_up_exps` → `ffn_gate_up_exps`
- `40×` `ffn_gate_shexp + ffn_up_shexp` → `ffn_gate_up_shexp`
- `10×` `attn_q + attn_k + attn_v` → `attn_qkv`

It copies raw quantized blocks byte-for-byte (100% bit-identical) and patches `split.tensors.count` automatically:

```bash
MODEL_DIR=./models/qwen4-35b-a3b

python3 rtx3090/merge_qwen4.py \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf"

# Symlink shard 2 next to the merged shard 1 so llama.cpp loads both shards seamlessly
ln -sf \
  "$(realpath "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")" \
  "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00002-of-00002.gguf"
```

### 3. Launch the Server

[`rtx3090/serve_qwen4.sh`](rtx3090/serve_qwen4.sh) exposes an OpenAI-compatible API (`/v1/chat/completions`, `/v1/responses`) on `http://127.0.0.1:8081`:

```bash
# Default: 256K context (262,144) in Q4_0 KV — best for long coding agent sessions & compaction headroom
MODEL_DIR=./models/qwen4-35b-a3b ./rtx3090/serve_qwen4.sh

# Alternative: 192K context (196,608) in lossless Q8_0 KV
MODEL_DIR=./models/qwen4-35b-a3b CTX=196608 KV=q8_0 ./rtx3090/serve_qwen4.sh
```

Multi-GPU box where your RTX 3090 isn't GPU 0? Pass `GPU_ID=1` (PCI bus ordering).

### 4. Connect OpenCode (or Any OpenAI-Compatible Client)

See [`rtx3090/opencode.example.json`](rtx3090/opencode.example.json).

> **Important for coding agents (OpenCode, etc.):** Always set the client's `"context"` limit **~16K below** `llama-server`'s `-c` value (e.g., `245760` for `-c 262144`, or `180000` for `-c 196608`). If the client thinks the window is equal to or larger than `-c`, auto-compaction can trigger too late and hit `finish_reason: length` mid-summary.

---

## Deep Dive: How We Hit 210+ tok/s on RTX 3090 (SM86)

Every microsecond of a `11.66 ms` steady-state decode step (verifying a 7-token speculative tree at 23K context) breaks down cleanly:

| Component | Time / Step | Share | Effective Bandwidth / Detail |
|---|---:|---:|---|
| 40-layer Qwen4 target GPU (`CUDA Graphs`) | `9.14 ms` | `78.4%` | `lm_head` Q6_K at **926 GB/s**, MoE `IQ4_XS` at **~860 GB/s** |
| 5-layer DFlash2 draft GPU + vocab selector | `1.45 ms` | `12.4%` | `807 MB` weights read (`255 MB` layers + `135 MB` selector + `417 MB` shared `lm_head`) |
| CPU / Host gaps (Engram PLE + tree verify + H2D/D2H) | `1.07 ms` | `9.2%` | Cut from `1.56 ms` via 1-shot pinned scatter staging |
| **Total wall time per 7-token spec step** | **`11.66 ms`** | **`100%`** | At `2.4–2.9 tok/step` → **`205–245+ tok/s`** |

### Key SM86 Optimizations Included

1. **In-Place Repacked Ampere PTX Streaming GEMMs (`mmq-stream.cu` / `mmq-stream.cuh`)**
   - Repacks `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` weights in-place on GPU at load time into 16-row coalesced `int4` tiles tailored for SM86 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
   - Multi-CTA Split-K (`k_stream_q8_0`) with tail-row handling for narrow projections (`ntiles <= 32`) and 1-warp/CTA dispatch for single-superblock `Q6_K` layers.
   - Zero register spills (`MINBLK=4`, unrolled `j=0..3` with single activation/scale load), hitting **~926 GB/s** on `output.weight` (`Q6_K`) and **~860 GB/s** on MoE experts (`IQ4_XS`).

2. **Direct QSA Sparse Mask Fusion (`fattn-gqaq.cuh`, `fattn-gqaq.cu`, `fattn.cu`, `ggml-cuda.cu`)**
   - At 170K context, Qwen4's 10 QSA sparse attention layers previously wrote `200 MB` of F16 `-inf` masks (`top_k_mask`) and read `400 MB` back (`compact_mask`) = `600 MB` of wasted VRAM traffic per step.
   - We intercept `FILL(0.0f) → TOP_K_MASK → FLASH_ATTN_EXT` at graph capture time, build a `170 KB` L2-resident `uint32_t word_qmask` bitset (`1 byte` per KV cell for up to `T <= 8` tree queries), vector-compact `(sparse_idx[], uint8_t sparse_qmask[], n_active)` directly into the first `~72 KB` of `sel->data`, and stream contiguous 1-byte masks inside `fattn_gqaq` (`-0.78 ms/step` at 170K, 100% bit-identical).

3. **Sparse `Q8_0` `RP=64` Flash Attention & Tile-Shared `Q8_0` Lightning Indexer (`fattn-gqaq.cuh`, `lightning-indexer.cu`, `llama-memory-hybrid-idx.cpp`)**
   - Fits `Q8_0` KV `RP=64` (up to `T=8, G=8`) inside SM86's 99 KiB shared-memory limit (`MT_SLOT=8`), unlocking `tree=7` and `tree=8` speculative verification on `Q8_0` KV without falling back to slow generic kernels.
   - Zero-copy `Q8_0` indexer scoring + O(1) contiguous kpool indexing (`is_kpool_contiguous_dense`).

4. **1-Shot Pinned Staging Host→GPU Upload (`ggml-backend.cpp`, `ggml-cuda.cu`)**
   - In mixed CPU/GPU graphs (CPU Engram split 0 → CUDA split 1), `ggml_backend_sched_copy_input` previously called `cudaStreamSynchronize` **3× per inter-split tensor** (`43.0` syncs/step) plus `21` separate pageable H2D `cudaMemcpyAsync` calls (`512 µs/step`).
   - We batch **all** host-memory split inputs (user inputs + CPU-split outputs) into a single `set_tensor_n` call, pack them into a persistent 256 KiB pinned staging buffer, issue **one** `cudaMemcpyAsync` + **one** vectorized `k_scatter_staged_tensors` kernel + **one** sync — cutting `43 → 9.9` syncs/step and `512 µs → 35 µs` (**14.7× faster**).

5. **11-Bit Early-Exit Top-K + 2-Kernel Exact 248K-Vocab Top-K (`top-k.cu`)**
   - Single-kernel 11-bit MSB radix select with parallel suffix scan for `ncols <= 65536` (QSA indexer pool selection: **7.4× faster**, `100 → 10` calls/step).
   - 2-kernel block-select + ascending-index merge (`top_k_smallk_block` + `top_k_smallk_merge`) for `ncols > 65536, k <= 64` (248K-vocab backend sampler: `70 → 14` launches/step, `-91 µs/step`), preserving exact lowest-index tie-breaking.

6. **Aggressive Epilogue & Prequantization Fusions (`dsv4-hc.cu`, `norm.cu`, `unary.cu`, `ssm-conv.cu`, `gated_delta_net.cu`, `ggml-cuda.cu`, `qwen4exp.cpp`)**
   - Inline `Q8_1` prequantization fused directly into `dsv4_hc_pre`, `rms_norm_mul`, `silu` (with folded `scale(0.25)`), and `swiglu` (`quantize_mmq_few_q8_1` dropped **9.1×**: `375 → 42` calls/step).
   - 3-op `{SIGMOID, SCALE, DSV4_HC_POST}` fusion, `SIGMOID` folded into `rms_norm_mul_silu_gate` for all 30 GDN layers, and fused `shexp_gate_mul_add_f32` for all 40 FFN layers.
   - Lazy GDN / conv / PLE tree-state commit & rollback (`tree-verify.cu`, `gated_delta_net.cu`) eliminating per-step state copy overhead across speculative trees.

7. **Vectorized 4-Warp `F32` & `BF16` Narrow GEMMs (`mmvf.cu`)**
   - `k_mmvf_f32_row4w` and `k_mmvf_bf16_row4w` launch 1 four-warp `float4`/`uint4` CTA per row (`__launch_bounds__(128, 8)`), saturating all 82 SMs on narrow matrices (`ffn_gate_inp` 256 rows, `ffn_gate_inp_shexp` 1 row, `indexer.k_proj` 128 rows, `indexer.q_proj` 512 rows) instead of launching 4–16 under-occupied cuBLAS/MMF blocks.

8. **Hybrid Speculative Decoding (`common/speculative.cpp`, `tools/server/server-context.cpp`)**
   - Combines **DFlash2 `Q8_0` tree drafting** (`LLAMA_SPEC_TREE=7, --spec-draft-n-max 5`) for novel reasoning/prose with **O(1) LZ77 n-gram lookup** (`n=10, m=15, cooldown=2`) for verbatim code edits and refactoring — verified under exact rejection sampling (`-bs`, `temp=1.0, top-p=0.95, top-k=20`).

---

## Verification & Correctness

All custom CUDA kernels are verified against `llama.cpp`'s CPU FP32 reference via `test-backend-ops` and end-to-end deterministic parity tests:

- `MUL_MAT` (`f32`, `q8_0`): **412 / 412 passed**
- `MUL_MAT` (`bf16`): **239 / 239 passed**
- `MUL_MAT_ID` (`q8_0`): **83 / 83 passed**
- `TOP_K` (including `ncols=248320`, `inf=1`, `ties=1`): **534 / 534 passed**
- `FLASH_ATTN_EXT` (`hsk=256`, `q8_0` & `q4_0`, `n_kv_max=2048`): **16 / 16 passed**
- `DSV4_HC_PRE`: **18 / 18 passed** · `DSV4_HC_POST`: **11 / 11 passed**
- **170K Context Direct-Mask Parity:** 100% **bit-for-bit identical** tokens, reasoning blocks, tool calls, and draft acceptance (`72/319, mean_len=2.33`) comparing `GGML_CUDA_NO_QSA_DIRECT_MASK=1` vs default.

Run the test suite yourself after building:

```bash
./build/bin/test-backend-ops test -o TOP_K
./build/bin/test-backend-ops test -o MUL_MAT -p "type_a=(f32|bf16|q8_0)"
./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -p "hsk=256.*type_K=(q8_0|q4_0)"
```

---

## Tuning & Environment Knobs

### Context & KV Presets (RTX 3090 24 GB)

| Preset | Command | VRAM Used | Best For |
|---|---|---:|---|
| **256K `Q4_0` KV** *(default)* | `./rtx3090/serve_qwen4.sh` | `~21.8 GB` | Long coding agent sessions, wide compaction margin |
| **192K `Q8_0` KV** | `CTX=196608 KV=q8_0 ./rtx3090/serve_qwen4.sh` | `~23.1 GB` | Maximum lossless KV precision |

### Speculative Tree Presets

| Preset | Flags | Behavior |
|---|---|---|
| **Balanced / Deep Coding** *(default)* | `SPEC_TREE=7 NDRAFT=5` | Highest throughput on code/edits & 170K ctx (`211.5–233.6 tok/s`) |
| **Lowest Step Latency** | `SPEC_TREE=6 NDRAFT=4` | Slightly faster single-step latency (`11.51 ms/step` @ 23K) |

### Optional RTX 3090 Clock Offsets
Decode is heavily GDDR6X bandwidth-bound. Our benchmarks were recorded with a modest, stable RTX 3090 offset of **`+90 MHz core / +1400 MHz memory`** (memory offset contributes ~+6–7% decode throughput). Stock clocks work out of the box with zero configuration (`~198–205 tok/s` coding avg).

### A/B Debug Toggles
Every custom fast path can be disabled individually at runtime for A/B benchmarking or parity checks:

- `GGML_CUDA_NO_QSA_DIRECT_MASK=1` — disable Direct QSA Sparse Mask Fusion
- `GGML_CUDA_NO_STAGED_SET=1` — disable 1-shot pinned staging H2D upload
- `GGML_CUDA_NO_FUSED_TOPK=1` — disable 11-bit & 2-kernel Top-K kernels
- `GGML_CUDA_NO_GQAQ=1` / `GGML_CUDA_NO_GQAQ_SPARSE=1` — disable `fattn-gqaq` / sparse mode

---

## Credits & License

Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (base commit `ad9d9e8`). Upstream documentation is preserved in [`README.llama.cpp.md`](README.llama.cpp.md). Licensed under the [MIT License](LICENSE).

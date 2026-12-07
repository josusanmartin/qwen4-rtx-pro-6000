#!/usr/bin/env bash
# Production launcher for our SM120-optimized SGLang Qwen4-35B-A3B-NVFP4 + DFlash2 stack
# on Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96 GB, SM120).
#
# Presets (set PROFILE=balanced | conc1 | conc4 | conc8 | conc16 | ide_edit):
#   balanced (default): DFLASH_BLOCK_SIZE=5, L2_PREFETCH=1, NVFP4 draft lm_head, FP8 draft,
#                       FP8 target lm_head, Fused Triton FP8 hc_mix (M<=128)
#                       -> CONC 1: 306 tok/s dec | CONC 4: 786-790 | CONC 8: 1,212 | CONC 16: 1,498 (1,976 peak)
#   conc1:              DFLASH_BLOCK_SIZE=6, L2_PREFETCH=1 -> CONC 1: 311.4 tok/s sustained dec (366 peak)
#   ide_edit:           DFLASH_BLOCK_SIZE=16, L2_PREFETCH=1 -> Non-thinking IDE file-edit: 747-835 tok/s
set -euo pipefail

PROFILE="${PROFILE:-balanced}"
PORT="${PORT:-30000}"
HOST="${HOST:-127.0.0.1}"
MODEL_PATH="${MODEL_PATH:-/content/models/qwen4-nvfp4}"
DRAFT_PATH="${DRAFT_PATH:-/content/models/qwen4-dflash2}"
VENV="${VENV:-/content/sglang-venv}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$PROFILE" in
  conc1)
    DEF_BS=6; DEF_L2=1; DEF_LDENSE=0; DEF_CG="1 4 8 16"
    ;;
  conc4)
    DEF_BS=5; DEF_L2=1; DEF_LDENSE=1; DEF_CG="1 4 8 16"
    ;;
  conc8|conc16|balanced)
    DEF_BS=5; DEF_L2=1; DEF_LDENSE=0; DEF_CG="1 4 8 16"
    ;;
  ide_edit)
    DEF_BS=16; DEF_L2=1; DEF_LDENSE=0; DEF_CG="1 4"
    ;;
  *)
    echo "Unknown PROFILE=$PROFILE (use balanced|conc1|conc4|conc8|conc16|ide_edit)" >&2
    exit 1
    ;;
esac

export QWEN4_G4_GEMV_CU="${QWEN4_G4_GEMV_CU:-$SCRIPT_DIR/sm120_fp8_gemv.cu}"
export QWEN4_G4_FP4_DRAFT_LMHEAD="${QWEN4_G4_FP4_DRAFT_LMHEAD:-1}"
export QWEN4_G4_FP8_DRAFT="${QWEN4_G4_FP8_DRAFT:-1}"
export QWEN4_G4_FP8_LMHEAD="${QWEN4_G4_FP8_LMHEAD:-1}"
export QWEN4_G4_FP8_HC="${QWEN4_G4_FP8_HC:-1}"
export QWEN4_G4_FP8_DENSE="${QWEN4_G4_FP8_DENSE:-$DEF_LDENSE}"
export QWEN4_G4_FP8_DENSE_MIN_NUMEL="${QWEN4_G4_FP8_DENSE_MIN_NUMEL:-8388608}"
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH="${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-$DEF_L2}"

DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-$DEF_BS}"
CG_BS="${CG_BS:-$DEF_CG}"

if [[ -f "$VENV/bin/activate" ]]; then
  source "$VENV/bin/activate"
fi

echo "[serve_sglang_g4] profile=$PROFILE block_size=$DFLASH_BLOCK_SIZE l2_prefetch=$SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH fp8_large_dense=$QWEN4_G4_FP8_DENSE" >&2

# shellcheck disable=SC2086
exec python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-verify-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --no-ple-offload-embedding \
  --mem-fraction-static "${MEM_FRAC:-0.85}" \
  --chunked-prefill-size "${CHUNK_PREFILL:-8192}" \
  --max-running-requests "${MAX_REQS:-32}" \
  --context-length "${CTX_LEN:-65536}" \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_PATH" \
  --speculative-dflash-block-size "$DFLASH_BLOCK_SIZE" \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --speculative-draft-attention-backend triton \
  --cuda-graph-bs-decode $CG_BS \
  --disable-prefill-cuda-graph \
  --host "$HOST" \
  --port "$PORT" \
  "$@"

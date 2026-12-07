#!/usr/bin/env bash
# Colab G4 (RTX PRO 6000 Blackwell 96 GB, SM120) launcher for Qwen4-35B-A3B
# Keeps 100% of weights + 11 GiB Engram table + all KV caches in 96 GB GDDR7 VRAM!
set -euo pipefail

CONC="${CONC:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVER_BIN="${SERVER_BIN:-$REPO_DIR/build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-/content/models/qwen4-35b-a3b}"

TARGET="${TARGET:-$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf}"
DRAFT="${DRAFT:-$MODEL_DIR/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"

# Default per-concurrency settings (all overrideable via env vars)
case "$CONC" in
  1)
    DEF_NP=1;  DEF_CTX=262144; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=2048; DEF_B=4096
    DEF_SPEC_TREE=7; DEF_NDRAFT=5; DEF_DRAFT_UB=128; DEF_NO_SPEC=0; DEF_NGRAM_M=96; DEF_NGRAM_N=8
    ;;
  4)
    DEF_NP=4;  DEF_CTX=262144; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=2048; DEF_B=4096
    DEF_SPEC_TREE=0; DEF_NDRAFT=2; DEF_DRAFT_UB=128; DEF_NO_SPEC=0; DEF_NGRAM_M=15; DEF_NGRAM_N=10
    ;;
  8)
    DEF_NP=8;  DEF_CTX=524288; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=2048; DEF_B=4096
    DEF_SPEC_TREE=0; DEF_NDRAFT=0; DEF_DRAFT_UB=256; DEF_NO_SPEC=1; DEF_NGRAM_M=15; DEF_NGRAM_N=10
    ;;
  16)
    DEF_NP=16; DEF_CTX=524288; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=2048; DEF_B=4096
    DEF_SPEC_TREE=0; DEF_NDRAFT=0; DEF_DRAFT_UB=256; DEF_NO_SPEC=1; DEF_NGRAM_M=15; DEF_NGRAM_N=10
    ;;
  *)
    DEF_NP="$CONC"; DEF_CTX=262144; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=2048; DEF_B=4096
    DEF_SPEC_TREE=0; DEF_NDRAFT=0; DEF_DRAFT_UB=256; DEF_NO_SPEC=1; DEF_NGRAM_M=15; DEF_NGRAM_N=10
    ;;
esac

NP="${NP:-$DEF_NP}"
CTX="${CTX:-$DEF_CTX}"
KV="${KV:-$DEF_KV}"
IDX_KV="${IDX_KV:-$DEF_IDX_KV}"
UB="${UB:-$DEF_UB}"
BATCH="${BATCH:-$DEF_B}"
SPEC_TREE="${SPEC_TREE:-$DEF_SPEC_TREE}"
NDRAFT="${NDRAFT:-$DEF_NDRAFT}"
DRAFT_UB="${DRAFT_UB:-$DEF_DRAFT_UB}"
NO_SPEC="${NO_SPEC:-$DEF_NO_SPEC}"
NGRAM_M="${NGRAM_M:-$DEF_NGRAM_M}"
NGRAM_N="${NGRAM_N:-$DEF_NGRAM_N}"
ENGRAM_CPU="${ENGRAM_CPU:-0}"

export LLAMA_SPEC_TREE="$SPEC_TREE"
export LLAMA_NGRAM_COOLDOWN="${NGRAM_COOLDOWN:-2}"
export LLAMA_NGRAM_DEEP_N="${NGRAM_DEEP_N:-10}"
export LLAMA_NGRAM_DEEP_CTX="${NGRAM_DEEP_CTX:-65536}"
export LLAMA_KV_HOST_PINNED=0
export LLAMA_IDX_TYPE_K="$IDX_KV"

OT_ARGS=()
if [[ "$ENGRAM_CPU" == "1" ]]; then
    OT_ARGS=(-ot per_layer_token_embd=CPU)
else
    OT_ARGS=(-ot per_layer_token_embd=CUDA0)
fi

SPEC_ARGS=()
if [[ "${NO_SPEC:-0}" != "1" ]]; then
    SPEC_ARGS=(
      -md "$DRAFT"
      --spec-type "${SPEC_TYPE:-ngram-simple,draft-dflash2}"
      --spec-draft-n-max "$NDRAFT"
      --spec-draft-n-ubatch "$DRAFT_UB"
      --spec-draft-sampling "${DRAFT_SAMPLING:-greedy}"
      -bs
      --spec-ngram-simple-size-n "${NGRAM_N:-10}"
      --spec-ngram-simple-size-m "${NGRAM_M:-15}"
    )
fi

echo "[serve_g4] conc=$CONC np=$NP ctx=$CTX kv=$KV idx_kv=$IDX_KV engram_cpu=$ENGRAM_CPU spec_tree=$SPEC_TREE ndraft=$NDRAFT draft_ub=$DRAFT_UB" >&2

exec "$SERVER_BIN" \
  -m "$TARGET" --alias qwen4-35b-a3b \
  -ngl 99 -c "$CTX" -fa on -ctk "$KV" -ctv "$KV" \
  -b "$BATCH" -ub "$UB" -np "$NP" \
  --lazy-mode off \
  "${OT_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  --cache-ram "${CACHE_RAM:-32768}" \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8081}" --no-webui "$@"

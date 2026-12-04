#!/usr/bin/env bash
# Single RTX 3090 (24 GB, SM86) launcher for Qwen4-35B-A3B-UD-IQ4_XS
#
# Presets:
#   Default (256K ctx, Q4_0 KV):  ./rtx3090/serve_qwen4.sh
#   Lossless KV (192K, Q8_0 KV):  CTX=196608 KV=q8_0 ./rtx3090/serve_qwen4.sh
#
# Environment variables:
#   MODEL_DIR   Directory containing the GGUFs (default: ./models/qwen4-35b-a3b)
#   TARGET      Path to shard 1 GGUF (defaults to merged shard if present, else unmerged)
#   DRAFT       Path to dflash2-Qwen4-35B-A3B-Q8_0.gguf
#   SERVER_BIN  Path to llama-server (default: <repo>/build/bin/llama-server)
#   GPU_ID      CUDA device index under PCI_BUS_ID ordering (default: 0)
#   CTX         Context length (default: 262144 for Q4_0 KV; use 196608 for Q8_0 KV)
#   KV          KV cache quant type: q4_0 or q8_0 (default: q4_0)
#   SPEC_TREE   Speculative verify tree width (default: 7; 6 or 7 recommended)
#   NDRAFT      DFlash2 draft depth (default: 5 for tree=7; 4 for tree=6)
#   HOST / PORT Bind host and port (default: 127.0.0.1:8081)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

SERVER_BIN="${SERVER_BIN:-$REPO_DIR/build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/models/qwen4-35b-a3b}"

if [[ -z "${TARGET:-}" ]]; then
  if [[ -f "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf" ]]; then
    TARGET="$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf"
  else
    TARGET="$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
  fi
fi
DRAFT="${DRAFT:-$MODEL_DIR/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"

if [[ ! -x "$SERVER_BIN" ]]; then
  echo "error: llama-server not found at $SERVER_BIN (build first, see README.md)" >&2
  exit 1
fi
if [[ ! -f "$TARGET" ]]; then
  echo "error: target model not found at $TARGET (set MODEL_DIR or TARGET)" >&2
  exit 1
fi
if [[ ! -f "$DRAFT" ]]; then
  echo "error: DFlash2 draft model not found at $DRAFT (set MODEL_DIR or DRAFT)" >&2
  exit 1
fi

export LLAMA_SPEC_TREE="${SPEC_TREE:-7}"
export LLAMA_NGRAM_COOLDOWN="${NGRAM_COOLDOWN:-2}"
export LLAMA_NGRAM_DEEP_N="${NGRAM_DEEP_N:-10}"
export LLAMA_NGRAM_DEEP_CTX="${NGRAM_DEEP_CTX:-65536}"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" exec "$SERVER_BIN" \
  -m "$TARGET" --alias qwen4-35b-a3b \
  -ngl 99 -c "${CTX:-262144}" -fa on -ctk "${KV:-q4_0}" -ctv "${KV:-q4_0}" \
  -b "${BATCH:-2048}" -ub "${UB:-1024}" -np 1 \
  --lazy-mode off -ot per_layer_token_embd=CPU \
  -md "$DRAFT" --spec-type "${SPEC_TYPE:-ngram-simple,draft-dflash2}" \
  --spec-draft-n-max "${NDRAFT:-5}" --spec-draft-n-ubatch 16 \
  --spec-draft-sampling "${DRAFT_SAMPLING:-greedy}" -bs \
  --spec-ngram-simple-size-n "${NGRAM_N:-10}" --spec-ngram-simple-size-m "${NGRAM_M:-15}" \
  --cache-ram "${CACHE_RAM:-16384}" \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8081}" --no-webui "$@"

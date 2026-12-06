#!/usr/bin/env bash
# Single RTX 3090 (24 GB, SM86) launcher for Qwen4-35B-A3B-UD-IQ4_XS
#
# Presets (select via `--preset <name>` or `PRESET=<name>`):
#   256k     (default) 262,144 ctx, all-VRAM Q4_0 KV (~23.3 GiB VRAM, 4,000+ t/s prefill, 216+ t/s coding)
#   192k-q8            196,608 ctx, all-VRAM lossless Q8_0 KV (~23.1 GiB VRAM)
#   512k               524,288 ctx, Hybrid GPU-Indexer (VRAM) + Pinned Host Q4_0 KV (2.8 GiB RAM, ~22.0 GiB VRAM)
#   1m               1,048,576 ctx, Hybrid GPU-Indexer (VRAM) + Pinned Host Q4_0 KV (5.6 GiB RAM, ~22.5 GiB VRAM)
#   1m-q8            1,048,576 ctx, Hybrid GPU-Indexer (Q4_0 VRAM) + Lossless Pinned Host Q8_0 KV (10.6 GiB RAM, ~22.5 GiB VRAM)
#
# Examples:
#   ./rtx3090/serve_qwen4.sh                       # 256K all-VRAM (max prefill & coding speed)
#   ./rtx3090/serve_qwen4.sh --preset 1m           # 1M context on single RTX 3090 (Q4_0 host KV)
#   ./rtx3090/serve_qwen4.sh --preset 1m-q8        # 1M context with lossless Q8_0 host KV
#   PRESET=512k GPU_ID=1 ./rtx3090/serve_qwen4.sh  # 512K hybrid context on GPU 1
#
# Environment overrides (all override the chosen preset if explicitly set):
#   PRESET          Preset name: 256k | 192k-q8 | 512k | 1m | 1m-q8 (default: 256k)
#   MODEL_DIR       Directory containing the GGUFs (default: ./models/qwen4-35b-a3b)
#   TARGET          Path to shard 1 GGUF (defaults to merged shard if present, else unmerged)
#   DRAFT           Path to dflash2-Qwen4-35B-A3B-Q8_0.gguf
#   SERVER_BIN      Path to llama-server (default: <repo>/build/bin/llama-server)
#   GPU_ID          CUDA device index under PCI_BUS_ID ordering (default: 0)
#   CTX             Context length (overrides preset)
#   KV              Main KV cache quant type: q4_0 or q8_0 (overrides preset)
#   IDX_KV          QSA indexer KV quant type: q4_0, q8_0, or f16 (overrides preset)
#   KV_HOST_PINNED  0 = all-VRAM KV, 1 = Hybrid GPU-Indexer + Pinned Host-RAM main KV (overrides preset)
#   UB              Physical micro-batch size -ub (overrides preset; 256 recommended at 1M)
#   SPEC_TREE       Speculative verify tree width (default: 7; 6 or 7 recommended)
#   NDRAFT          DFlash2 draft depth (default: 5 for tree=7; 4 for tree=6)
#   HOST / PORT     Bind host and port (default: 127.0.0.1:8081)

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./rtx3090/serve_qwen4.sh [--preset <256k|192k-q8|512k|1m|1m-q8>] [extra llama-server args...]

Context & KV Presets (Single RTX 3090 24 GB):
  256k     (default) 262,144 ctx | Q4_0 KV in VRAM        | ~23.3 GiB VRAM | Max speed (4,000+ t/s pp, 216+ t/s tg)
  192k-q8            196,608 ctx | Q8_0 KV in VRAM        | ~23.1 GiB VRAM | Lossless all-VRAM KV
  512k               524,288 ctx | Q4_0 KV in Pinned RAM  | ~22.0 GiB VRAM | +2.8 GiB RAM, GPU indexer
  1m               1,048,576 ctx | Q4_0 KV in Pinned RAM  | ~22.5 GiB VRAM | +5.6 GiB RAM, 233 t/s short / 170+ t/s deep
  1m-q8            1,048,576 ctx | Q8_0 KV in Pinned RAM  | ~22.5 GiB VRAM | +10.6 GiB RAM, lossless KV + Q4_0 GPU indexer

Any preset value can be overridden via env vars: CTX, KV, IDX_KV, KV_HOST_PINNED, UB, GPU_ID, MODEL_DIR, PORT.
EOF
}

PRESET="${PRESET:-256k}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --preset)
      [[ $# -ge 2 ]] || { echo "error: --preset requires a value" >&2; exit 1; }
      PRESET="$2"
      shift 2
      ;;
    --preset=*)
      PRESET="${1#*=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

case "$PRESET" in
  256k)
    DEF_CTX=262144;  DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=1024; DEF_HOST_KV=0
    ;;
  192k-q8)
    DEF_CTX=196608;  DEF_KV=q8_0; DEF_IDX_KV=q8_0; DEF_UB=1024; DEF_HOST_KV=0
    ;;
  512k)
    DEF_CTX=524288;  DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=512;  DEF_HOST_KV=1
    ;;
  1m)
    DEF_CTX=1048576; DEF_KV=q4_0; DEF_IDX_KV=q4_0; DEF_UB=256;  DEF_HOST_KV=1
    ;;
  1m-q8)
    DEF_CTX=1048576; DEF_KV=q8_0; DEF_IDX_KV=q4_0; DEF_UB=256;  DEF_HOST_KV=1
    ;;
  *)
    echo "error: unknown preset '$PRESET' (expected: 256k, 192k-q8, 512k, 1m, 1m-q8)" >&2
    exit 1
    ;;
esac

CTX="${CTX:-$DEF_CTX}"
KV="${KV:-$DEF_KV}"
IDX_KV="${IDX_KV:-$DEF_IDX_KV}"
UB="${UB:-$DEF_UB}"
KV_HOST_PINNED="${KV_HOST_PINNED:-$DEF_HOST_KV}"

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
export LLAMA_KV_HOST_PINNED="$KV_HOST_PINNED"
export LLAMA_IDX_TYPE_K="$IDX_KV"

echo "[serve_qwen4] preset=$PRESET ctx=$CTX kv=$KV idx_kv=$IDX_KV host_pinned_kv=$KV_HOST_PINNED ub=$UB gpu=${GPU_ID:-0}" >&2

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" exec "$SERVER_BIN" \
  -m "$TARGET" --alias qwen4-35b-a3b \
  -ngl 99 -c "$CTX" -fa on -ctk "$KV" -ctv "$KV" \
  -b "${BATCH:-2048}" -ub "$UB" -np 1 \
  --lazy-mode off -ot per_layer_token_embd=CPU \
  -md "$DRAFT" --spec-type "${SPEC_TYPE:-ngram-simple,draft-dflash2}" \
  --spec-draft-n-max "${NDRAFT:-5}" --spec-draft-n-ubatch 16 \
  --spec-draft-sampling "${DRAFT_SAMPLING:-greedy}" -bs \
  --spec-ngram-simple-size-n "${NGRAM_N:-10}" --spec-ngram-simple-size-m "${NGRAM_M:-15}" \
  --cache-ram "${CACHE_RAM:-16384}" \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8081}" --no-webui "${EXTRA_ARGS[@]}"

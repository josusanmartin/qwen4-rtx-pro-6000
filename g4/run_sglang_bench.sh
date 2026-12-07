#!/usr/bin/env bash
# Launch SGLang on Colab G4 (RTX PRO 6000 Blackwell 96 GB, SM120) and benchmark
# on the exact same frozen bench/bench_coding.py harness across CONC 1, 4, 8, 16.
#
# Usage:
#   LABEL=sgl_nvfp4_dflash2 MODE=dflash2 bash g4/run_sglang_bench.sh [--extra-sglang-args...]
set -euo pipefail

LABEL="${LABEL:-sgl_run}"
MODE="${MODE:-dflash2}"  # dflash2 | nextn | none
PORT="${PORT:-30000}"
CONCS="${CONCS:-1 4 8 16}"
MODEL_PATH="${MODEL_PATH:-/content/models/qwen4-nvfp4}"
DRAFT_PATH="${DRAFT_PATH:-/content/models/qwen4-dflash2}"
REPO_DIR="${REPO_DIR:-/content/qwen4-g4}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results}"
VENV="${VENV:-/content/sglang-venv}"
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:-}"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/${LABEL}_server.log"
JSON_FILE="$OUT_DIR/${LABEL}.json"

# Clean any stale sglang server on PORT
pkill -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true
pkill -f "sglang::scheduler" 2>/dev/null || true
sleep 2

cleanup() {
    if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null || true
        sleep 2
        kill -9 "$SRV_PID" 2>/dev/null || true
    fi
    pkill -f "sglang::scheduler" 2>/dev/null || true
}
trap cleanup EXIT

source "$VENV/bin/activate"

SPEC_ARGS=()
case "$MODE" in
  dflash2)
    SPEC_ARGS=(
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "$DRAFT_PATH"
      --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE:-8}"
      --speculative-draft-kv-cache-dtype bf16
      --speculative-use-block-verification
    )
    ;;
  nextn)
    SPEC_ARGS=(
      --speculative-algorithm NEXTN
      --speculative-num-steps "${NEXTN_STEPS:-3}"
      --speculative-eagle-topk "${NEXTN_TOPK:-1}"
      --speculative-num-draft-tokens "${NEXTN_DRAFT:-4}"
    )
    ;;
  none)
    SPEC_ARGS=()
    ;;
  *)
    echo "Unknown MODE=$MODE" >&2
    exit 1
    ;;
esac

echo "=== Starting SGLang server: LABEL=$LABEL MODE=$MODE PORT=$PORT ==="
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend "${GDN_PREFILL:-flashinfer}" \
  --linear-attn-decode-backend "${GDN_DECODE:-flashinfer}" \
  --mamba-ssm-dtype bfloat16 \
  --no-ple-offload-embedding \
  --mem-fraction-static "${MEM_FRAC:-0.85}" \
  --chunked-prefill-size "${CHUNK_PREFILL:-8192}" \
  --max-running-requests "${MAX_REQS:-32}" \
  --context-length "${CTX_LEN:-65536}" \
  "${SPEC_ARGS[@]}" \
  --host 127.0.0.1 \
  --port "$PORT" \
  "$@" >"$LOG_FILE" 2>&1 &
SRV_PID=$!

WAIT_SECS="${WAIT_SECS:-900}"
for i in $(seq 1 "$WAIT_SECS"); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "ERROR: SGLang exited prematurely! Tail of $LOG_FILE:" >&2
        tail -n 80 "$LOG_FILE" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "SGLang READY after ${i}s"
        break
    fi
    sleep 1
done

if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: SGLang did not become healthy in ${WAIT_SECS}s. Tail of $LOG_FILE:" >&2
    tail -n 80 "$LOG_FILE" >&2
    exit 1
fi

nvidia-smi --query-gpu=memory.used,memory.free,power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv

# shellcheck disable=SC2086
python "$REPO_DIR/bench/bench_coding.py" \
  --url "http://127.0.0.1:${PORT}" \
  --model qwen4-35b-a3b \
  --label "$LABEL" \
  --concs $CONCS \
  --repo-dir "$REPO_DIR" \
  --out "$JSON_FILE" \
  $EXTRA_BENCH_ARGS

echo "=== SGLang metrics / acceptance summary ==="
grep -iE "accept|spec|throughput|decode|cache hit|mem" "$LOG_FILE" | tail -n 25 || true

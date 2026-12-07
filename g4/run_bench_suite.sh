#!/usr/bin/env bash
# Runs a reproducible benchmark pass for a given CONC level and server config on G4.
# Usage:
#   LABEL=baseline_c1 CONC=1 ./g4/run_bench_suite.sh [extra bench_coding.py args...]
set -euo pipefail

LABEL="${LABEL:-run}"
CONC="${CONC:-1}"
PORT="${PORT:-8081}"
OUT_DIR="${OUT_DIR:-/content/qwen4-g4/results}"
REPO_DIR="${REPO_DIR:-/content/qwen4-g4}"
PARITY_REF="${PARITY_REF:-$OUT_DIR/parity_ref.json}"
CHECK_PARITY="${CHECK_PARITY:-0}"
SAVE_PARITY="${SAVE_PARITY:-0}"
NSYS_PROFILE="${NSYS_PROFILE:-0}"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/${LABEL}_server.log"
JSON_FILE="$OUT_DIR/${LABEL}.json"

# Ensure no stale llama-server is running on PORT
pkill -f "llama-server.*--port $PORT" 2>/dev/null || true
sleep 1

cleanup() {
    if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "=== Starting llama-server for LABEL=$LABEL CONC=$CONC ==="
CONC="$CONC" PORT="$PORT" bash "$REPO_DIR/g4/serve_g4.sh" >"$LOG_FILE" 2>&1 &
SRV_PID=$!

# Wait for /health
for i in $(seq 1 180); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "ERROR: llama-server exited prematurely! Tail of $LOG_FILE:" >&2
        tail -n 60 "$LOG_FILE" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "llama-server READY after ${i}s"
        break
    fi
    sleep 1
done

if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: llama-server did not become healthy in 180s" >&2
    tail -n 60 "$LOG_FILE" >&2
    exit 1
fi

nvidia-smi --query-gpu=memory.used,memory.free,power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv

if [[ "$SAVE_PARITY" == "1" ]]; then
    python3 "$REPO_DIR/bench/verify_parity.py" --url "http://127.0.0.1:${PORT}" --save "$PARITY_REF"
elif [[ "$CHECK_PARITY" == "1" && -f "$PARITY_REF" ]]; then
    python3 "$REPO_DIR/bench/verify_parity.py" --url "http://127.0.0.1:${PORT}" --compare "$PARITY_REF"
fi

python3 "$REPO_DIR/bench/bench_coding.py" \
    --url "http://127.0.0.1:${PORT}" \
    --model qwen4-35b-a3b \
    --label "$LABEL" \
    --concs "$CONC" \
    --repo-dir "$REPO_DIR" \
    --out "$JSON_FILE" \
    "$@"

echo "=== Server speculative/timing summary ==="
grep -iE "draft|accept|eval time|prompt eval|cuda graph|repack|VRAM" "$LOG_FILE" | tail -n 25 || true

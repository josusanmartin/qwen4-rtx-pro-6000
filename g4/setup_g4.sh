#!/usr/bin/env bash
# Bootstrap a Google Colab G4 (RTX PRO 6000 Blackwell 96 GB, SM120) runtime
# for Qwen4-35B-A3B optimization and benchmarking.
set -euo pipefail

WORKDIR="${WORKDIR:-/content/qwen4-g4}"
MODEL_DIR="${MODEL_DIR:-/content/models/qwen4-35b-a3b}"

echo "=== 1. Hardware & Toolchain Inspection ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem,power.limit,driver_version --format=csv
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER | head -n 40 || true
nvcc --version || true
which nsys ncu cmake ninja gcc g++ python3 uv || true
lscpu | grep -E "Model name|CPU\(s\):|Thread|Socket" || true
free -h
df -h /content /tmp

mkdir -p "$MODEL_DIR"

echo "=== 2. Install Python helpers (aiohttp, hf_hub, hf_transfer, ninja) ==="
if command -v uv >/dev/null 2>&1; then
    uv pip install --system -q aiohttp huggingface_hub hf_transfer ninja cmake || pip install -q aiohttp huggingface_hub hf_transfer ninja
else
    pip install -q aiohttp huggingface_hub hf_transfer ninja
fi

echo "=== 3. Download Qwen4-35B-A3B UD-IQ4_XS + DFlash2 BF16 (public HF) ==="
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download

model_dir = os.environ.get("MODEL_DIR", "/content/models/qwen4-35b-a3b")
files = [
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
    ("linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF", "dflash2-Qwen4-35B-A3B-BF16.gguf", "dflash2-Qwen4-35B-A3B-BF16.gguf"),
]
for repo, remote, local in files:
    dst = os.path.join(model_dir, local)
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        print(f"[skip] {dst} already exists ({os.path.getsize(dst)/1e9:.2f} GB)", flush=True)
        continue
    print(f"[download] {repo} :: {remote} -> {dst}", flush=True)
    p = hf_hub_download(repo_id=repo, filename=remote, local_dir=model_dir)
    if os.path.abspath(p) != os.path.abspath(dst):
        os.replace(p, dst)
    print(f"[done] {dst} ({os.path.getsize(dst)/1e9:.2f} GB)", flush=True)
PY

echo "=== 4. Detect CUDA Arch & Build llama.cpp fork ==="
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
echo "Detected CUDA compute capability: sm_${CC}"
cd "$WORKDIR"

# Check if nvcc supports the detected arch (fallback cleanly if toolkit < 12.8 on SM120)
ARCH_FLAG="$CC"
if ! echo "__global__ void k(){}" | nvcc -x cu -arch="sm_${CC}" -c - -o /tmp/test_arch.o 2>/dev/null; then
    echo "Warning: nvcc does not support sm_${CC} natively; checking sm_100 / sm_90 / sm_89"
    for cand in 120 100 90 89 86; do
        if echo "__global__ void k(){}" | nvcc -x cu -arch="sm_${cand}" -c - -o /tmp/test_arch.o 2>/dev/null; then
            ARCH_FLAG="$cand"
            break
        fi
    done
fi
rm -f /tmp/test_arch.o
echo "Building with -DCMAKE_CUDA_ARCHITECTURES=${ARCH_FLAG}"

cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH_FLAG}" \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

cmake --build build --target llama-server llama-quantize llama-bench test-backend-ops -j"$(nproc)"

echo "=== 5. Merge Qwen4 shard 1 (lossless byte-for-byte) & Quantize DFlash2 to Q8_0 ==="
if [[ ! -f "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf" ]]; then
    python3 "$WORKDIR/rtx3090/merge_qwen4.py" \
      "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
      "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf"
fi
ln -sf "$(realpath "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")" \
       "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-merged-00002-of-00002.gguf"

if [[ ! -f "$MODEL_DIR/dflash2-Qwen4-35B-A3B-Q8_0.gguf" ]]; then
    "$WORKDIR/build/bin/llama-quantize" \
      "$MODEL_DIR/dflash2-Qwen4-35B-A3B-BF16.gguf" \
      "$MODEL_DIR/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
      Q8_0
fi

echo "=== Setup Complete! ==="
ls -lh "$MODEL_DIR"

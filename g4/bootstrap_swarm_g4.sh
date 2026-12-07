#!/usr/bin/env bash
# Idempotent one-shot bootstrap for our SM120-optimized Qwen4-35B-A3B-NVFP4 + DFlash2
# SGLang server on a fresh Google Colab G4 (RTX PRO 6000 Blackwell 96 GB).
set -euo pipefail

echo "=== 1. Hardware check ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

echo "=== 2. Install uv & Python 3.12 SGLang venv ==="
if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if [[ ! -d /content/sglang ]]; then
  git clone --depth 1 https://github.com/sgl-project/sglang.git /content/sglang
fi
cd /content/sglang
if ! git rev-parse --verify HEAD^{commit} >/dev/null 2>&1 || ! ls python/sglang/srt/configs/qwen4_exp.py >/dev/null 2>&1 || ! grep -q 'qwen4_moe' python/sglang/srt/configs/qwen4_exp.py; then
  git fetch origin refs/pull/55182/head
  git checkout --detach FETCH_HEAD
fi

if [[ ! -d /content/sglang-venv ]]; then
  uv venv --python 3.12 /content/sglang-venv
fi
source /content/sglang-venv/bin/activate

# Install PyTorch cu130 + FlashInfer + SGLang kernel + SGLang editable + hf_transfer
if ! python -c "import sglang, flashinfer, sgl_kernel" >/dev/null 2>&1; then
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch flashinfer-python sglang-kernel nvidia-cutlass-dsl huggingface_hub hf_transfer
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    -e /content/sglang/python
fi

echo "=== 3. Apply G4 SM120 optimizer hooks ==="
cd /content/sglang
if ! grep -q 'G4-OPT-HOOK' python/sglang/srt/model_executor/model_runner.py; then
  git apply /content/qwen4-g4/g4/sglang_g4_hooks.patch
  echo "Applied sglang_g4_hooks.patch"
else
  echo "sglang_g4_hooks.patch already applied"
fi

echo "=== 4. Download Qwen4-35B-A3B-NVFP4 + DFlash2 draft ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /content/models
python - << 'PY'
from huggingface_hub import snapshot_download
import os
if not os.path.exists('/content/models/qwen4-nvfp4/config.json'):
    print('Downloading RadixArk/Qwen4-35B-A3B-NVFP4 (~47 GB)...', flush=True)
    snapshot_download('RadixArk/Qwen4-35B-A3B-NVFP4', local_dir='/content/models/qwen4-nvfp4')
else:
    print('qwen4-nvfp4 already present')
if not os.path.exists('/content/models/qwen4-dflash2/config.json'):
    print('Downloading RadixArk/Qwen4-35B-A3B-Dflash2 (~0.8 GB)...', flush=True)
    snapshot_download('RadixArk/Qwen4-35B-A3B-Dflash2', local_dir='/content/models/qwen4-dflash2')
else:
    print('qwen4-dflash2 already present')
PY

echo "=== 5. Check Anthropic /v1/messages endpoint support ==="
grep -rn "/v1/messages" /content/sglang/python/sglang/srt/entrypoints/ 2>/dev/null | head -n 5 || true

echo "=== BOOTSTRAP COMPLETE ==="

#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/pengqianhan/ARLoop-reproduce.git}"
BRANCH="${BRANCH:-colab-reproduce}"
WORK_DIR="${WORK_DIR:-/content/ARLoop}"

echo "=== [1/4] Installing uv ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "=== [2/4] Cloning / updating ARLoop repository ($BRANCH) ==="
if [[ ! -d "$WORK_DIR/.git" ]]; then
  git clone -b "$BRANCH" "$REPO_URL" "$WORK_DIR"
else
  git -C "$WORK_DIR" fetch origin "$BRANCH"
  git -C "$WORK_DIR" checkout "$BRANCH"
  git -C "$WORK_DIR" pull --ff-only origin "$BRANCH"
fi

cd "$WORK_DIR"

echo "=== [3/4] Setting up Python 3.11 virtual environment ==="
unset UV_SYSTEM_PYTHON
if [[ ! -d ".venv" ]]; then
  uv venv --python 3.11 .venv
fi
source .venv/bin/activate

uv pip install --python "$WORK_DIR/.venv/bin/python" -e ".[data,evaluation,vllm]" -e "third_party/flash-linear-attention[cuda]"

echo "=== [4/4] Verifying GPU, BF16, vLLM, and FLA ==="
"$WORK_DIR/.venv/bin/python" - << 'PY'
import shutil
import torch
import vllm
import fla

assert torch.cuda.is_available(), "CUDA GPU is not available!"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
free_disk_gb = shutil.disk_usage("/content").free / (1024 ** 3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | BF16 supported: {torch.cuda.is_bf16_supported()}")
print(f"PyTorch: {torch.__version__} | vLLM: {vllm.__version__} | Free /content disk: {free_disk_gb:.1f} GB")
PY

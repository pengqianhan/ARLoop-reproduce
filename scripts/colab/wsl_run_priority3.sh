#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-arloop-p3-dyn}"
GPU_TYPE="${GPU_TYPE:-L4}"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"

COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cleanup() {
  echo "=== [Cleanup] Stopping Colab session '$SESSION_NAME' ==="
  "$COLAB_BIN" stop -s "$SESSION_NAME" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

echo "=== [1/4] Provisioning Colab $GPU_TYPE session '$SESSION_NAME' ==="
"$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$GPU_TYPE"
"$COLAB_BIN" status -s "$SESSION_NAME" || true

echo "=== [2/4] Running Priority 3 ARLoop-1.2B 3-stage training dynamics ==="
"$COLAB_BIN" exec -s "$SESSION_NAME" --timeout 0 \
  -f "$REPO_ROOT/scripts/colab/run_priority3_dynamics.py"

echo "=== [3/4] Downloading priority3_dynamics.tar.gz to local workspace ==="
mkdir -p "$REPO_ROOT/results"
LOCAL_TAR="$REPO_ROOT/results/priority3_dynamics.tar.gz"
"$COLAB_BIN" download -s "$SESSION_NAME" "/content/priority3_dynamics.tar.gz" "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$REPO_ROOT/results"

echo "=== [4/4] Syncing results to gs://$GCS_BUCKET/results/priority3_dynamics ==="
"$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
  --bucket "$GCS_BUCKET" \
  --prefix "results/priority3_dynamics" \
  --local-dir "$REPO_ROOT/results/priority3_dynamics"

echo "=== Priority 3 Training Dynamics Completed Successfully! ==="

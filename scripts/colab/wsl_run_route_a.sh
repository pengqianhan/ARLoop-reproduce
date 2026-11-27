#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-arloop-eval}"
GPU_TYPE="${GPU_TYPE:-L4}"
MODEL_ID="${MODEL_ID:-osunlp/ARLoop-1.2B}"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"

COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_SLUG="$(echo "${MODEL_ID##*/}" | tr '[:upper:]' '[:lower:]' | sed 's/-/_/g; s/\./p/g')"

cleanup() {
  echo "=== [Cleanup] Stopping Colab session '$SESSION_NAME' to save Compute Units ==="
  "$COLAB_BIN" stop -s "$SESSION_NAME" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

echo "=== [1/4] Provisioning Colab $GPU_TYPE session '$SESSION_NAME' ==="
"$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$GPU_TYPE"

echo "=== [2/4] Running full 8-benchmark suite for $MODEL_ID ==="
"$COLAB_BIN" exec -s "$SESSION_NAME" --timeout 0 \
  --env "ARLOOP_EVAL_MODE=setup_and_full" \
  --env "ARLOOP_MODEL_ID=$MODEL_ID" \
  -f "$REPO_ROOT/scripts/colab/run_eval_colab.py"

echo "=== [3/4] Downloading evaluation archive to local workspace ==="
mkdir -p "$REPO_ROOT/results"
LOCAL_TAR="$REPO_ROOT/results/reproduce_${OUT_SLUG}.tar.gz"
"$COLAB_BIN" download -s "$SESSION_NAME" "/content/reproduce_${OUT_SLUG}.tar.gz" "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$REPO_ROOT/results"

echo "=== [4/4] Syncing results to gs://$GCS_BUCKET/results/reproduce_${OUT_SLUG} ==="
"$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
  --bucket "$GCS_BUCKET" \
  --prefix "results/reproduce_${OUT_SLUG}" \
  --local-dir "$REPO_ROOT/results/reproduce_${OUT_SLUG}"

echo "=== Route A Full Evaluation Completed Successfully! ==="

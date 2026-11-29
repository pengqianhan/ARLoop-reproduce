#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-arloop-eval-0p6b}"
GPU_TYPE="${GPU_TYPE:-L4}"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-96}"

COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cleanup() {
  echo "=== [Cleanup] Stopping Colab session '$SESSION_NAME' to save Compute Units ==="
  "$COLAB_BIN" stop -s "$SESSION_NAME" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

echo "=== [1/5] Provisioning Colab $GPU_TYPE session '$SESSION_NAME' ==="
"$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$GPU_TYPE"
"$COLAB_BIN" status -s "$SESSION_NAME" || true

run_model_eval() {
  local model_id="$1"
  local eval_mode="$2"
  local out_slug
  out_slug="$(echo "${model_id##*/}" | tr '[:upper:]' '[:lower:]' | sed 's/-/_/g; s/\./p/g')"

  echo "===================================================================="
  echo "=== Evaluating $model_id (mode=$eval_mode, batch=$MAX_BATCH_SIZE) ==="
  echo "===================================================================="

  "$COLAB_BIN" exec -s "$SESSION_NAME" --timeout 0 \
    --env "ARLOOP_EVAL_MODE=$eval_mode" \
    --env "ARLOOP_MODEL_ID=$model_id" \
    --env "ARLOOP_MAX_BATCH_SIZE=$MAX_BATCH_SIZE" \
    -f "$REPO_ROOT/scripts/colab/run_eval_colab.py"

  echo "=== Downloading reproduce_${out_slug}.tar.gz to local workspace ==="
  mkdir -p "$REPO_ROOT/results"
  local local_tar="$REPO_ROOT/results/reproduce_${out_slug}.tar.gz"
  "$COLAB_BIN" download -s "$SESSION_NAME" "/content/reproduce_${out_slug}.tar.gz" "$local_tar"
  tar -xzf "$local_tar" -C "$REPO_ROOT/results"

  echo "=== Syncing reproduce_${out_slug} to gs://$GCS_BUCKET/results/reproduce_${out_slug} ==="
  "$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
    --bucket "$GCS_BUCKET" \
    --prefix "results/reproduce_${out_slug}" \
    --local-dir "$REPO_ROOT/results/reproduce_${out_slug}"
}

# Model 1: osunlp/ARLoop-0.6B (setup VM + full 8-benchmark evaluation)
run_model_eval "osunlp/ARLoop-0.6B" "setup_and_full"

# Model 2: osunlp/ARLoop-baseline-0.6B (PreNormLoop-0.6B, reuse VM & cached datasets)
run_model_eval "osunlp/ARLoop-baseline-0.6B" "full"

echo "=== Priority 1 (ARLoop-0.6B & PreNormLoop-0.6B) Completed Successfully! ==="

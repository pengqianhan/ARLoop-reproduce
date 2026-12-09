#!/usr/bin/env bash
set -euo pipefail

SESSION="arloop-ep"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"
COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cleanup() {
  echo "=== [Cleanup] Stopping Colab session '$SESSION' ==="
  "$COLAB_BIN" stop -s "$SESSION" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

"$COLAB_BIN" new -s "$SESSION" --gpu L4
"$COLAB_BIN" exec -s "$SESSION" --timeout 0 -f "$REPO_ROOT/scripts/colab/run_plan_a_evalplus.py"
mkdir -p "$REPO_ROOT/results/plan_a_experiments"
"$COLAB_BIN" download -s "$SESSION" "/content/qwen_evalplus.tar.gz" "$REPO_ROOT/results/plan_a_experiments/qwen_evalplus.tar.gz"
tar -xzf "$REPO_ROOT/results/plan_a_experiments/qwen_evalplus.tar.gz" -C "$REPO_ROOT/results/plan_a_experiments"
"$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
  --bucket "$GCS_BUCKET" \
  --prefix "results/plan_a_experiments" \
  --local-dir "$REPO_ROOT/results/plan_a_experiments"
echo "=== Qwen3.5-2B-Base EvalPlus Complete! ==="

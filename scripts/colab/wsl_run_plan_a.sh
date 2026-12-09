#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-arloop-plana}"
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

echo "=== [0/4] Starting Colab CU balance ==="
"$COLAB_BIN" usage || true

echo "=== [1/4] Provisioning Colab GPU session '$SESSION_NAME' (L4 / G4 / A100) ==="
allocated=0
if "$COLAB_BIN" status -s "$SESSION_NAME" 2>&1 | grep -q "\[$SESSION_NAME\]"; then
  echo ">>> Reusing existing session '$SESSION_NAME'"
  "$COLAB_BIN" status -s "$SESSION_NAME" || true
  allocated=1
else
  for round in {1..3}; do
    for candidate in "--gpu L4" "--gpu G4" "--gpu A100" "--gpu A100 --high-mem"; do
      echo ">>> [Round $round/3] Trying: $candidate"
      # shellcheck disable=SC2086
      if "$COLAB_BIN" new -s "$SESSION_NAME" $candidate; then
        echo ">>> Allocated '$SESSION_NAME' with spec: $candidate"
        "$COLAB_BIN" status -s "$SESSION_NAME" || true
        allocated=1
        break 2
      fi
      sleep 3
    done
    sleep 10
  done
fi
if [[ "$allocated" -ne 1 ]]; then
  echo "ERROR: Could not allocate GPU for Plan A." >&2
  exit 1
fi

echo "=== [2/4] Running Plan A (Fig.10 Recurrence Extrapolation + Table 3 Qwen3.5-2B-Base 8-Task Eval) ==="
"$COLAB_BIN" exec -s "$SESSION_NAME" --timeout 0 \
  -f "$REPO_ROOT/scripts/colab/run_plan_a.py"

echo "=== [3/4] Downloading plan_a_experiments.tar.gz to local workspace ==="
mkdir -p "$REPO_ROOT/results"
LOCAL_TAR="$REPO_ROOT/results/plan_a_experiments.tar.gz"
"$COLAB_BIN" download -s "$SESSION_NAME" "/content/plan_a_experiments.tar.gz" "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$REPO_ROOT/results"

echo "=== [4/4] Syncing results to gs://$GCS_BUCKET/results/plan_a_experiments ==="
"$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
  --bucket "$GCS_BUCKET" \
  --prefix "results/plan_a_experiments" \
  --local-dir "$REPO_ROOT/results/plan_a_experiments"

echo "=== Plan A Completed Successfully! ==="

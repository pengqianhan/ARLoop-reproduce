#!/usr/bin/env bash
set -euo pipefail

MAX_TOKENS="${MAX_TOKENS:-2800000000}"
WARMUP_STEPS="${WARMUP_STEPS:-250.0}"
EXIT_AT_STEP="${EXIT_AT_STEP:-2561}"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"

COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -f "/mnt/c/Users/phan635/.gemini/config/arloop_wandb.env" ]]; then
  # shellcheck disable=SC1091
  source "/mnt/c/Users/phan635/.gemini/config/arloop_wandb.env"
fi

SESSION_NAME="arloop-p2-sw"
RUN_NAME="140m_arloop_sw_r2_1p34b"
CONFIG_PATH="configs/fineweb_edu/140m_arloop_sw_r2_online.yaml"

cleanup() {
  echo "=== [Cleanup] Stopping Colab session '$SESSION_NAME' ==="
  "$COLAB_BIN" stop -s "$SESSION_NAME" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

echo "===================================================================="
echo "=== Priority 2: $RUN_NAME ($CONFIG_PATH, exit_at_step=$EXIT_AT_STEP) ==="
echo "===================================================================="

allocated=0
for round in {1..8}; do
  for candidate in "--gpu A100" "--gpu A100 --high-mem" "--gpu G4"; do
    echo ">>> [Round $round/8] Trying high-throughput accelerator: $candidate"
    # shellcheck disable=SC2086
    if "$COLAB_BIN" new -s "$SESSION_NAME" $candidate; then
      echo ">>> Allocated '$SESSION_NAME' with spec: $candidate"
      "$COLAB_BIN" status -s "$SESSION_NAME" || true
      allocated=1
      break 2
    fi
    sleep 5
  done
  echo ">>> High-tier pools busy on round $round/8; waiting 20s..."
  sleep 20
done

if [[ "$allocated" -ne 1 ]]; then
  echo ">>> Falling back to L4..."
  "$COLAB_BIN" new -s "$SESSION_NAME" --gpu L4
  "$COLAB_BIN" status -s "$SESSION_NAME" || true
fi

env_args=(
  --env "ARLOOP_CONFIG_PATH=$CONFIG_PATH"
  --env "ARLOOP_RUN_NAME=$RUN_NAME"
  --env "ARLOOP_MAX_TOKENS=$MAX_TOKENS"
  --env "ARLOOP_WARMUP_STEPS=$WARMUP_STEPS"
  --env "ARLOOP_EXIT_AT_STEP=$EXIT_AT_STEP"
)
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  env_args+=(--env "WANDB_API_KEY=$WANDB_API_KEY")
fi

"$COLAB_BIN" exec -s "$SESSION_NAME" --timeout 0 \
  "${env_args[@]}" \
  -f "$REPO_ROOT/scripts/colab/run_train_colab.py"

echo "=== Downloading $RUN_NAME bundle to local workspace ==="
mkdir -p "$REPO_ROOT/results/route_b_ablation"
LOCAL_TAR="$REPO_ROOT/results/route_b_ablation/${RUN_NAME}_bundle.tar.gz"
"$COLAB_BIN" download -s "$SESSION_NAME" "/content/${RUN_NAME}_bundle.tar.gz" "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$REPO_ROOT/results/route_b_ablation"

echo "=== Uploading $RUN_NAME artifacts to gs://$GCS_BUCKET/results/route_b_ablation/$RUN_NAME ==="
"$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
  --bucket "$GCS_BUCKET" \
  --prefix "results/route_b_ablation/$RUN_NAME" \
  --local-dir "$REPO_ROOT/results/route_b_ablation/$RUN_NAME"

echo "=== Priority 2 (ARLoop-SW 140M Ablation) Completed Successfully! ==="

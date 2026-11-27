#!/usr/bin/env bash
set -euo pipefail

GPU_TYPE="${GPU_TYPE:-A100}"
MAX_TOKENS="${MAX_TOKENS:-2800000000}"
WARMUP_STEPS="${WARMUP_STEPS:-250.0}"
GCS_BUCKET="${GCS_BUCKET:-arloop-pengqianhan}"

COLAB_BIN="$HOME/.local/bin/colab"
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -f "/mnt/c/Users/phan635/.gemini/config/arloop_wandb.env" ]]; then
  # shellcheck disable=SC1091
  source "/mnt/c/Users/phan635/.gemini/config/arloop_wandb.env"
fi

ACTIVE_SESSION=""
cleanup() {
  if [[ -n "$ACTIVE_SESSION" ]]; then
    echo "=== [Cleanup] Stopping Colab session '$ACTIVE_SESSION' ==="
    "$COLAB_BIN" stop -s "$ACTIVE_SESSION" || true
  fi
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

run_single_experiment() {
  local session_name="$1"
  local config_path="$2"
  local run_name="$3"

  echo "===================================================================="
  echo "=== Starting Experiment: $run_name ($config_path) ==="
  echo "===================================================================="

  ACTIVE_SESSION="$session_name"
  allocated=0
  for round in {1..8}; do
    for candidate in "--gpu A100" "--gpu A100 --high-mem" "--gpu G4"; do
      echo ">>> [Round $round/8] Trying high-throughput accelerator: $candidate"
      # shellcheck disable=SC2086
      if "$COLAB_BIN" new -s "$session_name" $candidate; then
        echo ">>> Allocated '$session_name' with spec: $candidate"
        "$COLAB_BIN" status -s "$session_name" || true
        allocated=1
        break 2
      fi
      sleep 5
    done
    echo ">>> High-tier pools busy on round $round/8; waiting 20s before retrying..."
    sleep 20
  done

  if [[ "$allocated" -ne 1 ]]; then
    echo ">>> Falling back to L4..."
    if "$COLAB_BIN" new -s "$session_name" --gpu L4; then
      "$COLAB_BIN" status -s "$session_name" || true
      allocated=1
    fi
  fi

  if [[ "$allocated" -ne 1 ]]; then
    echo "ERROR: All GPU specs failed to allocate." >&2
    exit 1
  fi

  local env_args=(
    --env "ARLOOP_CONFIG_PATH=$config_path"
    --env "ARLOOP_RUN_NAME=$run_name"
    --env "ARLOOP_MAX_TOKENS=$MAX_TOKENS"
    --env "ARLOOP_WARMUP_STEPS=$WARMUP_STEPS"
  )
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    env_args+=(--env "WANDB_API_KEY=$WANDB_API_KEY")
  fi

  "$COLAB_BIN" exec -s "$session_name" --timeout 0 \
    "${env_args[@]}" \
    -f "$REPO_ROOT/scripts/colab/run_train_colab.py"

  echo "=== Downloading $run_name bundle to local workspace ==="
  mkdir -p "$REPO_ROOT/results/route_b_ablation"
  local local_tar="$REPO_ROOT/results/route_b_ablation/${run_name}_bundle.tar.gz"
  "$COLAB_BIN" download -s "$session_name" "/content/${run_name}_bundle.tar.gz" "$local_tar"
  tar -xzf "$local_tar" -C "$REPO_ROOT/results/route_b_ablation"

  echo "=== Uploading $run_name artifacts to gs://$GCS_BUCKET/results/route_b_ablation/$run_name ==="
  "$COLAB_PY" "$REPO_ROOT/scripts/colab/gcs_sync.py" upload \
    --bucket "$GCS_BUCKET" \
    --prefix "results/route_b_ablation/$run_name" \
    --local-dir "$REPO_ROOT/results/route_b_ablation/$run_name"

  echo "=== Stopping session '$session_name' before next run (resets 12h timer & saves CU) ==="
  "$COLAB_BIN" stop -s "$session_name" || true
  ACTIVE_SESSION=""
  "$COLAB_BIN" usage || true
}

# Run 1: ARLoop-140M (loop_count=2, Attention Residuals)
run_single_experiment \
  "arloop-b1-arloop" \
  "configs/fineweb_edu/140m_arloop_full_r2_online.yaml" \
  "140m_arloop_full_r2_2p8b"

# Run 2: PreNormLoop-140M (loop_count=2, Standard PreNorm Baseline)
run_single_experiment \
  "arloop-b1-prenorm" \
  "configs/fineweb_edu/140m_prenorm_r2_online.yaml" \
  "140m_prenorm_r2_2p8b"

echo "=== Route B1 Full Controlled Ablation Completed Successfully! ==="

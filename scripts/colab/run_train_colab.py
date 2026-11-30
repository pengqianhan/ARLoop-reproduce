#!/usr/bin/env python3
"""Remote Colab execution wrapper for Route B 140M pretraining + 10-task controlled evaluation."""
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


BRANCH = os.environ.get("ARLOOP_BRANCH", "colab-reproduce")
CONFIG_PATH = os.environ["ARLOOP_CONFIG_PATH"]
RUN_NAME = os.environ["ARLOOP_RUN_NAME"]
MAX_TOKENS = os.environ.get("ARLOOP_MAX_TOKENS", "2800000000")
WARMUP_STEPS = os.environ.get("ARLOOP_WARMUP_STEPS", "250.0")
EXIT_AT_STEP = os.environ.get("ARLOOP_EXIT_AT_STEP", "").strip()
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "")


def run_with_heartbeat(cmd: str, log_path: str, heartbeat_sec: int = 15, extra_env: dict | None = None) -> None:
    print(f"\n>>> Starting command (logging to {log_path}):\n{cmd}\n", flush=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    with open(log_path, "w", encoding="utf-8") as log_out:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdout=log_out,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

    last_pos = 0
    last_print = time.monotonic()
    with open(log_path, "r", encoding="utf-8", errors="replace") as log_in:
        while True:
            log_in.seek(last_pos)
            chunk = log_in.read()
            if chunk:
                last_pos = log_in.tell()
                sys.stdout.write(chunk)
                sys.stdout.flush()
                last_print = time.monotonic()
            elif time.monotonic() - last_print >= heartbeat_sec:
                gpu_stat = subprocess.getoutput(
                    "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"
                )
                print(f"[heartbeat {time.strftime('%H:%M:%S')}] pid={proc.pid} running | GPU: {gpu_stat}", flush=True)
                last_print = time.monotonic()

            rc = proc.poll()
            if rc is not None:
                log_in.seek(last_pos)
                rem = log_in.read()
                if rem:
                    sys.stdout.write(rem)
                    sys.stdout.flush()
                if rc != 0:
                    raise SystemExit(f"Command failed with exit code {rc}")
                break
            time.sleep(3)


# 1. Setup VM & Python 3.11 environment
run_with_heartbeat(
    f"""
    set -euo pipefail
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
    if [[ ! -d /content/ARLoop/.git ]]; then
      git clone -b "{BRANCH}" https://github.com/pengqianhan/ARLoop-reproduce.git /content/ARLoop
    else
      git -C /content/ARLoop fetch origin "{BRANCH}"
      git -C /content/ARLoop checkout "{BRANCH}"
      git -C /content/ARLoop pull --ff-only origin "{BRANCH}"
    fi
    bash /content/ARLoop/scripts/colab/setup_vm.sh
    """,
    f"/content/{RUN_NAME}_setup.log",
)

# 2. Auto-select micro_batch_size based on GPU VRAM (32 for >=35GB A100, 16 for 24GB GPUs)
vram_bytes = int(
    subprocess.check_output(
        [
            "/content/ARLoop/.venv/bin/python",
            "-c",
            "import torch; print(torch.cuda.get_device_properties(0).total_memory)",
        ],
        text=True,
    ).strip()
)
vram_gb = vram_bytes / (1024 ** 3)
micro_bs = 32 if vram_gb >= 35.0 else 16
print(f"Detected {vram_gb:.1f} GB VRAM -> using micro_batch_size={micro_bs} (world_batch_size=256)", flush=True)

# 3. Run streaming pretraining
train_env = {
    "HF_HUB_OFFLINE": "0",
    "HF_DATASETS_OFFLINE": "0",
    "TRANSFORMERS_OFFLINE": "0",
    "TORCHRUN_BIN": "/content/ARLoop/.venv/bin/torchrun",
    "WANDB_MODE": "online" if WANDB_API_KEY else "offline",
    "WANDB_SILENT": "false",
}
if WANDB_API_KEY:
    train_env["WANDB_API_KEY"] = WANDB_API_KEY

exit_arg = f"--exit_at_step {EXIT_AT_STEP}" if EXIT_AT_STEP else ""
train_log = f"/content/{RUN_NAME}_train.log"
run_with_heartbeat(
    f"""
    set -euo pipefail
    cd /content/ARLoop
    source .venv/bin/activate
    bash scripts/train/run_train.sh "{CONFIG_PATH}" 1 \
      --run_name "{RUN_NAME}" \
      --out_dir "outputs/{RUN_NAME}" \
      --max_tokens {MAX_TOKENS} \
      --warmup_steps {WARMUP_STEPS} \
      --micro_batch_size {micro_bs} \
      --dynamo_ddp_config no_optimization \
      --resume true \
      --save_wallclock_interval_seconds 1800 \
      --max_checkpoints_to_keep 2 \
      --save_last_step true {exit_arg}
    """,
    train_log,
    extra_env=train_env,
)

# 4. Export compact BF16 model weights FIRST so weights are guaranteed safe even if eval encounters any error
out_dir = Path("/content/ARLoop/outputs") / RUN_NAME
ckpt_candidates = sorted(
    [p for p in out_dir.rglob(f"step-*-{RUN_NAME}*") if p.is_file()],
    key=lambda p: p.name,
)
if not ckpt_candidates:
    raise SystemExit(f"No saved checkpoint found under {out_dir}")
latest_ckpt = ckpt_candidates[-1]
print(f"Found latest checkpoint: {latest_ckpt}", flush=True)

export_dir = Path(f"/content/bundle_{RUN_NAME}")
export_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(train_log, export_dir / "train.log")

clean_weights_path = export_dir / "model_bf16.pt"
subprocess.run(
    [
        "/content/ARLoop/.venv/bin/python",
        "-c",
        f"""
import sys, torch
sys.path.insert(0, '/content/ARLoop')
sys.path.insert(0, '/content/ARLoop/scripts/train')
from loopedlm.evaluation.checkpoint import strip_checkpoint_prefixes
ckpt = torch.load({str(latest_ckpt)!r}, map_location='cpu', weights_only=False)
raw_sd = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
clean_sd = {{k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
             for k, v in strip_checkpoint_prefixes(raw_sd).items()}}
torch.save(clean_sd, {str(clean_weights_path)!r})
print('Exported pure BF16 state_dict -> model_bf16.pt')
""",
    ],
    check=True,
)

# 5. Run 10-task zero-shot controlled evaluation against clean_weights_path (no pickled training objects!)
eval_json_rel = f"results/route_b_ablation/{RUN_NAME}_control.json"
eval_log = f"/content/{RUN_NAME}_eval.log"
try:
    run_with_heartbeat(
        f"""
        set -euo pipefail
        cd /content/ARLoop
        PYTHONPATH="/content/ARLoop:/content/ARLoop/scripts/train" \
        /content/ARLoop/.venv/bin/python scripts/evaluate/evaluate_lm_harness.py \
          --config "{CONFIG_PATH}" \
          --checkpoint "{clean_weights_path}" \
          --tasks arloop_controlled \
          --num-fewshot 0 \
          --batch-size 64 \
          --dtype bf16 \
          --output "{eval_json_rel}"
        """,
        eval_log,
    )
    shutil.copy2(Path("/content/ARLoop") / eval_json_rel, export_dir / f"{RUN_NAME}_control.json")
except BaseException as exc:
    print(f"WARNING: Evaluation raised {exc!r}; still packaging weights & logs!", flush=True)
finally:
    if Path(eval_log).exists():
        shutil.copy2(eval_log, export_dir / "eval.log")

tar_path = Path(f"/content/{RUN_NAME}_bundle.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(export_dir, arcname=RUN_NAME)
print(f"Packaged Route B bundle -> {tar_path} ({tar_path.stat().st_size / (1024**2):.2f} MB)", flush=True)

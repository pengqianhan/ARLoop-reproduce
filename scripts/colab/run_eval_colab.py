#!/usr/bin/env python3
"""Remote Colab execution wrapper for ARLoop setup and Route A evaluation with WebSocket heartbeat."""
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


MODE = os.environ.get("ARLOOP_EVAL_MODE", "setup_and_full")
MODEL_ID = os.environ.get("ARLOOP_MODEL_ID", "osunlp/ARLoop-1.2B")
BRANCH = os.environ.get("ARLOOP_BRANCH", "colab-reproduce")
MAX_BATCH_SIZE = os.environ.get("ARLOOP_MAX_BATCH_SIZE", "64")


def run_with_heartbeat(cmd: str, log_path: str, heartbeat_sec: int = 15) -> None:
    print(f"\n>>> Starting command (logging to {log_path}):\n{cmd}\n", flush=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_out:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdout=log_out,
            stderr=subprocess.STDOUT,
            text=True,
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


if MODE in ("setup", "smoke", "setup_and_full"):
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
        "/content/setup_vm.log",
    )

out_slug = MODEL_ID.split("/")[-1].lower().replace("-", "_").replace(".", "p")

if MODE == "smoke":
    out_dir = f"results/smoke_{out_slug}"
    run_with_heartbeat(
        f"""
        set -euo pipefail
        cd /content/ARLoop
        /content/ARLoop/.venv/bin/python scripts/evaluate/evaluate_all_benchmarks_vllm.py \
          --model "{MODEL_ID}" \
          --gpu-memory-utilization 0.88 \
          --max-batch-size "{MAX_BATCH_SIZE}" \
          --limit 10 \
          --evalplus-limit 5 \
          --bootstrap-iters 100 \
          --allow-code-execution \
          --output-dir "{out_dir}"
        """,
        "/content/eval_smoke.log",
    )
elif MODE in ("full", "setup_and_full"):
    out_dir = f"results/reproduce_{out_slug}"
    run_with_heartbeat(
        f"""
        set -euo pipefail
        cd /content/ARLoop
        /content/ARLoop/.venv/bin/python scripts/evaluate/evaluate_all_benchmarks_vllm.py \
          --model "{MODEL_ID}" \
          --gpu-memory-utilization 0.88 \
          --max-batch-size "{MAX_BATCH_SIZE}" \
          --allow-code-execution \
          --output-dir "{out_dir}"
        """,
        "/content/eval_full.log",
    )
    abs_out = Path("/content/ARLoop") / out_dir
    tar_path = Path(f"/content/reproduce_{out_slug}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(abs_out, arcname=f"reproduce_{out_slug}")
        tf.add("/content/eval_full.log", arcname=f"reproduce_{out_slug}/eval_full.log")
    print(f"Packaged evaluation artifacts -> {tar_path} ({tar_path.stat().st_size} bytes)", flush=True)

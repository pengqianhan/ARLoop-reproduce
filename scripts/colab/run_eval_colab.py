#!/usr/bin/env python3
"""Remote Colab execution wrapper for ARLoop setup and Route A evaluation."""
import os
import subprocess
import sys


MODE = os.environ.get("ARLOOP_EVAL_MODE", "smoke")
MODEL_ID = os.environ.get("ARLOOP_MODEL_ID", "osunlp/ARLoop-1.2B")
BRANCH = os.environ.get("ARLOOP_BRANCH", "colab-reproduce")


def run_streaming(cmd: str) -> None:
    print(f"\n>>> Running:\n{cmd}\n", flush=True)
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Command failed with exit code {rc}")


if MODE in ("setup", "smoke"):
    run_streaming(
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
        """
    )

if MODE == "smoke":
    run_streaming(
        f"""
        set -euo pipefail
        cd /content/ARLoop
        source .venv/bin/activate
        python scripts/evaluate/evaluate_all_benchmarks_vllm.py \
          --model "{MODEL_ID}" \
          --gpu-memory-utilization 0.85 \
          --max-batch-size 32 \
          --limit 10 \
          --evalplus-limit 5 \
          --bootstrap-iters 100 \
          --allow-code-execution \
          --output-dir results/smoke_1p2b
        """
    )
elif MODE == "full":
    out_slug = MODEL_ID.split("/")[-1].lower().replace("-", "_").replace(".", "p")
    run_streaming(
        f"""
        set -euo pipefail
        cd /content/ARLoop
        source .venv/bin/activate
        python scripts/evaluate/evaluate_all_benchmarks_vllm.py \
          --model "{MODEL_ID}" \
          --gpu-memory-utilization 0.85 \
          --max-batch-size 32 \
          --allow-code-execution \
          --output-dir "results/reproduce_{out_slug}"
        """
    )

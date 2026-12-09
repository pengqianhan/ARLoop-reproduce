#!/usr/bin/env python3
"""Quick (~5 min) Colab L4 runner for Qwen/Qwen3.5-2B-Base EvalPlus (MBPP & HumanEval)."""
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BRANCH = os.environ.get("ARLOOP_BRANCH", "colab-reproduce")


def run_with_heartbeat(cmd: str, log_path: str, heartbeat_sec: int = 15) -> None:
    print(f"\n>>> Starting command (logging to {log_path}):\n{cmd}\n", flush=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_out:
        proc = subprocess.Popen(["bash", "-lc", cmd], stdout=log_out, stderr=subprocess.STDOUT, text=True)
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
                    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"
                )
                print(f"[heartbeat {time.strftime('%H:%M:%S')}] pid={proc.pid} | GPU: {gpu_stat}", flush=True)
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


run_with_heartbeat(
    f"""
    set -euo pipefail
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
    if [[ ! -d /content/ARLoop/.git ]]; then
      git clone -b "{BRANCH}" https://github.com/pengqianhan/ARLoop-reproduce.git /content/ARLoop
    fi
    bash /content/ARLoop/scripts/colab/setup_vm.sh
    """,
    "/content/ep_setup.log",
)

inner = Path("/content/run_qwen_evalplus.py")
inner.write_text(
    r'''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "/content/ARLoop")
from loopedlm.evaluation.runtime import configure_evaluation_runtime
from loopedlm.evaluation.evalplus_adapter import run_evalplus_dataset
from vllm import LLM

configure_evaluation_runtime(online=True)
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["HF_ALLOW_CODE_EVAL"] = "1"

out_dir = Path("/content/ARLoop/results/plan_a_experiments/evalplus")
out_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
llm = LLM(
    model="Qwen/Qwen3.5-2B-Base",
    dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=4096,
    gpu_memory_utilization=0.75,
    enable_prefix_caching=True,
    trust_remote_code=True,
    language_model_only=True,
    seed=0,
)

for ds in ("mbpp", "humaneval"):
    print(f"\n===== EvalPlus: {ds} and {ds}+ =====", flush=True)
    run_evalplus_dataset(
        llm=llm,
        dataset_name=ds,
        output_dir=out_dir,
        max_new_tokens=1024,
        parallel=None,
        generation_only=False,
        limit=None,
    )

print(f"\n=== Qwen3.5-2B-Base EvalPlus Complete ({time.time()-t0:.1f}s) ===", flush=True)
''',
    encoding="utf-8",
)

run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export TOKENIZERS_PARALLELISM=false
    python /content/run_qwen_evalplus.py
    """,
    "/content/ep_run.log",
)

out_dir = Path("/content/ARLoop/results/plan_a_experiments/evalplus")
(out_dir / "ep_run.log").write_bytes(Path("/content/ep_run.log").read_bytes())
tar_path = Path("/content/qwen_evalplus.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(out_dir, arcname="evalplus")
print(f"Packed {tar_path} ({tar_path.stat().st_size/1024:.1f} KB)", flush=True)

#!/usr/bin/env python3
"""Remote Colab L4 runner for Priority 3: ARLoop-1.2B 3-stage training dynamics across HF revisions."""
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


BRANCH = os.environ.get("ARLOOP_BRANCH", "colab-reproduce")
MODEL_ID = "osunlp/ARLoop-1.2B"
# 6 checkpoints spanning Stage 1 (0-60%), Stage 2 (60-80%), and Stage 3 (80-100%)
REVISIONS = [
    ("step-020000", 42),
    ("step-060000", 126),
    ("step-120000", 252),
    ("step-160000", 336),
    ("step-200000", 420),
    ("main", 500),
]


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
    "/content/p3_setup.log",
)

# 2. Write inner evaluation script executed in .venv (computes exact FineWeb-Edu PPL + 3-task vLLM emergence)
inner_script = Path("/content/p3_eval_inner.py")
inner_script.write_text(
    """#!/usr/bin/env python3
import gc
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "osunlp/ARLoop-1.2B"
REVISIONS = [
    ("step-020000", 42, "Stage 1 (Web)"),
    ("step-060000", 126, "Stage 1 (Web)"),
    ("step-120000", 252, "Stage 1 (Web)"),
    ("step-160000", 336, "Stage 2 (Math/Code+)"),
    ("step-200000", 420, "Stage 3 (Cooldown)"),
    ("main", 500, "Stage 3 (Final)"),
]

out_dir = Path("/content/ARLoop/results/priority3_dynamics")
out_dir.mkdir(parents=True, exist_ok=True)

print("=== [1/2] Preparing fixed 128 x 4096 (524K tokens) FineWeb-Edu validation tensor ===", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
ds = load_dataset(
    "HuggingFaceFW/fineweb_edu_100BT-shuffled",
    data_files={"val": ["data/train-00099-of-00100.parquet"]},
    split="val",
    streaming=True,
)
seq_len = 4096
num_seqs = 128
needed = seq_len * num_seqs
buf = []
for row in ds:
    ids = tokenizer.encode(row["text"], add_special_tokens=False)
    buf.extend(ids)
    if tokenizer.eos_token_id is not None:
        buf.append(tokenizer.eos_token_id)
    if len(buf) >= needed:
        break
val_tensor = torch.tensor(buf[:needed], dtype=torch.long).view(num_seqs, seq_len)
val_tensor_path = out_dir / "fineweb_val_128x4096.pt"
torch.save(val_tensor, val_tensor_path)
print(f"Prepared fixed validation tensor: {tuple(val_tensor.shape)} ({val_tensor.numel():,} tokens)", flush=True)

ppl_helper = Path("/content/p3_ppl_one.py")
ppl_helper.write_text(
    '''import json, math, sys, torch
from transformers import AutoModelForCausalLM
model_id, rev, tensor_path, out_json = sys.argv[1:5]
val_tensor = torch.load(tensor_path, map_location="cpu", weights_only=True)
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
loss_sum, total_toks, bs = 0.0, 0, 4
seq_len = val_tensor.shape[1]
with torch.inference_mode():
    for i in range(0, val_tensor.shape[0], bs):
        batch = val_tensor[i:i+bs].to("cuda")
        out = model(input_ids=batch, labels=batch)
        n = batch.shape[0] * (seq_len - 1)
        loss_sum += float(out.loss.item()) * n
        total_toks += n
vl = loss_sum / total_toks
open(out_json, "w").write(json.dumps({"val_loss": round(vl, 4), "val_ppl": round(math.exp(vl), 3)}))
''',
    encoding="utf-8",
)

summary = []
for rev, tokens_b, stage in REVISIONS:
    print(f"\\n================ Evaluating {MODEL_ID} @ {rev} ({tokens_b}B, {stage}) ================", flush=True)
    # A. Exact held-out FineWeb-Edu Validation Perplexity in isolated subprocess (frees 100% VRAM on exit!)
    ppl_json = out_dir / f"ppl_{rev}.json"
    subprocess.run(
        ["/content/ARLoop/.venv/bin/python", str(ppl_helper), MODEL_ID, rev, str(val_tensor_path), str(ppl_json)],
        check=True,
    )
    ppl_res = json.loads(ppl_json.read_text(encoding="utf-8"))
    val_loss, val_ppl = ppl_res["val_loss"], ppl_res["val_ppl"]
    print(f"[{rev}] FineWeb-Edu Val Loss = {val_loss:.4f} | Val PPL = {val_ppl:.2f}", flush=True)

    entry = {
        "revision": rev,
        "tokens_billions": tokens_b,
        "stage": stage,
        "fineweb_val_loss": val_loss,
        "fineweb_val_ppl": val_ppl,
    }

    # B. Downstream Emergence (GSM8K CoT, WinoGrande, OpenBookQA) — identical settings across all 6 revisions
    rev_out = out_dir / f"vllm_{rev}.json"
    cmd = [
        "/content/ARLoop/.venv/bin/python",
        "scripts/evaluate/evaluate_vllm_lm_harness.py",
        "--model", MODEL_ID,
        "--revision", rev,
        "--tasks", "gsm8k_cot,winogrande,openbookqa",
        "--gpu-memory-utilization", "0.80",
        "--max-batch-size", "64",
        "--bootstrap-iters", "100",
        "--output", str(rev_out),
    ]
    subprocess.run(cmd, cwd="/content/ARLoop", check=True)
    res = json.loads(rev_out.read_text(encoding="utf-8"))["results"]
    entry["gsm8k_cot_flexible"] = round(res["gsm8k_cot"]["exact_match,flexible-extract"] * 100, 2)
    entry["winogrande_acc"] = round(res["winogrande"]["acc,none"] * 100, 2)
    entry["openbookqa_acc_norm"] = round(res["openbookqa"]["acc_norm,none"] * 100, 2)
    print(f"[{rev}] Emergence -> GSM8K={entry['gsm8k_cot_flexible']}%, WinoGrande={entry['winogrande_acc']}%, OBQA={entry['openbookqa_acc_norm']}%", flush=True)

    summary.append(entry)
    (out_dir / "arloop_1p2b_dynamics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Clean HF hub cache between revisions so disk stays light
    hf_cache = Path("/root/.cache/huggingface/hub/models--osunlp--ARLoop-1.2B")
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)

print("\\n=== Priority 3 Summary ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
""",
    encoding="utf-8",
)

run_with_heartbeat(
    """
    set -euo pipefail
    cd /content/ARLoop
    /content/ARLoop/.venv/bin/python /content/p3_eval_inner.py
    """,
    "/content/p3_dynamics.log",
)

out_dir = Path("/content/ARLoop/results/priority3_dynamics")
tar_path = Path("/content/priority3_dynamics.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(out_dir, arcname="priority3_dynamics")
    tf.add("/content/p3_dynamics.log", arcname="priority3_dynamics/p3_dynamics.log")
print(f"Packaged Priority 3 bundle -> {tar_path} ({tar_path.stat().st_size} bytes)", flush=True)

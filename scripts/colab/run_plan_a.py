#!/usr/bin/env python3
"""Remote Colab GPU runner for Plan A:
  1. Paper Fig. 10 / Appendix D.2: Inference-Time Recurrence Truncation & Extrapolation (R = 1..6)
     for osunlp/ARLoop-0.6B, osunlp/ARLoop-baseline-0.6B (PreNormLoop-0.6B), and osunlp/ARLoop-1.2B
     on fixed 65,536 FineWeb-Edu validation tokens.
  2. Paper Table 3 / Fig. 1: Headline External Baseline (Qwen/Qwen3.5-2B-Base) full 8-benchmark
     evaluation in the identical vLLM + lm-eval (arloop_largescale) + EvalPlus pipeline.
"""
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
                    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"
                )
                print(
                    f"[heartbeat {time.strftime('%H:%M:%S')}] pid={proc.pid} running | GPU: {gpu_stat}",
                    flush=True,
                )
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
    "/content/plana_setup.log",
)

# 2. Write Exp A1: Inference-Time Recurrence Truncation & Extrapolation (R = 1..6)
exp_a1 = Path("/content/plana_recurrence_extrapolation.py")
exp_a1.write_text(
    r'''#!/usr/bin/env python3
"""Inference-Time Recurrence Truncation & Extrapolation (R = 1..6) on FineWeb-Edu."""
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/content/ARLoop/results/plan_a_experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "recurrence_extrapolation.json"

N_SEQS = 32
SEQ_LEN = 2048
RECURRENCES = [1, 2, 3, 4, 5, 6]
MODELS = [
    ("ARLoop-0.6B", "osunlp/ARLoop-0.6B"),
    ("PreNormLoop-0.6B", "osunlp/ARLoop-baseline-0.6B"),
    ("ARLoop-1.2B", "osunlp/ARLoop-1.2B"),
]


def prepare_val_tensor(tokenizer):
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf = []
    seqs = []
    for ex in ds:
        ids = tokenizer.encode(ex["text"], add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= SEQ_LEN and len(seqs) < N_SEQS:
            seqs.append(buf[:SEQ_LEN])
            buf = buf[SEQ_LEN:]
        if len(seqs) >= N_SEQS:
            break
    return torch.tensor(seqs, dtype=torch.long)


@torch.no_grad()
def eval_model_at_recurrences(label, repo_id, val_ids):
    t0 = time.time()
    print(f"\n=== Evaluating Recurrence R=1..6 for {label} ({repo_id}) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda").eval()
    cfg = model.config
    is_arloop = (cfg.model_type == "arloop")
    n_phys = cfg.physical_layers
    r_train = cfg.loop_count

    # Evaluate all R in a single pass per batch by computing final logits after each loop!
    loss_sums = {r: 0.0 for r in RECURRENCES}
    tok_counts = {r: 0 for r in RECURRENCES}
    batch_size = 2

    for start in range(0, val_ids.shape[0], batch_size):
        ids = val_ids[start : start + batch_size].to("cuda")
        B, T = ids.shape
        position_ids = torch.arange(0, T, device="cuda")[None, :]
        labels = ids[:, 1:].contiguous()
        n_tok = labels.numel()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if is_arloop:
                embedded = (model.transformer.wte(ids) * cfg.embedding_scale).to(torch.bfloat16)
                ve = model.shared_value_embedding(ids)
                blocks, partial = [embedded], embedded
                for loop in range(max(RECURRENCES)):
                    q_loop = min(loop, r_train - 1)
                    for i, block in enumerate(model.transformer.h):
                        eff = loop * n_phys + i
                        q_eff = q_loop * n_phys + i
                        h = model._route(
                            model.attnres_queries[2 * q_eff],
                            model.attnres_norms[2 * q_eff],
                            blocks,
                            partial,
                            block.attn_norm,
                        )
                        if eff > 0 and eff % (cfg.attnres_block_size // 2) == 0:
                            blocks.append(partial)
                            partial = None
                        a = block.attn(h, position_ids, None, ve, None, eff)
                        partial = a if partial is None else partial + a
                        h = model._route(
                            model.attnres_queries[2 * q_eff + 1],
                            model.attnres_norms[2 * q_eff + 1],
                            blocks,
                            partial,
                            block.mlp_norm,
                        )
                        partial = partial + block.mlp(h)

                    r_cur = loop + 1
                    if r_cur in loss_sums:
                        h_fin = model._route(model.final_attnres_query, model.final_attnres_norm, blocks, partial)
                        with torch.autocast(device_type="cuda", enabled=False):
                            h_fin = model.transformer.ln_f(h_fin)
                        logits = F.linear(h_fin[:, :-1, :], model.transformer.wte.weight).float()
                        if cfg.logit_softcap is not None:
                            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
                        loss_sums[r_cur] += float(loss.item())
                        tok_counts[r_cur] += n_tok
            else:
                h = model.transformer.wte(ids) * cfg.embedding_scale
                ve = model.shared_value_embedding(ids)
                for loop in range(max(RECURRENCES)):
                    for i, block in enumerate(model.transformer.h):
                        eff = loop * n_phys + i
                        h = h + block.attn(block.norm_1(h), position_ids, None, ve, None, eff)
                        h = h + block.mlp(block.norm_2(h))
                    r_cur = loop + 1
                    if r_cur in loss_sums:
                        with torch.autocast(device_type="cuda", enabled=False):
                            h_fin = model.transformer.ln_f(h)
                        logits = F.linear(h_fin[:, :-1, :], model.transformer.wte.weight).float()
                        if cfg.logit_softcap is not None:
                            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
                        loss_sums[r_cur] += float(loss.item())
                        tok_counts[r_cur] += n_tok

    per_r = {}
    for r in RECURRENCES:
        avg_loss = loss_sums[r] / tok_counts[r]
        ppl = math.exp(min(avg_loss, 20.0))
        per_r[str(r)] = {"val_loss": round(avg_loss, 5), "val_ppl": round(ppl, 3)}
        print(f"  [{label}] R={r} | Val Loss={avg_loss:.4f} | Val PPL={ppl:.2f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "repo_id": repo_id,
        "trained_recurrence": r_train,
        "physical_layers": n_phys,
        "recurrences": per_r,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained("osunlp/ARLoop-0.6B", trust_remote_code=True)
    val_ids = prepare_val_tensor(tokenizer)
    res = {
        "meta": {
            "n_seqs": N_SEQS,
            "seq_len": SEQ_LEN,
            "total_tokens": N_SEQS * SEQ_LEN,
            "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
            "gpu": torch.cuda.get_device_name(0),
            "extrapolation_policy": "For ARLoop R > 3, reuse Loop 3 depth queries/norms; for PreNormLoop, unroll shared layers directly.",
        },
        "models": {},
    }
    for label, repo_id in MODELS:
        res["models"][label] = eval_model_at_recurrences(label, repo_id, val_ids)
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Saved Recurrence Extrapolation to {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
''',
    encoding="utf-8",
)

# 3. Write Exp A2: Headline External Baseline (Qwen/Qwen3.5-2B-Base, fallback Qwen/Qwen3-1.7B-Base)
exp_a2 = Path("/content/plana_eval_external_baseline.py")
exp_a2.write_text(
    r'''#!/usr/bin/env python3
"""Evaluate Paper Table 3 / Fig. 1 External Baseline (Qwen/Qwen3.5-2B-Base) in the identical
vLLM + lm-eval (arloop_largescale) + EvalPlus pipeline."""
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content/ARLoop")

from loopedlm.evaluation.runtime import PROJECT_ROOT, configure_evaluation_runtime

OUT_DIR = Path("/content/ARLoop/results/plan_a_experiments/external_baseline")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("Qwen/Qwen3.5-2B-Base", {"language_model_only": True}),
    ("Qwen/Qwen3.5-2B-Base", {"limit_mm_per_prompt": {"image": 0, "video": 0}}),
    ("Qwen/Qwen3-1.7B-Base", {}),
]


def main():
    t0 = time.time()
    configure_evaluation_runtime(online=True)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import gc
    import torch
    from lm_eval import simple_evaluate, utils
    from lm_eval.models.vllm_causallms import VLLM
    from lm_eval.tasks import TaskManager
    from loopedlm.evaluation.evalplus_adapter import run_evalplus_dataset

    adapter = None
    selected_model = None
    last_err = None
    for model_id, extra_kwargs in CANDIDATES:
        print(f"\n=== Trying vLLM load for external baseline: {model_id} (extra={extra_kwargs}) ===", flush=True)
        try:
            adapter = VLLM(
                pretrained=model_id,
                dtype="bfloat16",
                tensor_parallel_size=1,
                data_parallel_size=1,
                max_model_len=4096,
                max_gen_toks=1024,
                batch_size="auto",
                max_batch_size=64,
                add_bos_token=False,  # Qwen base tokenizers do not prepend BOS
                gpu_memory_utilization=0.75,
                enable_prefix_caching=True,
                trust_remote_code=True,
                seed=0,
                **extra_kwargs,
            )
            selected_model = model_id
            print(f">>> Successfully loaded {selected_model} in vLLM!", flush=True)
            break
        except Exception as e:
            print(f">>> Failed to load {model_id} in vLLM: {e}", flush=True)
            last_err = e
            gc.collect()
            torch.cuda.empty_cache()

    if adapter is None:
        raise RuntimeError(f"Could not load any external baseline in vLLM: {last_err}")

    task_manager = TaskManager(include_path=PROJECT_ROOT / "lm_eval_tasks")
    result = simple_evaluate(
        model=adapter,
        tasks=["arloop_largescale"],
        num_fewshot=None,
        bootstrap_iters=100000,
        task_manager=task_manager,
    )
    if result is None:
        raise RuntimeError("lm-eval returned no result")

    result_path = OUT_DIR / "arloop_largescale.json"
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=utils.handle_non_serializable) + "\n",
        encoding="utf-8",
    )
    print(utils.make_table(result), flush=True)

    evalplus_dir = OUT_DIR / "evalplus"
    evalplus_dir.mkdir(parents=True, exist_ok=True)
    evalplus_summary = {}
    for dataset_name in ("mbpp", "humaneval"):
        print(f"\n===== EvalPlus: {dataset_name} and {dataset_name}+ =====", flush=True)
        ep_res = run_evalplus_dataset(
            llm=adapter.model,
            dataset_name=dataset_name,
            output_dir=evalplus_dir,
            max_new_tokens=1024,
            allow_code_execution=True,
        )
        evalplus_summary[dataset_name] = ep_res

    meta = {
        "model_id": selected_model,
        "elapsed_sec": round(time.time() - t0, 1),
        "evalplus_summary": evalplus_summary,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"\n=== External Baseline {selected_model} Evaluation Complete ({meta['elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
''',
    encoding="utf-8",
)

# 4. Run Exp A1 first (fast, ~3-4 min), then Exp A2 in a fresh process (full VRAM for vLLM)
run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export TOKENIZERS_PARALLELISM=false
    python /content/plana_recurrence_extrapolation.py
    """,
    "/content/plana_exp1_extrapolation.log",
)

run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export TOKENIZERS_PARALLELISM=false
    python /content/plana_eval_external_baseline.py
    """,
    "/content/plana_exp2_baseline.log",
)

# 5. Pack results + logs
out_dir = Path("/content/ARLoop/results/plan_a_experiments")
for log_name in ["plana_setup.log", "plana_exp1_extrapolation.log", "plana_exp2_baseline.log"]:
    src = Path("/content") / log_name
    if src.exists():
        (out_dir / log_name).write_bytes(src.read_bytes())

tar_path = Path("/content/plan_a_experiments.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(out_dir, arcname="plan_a_experiments")

print(f"\n=== Plan A Suite Complete! Packed archive: {tar_path} ({tar_path.stat().st_size/1024:.1f} KB) ===", flush=True)

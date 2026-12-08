#!/usr/bin/env python3
"""Remote Colab GPU runner for Tier 1 Paper Reproduction Suite:
  1. Fig. 4, Fig. 8, Fig. 9 (Appendix C): Causal Layer Effect on 50 shared MATH & 50 MBPP examples
     comparing osunlp/ARLoop-0.6B vs osunlp/ARLoop-baseline-0.6B (PreNormLoop-0.6B).
  2. Fig. 3 & Fig. 5: Depth Attention Weights Heatmap & Cross-Recurrence Residual-Block Cosine Similarity
     on FineWeb-Edu validation tokens for osunlp/ARLoop-0.6B and osunlp/ARLoop-1.2B.
  3. Table 4: Single-GPU Training Peak Memory & Throughput Profiling at R=4 (140M & 370M)
     comparing PreNormLoop, ARLoop_full, and ARLoop_sw.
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
    "/content/t1_setup.log",
)

# 2. Write inner experiment script 1: Causal Layer Effect (Fig. 4, 8, 9)
exp1_script = Path("/content/t1_causal_layer_effect.py")
exp1_script.write_text(
    r'''#!/usr/bin/env python3
"""Exact Appendix C Causal Layer Effect (Fig. 4, Fig. 8, Fig. 9) on 50 MATH & 50 MBPP examples."""
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/content/ARLoop/results/tier1_experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "causal_layer_effect.json"

N_EXAMPLES = 50
MAX_SEQ_LEN = 1024

MODELS = {
    "ARLoop-0.6B": "osunlp/ARLoop-0.6B",
    "PreNormLoop-0.6B": "osunlp/ARLoop-baseline-0.6B",
}


def load_50_mbpp():
    for ds_name, cfg, split in [
        ("evalplus/mbppplus", None, "test"),
        ("google-research-datasets/mbpp", "sanitized", "test"),
    ]:
        try:
            ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            items = []
            for row in ds:
                prompt = f"Write a Python function to solve the following task.\n\n{row['prompt'].strip()}\n\nSolution:\n"
                sol = row["code"].strip()
                if prompt and sol:
                    items.append((prompt, sol))
                if len(items) >= N_EXAMPLES:
                    break
            print(f"[MBPP] Loaded {len(items)} examples from {ds_name}", flush=True)
            return ds_name, items
        except Exception as e:
            print(f"[MBPP] Fallback from {ds_name}: {e}", flush=True)
    raise RuntimeError("Could not load MBPP dataset")


def load_50_math():
    for ds_name, cfg, split in [
        ("DigitalLearningGmbH/MATH-lighteval", None, "test"),
        ("hendrycks/competition_math", None, "test"),
        ("EleutherAI/hendrycks_math", "algebra", "test"),
    ]:
        try:
            ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            items = []
            for row in ds:
                prob = row.get("problem", "").strip()
                sol = row.get("solution", "").strip()
                if prob and sol:
                    prompt = f"Problem:\n{prob}\n\nSolution:\n"
                    items.append((prompt, sol))
                if len(items) >= N_EXAMPLES:
                    break
            print(f"[MATH] Loaded {len(items)} examples from {ds_name}", flush=True)
            return ds_name, items
        except Exception as e:
            print(f"[MATH] Fallback from {ds_name}: {e}", flush=True)
    raise RuntimeError("Could not load MATH dataset")


def tokenize_examples(tokenizer, items):
    tokenized = []
    for prompt, sol in items:
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        s_ids = tokenizer.encode(sol, add_special_tokens=False)
        if len(p_ids) + len(s_ids) > MAX_SEQ_LEN:
            avail = MAX_SEQ_LEN - len(p_ids)
            if avail < 16:
                p_ids = p_ids[: MAX_SEQ_LEN - 64]
                avail = 64
            s_ids = s_ids[:avail]
        full_ids = p_ids + s_ids
        sol_start = len(p_ids)
        sol_end = len(full_ids)
        tokenized.append((torch.tensor([full_ids], dtype=torch.long), sol_start, sol_end))
    return tokenized


@torch.no_grad()
def run_arloop_causal(model, input_ids, sol_start, sol_end):
    """Exact ARLoopForCausalLM forward with state caching at every unrolled layer s."""
    device = input_ids.device
    cfg = model.config
    n_phys = cfg.physical_layers
    n_total = cfg.loop_count * n_phys
    length = input_ids.shape[1]
    position_ids = torch.arange(0, length, device=device)[None, :]
    sol_slice = slice(sol_start, sol_end)
    # Next-token prediction positions for solution tokens
    out_slice = slice(max(0, sol_start - 1), sol_end - 1)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        embedded = (model.transformer.wte(input_ids) * cfg.embedding_scale).to(torch.bfloat16)
        ve = model.shared_value_embedding(input_ids)

        # 1. Baseline pass: cache pre-layer states and baseline contributions c_{ell, t}
        blocks = [embedded]
        partial = embedded
        pre_states = []
        base_c = []
        for loop in range(cfg.loop_count):
            for i, block in enumerate(model.transformer.h):
                eff = loop * n_phys + i
                pre_states.append((list(blocks), partial))
                h = model._route(model.attnres_queries[2 * eff], model.attnres_norms[2 * eff], blocks, partial, block.attn_norm)
                if eff > 0 and eff % (cfg.attnres_block_size // 2) == 0:
                    blocks.append(partial)
                    partial = None
                a = block.attn(h, position_ids, None, ve, None, eff)
                partial = a if partial is None else partial + a
                h = model._route(model.attnres_queries[2 * eff + 1], model.attnres_norms[2 * eff + 1], blocks, partial, block.mlp_norm)
                m = block.mlp(h)
                partial = partial + m
                base_c.append((a[0, sol_slice] + m[0, sol_slice]).float())

        h_fin = model._route(model.final_attnres_query, model.final_attnres_norm, blocks, partial)
        with torch.autocast(device_type="cuda", enabled=False):
            h_fin = model.transformer.ln_f(h_fin)
        logits = F.linear(h_fin[:, out_slice, :], model.transformer.wte.weight).float()
        if cfg.logit_softcap is not None:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        base_p = F.softmax(logits[0], dim=-1)  # [T_sol, V]
        base_c_norms = [c.norm(dim=-1).clamp_min(1e-8) for c in base_c]

        # 2. Intervene on each unrolled layer s = 0..n_total-1 starting from pre_states[s]
        e_layer = torch.zeros((n_total, n_total), dtype=torch.float32, device=device)
        e_out = torch.zeros((n_total,), dtype=torch.float32, device=device)

        for s in range(n_total):
            b_cur = list(pre_states[s][0])
            p_cur = pre_states[s][1]
            for eff in range(s, n_total):
                block = model.transformer.h[eff % n_phys]
                h = model._route(model.attnres_queries[2 * eff], model.attnres_norms[2 * eff], b_cur, p_cur, block.attn_norm)
                if eff > 0 and eff % (cfg.attnres_block_size // 2) == 0:
                    b_cur.append(p_cur)
                    p_cur = None
                if eff == s:
                    a = torch.zeros_like(h)
                else:
                    a = block.attn(h, position_ids, None, ve, None, eff)
                p_cur = a if p_cur is None else p_cur + a
                h = model._route(model.attnres_queries[2 * eff + 1], model.attnres_norms[2 * eff + 1], b_cur, p_cur, block.mlp_norm)
                if eff == s:
                    m = torch.zeros_like(h)
                else:
                    m = block.mlp(h)
                p_cur = p_cur + m
                if eff > s:
                    c_bar = (a[0, sol_slice] + m[0, sol_slice]).float()
                    rel = (base_c[eff] - c_bar).norm(dim=-1) / base_c_norms[eff]
                    e_layer[s, eff] = rel.max()

            h_fin = model._route(model.final_attnres_query, model.final_attnres_norm, b_cur, p_cur)
            with torch.autocast(device_type="cuda", enabled=False):
                h_fin = model.transformer.ln_f(h_fin)
            logits = F.linear(h_fin[:, out_slice, :], model.transformer.wte.weight).float()
            if cfg.logit_softcap is not None:
                logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
            p_bar = F.softmax(logits[0], dim=-1)
            e_out[s] = (base_p - p_bar).norm(dim=-1).max()

    return e_layer.cpu(), e_out.cpu()


@torch.no_grad()
def run_prenorm_causal(model, input_ids, sol_start, sol_end):
    """Exact ARLoopBaselineForCausalLM forward with state caching at every unrolled layer s."""
    device = input_ids.device
    cfg = model.config
    n_phys = cfg.physical_layers
    n_total = cfg.loop_count * n_phys
    length = input_ids.shape[1]
    position_ids = torch.arange(0, length, device=device)[None, :]
    sol_slice = slice(sol_start, sol_end)
    out_slice = slice(max(0, sol_start - 1), sol_end - 1)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        h = model.transformer.wte(input_ids) * cfg.embedding_scale
        ve = model.shared_value_embedding(input_ids)

        pre_states = []
        base_c = []
        for loop in range(cfg.loop_count):
            for i, block in enumerate(model.transformer.h):
                eff = loop * n_phys + i
                pre_states.append(h)
                a = block.attn(block.norm_1(h), position_ids, None, ve, None, eff)
                h = h + a
                m = block.mlp(block.norm_2(h))
                h = h + m
                base_c.append((a[0, sol_slice] + m[0, sol_slice]).float())

        with torch.autocast(device_type="cuda", enabled=False):
            h_fin = model.transformer.ln_f(h)
        logits = F.linear(h_fin[:, out_slice, :], model.transformer.wte.weight).float()
        if cfg.logit_softcap is not None:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        base_p = F.softmax(logits[0], dim=-1)
        base_c_norms = [c.norm(dim=-1).clamp_min(1e-8) for c in base_c]

        e_layer = torch.zeros((n_total, n_total), dtype=torch.float32, device=device)
        e_out = torch.zeros((n_total,), dtype=torch.float32, device=device)

        for s in range(n_total):
            h_cur = pre_states[s]
            for eff in range(s, n_total):
                block = model.transformer.h[eff % n_phys]
                if eff == s:
                    a = torch.zeros_like(h_cur)
                else:
                    a = block.attn(block.norm_1(h_cur), position_ids, None, ve, None, eff)
                h_cur = h_cur + a
                if eff == s:
                    m = torch.zeros_like(h_cur)
                else:
                    m = block.mlp(block.norm_2(h_cur))
                h_cur = h_cur + m
                if eff > s:
                    c_bar = (a[0, sol_slice] + m[0, sol_slice]).float()
                    rel = (base_c[eff] - c_bar).norm(dim=-1) / base_c_norms[eff]
                    e_layer[s, eff] = rel.max()

            with torch.autocast(device_type="cuda", enabled=False):
                h_fin = model.transformer.ln_f(h_cur)
            logits = F.linear(h_fin[:, out_slice, :], model.transformer.wte.weight).float()
            if cfg.logit_softcap is not None:
                logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
            p_bar = F.softmax(logits[0], dim=-1)
            e_out[s] = (base_p - p_bar).norm(dim=-1).max()

    return e_layer.cpu(), e_out.cpu()


def aggregate_metrics(e_layer_max, e_out_max):
    n_total = e_out_max.shape[0]
    layer_effect_raw = []
    for s in range(n_total):
        if s < n_total - 1:
            layer_effect_raw.append(float(e_layer_max[s, s + 1 :].mean().item()))
        else:
            layer_effect_raw.append(0.0)
    out_effect_raw = [float(x) for x in e_out_max.tolist()]

    l_sum = sum(layer_effect_raw) or 1.0
    o_sum = sum(out_effect_raw) or 1.0
    layer_norm = [v / l_sum for v in layer_effect_raw]
    out_norm = [v / o_sum for v in out_effect_raw]

    # Per-loop mass (3 loops of 18 layers each)
    per_loop_layer = [
        round(sum(layer_norm[0:18]), 5),
        round(sum(layer_norm[18:36]), 5),
        round(sum(layer_norm[36:54]), 5),
    ]
    per_loop_out = [
        round(sum(out_norm[0:18]), 5),
        round(sum(out_norm[18:36]), 5),
        round(sum(out_norm[36:54]), 5),
    ]
    return {
        "layer_effect_norm": [round(v, 6) for v in layer_norm],
        "output_effect_norm": [round(v, 6) for v in out_norm],
        "layer_effect_raw": [round(v, 6) for v in layer_effect_raw],
        "output_effect_raw": [round(v, 6) for v in out_effect_raw],
        "per_loop_layer_share": per_loop_layer,
        "per_loop_output_share": per_loop_out,
    }


def main():
    t0 = time.time()
    mbpp_src, mbpp_items = load_50_mbpp()
    math_src, math_items = load_50_math()

    tokenizer = AutoTokenizer.from_pretrained("osunlp/ARLoop-0.6B", trust_remote_code=True)
    datasets_tok = {
        "MBPP": {"source": mbpp_src, "examples": tokenize_examples(tokenizer, mbpp_items)},
        "MATH": {"source": math_src, "examples": tokenize_examples(tokenizer, math_items)},
    }

    results = {
        "meta": {
            "n_examples": N_EXAMPLES,
            "max_seq_len": MAX_SEQ_LEN,
            "gpu": torch.cuda.get_device_name(0),
            "datasets": {"MBPP": mbpp_src, "MATH": math_src},
        },
        "models": {},
    }

    for label, repo_id in MODELS.items():
        print(f"\n=== Loading {label} ({repo_id}) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to("cuda").eval()
        is_arloop = (model.config.model_type == "arloop")
        n_total = model.config.loop_count * model.config.physical_layers
        results["models"][label] = {}

        for ds_key, ds_info in datasets_tok.items():
            t_ds = time.time()
            e_layer_max = torch.zeros((n_total, n_total), dtype=torch.float32)
            e_out_max = torch.zeros((n_total,), dtype=torch.float32)
            for idx, (ids, sol_s, sol_e) in enumerate(ds_info["examples"]):
                ids_gpu = ids.to("cuda")
                if is_arloop:
                    el, eo = run_arloop_causal(model, ids_gpu, sol_s, sol_e)
                else:
                    el, eo = run_prenorm_causal(model, ids_gpu, sol_s, sol_e)
                e_layer_max = torch.maximum(e_layer_max, el)
                e_out_max = torch.maximum(e_out_max, eo)
                if (idx + 1) % 10 == 0 or idx == 0:
                    print(
                        f"  [{label} | {ds_key}] {idx+1}/{N_EXAMPLES} done ({time.time()-t_ds:.1f}s)",
                        flush=True,
                    )
            agg = aggregate_metrics(e_layer_max, e_out_max)
            agg["elapsed_sec"] = round(time.time() - t_ds, 1)
            results["models"][label][ds_key] = agg
            print(
                f"  >>> {label} | {ds_key} per-loop layer share={agg['per_loop_layer_share']} "
                f"| output share={agg['per_loop_output_share']}",
                flush=True,
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    results["meta"]["total_elapsed_sec"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== Saved Causal Layer Effect results to {OUT_PATH} ({results['meta']['total_elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
''',
    encoding="utf-8",
)

# 3. Write inner experiment script 2: Depth Attention Weights & Cosine Similarity (Fig. 3 & Fig. 5)
exp2_script = Path("/content/t1_depth_attention_diag.py")
exp2_script.write_text(
    r'''#!/usr/bin/env python3
"""Depth Attention Weights & Residual-Block Pairwise Cosine Similarity Diagnostics (Fig. 3 & Fig. 5)."""
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/content/ARLoop/results/tier1_experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "depth_attention_diagnostics.json"

N_SEQS = 16
SEQ_LEN = 1024
MODELS = [
    ("ARLoop-0.6B", "osunlp/ARLoop-0.6B"),
    ("ARLoop-1.2B", "osunlp/ARLoop-1.2B"),
]


def prepare_val_batches(tokenizer):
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
    return torch.tensor(seqs, dtype=torch.long)  # [N_SEQS, SEQ_LEN]


@torch.no_grad()
def diagnose_model(label, repo_id, val_ids):
    t0 = time.time()
    print(f"\n=== Diagnosing Depth Attention for {label} ({repo_id}) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda").eval()
    cfg = model.config
    n_phys = cfg.physical_layers
    n_loops = cfg.loop_count
    n_layers_per_block = cfg.attnres_block_size // 2
    n_total_layers = n_loops * n_phys
    n_sublayers = 2 * n_total_layers + 1  # including final_attnres
    # Total residual sources: Embedding (0) + finalized blocks (1 .. num_blocks)
    num_blocks = (n_total_layers + n_layers_per_block - 1) // n_layers_per_block
    n_sources = 1 + num_blocks  # index 0 = Embedding, 1..num_blocks = Loop k Block j

    weight_sum = torch.zeros((n_sublayers, n_sources), dtype=torch.float64)
    cos_sum = torch.zeros((n_sources, n_sources), dtype=torch.float64)
    total_tokens = 0

    def route_and_record(sub_idx, query, norm, blocks, partial, output_norm=None):
        # Track global source indices for each entry in values
        values = blocks + [partial]
        src_indices = list(range(len(blocks))) + [len(blocks)]  # partial becomes block index len(blocks)
        # Note: at effective == 0, blocks=[embedded] and partial=embedded -> both index 0?
        # Keep exact mapping: blocks[0]=0 (Emb), blocks[k]=k, partial=len(blocks) (capped at n_sources-1)
        if len(blocks) == 1 and partial is blocks[0]:
            src_indices = [0, 0]
        else:
            src_indices = list(range(len(blocks))) + [min(len(blocks), n_sources - 1)]

        if len(values) > cfg.sw_blocks + 1:
            values = [values[0], *values[-cfg.sw_blocks:]]
            src_indices = [src_indices[0], *src_indices[-cfg.sw_blocks:]]

        with torch.autocast(device_type="cuda", enabled=False):
            stacked = torch.stack(values, dim=-2).float()
            scores = (stacked * (query.float() * norm.weight.float())).sum(-1)
            scores = scores * torch.rsqrt(stacked.square().mean(-1) + norm.eps)
            weights = scores.softmax(dim=-1)  # [B, T, K]
            w_tok_sum = weights.sum(dim=(0, 1)).double().cpu()  # [K]
            for k, s_idx in enumerate(src_indices):
                weight_sum[sub_idx, s_idx] += w_tok_sum[k]

            y = torch.zeros_like(partial, dtype=torch.float32)
            for i, value in enumerate(values):
                y = y + weights[..., i, None] * value.float()
            if output_norm is not None:
                y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.eps)
                y = y * output_norm.weight.float()
        return y.to(partial.dtype)

    batch_size = 2
    for start in range(0, val_ids.shape[0], batch_size):
        ids = val_ids[start : start + batch_size].to("cuda")
        B, T = ids.shape
        position_ids = torch.arange(0, T, device="cuda")[None, :]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            embedded = (model.transformer.wte(ids) * cfg.embedding_scale).to(torch.bfloat16)
            ve = model.shared_value_embedding(ids)
            blocks, partial = [embedded], embedded
            for loop in range(n_loops):
                for i, block in enumerate(model.transformer.h):
                    eff = loop * n_phys + i
                    h = route_and_record(
                        2 * eff,
                        model.attnres_queries[2 * eff],
                        model.attnres_norms[2 * eff],
                        blocks,
                        partial,
                        block.attn_norm,
                    )
                    if eff > 0 and eff % n_layers_per_block == 0:
                        blocks.append(partial)
                        partial = None
                    a = block.attn(h, position_ids, None, ve, None, eff)
                    partial = a if partial is None else partial + a
                    h = route_and_record(
                        2 * eff + 1,
                        model.attnres_queries[2 * eff + 1],
                        model.attnres_norms[2 * eff + 1],
                        blocks,
                        partial,
                        block.mlp_norm,
                    )
                    partial = partial + block.mlp(h)

            _ = route_and_record(
                2 * n_total_layers,
                model.final_attnres_query,
                model.final_attnres_norm,
                blocks,
                partial,
                None,
            )
            # Finalized blocks list: blocks + [partial] has length n_sources
            all_blocks = blocks + [partial]
            assert len(all_blocks) == n_sources, f"Expected {n_sources} blocks, got {len(all_blocks)}"
            # Pairwise cosine similarity averaged over tokens
            normed = [F.normalize(b.float().reshape(-1, cfg.hidden_size), dim=-1) for b in all_blocks]
            # [N_sources, B*T, D] -> einsum over D and sum over B*T
            mat = torch.stack(normed, dim=0)  # [S, N, D]
            # Compute token-level cosine matrix summed over N tokens
            for i_s in range(n_sources):
                for j_s in range(i_s, n_sources):
                    c = (mat[i_s] * mat[j_s]).sum(dim=-1).sum().double().cpu()
                    cos_sum[i_s, j_s] += c
                    if i_s != j_s:
                        cos_sum[j_s, i_s] += c
            total_tokens += B * T

    avg_weights = (weight_sum / total_tokens).tolist()
    avg_cos = (cos_sum / total_tokens).tolist()

    # Build human-readable block labels
    blocks_per_loop = n_phys // n_layers_per_block
    block_labels = ["Embedding"]
    for lp in range(1, n_loops + 1):
        for bk in range(1, blocks_per_loop + 1):
            block_labels.append(f"Loop {lp}, Block {bk}")

    # Key summary metrics: cross-recurrence cosine similarity (same block position across adjacent loops)
    cross_loop_cos = []
    for lp in range(n_loops - 1):
        for bk in range(blocks_per_loop):
            idx1 = 1 + lp * blocks_per_loop + bk
            idx2 = 1 + (lp + 1) * blocks_per_loop + bk
            cross_loop_cos.append({
                "pair": f"{block_labels[idx1]} <-> {block_labels[idx2]}",
                "cosine": round(avg_cos[idx1][idx2], 4),
            })

    # Final sublayer attention weight breakdown
    final_w = {block_labels[k]: round(avg_weights[-1][k], 4) for k in range(n_sources)}

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "repo_id": repo_id,
        "physical_layers": n_phys,
        "loop_count": n_loops,
        "attnres_block_size": cfg.attnres_block_size,
        "sw_blocks": cfg.sw_blocks,
        "total_tokens": total_tokens,
        "block_labels": block_labels,
        "attention_weights": [[round(x, 5) for x in row] for row in avg_weights],
        "cosine_similarity": [[round(x, 4) for x in row] for row in avg_cos],
        "cross_loop_cosine_summary": cross_loop_cos,
        "final_sublayer_weights": final_w,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  >>> {label} final_sublayer_weights={final_w}", flush=True)
    print(f"  >>> {label} cross_loop_cosine={cross_loop_cos}", flush=True)
    return out


def main():
    tokenizer = AutoTokenizer.from_pretrained("osunlp/ARLoop-0.6B", trust_remote_code=True)
    val_ids = prepare_val_batches(tokenizer)
    res = {
        "meta": {
            "n_seqs": N_SEQS,
            "seq_len": SEQ_LEN,
            "total_tokens": N_SEQS * SEQ_LEN,
            "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
            "gpu": torch.cuda.get_device_name(0),
        },
        "models": {},
    }
    for label, repo_id in MODELS:
        res["models"][label] = diagnose_model(label, repo_id, val_ids)
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Saved Depth Attention Diagnostics to {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
''',
    encoding="utf-8",
)

# 4. Write inner experiment script 3: Table 4 Training Memory & Throughput Profiling
exp3_script = Path("/content/t1_table4_profiling.py")
exp3_script.write_text(
    r'''#!/usr/bin/env python3
"""Table 4 Single-GPU Training Peak Memory (GiB) & Throughput (tokens/s) at R=4."""
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content/ARLoop")
sys.path.insert(0, "/content/ARLoop/third_party/flash-linear-attention")

import torch
from loopedlm.models.config import Config

OUT_DIR = Path("/content/ARLoop/results/tier1_experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "table4_profiling.json"

SEQ_LEN = 2048
WARMUP_STEPS = 5
BENCH_STEPS = 15


def benchmark_config(scale_label, variant_label, cfg_name, overrides, batch_size):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = Config.from_name(cfg_name, **overrides)
    model = cfg.construct_model(gradient_checkpointing=False).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)

    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, SEQ_LEN), device="cuda", dtype=torch.long)
    labels = torch.randint(0, cfg.vocab_size, (batch_size, SEQ_LEN), device="cuda", dtype=torch.long)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, labels=labels)
            loss = out["loss"]
        loss.backward()
        optimizer.step()

    # Warmup
    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Timed benchmark
    t0 = time.perf_counter()
    for _ in range(BENCH_STEPS):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_mem_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tokens_per_sec = (BENCH_STEPS * batch_size * SEQ_LEN) / elapsed

    del optimizer, model, input_ids, labels
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  [{scale_label} | {variant_label:11s}] bs={batch_size} | params={n_params/1e6:.1f}M | "
        f"Peak VRAM={peak_mem_gib:.2f} GiB | Throughput={tokens_per_sec/1e3:.2f}k tok/s",
        flush=True,
    )
    return {
        "batch_size": batch_size,
        "seq_len": SEQ_LEN,
        "params_m": round(n_params / 1e6, 2),
        "peak_memory_gib": round(peak_mem_gib, 3),
        "throughput_tok_s": round(tokens_per_sec, 1),
    }


def main():
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"=== Table 4 Profiling on {gpu_name} ({total_vram_gib:.1f} GiB VRAM) ===", flush=True)

    # Choose batch sizes that safely fit without OOM (matching paper's no-activation-checkpointing setup)
    if total_vram_gib >= 70:
        bs_map = {"140M": 8, "370M": 8}
    elif total_vram_gib >= 35:
        bs_map = {"140M": 8, "370M": 4}
    else:  # L4 24 GiB
        bs_map = {"140M": 4, "370M": 2}

    scales = [
        (
            "140M",
            bs_map["140M"],
            [
                ("PreNorm", "prenorm-small-140m", {"loop_count": 4, "attn_impl": "sdpa"}),
                ("ARLoop_full", "arloop-small-140m", {"loop_count": 4, "attnres_block_size": 6, "attnres_sliding_window": False, "attn_impl": "sdpa"}),
                ("ARLoop_sw", "arloop-small-140m", {"loop_count": 4, "attnres_block_size": 6, "attnres_sliding_window": True, "sw_blocks": 3, "attn_impl": "sdpa"}),
            ],
        ),
        (
            "370M",
            bs_map["370M"],
            [
                ("PreNorm", "prenorm-medium-370m", {"loop_count": 4, "attn_impl": "sdpa"}),
                ("ARLoop_full", "arloop-medium-370m", {"loop_count": 4, "attnres_block_size": 12, "attnres_sliding_window": False, "attn_impl": "sdpa"}),
                ("ARLoop_sw", "arloop-medium-370m", {"loop_count": 4, "attnres_block_size": 12, "attnres_sliding_window": True, "sw_blocks": 3, "attn_impl": "sdpa"}),
            ],
        ),
    ]

    results = {
        "meta": {
            "gpu": gpu_name,
            "total_vram_gib": round(total_vram_gib, 2),
            "loop_count": 4,
            "seq_len": SEQ_LEN,
            "warmup_steps": WARMUP_STEPS,
            "bench_steps": BENCH_STEPS,
            "activation_checkpointing": False,
        },
        "scales": {},
    }

    for scale_label, bs, variants in scales:
        print(f"\n--- Scale: {scale_label} (R=4, bs={bs}) ---", flush=True)
        scale_res = {}
        for var_label, cfg_name, overrides in variants:
            scale_res[var_label] = benchmark_config(scale_label, var_label, cfg_name, overrides, bs)

        # Compute relative overhead vs PreNorm
        pn_mem = scale_res["PreNorm"]["peak_memory_gib"]
        pn_tps = scale_res["PreNorm"]["throughput_tok_s"]
        for var_label in ["ARLoop_full", "ARLoop_sw"]:
            scale_res[var_label]["mem_delta_gib"] = round(scale_res[var_label]["peak_memory_gib"] - pn_mem, 3)
            scale_res[var_label]["tps_overhead_pct"] = round(
                (1.0 - scale_res[var_label]["throughput_tok_s"] / pn_tps) * 100.0, 2
            )
        results["scales"][scale_label] = scale_res

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== Saved Table 4 Profiling to {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
''',
    encoding="utf-8",
)

# 5. Execute all 3 Tier 1 experiments sequentially in .venv
run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export TOKENIZERS_PARALLELISM=false
    python /content/t1_depth_attention_diag.py
    """,
    "/content/t1_exp2_depth_attn.log",
)

run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export PYTHONPATH="/content/ARLoop:/content/ARLoop/third_party/flash-linear-attention:${PYTHONPATH:-}"
    python /content/t1_table4_profiling.py
    """,
    "/content/t1_exp3_table4.log",
)

run_with_heartbeat(
    """
    set -euo pipefail
    source /content/ARLoop/.venv/bin/activate
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export TOKENIZERS_PARALLELISM=false
    python /content/t1_causal_layer_effect.py
    """,
    "/content/t1_exp1_causal.log",
)

# 6. Pack all results + logs into /content/tier1_experiments.tar.gz
out_dir = Path("/content/ARLoop/results/tier1_experiments")
for log_name in ["t1_setup.log", "t1_exp1_causal.log", "t1_exp2_depth_attn.log", "t1_exp3_table4.log"]:
    src = Path("/content") / log_name
    if src.exists():
        (out_dir / log_name).write_bytes(src.read_bytes())

tar_path = Path("/content/tier1_experiments.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(out_dir, arcname="tier1_experiments")

print(f"\n=== Tier 1 Suite Complete! Packed archive: {tar_path} ({tar_path.stat().st_size/1024:.1f} KB) ===", flush=True)

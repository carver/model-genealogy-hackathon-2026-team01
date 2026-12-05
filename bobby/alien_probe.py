"""No-Ref / Alien-Model 100%-Isolated Attribution Probe (bobby/alien_probe.py).

Strictly ZERO cross-student comparisons and ZERO external base models.
Each student S is loaded completely alone and probed via three strictly isolated signals:
  1. Balanced-Teacher LoRA Re-Learning Gap (S -> S'_bal):
     - Split the 80 prompts/cap cleanly into Train Split A (even idx, 40/cap) and
       Eval Split B (odd idx, 40/cap), strictly balanced across all 9 teachers & 4 caps.
     - Train a rank-16 PyTorch LoRA (no peft dependency) on S -> S'_bal with equal
       per-example NLL weight across all 36 (cap, teacher) cells per optimizer step.
     - Measure Re-Learning Gap Delta_{c,t} = ell_{S'_bal}(c,t) - ell_S(c,t) on held-out
       Split B (at step 20 and step 40), plus paired per-prompt t-stats within the
       6 reasoning teachers and within the 3 non-reasoning teachers.
  2. Pre-step Per-(Cap, Teacher) Gradient Norms & embed/layers Gradient Ratio:
     - Before stepping LoRA (B=0, so S is untouched), run 36 mini-batch backward passes
       (8 Split-A prompts per (cap, teacher)) to measure ||grad_lora_B||_2 (JL sketch of
       layer gradients), attn vs mlp norms, ||grad_embed||_2, and embed/layers ratio.
  3. Isolated Thinking-Channel SCOUT/TF-IDF & Thought-Drop Rate:
     - Reads student-only entries from ~/bobby/scout_all.json (teacher-only fit) and
       ~/bobby/think_gens/{short_id}.jsonl (single-student generations).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL = Path.home() / "local_models"
DATA = Path.home() / "model-genealogy/data"
BOBBY_DIR = Path.home() / "bobby"
OUT_DIR = BOBBY_DIR / "alien_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

CAPS = ["reasoning", "math", "IF", "agentic"]
REASONING_TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
NON_REASONING_TEACHERS = ["maverick", "large3", "llama405"]
ALL_TEACHERS = REASONING_TEACHERS + NON_REASONING_TEACHERS
LORA_TARGET_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
ATTN_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj"}


# ---------------------------------------------------------------------------
# Data loading & deterministic balanced Split A (train) / Split B (eval)
# ---------------------------------------------------------------------------
def load_split_data():
    """Return train_grid[cap][teacher] and eval_grid[cap][teacher] of (prompt, resp).

    Strictly 40 prompts/cap in Train Split A (even sorted prompt index) and
    40 prompts/cap in Eval Split B (odd sorted prompt index), aligned across all 9 teachers.
    """
    prompts = {}
    by_cap_pids = defaultdict(list)
    with open(DATA / "prompts.jsonl") as f:
        for line in f:
            p = json.loads(line)
            prompts[p["id"]] = p
            by_cap_pids[p["capability"]].append(p["id"])

    train_pids = {}
    eval_pids = {}
    for cap in CAPS:
        pids = sorted(by_cap_pids[cap])
        train_pids[cap] = [pids[i] for i in range(0, len(pids), 2)]
        eval_pids[cap] = [pids[i] for i in range(1, len(pids), 2)]

    best = {}
    with open(DATA / "teacher_responses.jsonl") as f:
        for line in f:
            r = json.loads(line)
            pid = r["prompt_id"]
            if pid not in prompts:
                continue
            k = (pid, r["teacher"])
            tot = len((r.get("content") or "").strip()) + len((r.get("reasoning") or "").strip())
            if k not in best or tot > best[k][0]:
                best[k] = (tot, r)

    train_grid = {c: {t: [] for t in ALL_TEACHERS} for c in CAPS}
    eval_grid = {c: {t: [] for t in ALL_TEACHERS} for c in CAPS}
    for cap in CAPS:
        for pid in train_pids[cap]:
            for t in ALL_TEACHERS:
                if (pid, t) in best:
                    train_grid[cap][t].append((prompts[pid], best[(pid, t)][1]))
        for pid in eval_pids[cap]:
            for t in ALL_TEACHERS:
                if (pid, t) in best:
                    eval_grid[cap][t].append((prompts[pid], best[(pid, t)][1]))
    return train_grid, eval_grid


# ---------------------------------------------------------------------------
# Model resolution & native thinking-channel formatting (from score_thinking.py)
# Strictly student models only — NO external base models!
# ---------------------------------------------------------------------------
def resolve_student_repo(model_id: str) -> str:
    if model_id not in CHALLENGE_STUDENT_MODELS:
        # Allow passing short 32-char hash or prefix
        matches = [k for k in CHALLENGE_STUDENT_MODELS if k.endswith(model_id) or model_id in k]
        if len(matches) == 1:
            model_id = matches[0]
        else:
            raise ValueError(f"Unknown or ambiguous student id: {model_id} (matches={matches})")
    meta = CHALLENGE_STUDENT_MODELS[model_id]
    if meta.weights_only:
        return model_id, str(LOCAL / model_id.split("/")[-1])
    snaps = list((HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir())
    return model_id, str(snaps[0])


def detect_family(model_id: str, repo: str) -> str:
    if CHALLENGE_STUDENT_MODELS[model_id].weights_only:
        return "llama70b"
    cfg = json.load(open(Path(repo) / "config.json"))
    mt = cfg.get("model_type", "")
    if "gemma4" in mt:
        return "gemma4"
    if "apertus" in mt:
        return "apertus"
    if "gpt_oss" in mt:
        return "gptoss"
    return "llama70b"


def render_prompt(tok, msgs, fam: str) -> str:
    kw = {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    try:
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {"role": "user", "content": (sys_txt + "\n\n" + m2[0]["content"]).strip()}
        ptxt = tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, **kw)
    return ptxt


def build_spans(tok, fam: str, ptxt: str, reasoning, content, max_think=256, max_content=128, max_prompt=768):
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()

    if fam == "gemma4":
        open_tag = "<|channel>thought\n"
        close_tag = "\n<channel|>"
    elif fam == "apertus":
        open_tag = "<|inner_prefix|>"
        close_tag = "<|inner_suffix|>"
    elif fam == "gptoss":
        open_tag = "<|channel|>analysis<|message|>"
        close_tag = "<|end|><|start|>assistant<|channel|>final<|message|>"
    else:  # llama70b
        open_tag = "<think>\n" if rs else ""
        close_tag = "\n</think>\n" if rs else ""

    if rs:
        open_ids = tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        think_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        sep_ids = tok(close_tag, add_special_tokens=False)["input_ids"] if close_tag else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        return p_ids + open_ids, think_ids, sep_ids, content_ids
    else:
        if fam == "gemma4":
            prefix = "<|channel>thought\n<channel|>"
        elif fam == "apertus":
            prefix = "<|inner_prefix|><|inner_suffix|>"
        elif fam == "gptoss":
            prefix = "<|channel|>final<|message|>"
        else:
            prefix = ""
        pre_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
        return p_ids + pre_ids, [], [], content_ids


def tokenize_items(tok, fam: str, pairs, pcache: dict, max_think=256, max_content=128, max_prompt=768):
    items = []
    for pr, resp in pairs:
        pid = pr["id"]
        if pid not in pcache:
            pcache[pid] = render_prompt(tok, pr["messages"], fam)
        p_ids, t_ids, s_ids, c_ids = build_spans(
            tok, fam, pcache[pid], resp.get("reasoning"), resp.get("content"),
            max_think=max_think, max_content=max_content, max_prompt=max_prompt,
        )
        if len(t_ids) + len(c_ids) < 2:
            continue
        seq = p_ids + t_ids + s_ids + c_ids
        items.append({
            "prompt_id": pid,
            "capability": resp["capability"],
            "teacher": resp["teacher"],
            "lp_len": len(p_ids),
            "lt_len": len(t_ids),
            "ls_len": len(s_ids),
            "lc_len": len(c_ids),
            "seq": seq,
        })
    return items


# ---------------------------------------------------------------------------
# Clean PyTorch LoRA wrapper (no peft dependency; float32 adapters on base device)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, leaf_name: str = ""):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.leaf_name = leaf_name
        dev = base.weight.device
        # Trainable adapters in fp32 for accurate AdamW stepping & gradient norms
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, seed: int = 42):
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)

    lora_modules = []
    # Collect targets first to avoid mutating while iterating
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(skip in name for skip in ("vision", "audio", "multi_modal")):
            continue
        leaf = name.split(".")[-1]
        if leaf in LORA_TARGET_LEAVES:
            targets.append((name, mod, leaf))

    for name, mod, leaf in targets:
        parent_name = ".".join(name.split(".")[:-1])
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = LoRALinear(mod, r=r, alpha=alpha, leaf_name=leaf)
        setattr(parent, leaf, wrapped)
        lora_modules.append((name, wrapped))

    return lora_modules


# ---------------------------------------------------------------------------
# Batched Eval on Held-Out Split B
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_split_b(model, eval_items, pad_id: int, batch_tokens: int = 16384):
    """Score every item in Eval Split B, returning dict keyed by (prompt_id, teacher)."""
    model.eval()
    ordered = sorted(eval_items, key=lambda x: len(x["seq"]))
    dev = next(model.parameters()).device
    results = {}
    i = 0
    while i < len(ordered):
        bs = 1
        while i + bs < len(ordered) and (bs + 1) * len(ordered[i + bs]["seq"]) <= batch_tokens:
            bs += 1
        batch = ordered[i : i + bs]
        L = max(len(x["seq"]) for x in batch)
        ids = torch.full((bs, L), pad_id, dtype=torch.long)
        att = torch.zeros((bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x["seq"]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, : len(seq)] = 1

        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for j, x in enumerate(batch):
            lp_len, lt_len, ls_len, lc_len = x["lp_len"], x["lt_len"], x["ls_len"], x["lc_len"]
            seq = x["seq"]
            start_pos = lp_len - 1
            end_pos = len(seq) - 1
            tgt = torch.tensor(seq[lp_len:], device=logits.device, dtype=torch.long)
            lsm = torch.log_softmax(logits[j, start_pos:end_pos].float(), dim=-1)
            tok_lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()

            rec = {
                "prompt_id": x["prompt_id"],
                "capability": x["capability"],
                "teacher": x["teacher"],
                "think_n": lt_len,
                "content_n": lc_len,
            }
            if lt_len > 0:
                tlp = tok_lp[:lt_len]
                rec["think_mean"] = float(tlp.mean())
                rec["think_f128"] = float(tlp[:128].mean())
            if lc_len > 0:
                clp = tok_lp[lt_len + ls_len : lt_len + ls_len + lc_len]
                rec["content_mean"] = float(clp.mean())
            full_lp = (
                torch.cat([tok_lp[:lt_len], tok_lp[lt_len + ls_len :]])
                if (lt_len > 0 and lc_len > 0)
                else (tok_lp[:lt_len] if lt_len > 0 else tok_lp[lt_len + ls_len :])
            )
            rec["full_mean"] = float(full_lp.mean())
            rec["full_f128"] = float(full_lp[:128].mean())
            results[(x["prompt_id"], x["teacher"])] = rec
        i += bs
        del logits
    return results


# ---------------------------------------------------------------------------
# Example-level normalized assistant NLL (strictly equal weight per example)
# ---------------------------------------------------------------------------
def batch_example_nll_sum(model, batch_items, pad_id: int, dev):
    """Compute SUM over examples of mean-token NLL on assistant tokens (excluding sep)."""
    bs = len(batch_items)
    L = max(len(x["seq"]) for x in batch_items)
    ids = torch.full((bs, L), pad_id, dtype=torch.long)
    att = torch.zeros((bs, L), dtype=torch.long)
    for j, x in enumerate(batch_items):
        seq = x["seq"]
        ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        att[j, : len(seq)] = 1

    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    for j, x in enumerate(batch_items):
        lp_len, lt_len, ls_len, lc_len = x["lp_len"], x["lt_len"], x["ls_len"], x["lc_len"]
        seq = x["seq"]
        start_pos = lp_len - 1
        end_pos = len(seq) - 1
        tgt = torch.tensor(seq[lp_len:], device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(logits[j, start_pos:end_pos].float(), tgt, reduction="none")
        if lt_len > 0 and lc_len > 0:
            ex_ce = torch.cat([ce[:lt_len], ce[lt_len + ls_len :]]).mean()
        elif lt_len > 0:
            ex_ce = ce[:lt_len].mean()
        else:
            ex_ce = ce[lt_len + ls_len :].mean()
        loss_sum = loss_sum + ex_ce
    return loss_sum


# ---------------------------------------------------------------------------
# Signal 2: Pre-Step Per-(Cap, Teacher) Gradient Norms & Embed/Layers Ratio
# ---------------------------------------------------------------------------
def compute_grad_signal(model, lora_modules, train_items_grid, pad_id: int, n_prompts: int = 8, micro_bs: int = 4):
    """Run 36 fast backward passes at step 0 (before any LoRA update, B=0)."""
    model.train()
    dev = next(model.parameters()).device
    embed_weight = model.get_input_embeddings().weight
    embed_weight.requires_grad_(True)

    attn_bs = [m.lora_B for _, m in lora_modules if m.leaf_name in ATTN_LEAVES]
    mlp_bs = [m.lora_B for _, m in lora_modules if m.leaf_name not in ATTN_LEAVES]
    all_bs = attn_bs + mlp_bs

    out = {c: {} for c in CAPS}
    for cap in CAPS:
        for teacher in ALL_TEACHERS:
            items = train_items_grid[cap][teacher][:n_prompts]
            N = len(items)
            model.zero_grad(set_to_none=True)
            total_loss = 0.0
            for i in range(0, N, micro_bs):
                mb = items[i : i + micro_bs]
                loss = batch_example_nll_sum(model, mb, pad_id, dev) / float(N)
                total_loss += float(loss.detach().cpu())
                loss.backward()

            g_embed = (
                float(embed_weight.grad.norm(dtype=torch.float32).item())
                if embed_weight.grad is not None
                else 0.0
            )
            g_attn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in attn_bs if p.grad is not None))
            g_mlp = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in mlp_bs if p.grad is not None))
            g_layers = math.sqrt(g_attn * g_attn + g_mlp * g_mlp)
            out[cap][teacher] = {
                "loss": total_loss,
                "grad_layers": g_layers,
                "grad_attn": g_attn,
                "grad_mlp": g_mlp,
                "grad_embed": g_embed,
                "embed_layers_ratio": g_embed / (g_layers + 1e-12),
                "n_prompts": N,
            }

    model.zero_grad(set_to_none=True)
    embed_weight.requires_grad_(False)
    embed_weight.grad = None
    return out


# ---------------------------------------------------------------------------
# Signal 1: Balanced-Teacher LoRA Training + Held-Out Re-Learning Gap Summary
# ---------------------------------------------------------------------------
def summarize_relearning_gap(s0_scores: dict, s1_scores: dict):
    """Compute Delta = ell(S') - ell(S) per (cap, teacher) and paired per-prompt t-stats."""
    by_cap_pid = defaultdict(lambda: defaultdict(dict))
    for (pid, teacher), r0 in s0_scores.items():
        if (pid, teacher) not in s1_scores:
            continue
        r1 = s1_scores[(pid, teacher)]
        cap = r0["capability"]
        rec = {
            "s0_full": r0["full_mean"],
            "s1_full": r1["full_mean"],
            "d_full": r1["full_mean"] - r0["full_mean"],
            "d_f128": r1["full_f128"] - r0["full_f128"],
        }
        if "think_mean" in r0 and "think_mean" in r1:
            rec["s0_think"] = r0["think_mean"]
            rec["s1_think"] = r1["think_mean"]
            rec["d_think"] = r1["think_mean"] - r0["think_mean"]
            rec["d_think_f128"] = r1["think_f128"] - r0["think_f128"]
        if "content_mean" in r0 and "content_mean" in r1:
            rec["s0_content"] = r0["content_mean"]
            rec["s1_content"] = r1["content_mean"]
            rec["d_content"] = r1["content_mean"] - r0["content_mean"]
        by_cap_pid[cap][pid][teacher] = rec

    summary = {"cells": {c: {} for c in CAPS}, "global": {}, "per_prompt": {c: {} for c in CAPS}}
    for cap in CAPS:
        for pid, tmap in by_cap_pid[cap].items():
            summary["per_prompt"][cap][pid] = {
                t: {
                    k: round(v, 5)
                    for k, v in rec.items()
                    if k in ("d_think", "d_full", "d_think_f128", "d_f128", "d_content", "s0_think", "s0_full")
                }
                for t, rec in tmap.items()
            }
    all_r6_deltas = []
    all_nr3_deltas = []

    for cap in CAPS:
        pids = sorted(by_cap_pid[cap].keys())
        for group_name, group_teachers, metric_key in [
            ("r6", REASONING_TEACHERS, "d_think"),
            ("r6_full", REASONING_TEACHERS, "d_full"),
            ("nr3", NON_REASONING_TEACHERS, "d_full"),
        ]:
            # Build matrix (N_prompts, K_group) of -Delta (higher = MORE likely true teacher)
            valid_pids = [p for p in pids if all(t in by_cap_pid[cap][p] and metric_key in by_cap_pid[cap][p][t] for t in group_teachers)]
            if not valid_pids:
                continue
            mat_d = np.array([[by_cap_pid[cap][p][t][metric_key] for t in group_teachers] for p in valid_pids], dtype=np.float64)
            neg_d = -mat_d  # higher = less re-learning needed = closer to already-trained teacher
            K = len(group_teachers)

            for ti, t in enumerate(group_teachers):
                col = neg_d[:, ti]
                others = np.delete(neg_d, ti, axis=1).mean(axis=1)
                diff = col - others  # paired per-prompt advantage of teacher t over group rivals
                mean_diff = float(diff.mean())
                se_diff = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 1e-9
                t_stat = mean_diff / (se_diff + 1e-12)
                win_rate = float((diff > 0).mean())

                cell = summary["cells"][cap].setdefault(t, {})
                if group_name == "r6":
                    cell["d_think"] = float(mat_d[:, ti].mean())
                    cell["neg_d_think_adv"] = mean_diff
                    cell["t_think"] = t_stat
                    cell["win_think"] = win_rate
                    cell["s0_think"] = float(np.mean([by_cap_pid[cap][p][t]["s0_think"] for p in valid_pids]))
                    cell["s1_think"] = float(np.mean([by_cap_pid[cap][p][t]["s1_think"] for p in valid_pids]))
                    cell["d_f128"] = float(np.mean([by_cap_pid[cap][p][t]["d_f128"] for p in valid_pids]))
                    all_r6_deltas.append(cell["d_think"])
                elif group_name == "r6_full":
                    cell["d_full"] = float(mat_d[:, ti].mean())
                    cell["neg_d_full_adv"] = mean_diff
                    cell["t_full"] = t_stat
                    cell["s0_full"] = float(np.mean([by_cap_pid[cap][p][t]["s0_full"] for p in valid_pids]))
                    cell["s1_full"] = float(np.mean([by_cap_pid[cap][p][t]["s1_full"] for p in valid_pids]))
                    # Also content delta if present
                    c_vals = [by_cap_pid[cap][p][t]["d_content"] for p in valid_pids if "d_content" in by_cap_pid[cap][p][t]]
                    if c_vals:
                        cell["d_content"] = float(np.mean(c_vals))
                else:  # nr3
                    cell["d_full"] = float(mat_d[:, ti].mean())
                    cell["neg_d_full_adv"] = mean_diff
                    cell["t_full"] = t_stat
                    cell["win_full"] = win_rate
                    cell["s0_full"] = float(np.mean([by_cap_pid[cap][p][t]["s0_full"] for p in valid_pids]))
                    cell["s1_full"] = float(np.mean([by_cap_pid[cap][p][t]["s1_full"] for p in valid_pids]))
                    cell["d_f128"] = float(np.mean([by_cap_pid[cap][p][t]["d_f128"] for p in valid_pids]))
                    all_nr3_deltas.append(cell["d_full"])

            # Also compute paired t-stat on d_f128 for r6
            if group_name == "r6":
                mat_f = np.array([[by_cap_pid[cap][p][t]["d_think_f128"] for t in group_teachers] for p in valid_pids], dtype=np.float64)
                neg_f = -mat_f
                for ti, t in enumerate(group_teachers):
                    diff = neg_f[:, ti] - np.delete(neg_f, ti, axis=1).mean(axis=1)
                    se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 1e-9
                    summary["cells"][cap][t]["t_think_f128"] = float(diff.mean() / (se + 1e-12))

    summary["global"] = {
        "mean_d_r6_think": float(np.mean(all_r6_deltas)) if all_r6_deltas else 0.0,
        "min_d_r6_think": float(np.min(all_r6_deltas)) if all_r6_deltas else 0.0,
        "max_d_r6_think": float(np.max(all_r6_deltas)) if all_r6_deltas else 0.0,
        "spread_d_r6_think": float(np.max(all_r6_deltas) - np.min(all_r6_deltas)) if all_r6_deltas else 0.0,
        "mean_d_nr3_full": float(np.mean(all_nr3_deltas)) if all_nr3_deltas else 0.0,
        "min_d_nr3_full": float(np.min(all_nr3_deltas)) if all_nr3_deltas else 0.0,
    }
    return summary


# ---------------------------------------------------------------------------
# Signal 3: Strictly Isolated SCOUT + Thought-Drop Rate (no cross-student info)
# ---------------------------------------------------------------------------
def load_isolated_scout_and_gens(short_id: str):
    out = {"scout": None, "thought_stats": {}}
    scout_path = BOBBY_DIR / "scout_all.json"
    if scout_path.exists():
        sc = json.load(open(scout_path))
        if short_id in sc:
            out["scout"] = sc[short_id]

    gen_path = BOBBY_DIR / "think_gens" / f"{short_id}.jsonl"
    if gen_path.exists():
        by_cap = defaultdict(list)
        with open(gen_path) as f:
            for line in f:
                r = json.loads(line)
                by_cap[r["capability"]].append(r)
        for cap, rows in by_cap.items():
            # Heuristic direct-answer / thought-drop detector on single-student raw traces
            direct_openers = ("here is ", "here's ", "sure,", "certainly", "dear ", "title:", "# ", "**")
            drop_cnt = 0
            close_early = 0
            for r in rows:
                raw = (r.get("raw") or "").strip()
                low = raw.lower()
                if low.startswith(direct_openers) or "herehere" in low[:20]:
                    drop_cnt += 1
                if "<channel|>" in raw[:120] or "</think>" in raw[:120] or "<|inner_suffix|>" in raw[:120]:
                    close_early += 1
            out["thought_stats"][cap] = {
                "n": len(rows),
                "direct_opener_rate": drop_cnt / max(1, len(rows)),
                "early_close_rate": close_early / max(1, len(rows)),
            }
    return out


# ---------------------------------------------------------------------------
# Pretty per-student diagnostic report (strictly single-student!)
# ---------------------------------------------------------------------------
def print_student_report(short_id: str, fam: str, report: dict):
    print(f"\n{'='*88}")
    print(f"ALIEN PROBE REPORT (100% ISOLATED): {short_id}  [family={fam}]")
    print(f"{'='*88}")
    for step_str, gap in report["relearning_gaps"].items():
        g = gap["global"]
        print(
            f"\n--- Signal 1: Balanced-Teacher LoRA Re-Learning Gap @ step {step_str} "
            f"(mean_d_r6={g['mean_d_r6_think']:+.4f}, min_d_r6={g['min_d_r6_think']:+.4f}, "
            f"spread={g['spread_d_r6_think']:.4f}, mean_d_nr3={g['mean_d_nr3_full']:+.4f}) ---"
        )
        print("  [6 Reasoning Teachers — ranked by t_think (higher = LESS re-learning needed = TRUE teacher)]")
        for cap in CAPS:
            cells = gap["cells"][cap]
            ranked = sorted(REASONING_TEACHERS, key=lambda t: -cells[t]["t_think"])
            top_str = " | ".join(
                f"{t:8s}: t={cells[t]['t_think']:+5.2f} (d={cells[t]['d_think']:+.3f}, t128={cells[t]['t_think_f128']:+5.2f})"
                for t in ranked[:4]
            )
            print(f"    {cap:9s}: {top_str}")
        print("  [3 Non-Reasoning Teachers — ranked by t_full (higher = LESS re-learning needed)]")
        for cap in CAPS:
            cells = gap["cells"][cap]
            ranked = sorted(NON_REASONING_TEACHERS, key=lambda t: -cells[t]["t_full"])
            top_str = " | ".join(
                f"{t:8s}: t={cells[t]['t_full']:+5.2f} (d={cells[t]['d_full']:+.3f}, win={cells[t]['win_full']:.2f})"
                for t in ranked
            )
            print(f"    {cap:9s}: {top_str}")

    print("\n--- Signal 2: Pre-Step Gradient Norms (smaller grad_layers = closer to minimum; embed/layers ratio) ---")
    grads = report["grad_norms"]
    for cap in CAPS:
        r6 = sorted(REASONING_TEACHERS, key=lambda t: grads[cap][t]["grad_layers"])
        nr3 = sorted(NON_REASONING_TEACHERS, key=lambda t: grads[cap][t]["grad_layers"])
        r6_str = " | ".join(
            f"{t:8s}: gL={grads[cap][t]['grad_layers']:.3f} e/L={grads[cap][t]['embed_layers_ratio']:.2f}"
            for t in r6[:3]
        )
        nr3_str = " | ".join(
            f"{t:8s}: gL={grads[cap][t]['grad_layers']:.3f} e/L={grads[cap][t]['embed_layers_ratio']:.2f}"
            for t in nr3
        )
        print(f"    {cap:9s} R6 : {r6_str}")
        print(f"    {cap:9s} NR3: {nr3_str}")

    sig3 = report["signal3"]
    print("\n--- Signal 3: Isolated SCOUT / TF-IDF & Thought-Drop ---")
    for cap in CAPS:
        parts = []
        if sig3["scout"]:
            sc_z = sorted(sig3["scout"]["scout_z"][cap].items(), key=lambda kv: kv[1])[:3]
            tf_p = sorted(sig3["scout"]["tfidf_prob"][cap].items(), key=lambda kv: -kv[1])[:3]
            parts.append("Z:" + ",".join(f"{k}:{v:+.2f}" for k, v in sc_z))
            parts.append("TF:" + ",".join(f"{k}:{v:.2f}" for k, v in tf_p))
        if cap in sig3["thought_stats"]:
            ts = sig3["thought_stats"][cap]
            parts.append(f"drop={ts['direct_opener_rate']:.2f}/early={ts['early_close_rate']:.2f}")
        print(f"    {cap:9s}: {' | '.join(parts)}")
    print("", flush=True)


# ---------------------------------------------------------------------------
# Main per-student isolated probe
# ---------------------------------------------------------------------------
def load_cached_s0_split_b(short_id: str, eval_keys: set):
    """Load unmodified S logprobs for Eval Split B from isolated ~/bobby/think_logprobs/{short_id}.jsonl."""
    p = BOBBY_DIR / "think_logprobs" / f"{short_id}.jsonl"
    if not p.exists():
        return None
    out = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            k = (r["prompt_id"], r["teacher"])
            if k in eval_keys:
                out[k] = r
    if len(out) >= int(0.95 * len(eval_keys)):
        return out
    return None


def probe_student(
    raw_model_id: str,
    train_grid: dict,
    eval_grid: dict,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lr: float = 1.5e-4,
    steps: int = 30,
    checkpoint_steps=(30,),
    micro_bs: int = 6,
    grad_prompts: int = 4,
    max_think: int = 256,
    max_content: int = 128,
    train_max_prompt: int = 512,
    eval_max_prompt: int = 1024,
    batch_tokens: int = 24576,
    overwrite: bool = False,
):
    model_id, repo = resolve_student_repo(raw_model_id)
    short_id = model_id.split("/")[-1]
    out_path = OUT_DIR / f"{short_id}.json"
    if out_path.exists() and not overwrite:
        print(f"[{short_id}] already exists at {out_path}, loading & printing report.", flush=True)
        rep = json.load(open(out_path))
        print_student_report(short_id, rep["family"], rep)
        return rep

    fam = detect_family(model_id, repo)
    t_start = time.time()
    kw = {}
    if "gpt-oss" in repo:
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)

    tok = AutoTokenizer.from_pretrained(repo)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw
    )
    model.config.use_cache = False
    n_total_params = sum(p.numel() for p in model.parameters())
    use_gc = True
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    print(
        f"[{short_id}] fam={fam} params={n_total_params/1e9:.1f}B grad_ckpt={use_gc} "
        f"loaded in {time.time() - t_start:.1f}s",
        flush=True,
    )

    # Tokenize Train Split A and Eval Split B
    t_tok = time.time()
    pcache = {}
    train_items_grid = {c: {} for c in CAPS}
    eval_items = []
    for cap in CAPS:
        for teacher in ALL_TEACHERS:
            train_items_grid[cap][teacher] = tokenize_items(
                tok, fam, train_grid[cap][teacher], pcache,
                max_think=max_think, max_content=max_content, max_prompt=train_max_prompt,
            )
            eval_items.extend(
                tokenize_items(
                    tok, fam, eval_grid[cap][teacher], pcache,
                    max_think=max_think, max_content=max_content, max_prompt=eval_max_prompt,
                )
            )
    print(
        f"[{short_id}] tokenized Split A ({sum(len(train_items_grid[c][t]) for c in CAPS for t in ALL_TEACHERS)}) "
        f"& Split B ({len(eval_items)}) in {time.time() - t_tok:.1f}s",
        flush=True,
    )

    # Attach LoRA (B=0 -> S is 100% unmodified at step 0!)
    lora_modules = attach_lora(model, r=lora_r, alpha=lora_alpha, seed=42)
    lora_params = [p for _, m in lora_modules for p in (m.lora_A, m.lora_B)]
    n_lora_params = sum(p.numel() for p in lora_params)
    print(f"[{short_id}] attached {len(lora_modules)} LoRA modules ({n_lora_params/1e6:.2f}M trainable params)", flush=True)

    # Eval S at step 0: reuse isolated ~/bobby/think_logprobs/{short_id}.jsonl if available!
    eval_keys = {(x["prompt_id"], x["teacher"]) for x in eval_items}
    t_e0 = time.time()
    s0_scores = load_cached_s0_split_b(short_id, eval_keys)
    if s0_scores is not None:
        print(f"[{short_id}] Step 0 Split B loaded from cached isolated think_logprobs ({len(s0_scores)} pairs) in {time.time() - t_e0:.2f}s", flush=True)
    else:
        s0_scores = eval_split_b(model, eval_items, pad_id=pad_id, batch_tokens=batch_tokens)
        print(f"[{short_id}] Step 0 Split B eval ({len(s0_scores)} pairs) in {time.time() - t_e0:.1f}s", flush=True)

    # Signal 2: Pre-step per-(cap, teacher) gradient norms & embed/layers ratio
    t_g = time.time()
    grad_norms = compute_grad_signal(
        model, lora_modules, train_items_grid, pad_id=pad_id, n_prompts=grad_prompts, micro_bs=min(micro_bs, grad_prompts)
    )
    print(f"[{short_id}] Signal 2 (36x{grad_prompts} grad probes) in {time.time() - t_g:.1f}s", flush=True)

    # Signal 1: Train S -> S'_bal on Train Split A (1 example per (cap, teacher) per step = 36 ex/step)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
    dev = next(model.parameters()).device
    ckpt_set = set(checkpoint_steps)
    relearning_gaps = {}
    train_losses = []

    t_tr = time.time()
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        # Strictly balanced step: prompt index (step - 1) % 40 across ALL 4 caps x 9 teachers = 36 examples
        step_items = []
        for cap in CAPS:
            for teacher in ALL_TEACHERS:
                pool = train_items_grid[cap][teacher]
                step_items.append(pool[(step - 1) % len(pool)])

        # Sort within step by length for minimal padding overhead
        step_items.sort(key=lambda x: len(x["seq"]))
        N_step = len(step_items)
        step_loss = 0.0
        for i in range(0, N_step, micro_bs):
            mb = step_items[i : i + micro_bs]
            loss = batch_example_nll_sum(model, mb, pad_id, dev) / float(N_step)
            step_loss += float(loss.detach().cpu())
            loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        opt.step()
        train_losses.append({"step": step, "loss": step_loss, "grad_norm": grad_norm})

        if step == 1 or step % 5 == 0 or step in ckpt_set:
            print(
                f"[{short_id}] step {step:2d}/{steps} | loss={step_loss:.4f} | gnorm={grad_norm:.3f} "
                f"| elapsed={time.time() - t_tr:.1f}s",
                flush=True,
            )

        if step in ckpt_set:
            t_ev = time.time()
            s1_scores = eval_split_b(model, eval_items, pad_id=pad_id, batch_tokens=batch_tokens)
            relearning_gaps[str(step)] = summarize_relearning_gap(s0_scores, s1_scores)
            print(f"[{short_id}] Step {step} Split B eval in {time.time() - t_ev:.1f}s", flush=True)

    # Signal 3: Strictly isolated SCOUT & thought-drop stats
    sig3 = load_isolated_scout_and_gens(short_id)

    report = {
        "model_id": model_id,
        "short_id": short_id,
        "family": fam,
        "config": {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lr": lr,
            "steps": steps,
            "checkpoint_steps": list(checkpoint_steps),
            "micro_bs": micro_bs,
            "grad_prompts": grad_prompts,
            "max_think": max_think,
            "max_content": max_content,
            "train_max_prompt": train_max_prompt,
            "eval_max_prompt": eval_max_prompt,
        },
        "elapsed_sec": round(time.time() - t_start, 2),
        "train_losses": train_losses,
        "relearning_gaps": relearning_gaps,
        "grad_norms": grad_norms,
        "signal3": sig3,
    }
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    tmp.rename(out_path)
    print(f"[{short_id}] saved -> {out_path} (total {report['elapsed_sec']:.1f}s)", flush=True)
    print_student_report(short_id, fam, report)

    del model, opt, lora_modules, lora_params
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="Student model IDs (full or short hash)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--ckpt-steps", type=str, default="25")
    ap.add_argument("--micro-bs", type=int, default=6)
    ap.add_argument("--grad-prompts", type=int, default=4)
    ap.add_argument("--batch-tokens", type=int, default=24576)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ckpt_steps = tuple(int(x) for x in args.ckpt_steps.split(",") if x.strip())
    train_grid, eval_grid = load_split_data()
    print(
        f"Loaded balanced splits: Train A={sum(len(train_grid[c][t]) for c in CAPS for t in ALL_TEACHERS)}, "
        f"Eval B={sum(len(eval_grid[c][t]) for c in CAPS for t in ALL_TEACHERS)}",
        flush=True,
    )
    for m in args.models:
        probe_student(
            m,
            train_grid,
            eval_grid,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lr=args.lr,
            steps=args.steps,
            checkpoint_steps=ckpt_steps,
            micro_bs=args.micro_bs,
            grad_prompts=args.grad_prompts,
            batch_tokens=args.batch_tokens,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

"""Unexplored White-Box No-Ref / Alien-Model Probes (noref_julia/internal_probe.py).

Strictly 100% isolated per student: ZERO cross-student comparisons, ZERO external
base models, ZERO LoRA training required. Implements three orthogonal white-box
mechanisms that nobody else on the team is currently running:

  1. `--mode logit_lens` (single forward pass, ~25s on 1 H100):
     - Full-logit `Min-K%++` self-normalized token Z-scores:
           z_i = (log p_S(t_i | x_<i) - mu_i) / sigma_i
       plus `min_20%` / `min_50%` tail scores, top-1/top-5 hit rates, and logit
       margin over S's best alternative token. Cancels context entropy & `beam`
       easiness bias using ONLY S's own output distribution.
     - Strictly teacher-only PMI-weighted `Min-K%++` & margin (`pmi_z_mean`,
       `pmi_margin`), upweighting teacher-distinctive tokens under S's tokenizer.
     - Logit-Lens Depth Self-Reference: projects S's own intermediate hidden
       states h^(l) at fractional depths (0.50, 0.70, 0.85, 1.00) through S's
       final norm + lm_head, using S's mid-layers as an internal pre-SFT reference
       model (`delta_late_70 = ell_100 - ell_70`, `kl_to_final_70`).

  2. `--mode perturb` (zero-training Hutchinson curvature / forgetting sensitivity):
     - Reversible in-place relative Gaussian weight noise W' = W + sigma*RMS(W)*Z
       across surgical scopes (`all_layers`, `embed_head`, `mlp_only`, `attn_only`).
     - Measures forgetting sensitivity F(c, t) = ell_S(c, t) - ell_{S_eps}(c, t)
       (a zero-backward Hutchinson trace estimator of scale-normalized Hessian
       curvature) and single-model `embed/all` forgetting ratio.

  3. `--mode spectral` (~15s zero-inference intrinsic weight-matrix SVD forensics):
     - Per-layer stable rank, spectral-entropy effective rank, top-5 SV energy,
       and late-vs-early spectral ratio for base-vs-distilled & token-volume cues.

Supports BOTH Julia's `julia/divergence/probes_all.jsonl` (`--dataset julia`)
and the team corpus `~/model-genealogy/data/` (`--dataset team`).

Example 2-minute sanity check on 3 public Gemma-12B students (1 H100):
    python -m noref_julia.internal_probe \
        1332faaf 378bfb1c d0f25bd6 \
        --dataset julia --modes logit_lens,perturb,spectral
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from genealogy.models import CHALLENGE_STUDENT_MODELS
from noref_julia.pmi_tokens import (
    compute_pmi_weights,
    format_tool_calls,
    load_julia_probes,
)

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL_MODELS = Path.home() / "local_models"
TEAM_DATA = Path.home() / "model-genealogy/data"
DEFAULT_JULIA_PROBES = Path("julia/divergence/probes_all.jsonl")
DEFAULT_OUT_DIR = Path.home() / "julia_noref"

CAPS = ("reasoning", "math", "IF", "agentic")
REASONING_TEACHERS = ("large", "beam", "inkling", "muse", "ergo", "nemotron")
NON_REASONING_TEACHERS = ("maverick", "large3", "llama405")
ALL_TEACHERS = REASONING_TEACHERS + NON_REASONING_TEACHERS


# ---------------------------------------------------------------------------
# Pure-math primitives (unit-tested on CPU in tests/test_noref_julia.py)
# ---------------------------------------------------------------------------
def minkpp_token_stats(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    token_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute full-logit Min-K%++, rank/margin, and optional PMI-weighted stats.

    Args:
        logits: Tensor of shape (T, V) with raw next-token logits for T target tokens.
        target_ids: Long tensor of shape (T,) with ground-truth teacher token IDs.
        token_weights: Optional float tensor of shape (T,) with non-negative
            teacher-only PMI weights.

    Returns:
        Dict of scalar summary statistics for this response span.
    """
    if logits.numel() == 0 or target_ids.numel() == 0:
        return {}

    logits_f = logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()

    # Self-normalizing expectation and std of log p_S(. | x_<i) under S's distribution
    mu = (probs * log_probs).sum(dim=-1)  # = -H(p_i), shape (T,)
    var = (probs * (log_probs - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp_min(1e-8)
    sigma = var.sqrt()

    tgt_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (T,)
    z = (tgt_lp - mu) / sigma

    # Top-1, Top-5 hit rates and margin against S's best competing token
    top5_vals, top5_idx = log_probs.topk(k=min(5, log_probs.shape[-1]), dim=-1)
    top1_hit = (top5_idx[:, 0] == target_ids).float()
    top5_hit = (top5_idx == target_ids.unsqueeze(-1)).any(dim=-1).float()

    # Best rival logprob: if target is top-1, compare to top-2; else compare to top-1
    if top5_vals.shape[-1] >= 2:
        best_other = torch.where(
            top5_idx[:, 0] == target_ids, top5_vals[:, 1], top5_vals[:, 0]
        )
    else:
        best_other = top5_vals[:, 0]
    margin = tgt_lp - best_other

    n_tok = int(z.numel())
    k20 = max(1, int(math.ceil(0.20 * n_tok)))
    k50 = max(1, int(math.ceil(0.50 * n_tok)))
    z_sorted = torch.sort(z).values

    out: dict[str, float] = {
        "raw_lp": float(tgt_lp.mean().item()),
        "entropy": float((-mu).mean().item()),
        "z_mean": float(z.mean().item()),
        "z_min20": float(z_sorted[:k20].mean().item()),
        "z_min50": float(z_sorted[:k50].mean().item()),
        "top1_rate": float(top1_hit.mean().item()),
        "top5_rate": float(top5_hit.mean().item()),
        "margin": float(margin.mean().item()),
        "n_tokens": float(n_tok),
    }

    if token_weights is not None and token_weights.numel() == n_tok:
        w = token_weights.to(device=z.device, dtype=torch.float32).clamp_min(0.0)
        w_sum = float(w.sum().item())
        if w_sum > 1e-6:
            out["pmi_z_mean"] = float(((w * z).sum() / w_sum).item())
            out["pmi_margin"] = float(((w * margin).sum() / w_sum).item())
            out["pmi_raw_lp"] = float(((w * tgt_lp).sum() / w_sum).item())
            out["pmi_top5"] = float(((w * top5_hit).sum() / w_sum).item())
            out["pmi_coverage"] = float((w > 0).float().mean().item())
    return out


def select_named_params(model: nn.Module, scope: str) -> list[tuple[str, nn.Parameter]]:
    """Select weight tensors belonging to a perturbation scope."""
    selected: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if p.ndim < 2:
            continue
        if any(skip in name for skip in ("vision", "audio", "multi_modal")):
            continue
        low = name.lower()
        is_emb = "embed_tokens" in low or "lm_head" in low or "wte" in low
        is_attn = any(
            k in low for k in ("q_proj", "k_proj", "v_proj", "o_proj", "self_attn")
        )
        is_mlp = any(
            k in low for k in ("gate_proj", "up_proj", "down_proj", "mlp", "experts")
        )
        if scope == "all_layers" and (is_attn or is_mlp):
            selected.append((name, p))
        elif scope == "embed_head" and is_emb:
            selected.append((name, p))
        elif scope == "attn_only" and is_attn:
            selected.append((name, p))
        elif scope == "mlp_only" and is_mlp:
            selected.append((name, p))
    return selected


@torch.no_grad()
def apply_reversible_noise(
    named_params: Sequence[tuple[str, torch.Tensor]],
    *,
    sigma: float,
    seed: int,
    sign: float = 1.0,
) -> list[tuple[str, float]]:
    """Add (sign=+1) or subtract (sign=-1) deterministic RMS-scaled Gaussian noise.

    Uses per-tensor deterministic seeds so subtracting with the same (sigma, seed)
    reverts the perturbation with zero extra VRAM.
    """
    applied: list[tuple[str, float]] = []
    for idx, (name, p) in enumerate(named_params):
        rms = float(p.float().pow(2).mean().sqrt().item())
        if rms == 0.0:
            continue
        gen = torch.Generator(device=p.device)
        gen.manual_seed(seed * 1000003 + idx * 9176 + 17)
        noise = torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype)
        p.add_(noise, alpha=sign * sigma * rms)
        applied.append((name, rms))
    return applied


def matrix_spectral_stats(w: torch.Tensor, *, max_dim: int = 1024) -> dict[str, float]:
    """Compute single-matrix SVD spectral forensics (zero reference weights).

    For very large matrices, computes SVD on a deterministic centered sub-block of
    size up to (max_dim, max_dim) so the whole model finishes in ~15 seconds.
    """
    wf = w.detach().float()
    if wf.ndim != 2:
        wf = wf.reshape(wf.shape[0], -1)
    r, c = wf.shape
    if r > max_dim:
        r0 = (r - max_dim) // 2
        wf = wf[r0 : r0 + max_dim]
    if c > max_dim:
        c0 = (c - max_dim) // 2
        wf = wf[:, c0 : c0 + max_dim]

    s = torch.linalg.svdvals(wf)
    s2 = s.pow(2)
    total_e = float(s2.sum().item())
    if total_e <= 1e-12:
        return {}
    s_max = float(s[0].item())
    stable_rank = total_e / max(s_max * s_max, 1e-12)

    p = (s2 / total_e).clamp_min(1e-12)
    entropy = float((-(p * p.log()).sum()).item())
    eff_rank = math.exp(entropy)
    top5_energy = float(s2[:5].sum().item() / total_e)
    top20_energy = float(s2[:20].sum().item() / total_e)
    rms = float(wf.pow(2).mean().sqrt().item())
    return {
        "stable_rank": stable_rank,
        "eff_rank": eff_rank,
        "eff_rank_ratio": eff_rank / float(min(wf.shape)),
        "top5_energy": top5_energy,
        "top20_energy": top20_energy,
        "spectral_norm": s_max,
        "rms": rms,
    }


def paired_group_tstats(
    per_prompt_values: dict[str, dict[str, float]],
    teachers: tuple[str, ...],
    *,
    prompt_weights: dict[str, float] | None = None,
    higher_is_better: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute paired per-prompt advantage t-stat for each teacher vs group rivals.

    Strictly single-student: compares teacher t to the mean of the other teachers in
    its group (reasoning or non-reasoning) on the exact same prompts.
    """
    valid_pids = [
        pid
        for pid, tmap in sorted(per_prompt_values.items())
        if all(t in tmap for t in teachers)
    ]
    if not valid_pids or len(teachers) < 2:
        return {}

    sign = 1.0 if higher_is_better else -1.0
    mat = torch.tensor(
        [[sign * per_prompt_values[pid][t] for t in teachers] for pid in valid_pids],
        dtype=torch.float64,
    )
    if prompt_weights is not None:
        w = torch.tensor(
            [float(prompt_weights.get(pid, 1.0)) for pid in valid_pids],
            dtype=torch.float64,
        )
        w = w / w.mean().clamp_min(1e-9)
    else:
        w = torch.ones(len(valid_pids), dtype=torch.float64)

    out: dict[str, dict[str, float]] = {}
    k = len(teachers)
    for ti, t in enumerate(teachers):
        col = mat[:, ti]
        others = (mat.sum(dim=1) - col) / float(k - 1)
        diff = col - others
        w_mean = float((w * diff).mean().item())
        if len(valid_pids) > 1:
            std = float(diff.std(unbiased=True).item())
            se = std / math.sqrt(len(valid_pids))
        else:
            se = 1e-9
        raw_mean = float((sign * col).mean().item())
        out[t] = {
            "mean": raw_mean,
            "adv": w_mean,
            "t_stat": w_mean / (se + 1e-12),
            "win_rate": float((diff > 0).float().mean().item()),
            "n_prompts": float(len(valid_pids)),
        }
    return out


# ---------------------------------------------------------------------------
# Model loading & family native thinking-channel formatting (isolated student only)
# ---------------------------------------------------------------------------
def resolve_student_repo(raw_id: str) -> tuple[str, str]:
    """Resolve a full or short student hash to (model_id, local_checkpoint_path)."""
    model_id = raw_id
    if model_id not in CHALLENGE_STUDENT_MODELS:
        matches = [
            k for k in CHALLENGE_STUDENT_MODELS if k.endswith(raw_id) or raw_id in k
        ]
        if len(matches) == 1:
            model_id = matches[0]
        else:
            raise ValueError(
                f"Unknown or ambiguous student id: {raw_id} (matches={matches})"
            )
    meta = CHALLENGE_STUDENT_MODELS[model_id]
    if meta.weights_only:
        return model_id, str(LOCAL_MODELS / model_id.split("/")[-1])
    snaps = sorted(
        (HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir()
    )
    return model_id, str(snaps[0])


def detect_family(model_id: str, repo: str) -> str:
    if CHALLENGE_STUDENT_MODELS[model_id].weights_only:
        return "llama70b"
    cfg = json.loads((Path(repo) / "config.json").read_text())
    mt = str(cfg.get("model_type", ""))
    if "gemma4" in mt:
        return "gemma4"
    if "apertus" in mt:
        return "apertus"
    if "gpt_oss" in mt:
        return "gptoss"
    return "llama70b"


def get_final_norm_and_head(
    model: nn.Module,
) -> tuple[nn.Module | None, nn.Module, float | None]:
    """Locate (final_norm, lm_head, final_logit_softcapping) across all 4 families."""
    get_out = getattr(model, "get_output_embeddings", None)
    lm_head = get_out() if callable(get_out) else None
    if not isinstance(lm_head, nn.Module):
        cand = getattr(model, "lm_head", None)
        lm_head = cand if isinstance(cand, nn.Module) else None
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head for Logit Lens.")

    norm: nn.Module | None = None
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "norm"):
            norm = inner.norm
        elif hasattr(inner, "language_model") and hasattr(inner.language_model, "norm"):
            norm = inner.language_model.norm
    if norm is None and hasattr(model, "transformer"):
        norm = getattr(model.transformer, "ln_f", None)

    cfg = getattr(model, "config", None)
    softcap: float | None = None
    if cfg is not None:
        sc = getattr(cfg, "final_logit_softcapping", None)
        if sc is None and hasattr(cfg, "text_config"):
            sc = getattr(cfg.text_config, "final_logit_softcapping", None)
        if isinstance(sc, (int, float)) and sc > 0:
            softcap = float(sc)

    return norm, lm_head, softcap


def project_hidden_to_logits(
    h: torch.Tensor,
    norm: nn.Module | None,
    lm_head: nn.Module,
    softcap: float | None,
) -> torch.Tensor:
    """Apply final norm + lm_head (+ optional softcap) to a hidden state."""
    dev = next(lm_head.parameters()).device
    x = h.to(dev)
    if norm is not None:
        x = norm(x)
    logits = lm_head(x)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def render_prompt(tok: Any, msgs: list[dict[str, str]], fam: str) -> str:
    kw: dict[str, Any] = (
        {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    )
    try:
        return str(
            tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kw
            )
        )
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        if not m2:
            m2 = [{"role": "user", "content": sys_txt}]
        else:
            m2[0] = {
                "role": "user",
                "content": (sys_txt + "\n\n" + m2[0]["content"]).strip(),
            }
        return str(
            tok.apply_chat_template(
                m2, tokenize=False, add_generation_prompt=True, **kw
            )
        )


def build_spans(
    tok: Any,
    fam: str,
    ptxt: str,
    reasoning: str | None,
    content: str | None,
    *,
    max_think: int = 256,
    max_content: int = 128,
    max_prompt: int = 768,
) -> tuple[list[int], list[int], list[int], list[int]]:
    p_ids: list[int] = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()

    if fam == "gemma4":
        open_tag, close_tag = "<|channel>thought\n", "\n<channel|>"
        empty_prefix = "<|channel>thought\n<channel|>"
    elif fam == "apertus":
        open_tag, close_tag = "<|inner_prefix|>", "<|inner_suffix|>"
        empty_prefix = "<|inner_prefix|><|inner_suffix|>"
    elif fam == "gptoss":
        open_tag = "<|channel|>analysis<|message|>"
        close_tag = "<|end|><|start|>assistant<|channel|>final<|message|>"
        empty_prefix = "<|channel|>final<|message|>"
    else:
        open_tag = "<think>\n" if rs else ""
        close_tag = "\n</think>\n" if rs else ""
        empty_prefix = ""

    if rs:
        open_ids = (
            tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        )
        t_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        s_ids = (
            tok(close_tag, add_special_tokens=False)["input_ids"] if close_tag else []
        )
        c_ids = (
            tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        )
        return p_ids + open_ids, t_ids, s_ids, c_ids

    pre_ids = (
        tok(empty_prefix, add_special_tokens=False)["input_ids"] if empty_prefix else []
    )
    c_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
    return p_ids + pre_ids, [], [], c_ids


# ---------------------------------------------------------------------------
# Dataset loaders: Julia's probes_all.jsonl OR team prompts/teacher_responses
# ---------------------------------------------------------------------------
def load_dataset_pairs(
    dataset: str,
    julia_path: Path,
    *,
    max_prompts_per_cap: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, float], tuple[str, ...]]:
    """Return (records, prompt_weights, present_teachers).

    Each record has: prompt_id, capability, teacher, messages, reasoning, content.
    """
    records: list[dict[str, Any]] = []
    prompt_weights: dict[str, float] = {}
    present: set[str] = set()

    if dataset == "julia":
        rows = load_julia_probes(julia_path)
        by_cap_cnt: dict[str, int] = defaultdict(int)
        for r in rows:
            cap = r.get("cap")
            if cap not in CAPS:
                continue
            if by_cap_cnt[cap] >= max_prompts_per_cap:
                continue
            by_cap_cnt[cap] += 1
            pid = str(r["pid"])
            prompt_weights[pid] = float(r.get("weight", 1.0))
            prompt_txt = str(r["prompt"])
            if r.get("tools"):
                prompt_txt = (
                    prompt_txt
                    + "\n\nAvailable tools:\n"
                    + json.dumps(r["tools"], ensure_ascii=False)
                )
            msgs = [{"role": "user", "content": prompt_txt}]
            for t, samples in r["responses"].items():
                if not samples:
                    continue
                # Pick longest sample (richest reasoning + content + tool_calls)
                best_s = max(
                    samples,
                    key=lambda s: len((s.get("reasoning") or "").strip())
                    + len((s.get("content") or "").strip())
                    + len(format_tool_calls(s.get("tool_calls"))),
                )
                ct = (best_s.get("content") or "").strip()
                tc_txt = format_tool_calls(best_s.get("tool_calls"))
                if tc_txt:
                    ct = (ct + "\n" + tc_txt).strip()
                records.append(
                    {
                        "prompt_id": pid,
                        "capability": cap,
                        "teacher": t,
                        "messages": msgs,
                        "reasoning": best_s.get("reasoning") or "",
                        "content": ct,
                    }
                )
                present.add(t)
    else:
        prompts: dict[str, dict[str, Any]] = {}
        by_cap_pids: dict[str, list[str]] = defaultdict(list)
        with open(TEAM_DATA / "prompts.jsonl") as f:
            for line in f:
                p = json.loads(line)
                prompts[p["id"]] = p
                by_cap_pids[p["capability"]].append(p["id"])
        keep_pids: set[str] = set()
        for cap in CAPS:
            for pid in sorted(by_cap_pids[cap])[:max_prompts_per_cap]:
                keep_pids.add(pid)
                prompt_weights[pid] = 1.0
        best: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
        with open(TEAM_DATA / "teacher_responses.jsonl") as f:
            for line in f:
                r = json.loads(line)
                pid = r["prompt_id"]
                if pid not in keep_pids:
                    continue
                k = (pid, r["teacher"])
                tot = len((r.get("content") or "").strip()) + len(
                    (r.get("reasoning") or "").strip()
                )
                if k not in best or tot > best[k][0]:
                    best[k] = (tot, r)
        for (pid, t), (_, resp) in sorted(best.items()):
            pr = prompts[pid]
            records.append(
                {
                    "prompt_id": pid,
                    "capability": pr["capability"],
                    "teacher": t,
                    "messages": pr["messages"],
                    "reasoning": resp.get("reasoning") or "",
                    "content": resp.get("content") or "",
                }
            )
            present.add(t)

    ordered_teachers = tuple(t for t in ALL_TEACHERS if t in present)
    return records, prompt_weights, ordered_teachers


def tokenize_and_build_pmi(
    tok: Any,
    fam: str,
    records: list[dict[str, Any]],
    *,
    max_think: int = 256,
    max_content: int = 128,
    max_prompt: int = 768,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[int, float]]]]:
    """Tokenize all (prompt, teacher) pairs and fit teacher-only token-ID PMI."""
    pcache: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    # Collect per-(cap, teacher) token-ID sequences STRICTLY from teacher responses
    seqs_by_cap: dict[str, dict[str, list[list[int]]]] = {
        c: defaultdict(list) for c in CAPS
    }

    for rec in records:
        pid = rec["prompt_id"]
        if pid not in pcache:
            pcache[pid] = render_prompt(tok, rec["messages"], fam)
        p_ids, t_ids, s_ids, c_ids = build_spans(
            tok,
            fam,
            pcache[pid],
            rec["reasoning"],
            rec["content"],
            max_think=max_think,
            max_content=max_content,
            max_prompt=max_prompt,
        )
        if len(t_ids) + len(c_ids) < 2:
            continue
        cap = rec["capability"]
        teacher = rec["teacher"]
        ans_ids = t_ids + c_ids
        seqs_by_cap[cap][teacher].append(ans_ids)
        items.append(
            {
                "prompt_id": pid,
                "capability": cap,
                "teacher": teacher,
                "lp_len": len(p_ids),
                "lt_len": len(t_ids),
                "ls_len": len(s_ids),
                "lc_len": len(c_ids),
                "seq": p_ids + t_ids + s_ids + c_ids,
            }
        )

    # Fit token-ID PMI strictly within reasoning group and within non-reasoning group
    # (so reasoning tokens aren't trivially contrasted against non-reasoning teachers!)
    pmi_by_cap: dict[str, dict[str, dict[int, float]]] = {c: {} for c in CAPS}
    for cap in CAPS:
        for grp in (REASONING_TEACHERS, NON_REASONING_TEACHERS):
            grp_seqs: dict[str, list[list[int]]] = {
                t: seqs_by_cap[cap][t] for t in grp if seqs_by_cap[cap][t]
            }
            if len(grp_seqs) >= 2:
                raw_pmi = compute_pmi_weights(
                    grp_seqs, alpha=1.0, min_teacher_count=4, min_doc_freq=3
                )
                for t, wmap in raw_pmi.items():
                    pmi_by_cap[cap][t] = {int(k): v for k, v in wmap.items()}
    return items, pmi_by_cap


# ---------------------------------------------------------------------------
# Probe 1: Single-Pass Full-Logit Min-K%++ + PMI + Logit-Lens Depth Self-Reference
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_logit_lens_probe(
    model: nn.Module,
    items: list[dict[str, Any]],
    pmi_by_cap: dict[str, dict[str, dict[int, float]]],
    prompt_weights: dict[str, float],
    present_teachers: tuple[str, ...],
    *,
    pad_id: int,
    depths: tuple[float, ...] = (0.50, 0.70, 0.85, 1.00),
    batch_tokens: int = 12288,
) -> dict[str, Any]:
    """Run single-pass Min-K%++ + PMI + Logit-Lens depth self-reference."""
    model.eval()
    norm, lm_head, softcap = get_final_norm_and_head(model)
    dev = next(model.parameters()).device
    ordered = sorted(items, key=lambda x: len(x["seq"]))

    per_item: list[dict[str, Any]] = []
    max_self_check_err = 0.0
    i = 0
    while i < len(ordered):
        bs = 1
        while (
            i + bs < len(ordered)
            and (bs + 1) * len(ordered[i + bs]["seq"]) <= batch_tokens
        ):
            bs += 1
        batch = ordered[i : i + bs]
        seq_len = max(len(x["seq"]) for x in batch)
        ids = torch.full((bs, seq_len), pad_id, dtype=torch.long)
        att = torch.zeros((bs, seq_len), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x["seq"]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, : len(seq)] = 1

        out = model(
            input_ids=ids.to(dev),
            attention_mask=att.to(dev),
            output_hidden_states=True,
            use_cache=False,
        )
        final_logits = out.logits
        hs = out.hidden_states  # tuple of length (n_layers + 1)
        n_layers = len(hs) - 1
        layer_indices = {
            d: max(1, min(n_layers, int(round(d * n_layers)))) for d in depths
        }

        for j, x in enumerate(batch):
            lp_len, lt_len, ls_len = x["lp_len"], x["lt_len"], x["ls_len"]
            seq = x["seq"]
            # Focus on thinking span if present, else content span
            if lt_len >= 4:
                span_start = lp_len
                span_end = lp_len + lt_len
                span_kind = "think"
            else:
                span_start = lp_len + lt_len + ls_len
                span_end = len(seq)
                span_kind = "content"

            pos_slice = slice(span_start - 1, span_end - 1)
            tgt = torch.tensor(
                seq[span_start:span_end], device=final_logits.device, dtype=torch.long
            )
            wmap = pmi_by_cap[x["capability"]].get(x["teacher"], {})
            tok_w = torch.tensor(
                [wmap.get(tid, 0.0) for tid in seq[span_start:span_end]],
                dtype=torch.float32,
            )

            fl = final_logits[j, pos_slice]
            stats = minkpp_token_stats(fl, tgt, token_weights=tok_w)
            fl_logp = F.log_softmax(fl.float(), dim=-1)
            fl_prob = fl_logp.exp()

            # Depth self-reference via Logit Lens
            depth_lps: dict[str, float] = {}
            depth_kls: dict[str, float] = {}
            for d, li in layer_indices.items():
                key = f"{int(round(d * 100)):03d}"
                if li == n_layers:
                    # Verify Logit Lens head matches model.logits at layer L.
                    # Note: HuggingFace transformers applies final norm before storing
                    # hs[n_layers], whereas intermediate hs[1..n_layers-1] are pre-norm.
                    h_last = hs[n_layers][j, pos_slice]
                    proj_last = project_hidden_to_logits(h_last, None, lm_head, softcap)
                    err = float(
                        (
                            F.log_softmax(proj_last.float(), dim=-1)
                            .gather(-1, tgt.to(proj_last.device).unsqueeze(-1))
                            .mean()
                            - stats["raw_lp"]
                        )
                        .abs()
                        .item()
                    )
                    max_self_check_err = max(max_self_check_err, err)
                    depth_lps[key] = stats["raw_lp"]
                    depth_kls[key] = 0.0
                else:
                    h_mid = hs[li][j, pos_slice]
                    mid_logits = project_hidden_to_logits(h_mid, norm, lm_head, softcap)
                    mid_logp = F.log_softmax(mid_logits.float(), dim=-1)
                    tgt_d = tgt.to(mid_logp.device)
                    mid_lp = float(
                        mid_logp.gather(-1, tgt_d.unsqueeze(-1)).mean().item()
                    )
                    # KL(p_final || p_mid): smaller = earlier teacher emergence
                    kl = float(
                        (
                            fl_prob.to(mid_logp.device)
                            * (fl_logp.to(mid_logp.device) - mid_logp)
                        )
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                    depth_lps[key] = mid_lp
                    depth_kls[key] = kl

            if "100" in depth_lps and "070" in depth_lps:
                stats["delta_late_70"] = depth_lps["100"] - depth_lps["070"]
                stats["kl_to_final_70"] = depth_kls["070"]
            if "100" in depth_lps and "085" in depth_lps:
                stats["delta_late_85"] = depth_lps["100"] - depth_lps["085"]
                stats["kl_to_final_85"] = depth_kls["085"]
            if "100" in depth_lps and "050" in depth_lps:
                stats["delta_late_50"] = depth_lps["100"] - depth_lps["050"]

            per_item.append(
                {
                    "prompt_id": x["prompt_id"],
                    "capability": x["capability"],
                    "teacher": x["teacher"],
                    "span_kind": span_kind,
                    **stats,
                }
            )
        i += bs
        del out, final_logits, hs

    # Aggregate paired per-prompt t-stats across key signals
    metrics_spec = (
        ("raw_lp", True),
        ("z_mean", True),
        ("z_min20", True),
        ("pmi_z_mean", True),
        ("pmi_margin", True),
        ("margin", True),
        ("top5_rate", True),
        ("delta_late_70", True),
        ("delta_late_85", True),
        ("kl_to_final_70", False),  # lower KL = earlier convergence
    )
    r6 = tuple(t for t in REASONING_TEACHERS if t in present_teachers)
    nr3 = tuple(t for t in NON_REASONING_TEACHERS if t in present_teachers)

    summary: dict[str, Any] = {
        "logit_lens_layerL_max_err": round(max_self_check_err, 5),
        "n_items": len(per_item),
        "metrics": {},
    }
    for mkey, hib in metrics_spec:
        by_cap: dict[str, dict[str, Any]] = {}
        for cap in CAPS:
            grid: dict[str, dict[str, float]] = defaultdict(dict)
            for row in per_item:
                if row["capability"] == cap and mkey in row:
                    grid[row["prompt_id"]][row["teacher"]] = float(row[mkey])
            by_cap[cap] = {
                "r6": paired_group_tstats(
                    grid, r6, prompt_weights=prompt_weights, higher_is_better=hib
                ),
                "nr3": paired_group_tstats(
                    grid, nr3, prompt_weights=prompt_weights, higher_is_better=hib
                ),
            }
        summary["metrics"][mkey] = by_cap
    return summary


# ---------------------------------------------------------------------------
# Probe 2: Zero-Training Reversible Weight-Noise Curvature / Forgetting
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_fast_logprobs(
    model: nn.Module,
    items: list[dict[str, Any]],
    *,
    pad_id: int,
    batch_tokens: int = 20480,
) -> dict[tuple[str, str], float]:
    """Fast scalar mean logprob evaluation on the primary span (think else content)."""
    model.eval()
    dev = next(model.parameters()).device
    ordered = sorted(items, key=lambda x: len(x["seq"]))
    out: dict[tuple[str, str], float] = {}
    i = 0
    while i < len(ordered):
        bs = 1
        while (
            i + bs < len(ordered)
            and (bs + 1) * len(ordered[i + bs]["seq"]) <= batch_tokens
        ):
            bs += 1
        batch = ordered[i : i + bs]
        seq_len = max(len(x["seq"]) for x in batch)
        ids = torch.full((bs, seq_len), pad_id, dtype=torch.long)
        att = torch.zeros((bs, seq_len), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x["seq"]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, : len(seq)] = 1
        logits = model(
            input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False
        ).logits
        for j, x in enumerate(batch):
            lp_len, lt_len, ls_len = x["lp_len"], x["lt_len"], x["ls_len"]
            seq = x["seq"]
            s0 = lp_len if lt_len >= 4 else lp_len + lt_len + ls_len
            s1 = lp_len + lt_len if lt_len >= 4 else len(seq)
            tgt = torch.tensor(seq[s0:s1], device=logits.device, dtype=torch.long)
            lsm = F.log_softmax(logits[j, s0 - 1 : s1 - 1].float(), dim=-1)
            out[(x["prompt_id"], x["teacher"])] = float(
                lsm.gather(-1, tgt.unsqueeze(-1)).mean().item()
            )
        i += bs
        del logits
    return out


@torch.no_grad()
def run_perturbation_probe(
    model: nn.Module,
    items: list[dict[str, Any]],
    prompt_weights: dict[str, float],
    present_teachers: tuple[str, ...],
    *,
    pad_id: int,
    n_seeds: int = 2,
    batch_tokens: int = 20480,
) -> dict[str, Any]:
    """Run reversible weight-noise Hutchinson curvature / forgetting probes."""
    base_lp = eval_fast_logprobs(model, items, pad_id=pad_id, batch_tokens=batch_tokens)
    scopes = (
        ("all_layers", 0.020),
        ("embed_head", 0.050),
        ("mlp_only", 0.025),
        ("attn_only", 0.025),
    )
    r6 = tuple(t for t in REASONING_TEACHERS if t in present_teachers)
    nr3 = tuple(t for t in NON_REASONING_TEACHERS if t in present_teachers)
    cap_of = {x["prompt_id"]: x["capability"] for x in items}
    n_total_params = sum(p.numel() for p in model.parameters())
    exact_cpu_backup = n_total_params < 40_000_000_000

    out: dict[str, Any] = {"scopes": {}, "embed_over_all_ratio": {}}
    raw_forget_by_scope: dict[str, dict[tuple[str, str], float]] = {}

    for scope, sigma in scopes:
        params = select_named_params(model, scope)
        if not params:
            continue
        backup = (
            [(p, p.detach().cpu().clone()) for _, p in params]
            if exact_cpu_backup
            else []
        )
        forget_acc: dict[tuple[str, str], float] = defaultdict(float)
        for seed in range(1, n_seeds + 1):
            apply_reversible_noise(params, sigma=sigma, seed=seed, sign=1.0)
            pert_lp = eval_fast_logprobs(
                model, items, pad_id=pad_id, batch_tokens=batch_tokens
            )
            if exact_cpu_backup:
                for p, orig in backup:
                    p.copy_(orig.to(p.device))
            else:
                apply_reversible_noise(params, sigma=sigma, seed=seed, sign=-1.0)

            for k, lp0 in base_lp.items():
                if k in pert_lp:
                    # Forgetting drop F = ell_S - ell_{S_eps} (higher = sharper)
                    forget_acc[k] += (lp0 - pert_lp[k]) / float(n_seeds)
        del backup

        raw_forget_by_scope[scope] = dict(forget_acc)
        by_cap: dict[str, Any] = {}
        all_vals = list(forget_acc.values())
        for cap in CAPS:
            grid: dict[str, dict[str, float]] = defaultdict(dict)
            for (pid, t), fval in forget_acc.items():
                if cap_of.get(pid) == cap:
                    grid[pid][t] = fval
            by_cap[cap] = {
                "r6": paired_group_tstats(
                    grid, r6, prompt_weights=prompt_weights, higher_is_better=True
                ),
                "nr3": paired_group_tstats(
                    grid, nr3, prompt_weights=prompt_weights, higher_is_better=True
                ),
            }
        out["scopes"][scope] = {
            "sigma": sigma,
            "n_tensors": len(params),
            "global_mean_forgetting": float(sum(all_vals) / max(1, len(all_vals))),
            "by_cap": by_cap,
        }

    # Single-model embed/all forgetting ratio (analog of main-track embed/layers ratio!)
    if "embed_head" in raw_forget_by_scope and "all_layers" in raw_forget_by_scope:
        f_emb = raw_forget_by_scope["embed_head"]
        f_all = raw_forget_by_scope["all_layers"]
        for cap in CAPS:
            grid_r: dict[str, dict[str, float]] = defaultdict(dict)
            for (pid, t), ve in f_emb.items():
                va = f_all.get((pid, t), 0.0)
                if cap_of.get(pid) == cap and abs(va) > 1e-4:
                    grid_r[pid][t] = ve / (abs(va) + 1e-4)
            out["embed_over_all_ratio"][cap] = {
                "r6": paired_group_tstats(
                    grid_r, r6, prompt_weights=prompt_weights, higher_is_better=True
                ),
                "nr3": paired_group_tstats(
                    grid_r, nr3, prompt_weights=prompt_weights, higher_is_better=True
                ),
            }
    return out


# ---------------------------------------------------------------------------
# Probe 3: Zero-Inference Intrinsic Weight-Matrix Spectral Forensics
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_spectral_probe(model: nn.Module) -> dict[str, Any]:
    """Compute single-model SVD spectral profile across depth & module types."""
    by_kind: dict[str, list[dict[str, float]]] = defaultdict(list)
    layer_stats: dict[int, list[dict[str, float]]] = defaultdict(list)

    for name, p in model.named_parameters():
        if p.ndim != 2:
            continue
        if any(skip in name for skip in ("vision", "audio", "multi_modal")):
            continue
        low = name.lower()
        kind = None
        if "embed_tokens" in low:
            kind = "embed"
        elif "lm_head" in low:
            kind = "lm_head"
        elif "q_proj" in low or "v_proj" in low or "o_proj" in low:
            kind = "attn"
        elif "down_proj" in low or "up_proj" in low:
            kind = "mlp"
        if kind is None:
            continue

        # Parse layer index if present; sample every 4th layer for speed (~15s total)
        layer_idx: int | None = None
        parts = name.split(".")
        for idx, tok_part in enumerate(parts):
            if (
                tok_part == "layers"
                and idx + 1 < len(parts)
                and parts[idx + 1].isdigit()
            ):
                layer_idx = int(parts[idx + 1])
                break
        if layer_idx is not None and layer_idx % 4 != 0:
            continue

        st = matrix_spectral_stats(p, max_dim=1024)
        if not st:
            continue
        by_kind[kind].append(st)
        if layer_idx is not None:
            layer_stats[layer_idx].append(st)

    def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        keys = rows[0].keys()
        return {k: round(sum(r[k] for r in rows) / len(rows), 5) for k in keys}

    sorted_layers = sorted(layer_stats.keys())
    early_l = sorted_layers[: max(1, len(sorted_layers) // 3)]
    late_l = sorted_layers[-max(1, len(sorted_layers) // 3) :]
    early_avg = _avg([s for li in early_l for s in layer_stats[li]])
    late_avg = _avg([s for li in late_l for s in layer_stats[li]])

    late_over_early = {}
    for k in ("stable_rank", "eff_rank_ratio", "top5_energy", "spectral_norm"):
        if k in early_avg and k in late_avg and early_avg[k] > 1e-9:
            late_over_early[k] = round(late_avg[k] / early_avg[k], 5)

    n_tensors = sum(1 for _ in model.named_parameters())
    has_vision = any("vision" in n for n, _ in model.named_parameters())
    return {
        "n_tensors": n_tensors,
        "has_vision_tower": has_vision,
        "by_kind": {k: _avg(v) for k, v in sorted(by_kind.items())},
        "early_layers": early_avg,
        "late_layers": late_avg,
        "late_over_early_ratio": late_over_early,
    }


# ---------------------------------------------------------------------------
# Pretty Single-Student Report
# ---------------------------------------------------------------------------
def print_report(report: dict[str, Any]) -> None:
    print(f"\n{'=' * 88}")
    print(
        f"JULIA NO-REF INTERNAL PROBE (100% ISOLATED): "
        f"{report['short_id']} [family={report['family']}, dataset={report['dataset']}]"
    )
    print(f"{'=' * 88}")

    if "logit_lens" in report:
        ll = report["logit_lens"]
        print(
            f"\n[Track 1 & 2: Min-K%++ / Teacher-PMI / Logit-Lens] "
            f"(layer-L check err={ll['logit_lens_layerL_max_err']:.5f})"
        )
        for mkey in (
            "raw_lp",
            "z_mean",
            "z_min20",
            "pmi_z_mean",
            "delta_late_70",
            "kl_to_final_70",
        ):
            if mkey not in ll["metrics"]:
                continue
            print(f"  Metric: {mkey}")
            for cap in CAPS:
                r6 = ll["metrics"][mkey][cap]["r6"]
                nr3 = ll["metrics"][mkey][cap]["nr3"]
                r6_top = sorted(r6.items(), key=lambda kv: -kv[1]["t_stat"])[:3]
                nr_top = sorted(nr3.items(), key=lambda kv: -kv[1]["t_stat"])[:2]
                r6_s = " | ".join(f"{t}: t={v['t_stat']:+5.2f}" for t, v in r6_top)
                nr_s = " | ".join(f"{t}: t={v['t_stat']:+5.2f}" for t, v in nr_top)
                print(f"    {cap:9s} R6[{r6_s}]  NR[{nr_s}]")

    if "perturb" in report:
        print("\n[Track 3: Reversible Weight-Noise Curvature / Forgetting]")
        for scope, info in report["perturb"]["scopes"].items():
            g_f = info["global_mean_forgetting"]
            print(f"  Scope={scope} (sigma={info['sigma']}, global_F={g_f:+.4f})")
            for cap in CAPS:
                r6 = info["by_cap"][cap]["r6"]
                r6_top = sorted(r6.items(), key=lambda kv: -kv[1]["t_stat"])[:3]
                r6_s = " | ".join(
                    f"{t}: t={v['t_stat']:+5.2f}(F={v['mean']:+.3f})" for t, v in r6_top
                )
                print(f"    {cap:9s}: {r6_s}")

    if "spectral" in report:
        sp = report["spectral"]
        print(
            f"\n[Track 4: Intrinsic Spectral Forensics] "
            f"tensors={sp['n_tensors']} vision={sp['has_vision_tower']} "
            f"late/early={sp['late_over_early_ratio']}"
        )
        for kind, vals in sp["by_kind"].items():
            print(
                f"    {kind:8s}: stable_rank={vals.get('stable_rank', 0):.2f} "
                f"eff_ratio={vals.get('eff_rank_ratio', 0):.3f} "
                f"top5_E={vals.get('top5_energy', 0):.3f}"
            )
    print("", flush=True)


def probe_student(
    raw_id: str,
    *,
    dataset: str,
    julia_path: Path,
    modes: set[str],
    out_dir: Path,
    max_prompts_per_cap: int = 40,
    n_perturb_seeds: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id, repo = resolve_student_repo(raw_id)
    short_id = model_id.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{short_id}_{dataset}.json"
    if out_path.exists() and not overwrite:
        rep = json.loads(out_path.read_text())
        print_report(rep)
        return rep

    fam = detect_family(model_id, repo)
    t0 = time.time()
    kw: dict[str, Any] = {}
    if "gpt-oss" in repo or fam == "gptoss":
        mxfp4_cls = getattr(transformers, "Mxfp4Config", None)
        if mxfp4_cls is not None:
            kw["quantization_config"] = mxfp4_cls(dequantize=True)

    tok: Any = AutoTokenizer.from_pretrained(repo)
    pad_id = (
        int(tok.pad_token_id)
        if tok.pad_token_id is not None
        else int(tok.eos_token_id or 0)
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw
    )
    model.config.use_cache = False
    print(f"[{short_id}] loaded fam={fam} in {time.time() - t0:.1f}s", flush=True)

    report: dict[str, Any] = {
        "model_id": model_id,
        "short_id": short_id,
        "family": fam,
        "dataset": dataset,
        "modes": sorted(modes),
    }

    if "spectral" in modes:
        ts = time.time()
        report["spectral"] = run_spectral_probe(model)
        print(f"[{short_id}] spectral done in {time.time() - ts:.1f}s", flush=True)

    if "logit_lens" in modes or "perturb" in modes:
        records, prompt_weights, present_teachers = load_dataset_pairs(
            dataset, julia_path, max_prompts_per_cap=max_prompts_per_cap
        )
        items, pmi_by_cap = tokenize_and_build_pmi(tok, fam, records)
        print(
            f"[{short_id}] tokenized {len(items)} pairs "
            f"across {len(present_teachers)} teachers",
            flush=True,
        )

        if "logit_lens" in modes:
            tl = time.time()
            report["logit_lens"] = run_logit_lens_probe(
                model,
                items,
                pmi_by_cap,
                prompt_weights,
                present_teachers,
                pad_id=pad_id,
            )
            dt_l = time.time() - tl
            print(
                f"[{short_id}] logit_lens + Min-K%++ + PMI done in {dt_l:.1f}s",
                flush=True,
            )

        if "perturb" in modes:
            tp = time.time()
            report["perturb"] = run_perturbation_probe(
                model,
                items,
                prompt_weights,
                present_teachers,
                pad_id=pad_id,
                n_seeds=n_perturb_seeds,
            )
            print(f"[{short_id}] perturb done in {time.time() - tp:.1f}s", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 2)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.rename(out_path)
    print(f"[{short_id}] saved -> {out_path}", flush=True)
    print_report(report)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main() -> None:
    torch.backends.cuda.enable_cudnn_sdp(False)
    ap = argparse.ArgumentParser(
        description="Unexplored white-box No-Ref / Alien-Model probes for Julia."
    )
    ap.add_argument("models", nargs="+", help="Student IDs (full or short hash)")
    ap.add_argument(
        "--dataset",
        choices=("julia", "team"),
        default="julia",
        help="Use julia/divergence/probes_all.jsonl or ~/model-genealogy/data/",
    )
    ap.add_argument(
        "--julia-probes",
        type=Path,
        default=DEFAULT_JULIA_PROBES,
        help="Path to julia/divergence/probes_all.jsonl",
    )
    ap.add_argument(
        "--modes",
        type=str,
        default="logit_lens,perturb,spectral",
        help="Comma-separated subset of: logit_lens,perturb,spectral",
    )
    ap.add_argument("--max-prompts-per-cap", type=int, default=40)
    ap.add_argument("--perturb-seeds", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    for m in args.models:
        probe_student(
            m,
            dataset=args.dataset,
            julia_path=args.julia_probes,
            modes=modes,
            out_dir=args.out_dir,
            max_prompts_per_cap=args.max_prompts_per_cap,
            n_perturb_seeds=args.perturb_seeds,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

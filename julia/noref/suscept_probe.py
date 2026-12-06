"""Valley-vs-slope susceptibility probe: one student, in isolation (No-Ref pilot).

Idea (local-posterior susceptibility, forward passes only): a model trained on teacher T's
data for capability c sits at a minimum ("valley") of the loss on that data; on data it was
not trained on it sits on a slope. With antithetic weight perturbations +d and -d around the
trained weights w*, for each cell k = (capability, teacher):

    curvature part  C_k = (L_k(w*+d) + L_k(w*-d) - 2 L_k(w*)) / 2   ~ 1/2 d^T H_k d
    slope part      S_k = (L_k(w*+d) - L_k(w*-d)) / 2                 ~ g_k . d

    valley score    V_k = mean(C_k) / rms(S_k)     high: at a minimum for this data
    gradient cosine cos(g_k, g_k') = E[S_k S_k'] / sqrt(E[S_k^2] E[S_k'^2])

Only the student itself is used: no other student, no base model, no reference model.
Teacher texts come from julia/divergence/probes_all.jsonl.

Usage (on the node, from the repo root of branch bobby/julia-noref):
  CUDA_VISIBLE_DEVICES=N python -m noref_julia.suscept_probe 1332faaf 378bfb1c d0f25bd6 \
      [--pairs 12] [--sigma 0.03] [--per-cell 6] [--scope down_o]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from noref_julia.internal_probe import (
    ALL_TEACHERS,
    CAPS,
    DEFAULT_JULIA_PROBES,
    build_spans,
    detect_family,
    load_dataset_pairs,
    render_prompt,
    resolve_student_repo,
)

OUT = Path.home() / "julia_noref" / "suscept"


def build_items(tok, fam, records, per_cell):
    """Tokenize up to per_cell records per (capability, teacher) cell."""
    cnt: dict[tuple[str, str], int] = {}
    items = []
    for r in records:
        k = (r["capability"], r["teacher"])
        if cnt.get(k, 0) >= per_cell:
            continue
        ptxt = render_prompt(tok, r["messages"], fam)
        pre, think, sep, cont = build_spans(
            tok, fam, ptxt, r["reasoning"], r["content"], max_think=192, max_content=96, max_prompt=512
        )
        resp = think + sep + cont
        if len(resp) < 4:
            continue
        cnt[k] = cnt.get(k, 0) + 1
        items.append({"cell": k, "ids": pre + resp, "start": len(pre)})
    return items


@torch.inference_mode()
def cell_losses(model, items, pad_id, batch_tokens=12000):
    """Mean per-token NLL of each item's response; returns tensor [n_items].
    Left padding + logits_to_keep: only response positions get vocabulary logits."""
    dev = next(model.parameters()).device
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out = torch.zeros(len(items), dtype=torch.float64)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and (j - i + 1) * len(items[order[j]]["ids"]) <= batch_tokens:
            j += 1
        j = max(j, i + 1)
        batch = [items[k] for k in order[i:j]]
        L = max(len(b["ids"]) for b in batch)
        keep = max(len(b["ids"]) - b["start"] for b in batch) + 1
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for r, b in enumerate(batch):
            ids[r, L - len(b["ids"]):] = torch.tensor(b["ids"])
            att[r, L - len(b["ids"]):] = 1
        ids, att = ids.to(dev), att.to(dev)
        try:
            logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits
        except TypeError:
            logits = model(input_ids=ids, attention_mask=att).logits[:, -keep:]
        targets = ids[:, -(keep - 1):]
        for r, b in enumerate(batch):
            n = len(b["ids"]) - b["start"]
            lg = logits[r, :-1][-n:].float()
            lp = torch.log_softmax(lg, -1).gather(-1, targets[r, -n:, None]).squeeze(-1)
            out[order[i + r]] = float(-lp.double().mean())
        del logits
        i = j
    return out


def target_params(model, scope):
    keys = {"down_o": ("mlp.down_proj.weight", "self_attn.o_proj.weight"),
            "down": ("mlp.down_proj.weight",),
            "mlp": ("mlp.down_proj.weight", "mlp.up_proj.weight", "mlp.gate_proj.weight")}[scope]
    ps = [(n, p) for n, p in model.named_parameters() if n.endswith(keys) and "layers." in n]
    if not ps:
        raise RuntimeError("no target parameters found")
    return ps


@torch.inference_mode()
def perturb(params, originals, sign, sigma, seed):
    """W = W0 + sign * sigma * rms(W0) * Z (Z seeded, identical for +/-)."""
    for idx, ((_, p), w0) in enumerate(zip(params, originals)):
        g = torch.Generator(device=p.device).manual_seed(seed * 1000003 + idx)
        z = torch.randn(p.shape, generator=g, device=p.device, dtype=torch.float32)
        rms = w0.float().pow(2).mean().sqrt()
        p.copy_((w0.float() + sign * sigma * rms * z).to(p.dtype))


@torch.inference_mode()
def restore(params, originals):
    for (_, p), w0 in zip(params, originals):
        p.copy_(w0)


def probe(raw_id, args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id, repo = resolve_student_repo(raw_id)
    short = model_id.split("/")[-1]
    fam = detect_family(model_id, repo)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.config.use_cache = False
    model.eval()
    records, _, teachers = load_dataset_pairs("julia", Path(args.probes), max_prompts_per_cap=40)
    items = build_items(tok, fam, records, args.per_cell)
    cells = sorted({it["cell"] for it in items})
    idx = {c: [i for i, it in enumerate(items) if it["cell"] == c] for c in cells}
    params = target_params(model, args.scope)
    originals = [p.detach().clone() for _, p in params]
    print(f"[{short}] fam={fam} loaded {time.time() - t0:.0f}s | {len(items)} items, {len(cells)} cells, "
          f"{sum(p.numel() for _, p in params) / 1e9:.2f}B perturbed params", flush=True)

    def per_cell(v):
        return torch.stack([v[idx[c]].mean() for c in cells])

    base = per_cell(cell_losses(model, items, pad_id))
    C, S = [], []
    for j in range(args.pairs):
        lp = []
        for sign in (+1, -1):
            perturb(params, originals, sign, args.sigma, seed=j + 1)
            lp.append(per_cell(cell_losses(model, items, pad_id)))
        restore(params, originals)
        C.append((lp[0] + lp[1] - 2 * base) / 2)
        S.append((lp[0] - lp[1]) / 2)
        print(f"  pair {j + 1}/{args.pairs} done ({time.time() - t0:.0f}s), mean curvature {C[-1].mean():+.4f}", flush=True)
    C, S = torch.stack(C), torch.stack(S)          # [pairs, cells]
    V = C.mean(0) / (S.pow(2).mean(0).sqrt() + 1e-9)
    G = (S.T @ S) / args.pairs
    d = G.diag().clamp_min(1e-12).sqrt()
    cos = G / (d[:, None] * d[None, :])
    rep = {"model_id": model_id, "family": fam, "sigma": args.sigma, "pairs": args.pairs, "scope": args.scope,
           "cells": [list(c) for c in cells], "base_loss": base.tolist(), "curv_mean": C.mean(0).tolist(),
           "slope_rms": S.pow(2).mean(0).sqrt().tolist(), "valley": V.tolist(), "grad_cos": cos.tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{short}_s{args.sigma}.json").write_text(json.dumps(rep))
    report(rep)
    del model
    torch.cuda.empty_cache()


def report(rep):
    cells = [tuple(c) for c in rep["cells"]]
    print(f"\n=== {rep['model_id']} ({rep['family']}), sigma={rep['sigma']}, pairs={rep['pairs']}")
    for cap in CAPS:
        rows = [(rep["valley"][i], rep["base_loss"][i], rep["curv_mean"][i], rep["slope_rms"][i], t)
                for i, (c, t) in enumerate(cells) if c == cap]
        rows.sort(reverse=True)
        print(f"  {cap:9} by valley score: " + "  ".join(f"{t}:{v:+.2f}" for v, *_r, t in rows))
        rows.sort(key=lambda r: r[1])
        print(f"  {'':9} by base loss  : " + "  ".join(f"{t}:{lo:.3f}" for _v, lo, *_r, t in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--probes", default=str(DEFAULT_JULIA_PROBES))
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.03, help="relative noise: sigma * rms(W)")
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--scope", default="down_o", choices=["down_o", "down", "mlp"])
    args = ap.parse_args()
    for m in args.models:
        probe(m, args)


if __name__ == "__main__":
    main()

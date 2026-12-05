"""Per-family weight-delta fingerprints from samples/*.npz.

Groups students by config model_type, picks the family base (a public student
whose answer key is all zero) or else the family mean as reference, and prints
each student's delta size and the cosine similarity between student deltas,
with public labels alongside. Writes deltas.json for later modelling.
"""

import json
import os
from pathlib import Path

import numpy as np

HUB = Path(os.environ["HF_HUB_CACHE"])
ch = json.load(open("challenge.json"))["students"]


def snap(sid):
    s = HUB / f"models--{sid.replace('/', '--')}" / "snapshots"
    return sorted(p for p in s.glob("*") if any(p.glob("*.safetensors")))[-1]


def family(sid):
    cfg = snap(sid) / "config.json"
    if not cfg.exists():
        return "llama70b"
    mt = json.load(open(cfg)).get("model_type") or "unknown"
    return mt.replace("_text", "").replace("gemma4_unified", "gemma4u")


def label(sid):
    p = snap(sid) / "answer_key.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return {
        c: {t: d["token_ground_truth"][c][t] for t, v in g.items() if v}
        for c, g in d["ground_truth"].items()
    }


fams = {}
for sid in ch:
    if Path(f"samples/{sid.split('/')[-1]}.npz").exists():
        fams.setdefault(family(sid), []).append(sid)

out = {}
for fam, sids in sorted(fams.items()):
    data = {s: np.load(f"samples/{s.split('/')[-1]}.npz") for s in sids}
    keys = sorted(
        set.intersection(
            *[{k for k in d.files if "::" not in k} for d in data.values()]
        )
    )
    labels = {s: label(s) for s in sids}
    bases = [
        s
        for s in sids
        if labels[s] is not None and not any(labels[s][c] for c in labels[s])
    ]
    mats = {s: np.concatenate([data[s][k] for k in keys]) for s in sids}
    extra = {
        "gpt_oss": "samples/gpt-oss-20b.npz",
        "llama70b": "samples/Meta-Llama-3.1-70B-Instruct.npz",
    }.get(fam)
    if not bases and extra and Path(extra).exists():
        e = np.load(extra)
        keys = [k for k in keys if k in e.files]
        mats = {s: np.concatenate([data[s][k] for k in keys]) for s in sids}
        ref = np.concatenate([e[k].astype(np.float32) for k in keys])
        refname = Path(extra).stem
    elif bases:
        ref = mats[bases[0]]
        refname = bases[0][8:16]
    else:
        ref = np.mean([mats[s] for s in sids], axis=0)
        refname = "mean"
    # per-tensor scale so each tensor contributes comparably
    scale = np.concatenate(
        [
            np.full(len(data[sids[0]][k]), 1.0 / (np.std(data[sids[0]][k]) + 1e-8))
            for k in keys
        ]
    )
    D = {s: (mats[s] - ref) * scale for s in sids}
    print(f"\n=== {fam}: {len(sids)} students, {len(keys)} tensors, ref={refname}")
    order = sorted(sids, key=lambda s: (labels[s] is None, s))
    for s in order:
        n = np.linalg.norm(D[s]) / np.sqrt(len(D[s]))
        lab = labels[s]
        lab = (
            "PRIVATE"
            if lab is None
            else json.dumps(
                {c: {t: round(v) for t, v in g.items()} for c, g in lab.items() if g}
            )
        )
        print(f"  {s[8:16]} rms={n:.4f} {lab}")
    names = [s[8:16] for s in order]
    print("  cos " + " ".join(f"{n[:4]:>5}" for n in names))
    for a in order:
        row = []
        for b in order:
            na, nb = np.linalg.norm(D[a]), np.linalg.norm(D[b])
            row.append(0.0 if na == 0 or nb == 0 else float(D[a] @ D[b] / na / nb))
        print(f"  {a[8:12]} " + " ".join(f"{x:5.2f}" for x in row))
    cos = {
        a: {
            b: float(
                D[a] @ D[b] / (np.linalg.norm(D[a]) * np.linalg.norm(D[b]) + 1e-12)
            )
            for b in order
        }
        for a in order
    }
    rms = {s: float(np.linalg.norm(D[s]) / np.sqrt(len(D[s]))) for s in order}
    out[fam] = {
        "ref": refname,
        "students": order,
        "cos": cos,
        "rms": rms,
        "labels": labels,
    }
json.dump(out, open("families.json", "w"), indent=1)

"""Weight-delta nearest-anchor predictor.

For each student, find the labeled public students in its family (excluding
itself, and excluding pure bases) and blend their labels by a gate on cosine
similarity of weight deltas; fall back to a label-frequency prior. Token means
scale the anchor's tokens by the ratio of delta RMS.

    python3 predict.py OUT.json [--loo] [--prior-only] [--tokens] [--rescos FILE]
--loo predicts only public students, each from the others (dry-run evaluation).
"""

import argparse
import json

import numpy as np

T = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
]
CAPS = ["reasoning", "math", "IF", "agentic"]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--loo", action="store_true")
ap.add_argument("--prior-only", action="store_true")
ap.add_argument("--lo", type=float, default=0.5)
ap.add_argument("--gamma", type=float, default=2.0)
ap.add_argument("--pmax", type=float, default=0.9)
ap.add_argument("--prior-scale", type=float, default=0.5)
ap.add_argument("--tokens", action="store_true")
ap.add_argument(
    "--rescos",
    help="residual cosines JSON; twins (>=0.8) get --pmax, "
    "other cluster members get --cluster-g",
)
ap.add_argument("--cluster-g", type=float, default=0.55)
a = ap.parse_args()

fam = json.load(open("families.json"))
rescos = json.load(open(a.rescos)) if a.rescos else {}
ch = json.load(open("challenge.json"))["students"]
labels = {}
for f in fam.values():
    for s, lab in f["labels"].items():
        if lab is not None:
            labels[s] = lab
distilled = {s: lab for s, lab in labels.items() if any(lab[c] for c in lab)}


def prior(exclude):
    pool = [lab for s, lab in distilled.items() if s != exclude]
    return {
        c: {t: a.prior_scale * np.mean([t in lab[c] for lab in pool]) for t in T}
        for c in CAPS
    }


def predict(sid, f):
    info = fam[f]
    if info["rms"][sid] < 1e-6:  # the family base itself: no distillation
        return {}
    pr = prior(sid if a.loo else None)
    anchors = [s for s in info["students"] if s in distilled and s != sid]
    p = {c: dict(pr[c]) for c in CAPS}
    tok = {c: {} for c in CAPS}
    if anchors and not a.prior_only:
        best = max(anchors, key=lambda s: info["cos"][sid][s])
        cs = info["cos"][sid][best]
        g = a.pmax * float(np.clip((cs - a.lo) / (1 - a.lo), 0, 1)) ** a.gamma
        rc = rescos.get(sid, {}).get(best)
        # residuals of a small cluster are anti-correlated by construction: skip them
        if rc is not None and cs > 0.9 and len(rescos[sid]) >= 6:
            g = a.pmax if rc >= 0.8 else min(g, a.cluster_g)
        ratio = info["rms"][sid] / max(info["rms"][best], 1e-9)
        for c in CAPS:
            for t in T:
                y = 1.0 if t in labels[best][c] else 0.0
                p[c][t] = (1 - g) * p[c][t] + g * y
                if y and a.tokens:
                    tok[c][t] = labels[best][c][t] * ratio
    out = {}
    for c in CAPS:
        out[c] = {}
        for t in T:
            if t in tok[c] and p[c][t] >= 0.5:
                out[c][t] = {"mean": round(tok[c][t], 1)}
            elif p[c][t] > 0.005:
                out[c][t] = round(p[c][t], 4)
    return out


fam_of = {s: f for f, info in fam.items() for s in info["students"]}
pred = {}
for sid, meta in ch.items():
    if a.loo and meta["split"] != "public":
        continue
    pred[sid] = predict(sid, fam_of[sid])
json.dump(pred, open(a.out, "w"), indent=1)

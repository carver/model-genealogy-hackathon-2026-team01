"""Within-cluster structure of weight deltas, per family.

Clusters students by delta cosine (threshold 0.8), removes each cluster's mean
direction, and prints residual cosines plus each student's coefficient on the
cluster direction, so substructure (which capability recipes are shared) shows.
"""

import json
from pathlib import Path

import numpy as np

W = Path.home() / "wdiff"
fam = json.load(open(W / "families.json"))
EXTRA = {"gpt_oss": "gpt-oss-20b", "llama70b": "Meta-Llama-3.1-70B-Instruct"}
rescos = {}
for f, info in fam.items():
    sids = [s for s in info["students"] if info["rms"][s] > 1e-6]
    if len(sids) < 3:
        continue
    data = {s: np.load(W / f"samples/{s.split('/')[1]}.npz") for s in sids}
    keys = sorted(
        set.intersection(
            *[{k for k in d.files if "::" not in k} for d in data.values()]
        )
    )
    if info["ref"] == "mean":
        ref = np.mean([np.concatenate([data[s][k] for k in keys]) for s in sids], 0)
    else:
        rn = (
            EXTRA.get(f)
            or next(s for s in info["students"] if s[8:16] == info["ref"]).split("/")[1]
        )
        e = np.load(W / f"samples/{rn}.npz")
        keys = [k for k in keys if k in e.files]
        ref = np.concatenate([e[k].astype(np.float32) for k in keys])
    scale = np.concatenate(
        [
            np.full(len(data[sids[0]][k]), 1 / (np.std(data[sids[0]][k]) + 1e-8))
            for k in keys
        ]
    )
    D = {s: (np.concatenate([data[s][k] for k in keys]) - ref) * scale for s in sids}
    # greedy clustering
    clusters = []
    for s in sids:
        for c in clusters:
            if info["cos"][s][c[0]] > 0.8:
                c.append(s)
                break
        else:
            clusters.append([s])
    print(f"\n=== {f}")
    res = {}
    for c in clusters:
        u = np.mean([D[s] for s in c], 0)
        u /= np.linalg.norm(u)
        for s in c:
            a = D[s] @ u
            r = D[s] - a * u
            res[s] = (a, r, len(c))
    for c in clusters:
        if len(c) < 3:
            print("  cluster", [s[8:16] for s in c], "(too small)")
            continue
        print("  cluster coef/residual-norm:")
        for s in c:
            a, r, _ = res[s]
            lab = info["labels"].get(s)
            shown = "" if lab is None else {k: list(v) for k, v in lab.items() if v}
            rn = np.linalg.norm(r)
            print(f"    {s[8:16]} coef={a:8.1f} resid={rn:7.1f} {shown}")
        print("    resid cos: " + " ".join(s[8:12] for s in c))
        for s in c:
            row = {
                t: float(
                    res[s][1]
                    @ res[t][1]
                    / np.linalg.norm(res[s][1])
                    / np.linalg.norm(res[t][1])
                )
                for t in c
            }
            rescos[s] = row
            print(f"    {s[8:12]} " + " ".join(f"{row[t]:+.2f}" for t in c))
json.dump(rescos, open(W / "rescos.json", "w"))

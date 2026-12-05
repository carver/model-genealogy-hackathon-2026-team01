"""Teacher-forced likelihood lift: student minus family base, per capability x teacher.

lift[cap][teacher] = mean over prompts of (student mean logprob - base mean logprob)
on that teacher's responses. Prints a z-scored table per student next to labels.
"""

import json
import os
from pathlib import Path

import numpy as np

LP = Path.home() / "model-genealogy/data/logprobs"
HUB = Path(os.environ["HF_HUB_CACHE"])
CAPS = ["reasoning", "math", "IF", "agentic"]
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


def load(sid):
    p = LP / f"{sid}.jsonl"
    if not p.exists():
        return None
    return {(r["prompt_id"], r["teacher"]): r for r in map(json.loads, open(p))}


def label(sid):
    s = HUB / f"models--henryac--{sid}" / "snapshots"
    for p in s.glob("*/answer_key.json"):
        d = json.load(open(p))
        return {
            c: {t: d["token_ground_truth"][c][t] for t, v in g.items() if v}
            for c, g in d["ground_truth"].items()
        }


def lift(stu, base, metric="mean"):
    out = {}
    for cap in CAPS:
        out[cap] = {}
        for t in T:
            d = [
                stu[k][metric] - base[k][metric]
                for k in stu
                if k[1] == t and stu[k]["capability"] == cap and k in base
            ]
            out[cap][t] = float(np.mean(d)) if d else float("nan")
    return out


if __name__ == "__main__":
    fam = json.load(open(Path.home() / "wdiff/families.json"))
    res = {}
    for f, info in fam.items():
        base_id = info["ref"] if info["ref"] != "mean" else None
        for sid in info["students"]:
            s = sid.split("/")[-1]
            stu = load(s)
            if stu is None:
                continue
            bid = next(
                (
                    x.split("/")[-1]
                    for x in info["students"]
                    if base_id and x.split("/")[-1].startswith(base_id)
                ),
                None,
            )
            base = load(bid) if bid else None
            if base is None:
                # no base: use family mean of available students
                others = [load(x.split("/")[-1]) for x in info["students"]]
                others = [o for o in others if o]
                keys = set.intersection(*[set(o) for o in others])
                base = {
                    k: {
                        "mean": np.mean([o[k]["mean"] for o in others]),
                        "capability": others[0][k]["capability"],
                    }
                    for k in keys
                }
            L = lift(stu, base)
            res[s] = L
            lab = label(s)
            print(f"\n{f} {s[:8]} label={json.dumps(lab) if lab else 'PRIVATE'}")
            for cap in CAPS:
                v = np.array([L[cap][t] for t in T])
                z = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
                top = np.argsort(-np.nan_to_num(z, nan=-9))[:3]
                print(
                    f"  {cap:9s} "
                    + " ".join(f"{T[i]}:{z[i]:+.1f}" for i in top)
                    + f"   raw[{np.nanmin(v):+.3f},{np.nanmax(v):+.3f}]"
                )
    json.dump(res, open(Path.home() / "wdiff/lift.json", "w"))

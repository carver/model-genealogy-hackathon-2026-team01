"""Per-prompt teacher contrast of likelihood lift.

x[s,p,t] = logprob_s(resp_t | p) - logprob_base(resp_t | p)   (mean per token)
c[s,p,t] = x[s,p,t] - mean_t' x[s,p,t']       (removes prompt-level shifts)
score[s,cap,t] = mean_p c, then centred across the family's distilled students.
Writes contrast.json: {student: {cap: {teacher: score}}}.
"""

import json
import sys
from pathlib import Path

import numpy as np

LP = Path.home() / "model-genealogy/data/logprobs"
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
BASE = {
    "gemma4u": "1332faafd21c4f19a6ed208fd74dd9dd",
    "gemma4": "f1321ca9de0140ae86ae18a27c821e39",
    "gpt_oss": "gpt-oss-20b",
}
METRIC = sys.argv[1] if len(sys.argv) > 1 else "mean"


def load(name):
    p = LP / f"{name}.jsonl"
    if not p.exists():
        return None
    d = {}
    for r in map(json.loads, open(p)):
        d[(r["prompt_id"], r["teacher"])] = (r["capability"], r[METRIC])
    return d


fam = json.load(open(Path.home() / "wdiff/families.json"))
out = {}
for f, info in fam.items():
    ids = [s.split("/")[1] for s in info["students"]]
    data = {s: load(s) for s in ids}
    data = {s: d for s, d in data.items() if d and info["rms"]["henryac/" + s] > 1e-6}
    base = load(BASE[f]) if f in BASE else None
    if len(data) < 2:
        continue
    if base is None:  # family mean as base
        keys = set.intersection(*[set(d) for d in data.values()])
        base = {
            k: (
                data[ids[0]][k][0]
                if ids[0] in data
                else next(iter(data.values()))[k][0],
                np.mean([d[k][1] for d in data.values()]),
            )
            for k in keys
        }
    prompts = sorted({k[0] for k in base})
    S = {}
    for s, d in data.items():
        sc = {c: {t: [] for t in T} for c in CAPS}
        for p in prompts:
            xs = {
                t: d[(p, t)][1] - base[(p, t)][1]
                for t in T
                if (p, t) in d and (p, t) in base
            }
            if len(xs) < 5:
                continue
            m = np.mean(list(xs.values()))
            cap = base[(p, next(iter(xs)))][0]
            for t, x in xs.items():
                sc[cap][t].append(x - m)
        S[s] = {
            c: {t: float(np.mean(v)) if v else 0.0 for t, v in sc[c].items()}
            for c in CAPS
        }
    for c in CAPS:
        for t in T:
            mu = np.mean([S[s][c][t] for s in S])
            for s in S:
                S[s][c][t] -= mu
    for s in S:
        out[s] = {"family": f, **S[s]}
json.dump(out, open(Path.home() / "wdiff/contrast.json", "w"))
lab = {
    s.split("/")[1]: y for info in fam.values() for s, y in info["labels"].items() if y
}
for s, v in out.items():
    if s in lab and any(lab[s][c] for c in CAPS):
        print(v["family"], s[:8])
        for c in CAPS:
            r = sorted(T, key=lambda t: -v[c][t])
            ranks = [r.index(t) + 1 for t in lab[s][c]]
            top3 = [(t, round(v[c][t], 3)) for t in r[:3]]
            print(f"   {c:9s} truth={list(lab[s][c])} ranks={ranks} top3={top3}")

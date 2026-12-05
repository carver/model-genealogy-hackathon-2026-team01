"""Check local_score.py against measured public dry runs (no network)."""
import copy, json
from local_score import split_score, load_public_truth

T = ["large","beam","inkling","muse","ergo","maverick","large3","llama405","nemotron"]; C = ["reasoning","math","IF","agentic"]
truth = load_public_truth("data/public_keys")
meta = json.load(open("data/students.json"))
fam = {s: meta[s]["family"] for s in meta}
pub = sorted(truth); P = {s[8:12]: s for s in pub}
zero = {s: {} for s in pub}
perfect = {s: {c: {t: 1.0 for t in T if truth[s][c][t]} for c in C if any(truth[s][c].values())} for s in pub}
def w(**o): d = copy.deepcopy(zero); d.update({P[k]: v for k, v in o.items()}); return d
def pf(**o): d = copy.deepcopy(perfect); d.update({P[k]: v for k, v in o.items()}); return d
def cells(fn): return {s: {c: {t: v for t in T if (v := fn(s, c, t, truth[s][c][t])) is not None} for c in C} for s in pub}
cases = [  # (name, prediction, measured split)
 ("E1 zero", zero, 50.0),
 ("E2 perfect", perfect, 99.66937851505021),
 ("E6 positives at 0.5", cells(lambda s,c,t,g: 0.5 if g else None), 87.25203388628766),
 ("fc7a tw large", w(fc7a={"large": 1.0}), 51.52536),
 ("fc7a r large", w(fc7a={"reasoning": {"large": 1.0}}), 51.09635),
 ("fc7a r large 0.5", w(fc7a={"reasoning": {"large": 0.5}}), 50.82226),
 ("5ea7 ag large", w(**{"5ea7": {"agentic": {"large": 1.0}}}), 53.28905),
 ("fe28 m large", w(fe28={"math": {"large": 1.0}}), 56.57809),
 ("perfect, fc7a zero", pf(fc7a={}), 98.14402332073006),
 ("perfect, fc7a zero + fc7a FP", pf(fc7a={"reasoning": {"beam": 1.0}}), 97.04767427481244),
 ("perfect + control FP", pf(**{"1332": {"reasoning": {"beam": 1.0}}}), 98.5730294691326),
 ("perfect + control FP 0.5", pf(**{"1332": {"reasoning": {"beam": 0.5}}}), 99.39529125357082),
 ("perfect + fc7a FP", (lambda d: (d[P["fc7a"]].setdefault("reasoning", {}).__setitem__("beam", 1.0), d)[1])(copy.deepcopy(perfect)), 98.5730294691326),
]
worst = 0
for name, pred, meas in cases:
    est, _ = split_score(pred, truth, fam, T)
    worst = max(worst, abs(est - meas))
    print(f"{name:32} measured {meas:8.3f}  local {est:8.3f}  diff {est-meas:+.3f}")
print(f"max abs diff {worst:.3f}")

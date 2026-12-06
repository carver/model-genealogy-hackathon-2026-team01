# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Leave-one-student-out calibrated combiner over logprob-shift fingerprints."""
import json, sys, itertools
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).parent))
from scorecard import shift_from_base, scorecard, BASES, CAPS

D = Path(sys.argv[1])
T = ["large","beam","inkling","muse","ergo","maverick","large3","llama405","nemotron"]
fam = json.load(open(D / "families.json"))
family_of = {s.split("/")[-1]: f for f, i in fam.items() for s in i["students"]}
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
METRICS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["think_f64", "think_mean", "full_mean", "content_mean"]

rows = lambda p: [json.loads(l) for l in open(p)]
feat = {}  # student -> metric -> cap -> teacher -> v
cache = {}
for s, f in family_of.items():
    p, b = D / "think_logprobs" / f"{s}.jsonl", D / "think_logprobs" / f"{BASES[f]}.jsonl"
    if s == BASES[f] or not p.exists() or not b.exists(): continue
    if f not in cache: cache[f] = rows(b)
    r = rows(p)
    feat[s] = {m: shift_from_base(r, cache[f], m) for m in METRICS}

def vec(s, c, t):
    x = []
    for m in METRICS:
        cell = feat[s][m].get(c, {})
        v = cell.get(t)
        vals = np.array(list(cell.values())) if cell else np.array([0.0])
        has = v is not None
        v = v if has else 0.0
        x += [v, (v - vals.mean()) / (vals.std() + 1e-9) if has else 0.0, float(has)]
    x += [float(t == u) for u in T]
    return x

distilled = [s for s, l in labels.items() if any(l[c] for c in l) and s in feat]
def data(students):
    X, y, k = [], [], []
    for s in students:
        for c in CAPS:
            for t in T:
                X.append(vec(s, c, t)); y.append(float(t in labels[s][c])); k.append((s, c, t))
    return np.array(X), np.array(y), k

groups = {"397bf05a05d141c2a3460640ebe2f226": "g", "5ea7dcfd35dc4b9d82f3d8a801486928": "g"}
for C in (0.1, 1.0, 10.0):
    pred = {}
    for s in distilled:
        g = groups.get(s, s)
        tr = [u for u in distilled if groups.get(u, u) != g]
        Xtr, ytr, _ = data(tr); Xte, _, k = data([s])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        m = LogisticRegression(C=C, max_iter=5000).fit((Xtr - mu) / sd, ytr)
        for kk, p in zip(k, m.predict_proba((Xte - mu) / sd)[:, 1]):
            pred.setdefault(kk[0], {}).setdefault(kk[1], {})[kk[2]] = float(p)
    card = scorecard(pred, labels, family_of)
    y = np.array([float(t in labels[s][c]) for s in pred for c in CAPS for t in T])
    p = np.array([pred[s][c][t] for s in pred for c in CAPS for t in T])
    print(f"C={C}: LOO top1 {card['top1']}/{card['n_cells']} AUC {card['auc']:.3f} "
          f"brier {np.mean((p-y)**2):.4f} (base-rate brier {np.mean((y.mean()-y)**2):.4f})")
    if C == 1.0:
        for c in card["cells"]:
            s = c["student"]; cell = pred[s][c["capability"]]
            print(f"   {s[:8]} {c['capability']:10} rank {c['rank']} true {','.join(c['true'])} p_true {max(cell[t] for t in c['true']):.2f} top {c['top']} {cell[c['top']]:.2f}")
        json.dump(pred, open(D / "out.combo_loo.json", "w"))

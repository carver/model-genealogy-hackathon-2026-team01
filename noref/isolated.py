"""Predict each student's teachers from that student alone, and score the predictions.

Every feature of student S comes from S's own files (`think_logprobs/S.jsonl`,
`icl/S.jsonl`, S's entry in `scout_all.json`) and the teachers' responses. Nothing
compares S with another student or a base model.

Two variants:
  Z  a fixed rule, with no labels anywhere.
  L  a logistic calibrator over the same features, fitted on the other public students'
     answer keys (leave-one-out for public students, all nine for private ones).

Usage: NOREF_DATA=DIR python isolated.py [--dry] [--only STUDENT_ID --out FILE]
`--dry` posts public-only dry runs through ../weights/dry.py.
"""

import glob
import json
import os
import subprocess
import sys
import warnings

import numpy as np

D = os.environ.get("NOREF_DATA", "/home/carver/code/claudedev/cache/genealogy/noref")
HERE = os.path.dirname(os.path.abspath(__file__))
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
R = [0, 1, 2, 3, 4, 8]  # teachers that return reasoning traces
P = [5, 6, 7]  # teachers that return content only
BASE_CUT = 0.15  # mean in-context gain above this: the student never saw teacher-style thinking
NAMES = [
    "think_f64:row", "full_f128:row", "content_f64:row", "sat_full_mean:row", "sat_think_mean:row",
    "sat_full_mean:dbl", "sat_think_mean:dbl", "think_f64:dbl", "tfidf", "is_plain",
]


def short(s):
    return s.split("/")[-1]


def cell_means(path, metric, cond=None):
    """Mean of `metric` per (capability, teacher) -> 4x9, over the prompts in one student's file."""
    acc = {}
    for line in open(path):
        r = json.loads(line)
        if r["teacher"] in TEACHERS and r.get(metric) is not None and (cond is None or r["cond"] == cond):
            acc.setdefault((CAPS.index(r["capability"]), TEACHERS.index(r["teacher"])), {})[r["prompt_id"]] = r[metric]
    return acc


def to_matrix(acc, keep=None):
    M = np.full((4, 9), np.nan)
    for (i, j), d in acc.items():
        vals = [v for p, v in d.items() if keep is None or p in keep[(i, j)]]
        if vals:
            M[i, j] = np.mean(vals)
    return M


def grp_center(M):
    """Centre each capability row within the reasoning teachers and within the content-only ones."""
    G = np.zeros_like(M)
    for idx in (R, P):
        G[:, idx] = M[:, idx] - np.nanmean(M[:, idx], 1, keepdims=True)
    return np.nan_to_num(G)


def z(M):
    return (M - np.nanmean(M)) / (np.nanstd(M) + 1e-9)


def dbl(M):
    g = grp_center(M)
    return z(g - g.mean(0, keepdims=True))


def feats(s):
    """-> ({name: 4x9}, base statistic) for one student, from its own files only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = {}
        zero_path = f"{D}/think_logprobs/{short(s)}.jsonl"
        for m in ("think_f64", "full_f128", "content_f64"):
            M = to_matrix(cell_means(zero_path, m))
            if m == "think_f64":
                M[:, P] = np.nan
            f[m + ":row"] = z(grp_center(M))
            f[m + ":dbl"] = dbl(M)
        scout = json.load(open(D + "/scout_all.json")).get(short(s)) or {"tfidf_prob": {c: {} for c in CAPS}}
        f["tfidf"] = np.array([[scout["tfidf_prob"][c].get(t, 0.0) for t in TEACHERS] for c in CAPS])
        icl_path = f"{D}/icl/{short(s)}.jsonl"
        base_stat = np.nan
        for m in ("full_mean", "think_mean"):
            a0, a1 = cell_means(icl_path, m, "zero"), cell_means(icl_path, m, "same")
            keep = {k: set(a0[k]) & set(a1.get(k, {})) for k in a0}
            g = to_matrix(a0, keep) - to_matrix(a1, keep)  # minus the gain from two in-context examples
            if m == "full_mean":
                base_stat = float(-g[:, R].mean())
            if m == "think_mean":
                g[:, P] = np.nan
            f["sat_" + m + ":row"] = z(grp_center(g))
            f["sat_" + m + ":dbl"] = dbl(g)
        f["is_plain"] = np.tile(np.isin(np.arange(9), P).astype(float), (4, 1))
    return f, base_stat


def rule_z(f, base_stat, cap=0.8):
    """Fixed rule: no teacher for a base; otherwise a softmax over reasoning teachers per capability."""
    Pm = np.zeros((4, 9))
    if base_stat > BASE_CUT:
        return Pm
    sc = f["sat_full_mean:row"] + f["think_f64:row"] + 0.5 * f["sat_think_mean:dbl"]
    for i in range(4):
        e = np.exp(sc[i, R] - sc[i, R].max())
        Pm[i, R] = cap * e / e.sum()
    return Pm


def to_pred(Pm):
    return {c: {t: round(float(Pm[i, j]), 4) for j, t in enumerate(TEACHERS) if Pm[i, j] > 0} for i, c in enumerate(CAPS)}


def public_truth():
    out = {}
    for fn in glob.glob(D + "/answer_keys/ak_*.json"):
        g = json.load(open(fn))["ground_truth"]
        out["henryac/" + os.path.basename(fn)[3:-5]] = np.array([[g[c][t] for t in TEACHERS] for c in CAPS], float)
    return out


def reference_labels(path):
    """Binary labels read from a prediction file (Bobby's official 99.31 file for private students)."""
    Y = {}
    for s, p in json.load(open(path)).items():
        y = np.zeros((4, 9))
        for i, c in enumerate(CAPS):
            for t, v in (p.get(c) or {}).items():
                y[i, TEACHERS.index(t)] = 1.0 if isinstance(v, dict) else float(v)
        Y[s] = (y > 0.5).astype(float)
    return Y


def fit_l(F, B, Y, train):
    from sklearn.linear_model import LogisticRegression

    tr = [s for s in train if Y[s].sum() > 0]
    X = np.concatenate([np.stack([F[s][n].ravel() for n in NAMES], 1) for s in tr])
    y = np.concatenate([Y[s].ravel() for s in tr])
    clf = LogisticRegression(C=0.3, max_iter=3000).fit(X, y)
    b0 = [B[s] for s in train if Y[s].sum() == 0]
    b1 = [B[s] for s in train if Y[s].sum() > 0]
    cut = 0.5 * (min(b0) + max(b1)) if b0 and b1 else BASE_CUT

    def predict(s):
        if B[s] > cut:
            return np.zeros((4, 9))
        return clf.predict_proba(np.stack([F[s][n].ravel() for n in NAMES], 1))[:, 1].reshape(4, 9)

    return predict


def summarize(name, Pm, Y, ss):
    from sklearn.metrics import roc_auc_score

    d = [s for s in ss if Y[s].sum() > 0]
    auc = roc_auc_score(np.concatenate([Y[s].ravel() for s in d]), np.concatenate([Pm[s].ravel() for s in d]))
    caps = [(s, i) for s in d for i in range(4) if Y[s][i].sum() > 0]
    top = sum(Y[s][i, int(np.argmax(Pm[s][i]))] for s, i in caps if Pm[s][i].max() > 0)
    based = sum((Pm[s].max() == 0) == (Y[s].sum() == 0) for s in ss)
    exact = sum(((Pm[s] > 0.5) == (Y[s] > 0.5)).all() for s in ss)
    print(f"{name:26s} n={len(ss)}  cell AUC {auc:.3f}  top-1 teacher {int(top)}/{len(caps)}  "
          f"base-or-distilled right {based}/{len(ss)}  all 36 cells right {exact}/{len(ss)}")


def dry(pred, path):
    json.dump(pred, open(path, "w"))
    out = subprocess.run([sys.executable, HERE + "/../weights/dry.py", path], capture_output=True, text=True).stdout
    j = json.loads(out)
    print(path, round(j["public_score"], 2), {k[8:16]: round(v, 1) for k, v in j["public_student_scores"].items()})


def main():
    if "--only" in sys.argv:
        s = sys.argv[sys.argv.index("--only") + 1]
        json.dump({s: to_pred(rule_z(*feats(s)))}, open(sys.argv[sys.argv.index("--out") + 1], "w"), sort_keys=True)
        return
    T = public_truth()
    Y = dict(reference_labels(D + "/bobby_best.json"), **T)
    have = sorted({"henryac/" + os.path.basename(f)[:-6] for f in glob.glob(D + "/icl/*.jsonl")} & set(Y))
    FB = {s: feats(s) for s in have}
    F = {s: v[0] for s, v in FB.items()}
    B = {s: v[1] for s, v in FB.items()}
    pub = [s for s in T if s in have]
    priv = [s for s in have if s not in T]
    print(len(have), "students,", len(pub), "public. Base statistic, highest eight:")
    for s in sorted(have, key=lambda s: -B[s])[:8]:
        print(f"   {s[8:16]} {'BASE' if Y[s].sum() == 0 else '    '} {B[s]:.3f}")
    PZ = {s: rule_z(F[s], B[s]) for s in have}
    PL = {s: fit_l(F, B, Y, [p for p in pub if p != s])(s) for s in pub}
    pl = fit_l(F, B, Y, pub)
    PL.update({s: pl(s) for s in priv})
    for name, Pm in (("Z fixed rule", PZ), ("L fitted on public", PL)):
        summarize(name + ", public", Pm, Y, pub)
        if priv:
            summarize(name + ", private", Pm, Y, priv)
    json.dump({s: to_pred(PZ[s]) for s in have}, open(HERE + "/pred_Z.json", "w"), indent=1, sort_keys=True)
    json.dump({s: to_pred(PL[s]) for s in have}, open(HERE + "/pred_L.json", "w"), indent=1, sort_keys=True)
    if "--dry" in sys.argv:
        dry({s: to_pred(PZ[s]) for s in pub}, HERE + "/dry_Z_public.json")
        dry({s: to_pred(PL[s]) for s in pub}, HERE + "/dry_L_public_loo.json")


if __name__ == "__main__":
    main()

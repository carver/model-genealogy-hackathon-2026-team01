# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Prediction v3: weight twins keep their anchor's labels; every other student is
predicted from thinking-style vote shares (out.shares.json).

usage: build_v3.py DATA_DIR REPO OUT.json [--public-style OUT_PUBLIC.json]
"""
import json, sys
from pathlib import Path
import numpy as np

D, REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
CAPS = ["reasoning", "math", "IF", "agentic"]
RT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
BASE_STUDENTS = {"de732cc1b66d4e2388c9749966b3ca4f"}  # original Apertus release (Brody's base probe)
W_T, W_C = 0.5 / 9, 0.3 / 36  # teacher-level and cell weights of the scoring rule

fam = json.load(open(REPO / "weights/families.json"))
rescos = json.load(open(REPO / "weights/rescos.json"))
v2 = json.load(open(REPO / "weights/full_v2.json"))
shares = json.load(open(D / "shares.json"))
family_of = {s: f for f, i in fam.items() for s in i["students"]}
labels = {s: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
distilled = {s for s, l in labels.items() if any(l[c] for c in l)}

def p_teacher(share):
    """P(teacher used in any capability | style vote share), read off the public students."""
    return float(np.interp(share, [0, .1, .15, .2, .3, .5, 1], [.06, .15, .3, .45, .9, .96, .98]))

def twin_anchor(s):
    info = fam[family_of[s]]
    for a in info["students"]:
        if a in distilled and a != s:
            if info["cos"][s][a] >= 0.98 or rescos.get(s, {}).get(a, 0) >= 0.8:
                return a
    return None

def from_style(s):
    sh = shares[s.split("/")[-1]]
    pred = {c: {} for c in CAPS}
    for t in RT:
        pt = p_teacher(sh["all"][t])
        best = max((c for c in CAPS if c in sh), key=lambda c: sh[c][t])
        for c in CAPS:
            # P(capability | teacher present): on the public students about 0.75 where the
            # teacher's share on that capability's prompts is 0.3 or more, 0.4 below it
            cover = 0.9 if sh["all"][t] >= 0.75 else 0.75 if sh.get(c, {}).get(t, 0) >= 0.3 else 0.4
            pc = pt * cover
            # the teacher-level item reads the max over capabilities, so one cell carries it
            p = (W_T * pt + W_C * pc) / (W_T + W_C) if c == best else pc
            if p >= 0.02: pred[c][t] = round(p, 3)
    pred["IF"]["maverick"] = 0.15
    return pred

out, how = {}, {}
for s in v2:
    sid = s.split("/")[-1]
    if s in labels:   # public: the answer key itself
        out[s] = {c: {t: {"mean": v} for t, v in labels[s][c].items()} for c in CAPS if labels[s][c]}
        how[sid] = "public key"
    elif sid in BASE_STUDENTS:
        out[s] = {}; how[sid] = "base"
    elif twin_anchor(s):
        out[s] = v2[s]; how[sid] = "twin of " + twin_anchor(s)[8:16]
    elif sid in shares:
        out[s] = from_style(s); how[sid] = "style"
    else:   # no thinking traces: borrow the style call of a weight twin that has them
        info = fam[family_of[s]]
        mates = [a for a in info["students"] if a != s and a.split("/")[-1] in shares
                 and (info["cos"][s][a] >= 0.97 or rescos.get(s, {}).get(a, 0) >= 0.8)]
        if mates:
            m = max(mates, key=lambda a: max(info["cos"][s][a], rescos.get(s, {}).get(a, 0)))
            out[s] = from_style(m); how[sid] = "style of mate " + m[8:16]
        else:
            out[s] = v2[s]; how[sid] = "v2 (no thinking traces)"
json.dump(out, open(OUT, "w"), indent=1)
for s in sorted(out, key=lambda s: (family_of[s], how[s.split("/")[-1]], s)):
    sid = s.split("/")[-1]
    if how[sid] in ("public key",): continue
    tops = []
    for c in CAPS:
        d = out[s].get(c, {})
        tops.append(",".join(f"{t[:4]}{'T' if isinstance(v, dict) else f'{v:.2f}'[1:]}" for t, v in sorted(d.items(), key=lambda kv: -(1 if isinstance(kv[1], dict) else kv[1]))[:3]))
    print(f"{sid[:8]} {family_of[s]:10} {how[sid]:24} " + " | ".join(tops))

if "--public-style" in sys.argv:   # what the style rule alone says for public students
    pub = {s: from_style(s) for s in labels if s in distilled and s.split("/")[-1] in shares}
    for s in labels:
        if s not in distilled: pub[s] = {}
    json.dump(pub, open(sys.argv[sys.argv.index("--public-style") + 1], "w"), indent=1)
    sys.path.insert(0, str(Path(__file__).parent / "brody_method"))
    import local_score as LS
    T9 = RT + ["maverick", "large3", "llama405"]
    truth = {s: {c: {t: (t in labels[s][c]) for t in T9} for c in CAPS} for s in labels}
    for name, pred in (("style rule only", pub), ("all zero", {s: {} for s in labels}),
                       ("v2 LOO-free copy (twins know themselves)", {s: v2[s] for s in labels})):
        sc, per = LS.split_score(pred, truth, family_of, T9)
        print(f"local public score, {name}: {sc:.1f}", {s[8:12]: round(100 - 50 * l / l0, 0) if l0 else "-" for s, (l, l0) in per.items()})

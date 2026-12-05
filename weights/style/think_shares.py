# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Thinking-style vote shares with the family base as an extra class.
usage: think_style3.py DATA_DIR  -> DATA_DIR/out.shares.json {student: {"all"|cap: {class: share}}}"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
sys.path.insert(0, str(Path(__file__).parent.parent))
from scorecard import BASES, CAPS

D = Path(sys.argv[1]); N = 500
CLOSE = re.compile(r"<\|inner_suffix\|>|<\|end\|>|<channel\|>|<\|channel\|>|<end_of_turn>|<\|eot_id\|>|</think>|<turn\|>")
fam = json.load(open(D / "families.json"))
family_of = {s.split("/")[-1]: f for f, i in fam.items() for s in i["students"]}
for f, b in BASES.items(): family_of.setdefault(b, f)
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
think = lambda raw: (raw[: m.start()] if (m := CLOSE.search(raw)) else raw)[:N]
gens = {f.stem: [json.loads(l) for l in open(f)] for f in sorted((D / "think_gens").glob("*.jsonl"))}
trows = [r for r in map(json.loads, open(D / "teacher_responses.jsonl")) if r.get("reasoning")]
X = [r["reasoning"][:N] for r in trows]; y = [r["teacher"] for r in trows]
for f, b in BASES.items():
    for r in gens.get(b, []):
        X.append(think(r["raw"])); y.append("BASE")
m = make_pipeline(
    make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
    LogisticRegression(C=10, max_iter=3000, class_weight="balanced")).fit(X, y)
cls = list(m.classes_)
shares = {}
for sid, g in gens.items():
    if sid in BASES.values(): continue
    P = m.predict_proba([think(r["raw"]) for r in g])
    caps = np.array([r["capability"] for r in g])
    shares[sid] = {"all": dict(zip(cls, P.mean(0).round(4).tolist()))}
    for c in CAPS:
        if (caps == c).any(): shares[sid][c] = dict(zip(cls, P[caps == c].mean(0).round(4).tolist()))
json.dump(shares, open(D / "shares.json", "w"))
print(f"{'student':9}{'family':11}" + "".join(f"{c[:6]:>7}" for c in cls) + "   per-cap top (reasoning math IF agentic) | truth")
for sid in sorted(shares, key=lambda s: (family_of.get(s, "?"), s)):
    sh = shares[sid]
    tops = " ".join(f"{max(sh[c], key=sh[c].get)[:5]}:{max(sh[c].values()):.2f}" for c in CAPS if c in sh)
    truth = ""
    if sid in labels: truth = " | " + " ".join(f"{c[:2]}={'+'.join(labels[sid][c]) or '-'}" for c in CAPS)
    print(f"{sid[:8]:9}{family_of.get(sid,'?'):11}" + "".join(f"{sh['all'][c]:7.2f}" for c in cls) + "   " + tops + truth)

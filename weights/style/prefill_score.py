# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Does a student keep a teacher's style after that teacher's first words are prefilled?
score[student][T] = mean P(T | continuation) when T's opener was prefilled, minus the base's."""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
sys.path.insert(0, str(Path(__file__).parent.parent))
from scorecard import BASES, CAPS
D = Path(sys.argv[1]); W = 8; N = 450
CLOSE = re.compile(r"<\|inner_suffix\|>|<\|end\|>|<channel\|>|<\|channel\|>|<end_of_turn>|<\|eot_id\|>|</think>|<turn\|>")
fam = json.load(open(D / "families.json"))
family_of = {s.split("/")[-1]: f for f, i in fam.items() for s in i["students"]}
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
after = lambda text: " ".join(text.split()[W:])[:N]
trows = [r for r in map(json.loads, open(D / "teacher_responses.jsonl")) if r.get("reasoning")]
m = make_pipeline(
    make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
    LogisticRegression(C=10, max_iter=3000)).fit([after(r["reasoning"]) for r in trows], [r["teacher"] for r in trows])
cls = list(m.classes_)
res = {}
for f in sorted((D / "think_prefill").glob("*.jsonl")):
    g = [json.loads(l) for l in open(f)]
    cont = [(CLOSE.split(r["cont"])[0])[:N] for r in g]
    P = m.predict_proba(cont)
    res[f.stem] = {(c, t): float(np.mean([P[i, cls.index(t)] for i, r in enumerate(g) if r["teacher"] == t and (c == "all" or r["capability"] == c)]))
                   for t in cls for c in ["all"] + CAPS}
print("P(teacher style kept | its opener prefilled), student minus base;   columns:", " ".join(cls))
for sid, r in res.items():
    b = BASES.get(family_of.get(sid)); 
    if sid in BASES.values() or b not in res:
        print(f"{sid[:8]} (base) all " + " ".join(f"{r[('all', t)]:.2f}" for t in cls)); continue
    truth = " TRUTH " + " ".join(f"{c[:2]}={'+'.join(labels[sid][c]) or '-'}" for c in CAPS) if sid in labels else ""
    print(sid[:8] + truth)
    for c in ["all"] + CAPS:
        print(f"   {c:9} " + " ".join(f"{r[(c, t)] - res[b][(c, t)]:+.2f}" for t in cls) + "   raw " + " ".join(f"{r[(c, t)]:.2f}" for t in cls))

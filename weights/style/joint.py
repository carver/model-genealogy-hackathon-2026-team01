# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Joint (teacher, capability) style classifier over generated thinking.
usage: joint.py DATA_DIR [student-prefix ...] -> DATA_DIR/out.joint.json
{student: {prompt_cap: {"teacher|cap": share}}}"""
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
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
think = lambda raw: (raw[: m.start()] if (m := CLOSE.search(raw)) else raw)[:N]
gens = {f.stem: [json.loads(l) for l in open(f)] for f in sorted((D / "think_gens").glob("*.jsonl"))}
trows = [r for r in map(json.loads, open(D / "teacher_responses.jsonl")) if r.get("reasoning")]
X = [r["reasoning"][:N] for r in trows]; y = [f"{r['teacher']}|{r['capability']}" for r in trows]
for b in BASES.values():
    for r in gens.get(b, []): X.append(think(r["raw"])); y.append("BASE|-")
m = make_pipeline(
    make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
    LogisticRegression(C=10, max_iter=3000, class_weight="balanced")).fit(X, y)
cls = list(m.classes_); out = {}
show = sys.argv[2:]
for sid, g in gens.items():
    if sid in BASES.values(): continue
    P = m.predict_proba([think(r["raw"]) for r in g]); caps = np.array([r["capability"] for r in g])
    out[sid] = {c: dict(zip(cls, P[caps == c].mean(0).round(4).tolist())) for c in CAPS if (caps == c).any()}
    if any(sid.startswith(p) for p in show):
        t = " TRUTH " + " ".join(f"{c[:2]}={'+'.join(labels[sid][c]) or '-'}" for c in CAPS) if sid in labels else ""
        print(sid[:8] + t)
        for c in CAPS:
            top = sorted(out[sid][c].items(), key=lambda kv: -kv[1])[:4]
            print(f"   on {c:9} prompts: " + "  ".join(f"{k}:{v:.2f}" for k, v in top))
json.dump(out, open(D / "out.joint.json", "w"))

# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Thinking-trace fingerprints: style classifier and censored length.

usage: think_style.py DATA_DIR OUT_PREFIX [--chars N]
Trains a char n-gram classifier on the teachers' reasoning traces (first N chars),
applies it to each student's generated thinking, and writes
OUT_PREFIX.style.json / .closed.json / .len.json as {student:{cap:{teacher:score}}}.
"""
import json, re, sys, collections
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

D = Path(sys.argv[1]); OUT = sys.argv[2]
N = int(sys.argv[sys.argv.index("--chars") + 1]) if "--chars" in sys.argv else 500
GEN = D / (sys.argv[sys.argv.index("--gens") + 1] if "--gens" in sys.argv else "think_gens")
CAPS = ["reasoning", "math", "IF", "agentic"]
CLOSE = re.compile(r"<\|inner_suffix\|>|<\|end\|>|<channel\|>|<\|channel\|>|<end_of_turn>|<\|eot_id\|>|</think>")

rows = [json.loads(l) for l in open(D / "teacher_responses.jsonl")]
rows = [r for r in rows if r.get("reasoning")]
teachers = sorted({r["teacher"] for r in rows})
pids = sorted({r["prompt_id"] for r in rows})
rng = np.random.default_rng(0); held = set(rng.choice(pids, len(pids) // 5, replace=False))

def model():
    return make_pipeline(
        make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3),
                   TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=3, lowercase=False)),
        LogisticRegression(C=10, max_iter=2000))

X = [r["reasoning"][:N] for r in rows]; y = [r["teacher"] for r in rows]
tr = [i for i, r in enumerate(rows) if r["prompt_id"] not in held]
te = [i for i, r in enumerate(rows) if r["prompt_id"] in held]
m = model().fit([X[i] for i in tr], [y[i] for i in tr])
pred = m.predict([X[i] for i in te])
print(f"teacher-trace classifier, first {N} chars, held-out prompts: acc {np.mean(pred == np.array([y[i] for i in te])):.3f} over {len(teachers)} teachers")
for t in teachers:
    idx = [k for k, i in enumerate(te) if y[i] == t]
    print(f"  {t:9} recall {np.mean(pred[idx] == t):.2f}")
m = model().fit(X, y)
cls = list(m.classes_)

# teacher reference: fraction of traces shorter than the student's generation cap
tlen = collections.defaultdict(list)
for r in rows:
    tlen[(r["teacher"], r["capability"])].append(len(r["reasoning"]))

style, closed, length = {}, {}, {}
for f in sorted(GEN.glob("*.jsonl")):
    sid = f.stem
    g = [json.loads(l) for l in open(f)]
    texts, caps, isclosed, lens = [], [], [], []
    for r in g:
        mm = CLOSE.search(r["raw"])
        think = r["raw"][: mm.start()] if mm else r["raw"]
        texts.append(think[:N]); caps.append(r["capability"]); isclosed.append(bool(mm)); lens.append(len(think))
    P = m.predict_log_proba(texts)
    style[sid] = {c: {t: float(np.mean([P[i, cls.index(t)] for i in range(len(g)) if caps[i] == c])) for t in cls} for c in CAPS if c in caps}
    cf = {c: float(np.mean([isclosed[i] for i in range(len(g)) if caps[i] == c])) for c in CAPS if c in caps}
    ml = {c: float(np.median([lens[i] for i in range(len(g)) if caps[i] == c])) for c in CAPS if c in caps}
    closed[sid] = cf; length[sid] = ml
    print(sid[:8], "closed", {c: round(v, 2) for c, v in cf.items()}, "medlen", {c: int(v) for c, v in ml.items()},
          "| style top:", {c: max(style[sid][c], key=style[sid][c].get) for c in style[sid]})
json.dump(style, open(OUT + ".style.json", "w"))
json.dump({"closed": closed, "length": length}, open(OUT + ".len.json", "w"))

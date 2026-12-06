# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Style fingerprint from generated thinking: per-capability and pooled classifiers
trained on teacher reasoning traces; scores are mean log-prob minus the family base's.
usage: think_style2.py DATA_DIR [--chars N]"""
import json, re, sys, collections
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
sys.path.insert(0, str(Path(__file__).parent))
from scorecard import scorecard, BASES, CAPS

D = Path(sys.argv[1])
N = int(sys.argv[sys.argv.index("--chars") + 1]) if "--chars" in sys.argv else 500
CLOSE = re.compile(r"<\|inner_suffix\|>|<\|end\|>|<channel\|>|<\|channel\|>|<end_of_turn>|<\|eot_id\|>|</think>|<turn\|>")
fam = json.load(open(D / "families.json"))
family_of = {s.split("/")[-1]: f for f, i in fam.items() for s in i["students"]}
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
trows = [r for r in map(json.loads, open(D / "teacher_responses.jsonl")) if r.get("reasoning")]

def model():
    return make_pipeline(
        make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
                   TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
        LogisticRegression(C=10, max_iter=3000))

models = {"pooled": model().fit([r["reasoning"][:N] for r in trows], [r["teacher"] for r in trows])}
for c in CAPS:
    sub = [r for r in trows if r["capability"] == c]
    models[c] = model().fit([r["reasoning"][:N] for r in sub], [r["teacher"] for r in sub])

def think(raw):
    m = CLOSE.search(raw)
    return raw[: m.start()] if m else raw

gens = {}
for d in ("think_gens", "think_gens_w"):
    for f in sorted((D / d).glob("*.jsonl")) if (D / d).exists() else []:
        gens[f.stem] = [json.loads(l) for l in open(f)]
print(len(gens), "models with thinking traces; labeled:", sorted(s[:8] for s in gens if s in labels))

out = {}
for kind in ("pooled", "percap"):
    raw = {}
    for sid, g in gens.items():
        raw[sid] = {}
        for c in CAPS:
            texts = [think(r["raw"])[:N] for r in g if r["capability"] == c]
            if not texts: continue
            m = models["pooled" if kind == "pooled" else c]
            P = m.predict_log_proba(texts)
            raw[sid][c] = {t: float(P[:, i].mean()) for i, t in enumerate(m.classes_)}
    rel = {}
    for sid, sc in raw.items():
        b = BASES.get(family_of.get(sid))
        if sid == b or b not in raw: continue
        rel[sid] = {c: {t: v - raw[b][c][t] for t, v in cell.items()} for c, cell in sc.items()}
    out[kind] = rel
    json.dump(rel, open(D / f"out.style_{kind}.json", "w"))
    for view, sc in (("raw", raw), ("minus base", rel)):
        card = scorecard(sc, labels, family_of)
        print(f"{kind:7} {view:10} top1 {card['top1']}/{card['n_cells']} auc {card['auc']:.3f} missing {card['n_missing']}")
    card = scorecard(rel, labels, family_of)
    for c in card["cells"]:
        print(f"    {c['student'][:8]} {c['capability']:10} rank {c['rank']} true {','.join(c['true'])} top {c['top']}")
# all students: top teacher per capability (minus base, per-capability model)
print("\nstudent  family      " + "".join(f"{c:>22}" for c in CAPS))
for sid, sc in sorted(out["percap"].items(), key=lambda kv: (family_of[kv[0]], kv[0])):
    cells = ""
    for c in CAPS:
        o = sorted(sc[c], key=lambda t: -sc[c][t])
        cells += f"{o[0] + f' {sc[c][o[0]]:+.2f}/{sc[c][o[1]]:+.2f}':>22}"
    lab = " PUB" if sid in labels else ""
    print(f"{sid[:8]} {family_of[sid]:11}{cells}{lab}")

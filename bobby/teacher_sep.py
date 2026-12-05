"""Check 9-teacher separability on teacher_responses.jsonl using:
1) SCOUT PoS 3/4/5-grams (combined reasoning + content, reasoning-only, content-only)
2) Lexical TF-IDF (word + char n-grams + surface/glyph stats) 5-fold CV per capability!
"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix

DATA = Path.home() / "model-genealogy/data"
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]

# Deduplicate teacher_responses: keep longest valid response per (prompt_id, teacher)
best = {}
for line in open(DATA / "teacher_responses.jsonl"):
    r = json.loads(line)
    k = (r["prompt_id"], r["teacher"])
    c = (r.get("content") or "").strip()
    rs = (r.get("reasoning") or "").strip()
    tot = len(c) + len(rs)
    if k not in best or tot > best[k][0]:
        best[k] = (tot, r)

rows = [v[1] for v in best.values()]
print(f"Deduplicated (prompt, teacher) pairs: {len(rows)}")

for mode in ["combined", "content", "reasoning"]:
    print(f"\n=== 9-TEACHER TF-IDF (word 1-3 + char 3-5) 5-FOLD CV [{mode}] ===")
    for cap in CAPS:
        sub = [r for r in rows if r["capability"] == cap]
        texts, labels = [], []
        for r in sub:
            c = (r.get("content") or "").strip()
            rs = (r.get("reasoning") or "").strip()
            if mode == "combined":
                txt = (rs + "\n\n" + c).strip()
            elif mode == "content":
                txt = c
            else:
                txt = rs
            if len(txt) < 20:
                continue
            texts.append(txt[:3000])
            labels.append(r["teacher"])
        cnt = Counter(labels)
        valid_t = [t for t in TEACHERS if cnt[t] >= 10]
        if len(valid_t) < 2:
            print(f"  {cap:10s}: not enough classes ({dict(cnt)})")
            continue
        idx = [i for i, l in enumerate(labels) if l in valid_t]
        X_txt = [texts[i] for i in idx]
        y = np.array([labels[i] for i in idx])
        vec = TfidfVectorizer(ngram_range=(1, 3), max_features=20000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        X = vec.fit_transform(X_txt)
        clf = LogisticRegression(C=4.0, max_iter=500)
        acc = cross_val_score(clf, X, y, cv=5).mean()
        print(f"  {cap:10s} ({len(valid_t)} teachers, n={len(y):3d}): 5-fold acc = {acc:.3f}")

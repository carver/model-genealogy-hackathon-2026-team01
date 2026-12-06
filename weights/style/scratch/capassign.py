# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from scorecard import shift_from_base, BASES, CAPS
D = Path(sys.argv[1])
fam = json.load(open(D / "families.json"))
family_of = {s.split("/")[-1]: f for f, i in fam.items() for s in i["students"]}
labels = {s.split("/")[-1]: l for i in fam.values() for s, l in i["labels"].items() if l is not None}
shares = json.load(open(D / "out.shares.json"))
rows = lambda p: [json.loads(l) for l in open(p)]
RT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
want = sys.argv[2:] or [s for s in shares]
for sid in sorted(want, key=lambda s: (family_of[s], s)):
    f = family_of[sid]; p = D / "think_logprobs" / f"{sid}.jsonl"; b = D / "think_logprobs" / f"{BASES[f]}.jsonl"
    if not p.exists() or not b.exists(): print(sid[:8], "no logprobs"); continue
    r, rb = rows(p), rows(b)
    sh = shares[sid]["all"]
    S = [t for t in RT if sh[t] >= 0.12]
    line = f"{sid[:8]} {f:10} S=" + ",".join(f"{t}:{sh[t]:.2f}" for t in S)
    if sid in labels: line += "  TRUTH " + " ".join(f"{c[:2]}={'+'.join(labels[sid][c]) or '-'}" for c in CAPS)
    print(line)
    for m in ("think_f64", "think_mean", "content_mean"):
        d = shift_from_base(r, rb, m)
        print(f"    {m:13}" + " | ".join(f"{c[:2]} " + " ".join(f"{t[:4]}{d.get(c, {}).get(t, float('nan')):+.2f}" for t in S) for c in CAPS))

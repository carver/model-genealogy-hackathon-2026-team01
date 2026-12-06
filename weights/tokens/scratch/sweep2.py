# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json, sys
sys.argv=['x']; import importlib.util
src=open('sweep.py').read().split("print({k:")[0]
exec(src)
fam=json.load(open('families.json'))
tok={s:l for d in fam.values() for s,l in d.get('labels',{}).items() if l}
print({s[8:12]:l for s,l in tok.items()})
def scale(k, r, var=None, only=None):
    d = perfect()
    for c, cell in d[P[k]].items():
        if only and c not in only: continue
        for t in cell:
            m = tok[P[k]][c][t] * r
            cell[t] = {"mean": m} if var is None else {"mean": m, "variance": var}
    return d
def allexact():
    d=perfect()
    for s in d:
        for c,cell in d[s].items():
            for t in cell: cell[t]={"mean":tok[s][c][t]}
    return d
run("all exact means", allexact())
for k in ("d3b3", "fc7a"):
    for r in (0.2, 0.4, 0.5, 0.6, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 5.0):
        run(f"{k} mean x{r}", scale(k, r))
for v in (0.01, 1.0, 100.0, 625.0, 2500.0, 10000.0, 62500.0): run(f"d3b3 exact var {v}", scale("d3b3", 1.0, var=v))
for v in (1.0, 625.0, 2500.0, 10000.0, 62500.0, 250000.0): run(f"d3b3 x2 var {v}", scale("d3b3", 2.0, var=v))
for v in (1.0, 100.0, 625.0, 2500.0, 10000.0): run(f"fc7a x2 var {v}", scale("fc7a", 2.0, var=v))
run("d3b3 exact, reasoning only", scale("d3b3", 1.0, only=["reasoning"]))

# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json
src=open('sweep2.py').read().split('run("all exact means"')[0]
exec(src)
def allexact(var=None, mult=1.0):
    d=perfect()
    for s in d:
        for c,cell in d[s].items():
            for t in cell:
                cell[t]={"mean":tok[s][c][t]*mult} if var is None else {"mean":tok[s][c][t]*mult,"variance":var}
    return d
for v in (None, 100.0, 25.0, 4.0, 1.0, 0.01, 0.0): run(f"ALL exact var {v}", allexact(v))
for m in (1.02, 1.04, 0.96, 1.1):
    for v in (None, 1.0, 25.0, 100.0): run(f"ALL x{m} var {v}", allexact(v, m))

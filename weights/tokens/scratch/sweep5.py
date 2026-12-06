# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
src=open('sweep3.py').read().split('for v in (None, 100.0')[0]
exec(src)
def setall(fn):
    d=perfect()
    for s in d:
        for c,cell in d[s].items():
            for t in cell: cell[t]={"mean":fn(tok[s][c][t]),"variance":1.0}
    return d
# probe bucket edges: map nominal -> test value
tests={"lo-in":{50:27,96.227146:53,100:53,250:205},"lo-out":{50:23,96.227146:47,100:47,250:195},
       "hi-in":{50:47,96.227146:97,100:97,250:390},"hi-out":{50:53,96.227146:103,100:103,250:410},
       "centers":{50:37,96.227146:75,100:75,250:300}}
for n,m in tests.items(): run(n, setall(lambda v:m[v]))

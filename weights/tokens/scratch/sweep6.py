# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import copy
src=open('sweep5.py').read().split('# probe bucket edges')[0]
exec(src)
best=setall(lambda v:{50:37,96.227146:75,100:75,250:300}[v])
def mod(k,fn):
    d=copy.deepcopy(best); fn(d[P[k]]); return d
run("best", best)
run("378b FP cell same teacher (beam IF)", mod("378b", lambda s: s["IF"].__setitem__("beam",1.0)))
run("378b FN cell same teacher (-math beam)", mod("378b", lambda s: s.pop("math")))
run("378b FP new teacher+cell (ergo R)", mod("378b", lambda s: s["reasoning"].__setitem__("ergo",1.0)))
run("378b FN teacher+cell (-maverick)", mod("378b", lambda s: s["IF"].pop("maverick")))
run("378b IF maverick->llama405", mod("378b", lambda s: (s["IF"].pop("maverick"), s["IF"].__setitem__("llama405",1.0))))
run("378b ergo wrong cap+extra (IF ergo .5)", mod("378b", lambda s: s["IF"].__setitem__("ergo",0.5)))
run("d3b3 FN cell (-agentic)", mod("d3b3", lambda s: s.pop("agentic")))
run("d3b3 FP teacher+cell (ergo R)", mod("d3b3", lambda s: s["reasoning"].__setitem__("ergo",1.0)))
run("d3b3 plain 1.0 one cell", mod("d3b3", lambda s: s["agentic"].__setitem__("large",1.0)))
run("d3b3 wrong bucket (75) one cell", mod("d3b3", lambda s: s["agentic"].__setitem__("large",{"mean":75,"variance":1.0})))
run("d3b3 wrong bucket (150) one cell", mod("d3b3", lambda s: s["agentic"].__setitem__("large",{"mean":150,"variance":1.0})))
run("5ea7 plain one cell(100M)", mod("5ea7", lambda s: s["math"].__setitem__("beam",1.0)))
run("5ea7 150 one cell(100M)", mod("5ea7", lambda s: s["math"].__setitem__("beam",{"mean":150,"variance":1.0})))
run("fc7a 0.9 all cells", mod("fc7a", lambda s: [s[c].__setitem__("large",0.9) for c in s]))

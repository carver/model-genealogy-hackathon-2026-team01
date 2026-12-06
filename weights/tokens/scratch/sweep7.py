# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import copy
src=open('sweep5.py').read().split('# probe bucket edges')[0]
exec(src)
best=setall(lambda v:{50:37,96.227146:75,100:75,250:300}[v])
d=copy.deepcopy(best); s=d[P["378b"]]; s["IF"]["beam"]=0.5; s["agentic"]["beam"]=0.3
run("378b beam FP cells IF .5, agentic .3", d)
d=copy.deepcopy(best); s=d[P["378b"]]; s["IF"]["beam"]=0.5; s["agentic"]["beam"]=0.3; s["math"]["beam"]=0.4
run("378b same, and true math beam cell at .4", d)
d=copy.deepcopy(best); s=d[P["378b"]]; s["math"]["beam"]=0.4
run("378b true math beam cell at .4 only", d)

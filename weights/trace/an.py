# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json,sys,collections,statistics as S
def load(m): return {(r['prompt_id'],r['teacher']):r for r in map(json.loads,open(f'out/{m}.IF.jsonl'))}
root=load('c6777ca8'); kids={m:load(m) for m in ['5ba3ff6b','81ae97f2','378bfb1c']}
T=["large","beam","inkling","muse","ergo","nemotron","maverick","large3","llama405"]
def spans(r):
    nt,ns,nc=r['nt'],r['ns'],r['nc']
    return list(range(nt)), list(range(nt+ns,nt+ns+nc))
for m,k in kids.items():
    print('==',m,'minus c6777ca8: mean per-token gain (think | content), by teacher')
    for t in T:
        th=[];ct=[]
        for key,r in k.items():
            if key[1]!=t: continue
            p=root[key]; ti,ci=spans(r)
            d=[a-b for a,b in zip(r['lp'],p['lp'])]
            if ti: th.append(S.mean(d[i] for i in ti))
            if ci: ct.append(S.mean(d[i] for i in ci))
        print(f"  {t:9s} think {S.mean(th) if th else float('nan'):+.3f} (n={len(th)})  content {S.mean(ct) if ct else float('nan'):+.3f} (n={len(ct)})")
# position profile for ergo vs others, child 5ba3
def prof(k,t,which):
    b=collections.defaultdict(list)
    for key,r in k.items():
        if key[1]!=t: continue
        p=root[key]; ti,ci=spans(r); idx=ti if which=='think' else ci
        for n,i in enumerate(idx):
            b[min(n//16,15)].append(r['lp'][i]-p['lp'][i])
    return [round(S.mean(b[j]),2) if b[j] else None for j in range(16)]
print('== position profile (16-token buckets) think, 5ba3ff6b'); 
for t in ['ergo','beam','inkling','large','muse','nemotron']: print(f"  {t:9s}",prof(kids['5ba3ff6b'],t,'think'))
print('== position profile think, 81ae97f2')
for t in ['ergo','beam','inkling']: print(f"  {t:9s}",prof(kids['81ae97f2'],t,'think'))
print('== position profile content, 378bfb1c')
for t in ['maverick','large3','llama405']: print(f"  {t:9s}",prof(kids['378bfb1c'],t,'content'))

# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json,collections,statistics as S
def load(m): return {(r['prompt_id'],r['teacher']):r for r in map(json.loads,open(f'out/{m}.IF.jsonl'))}
root=load('c6777ca8'); A=load('5ba3ff6b'); M=load('378bfb1c')
def agg(k,t,which,n=3):
    tot=collections.Counter(); cnt=collections.Counter()
    for key,r in k.items():
        if key[1]!=t: continue
        p=root[key]; nt,ns,nc=r['nt'],r['ns'],r['nc']
        idx=range(nt) if which=='think' else range(nt+ns,nt+ns+nc)
        idx=list(idx)
        for a in range(len(idx)-n+1):
            g=''.join(r['toks'][i] for i in idx[a:a+n]); d=sum(r['lp'][i]-p['lp'][i] for i in idx[a:a+n])
            tot[g]+=d; cnt[g]+=1
    return tot,cnt
def show(k,t,which,n,top=14,minc=6):
    tot,cnt=agg(k,t,which,n)
    rows=[(tot[g],cnt[g],g) for g in tot if cnt[g]>=minc]
    rows.sort(reverse=True)
    print(f'-- {t} {which} {n}-grams: biggest total gain (nats, count, mean/occurrence)')
    for d,c,g in rows[:top]: print(f"   {d:+7.1f} {c:4d} {d/c:+.2f}  {g!r}")
show(A,'ergo','think',3); show(A,'ergo','think',1,top=14,minc=15)
show(M,'maverick','content',3,minc=5); show(M,'maverick','content',1,top=12,minc=12)
def trace(k,key,which,lo=0,hi=48):
    r=k[key];p=root[key]; nt,ns,nc=r['nt'],r['ns'],r['nc']
    idx=list(range(nt) if which=='think' else range(nt+ns,nt+ns+nc))[lo:hi]
    return ' '.join(f"{r['toks'][i].replace(chr(10),'⏎')}[{r['lp'][i]-p['lp'][i]:+.1f}]" for i in idx)
# pick the ergo prompt with median gain, and show same prompt for beam
g=sorted((S.mean(a-b for a,b in zip(r['lp'][:r['nt']],root[k]['lp'][:r['nt']])),k) for k,r in A.items() if k[1]=='ergo')
pid=g[len(g)//2][1][0]; print('PROMPT',pid, 'median ergo gain',round(g[len(g)//2][0],2))
P={p['id']:p for p in map(json.loads,open('prompts.jsonl'))} if __import__('os').path.exists('prompts.jsonl') else {}
if P: print('USER:',P[pid]['messages'][-1]['content'][:300])
print('ERGO  :',trace(A,(pid,'ergo'),'think'))
print('BEAM  :',trace(A,(pid,'beam'),'think'))
print('INKL  :',trace(A,(pid,'inkling'),'think',0,32))
g2=sorted((S.mean(a-b for a,b in zip(r['lp'],root[k]['lp'])),k) for k,r in M.items() if k[1]=='maverick')
pid2=g2[len(g2)//2][1][0]; print('PROMPT',pid2)
if P: print('USER:',P[pid2]['messages'][-1]['content'][:300])
print('MAVERICK:',trace(M,(pid2,'maverick'),'content',0,40))
print('LARGE3  :',trace(M,(pid2,'large3'),'content',0,40))
print('LLAMA405:',trace(M,(pid2,'llama405'),'content',0,40))

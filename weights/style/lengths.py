# ruff: noqa: E501, E401, E701, E702, E731, I001
import json,glob,re,statistics as st,collections,sys
CLOSE=re.compile(r"<\|inner_suffix\|>|<\|end\|>|<channel\|>|<\|eot_id\|>")
T=collections.defaultdict(dict)
for r in map(json.loads,open("teacher_responses.jsonl")):
    if r.get("reasoning"): T[(r["teacher"],r["capability"])][r["prompt_id"]]=len(r["reasoning"])
TS=["beam","inkling","ergo","large","nemotron","muse"]
shares=json.load(open("out.shares.json"))
print("median thinking chars on the same prompts; teachers first")
for f in sorted(glob.glob("think_long/*.jsonl")):
    g=[json.loads(l) for l in open(f)]; sid=f.split("/")[-1][:-6]; out=[]
    for c in ("math","reasoning"):
        rows=[r for r in g if r["capability"]==c]
        L={r["prompt_id"]:len(CLOSE.split(r["raw"])[0]) for r in rows}
        closed=sum(r["closed"] for r in rows)
        # per-prompt log-ratio to each teacher (same prompts): median |log(student/teacher)|
        d={t: st.median(abs(__import__("math").log((L[p]+1)/(T[(t,c)][p]+1))) for p in L if p in T[(t,c)]) for t in TS}
        best=sorted(d,key=d.get)[:2]
        out.append(f"{c[:4]} med {st.median(L.values()):5.0f} closed {closed:2}/{len(rows)} nearest {best[0]}:{d[best[0]]:.2f} {best[1]}:{d[best[1]]:.2f}")
    sh=shares.get(sid,{}).get("all",{}); top=max(sh,key=sh.get) if sh else "(base)"
    print(f"{sid[:8]} {' | '.join(out)} | style {top} {sh.get(top,0):.2f}")
print({t:(round(st.median(T[(t,'math')].values())),round(st.median(T[(t,'reasoning')].values()))) for t in TS})

# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import copy, json, os, sys, time, urllib.request, urllib.error
sys.path.insert(0, "method"); from local_score import load_public_truth
truth = load_public_truth("method/data/public_keys"); C = ["reasoning","math","IF","agentic"]
P = {s[8:12]: s for s in truth}
def perfect(means=()):
    d = {}
    for s, g in truth.items():
        d[s] = {c: {t: ({"mean": v} if s[8:12] in means else 1.0) for t, v in g[c].items() if v} for c in C if any(g[c].values())}
    return d
def run(note, pred):
    req = urllib.request.Request("https://llmgenealogy.com/v1/submissions?dry_run=true", data=json.dumps(pred).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "ModelGenealogyStarter/0.1.0", "Authorization": f"Bearer {os.environ['TEAM_API_KEY']}"})
    try: r = json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e: print(note, "HTTP", e.code, e.read().decode()[:200]); return
    ss = {k[8:12]: round(v, 4) for k, v in r["public_student_scores"].items()}
    json.dump({"note": note, "pred": pred, "result": r}, open("log.jsonl", "a")); open("log.jsonl", "a").write("\n")
    print(f"{note:34} pub {r['public_score']:.4f}  {ss}", flush=True); time.sleep(0.4)
def scale(k, r, var=None, only=None):
    d = perfect()
    for c, cell in d[P[k]].items():
        if only and c not in only: continue
        for t in cell:
            m = truth[P[k]][c][t] * r
            cell[t] = {"mean": m} if var is None else {"mean": m, "variance": var}
    return d
print({k: {c: {t: v for t, v in truth[P[k]][c].items() if v} for c in C} for k in ("d3b3", "fc7a")})
run("perfect plain", perfect())
run("perfect all exact means", perfect(means=set(P)))
for k in ("d3b3", "fc7a"):
    for r in (0.2, 0.4, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 5.0):
        run(f"{k} mean x{r}", scale(k, r))
run("d3b3 exact, reasoning only", scale("d3b3", 1.0, only=["reasoning"]))
run("d3b3 x2, reasoning only", scale("d3b3", 2.0, only=["reasoning"]))
for v in (1.0, 625.0, 10000.0): run(f"d3b3 exact var {v}", scale("d3b3", 1.0, var=v))
for v in (625.0, 10000.0, 62500.0): run(f"d3b3 x2 var {v}", scale("d3b3", 2.0, var=v))

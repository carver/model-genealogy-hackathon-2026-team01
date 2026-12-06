"""Build a corrected file: SPEC is group=cap[,cap]... ; add 'noIF' to drop Ergo's IF cell for that group."""
import json, sys
W = "/home/carver/code/claudedev/genealogy-team01-wt-tokbuckets/weights/tokens/"
G = {"G1": ("5ba3ff6b", "c7d39256", "536a635e"), "G2": ("e1242b3c", "db5bb7db", "fcc75b6a"),
     "G3": ("81ae97f2", "9c7723b2", "7d6c3686"), "G4": ("fa705e29",)}
out, *specs = sys.argv[1:]
d = json.load(open(W + "full_bucketC.json"))
sid = lambda p: next(s for s in d if s.split("/")[1].startswith(p))
for cap in ("reasoning", "math", "agentic"):
    d[sid("7bfc4833")][cap]["large"] = {"mean": 70.7, "variance": 1.0}
for spec in specs:
    g, caps = spec.split("=")
    for p in G[g]:
        for c in caps.split(","):
            if c == "noIF": d[sid(p)]["IF"].pop("ergo")
            elif ":" in c: cc, pr = c.split(":"); d[sid(p)][cc]["ergo"] = float(pr)
            else: d[sid(p)][c]["ergo"] = 1.0
f = open(W + out, "w"); json.dump(d, f, indent=2); f.write("\n"); f.close()
fam = json.load(open("/tmp/claude-1000/s/545736887191/scratchpad/tok/families.json"))
pubs = [s for x in fam.values() for s, l in x.get("labels", {}).items() if l is not None]
json.dump({s: d[s] for s in pubs}, open("/tmp/claude-1000/s/545736887191/scratchpad/tok/final_public.json", "w"))

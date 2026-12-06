# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json
sc = json.load(open("/home/team01/bobby/scout_all.json")); pred = json.load(open("/home/team01/bobby/full_bobby.json"))
fam = json.load(open("/home/team01/wdiff/families.json"))
bases = {"gpt_oss": "gpt-oss-20b", "llama70b": "Meta-Llama-3.1-70B-Instruct", "apertus1p5": "de732cc1b66d4e2388c9749966b3ca4f"}
for f, bid in bases.items():
    b = sc[bid]
    for s in sorted(fam[f]["students"]):
        e = sc.get(s.split("/")[-1])
        if not e:
            continue
        out = []
        for c in ("reasoning", "math", "IF", "agentic"):
            tp = e["tfidf_prob"].get(c, {}); bp = b["tfidf_prob"].get(c, {})
            top = sorted(((tp[t] - bp.get(t, 0), t) for t in tp), reverse=True)[:2]
            pr = "+".join(pred[s].get(c, {}).keys())
            out.append(c[:2] + "[" + pr + "] " + " ".join("%s%+.2f" % (t, d) for d, t in top))
        print(s.split("/")[-1][:8], " | ".join(out))

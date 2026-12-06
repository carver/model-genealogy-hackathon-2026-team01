# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Run Bobby's family solver, unchanged, on scores from another probe set."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "bobby"))
import fuse_predict as fp
w = Path.home() / "wdiff"; fam = json.load(open(w / "families.json"))
lp = fp.LogprobStore(Path(sys.argv[1])); scout = json.load(open(Path.home() / "bobby/scout_all.json"))
pub = {s: l for d in fam.values() for s, l in d.get("labels", {}).items() if l is not None}
ref = json.load(open(Path.home() / "bobby/full_bobby.json"))
for f in sys.argv[2:]:
    ex = []
    g = fp.build_family_geometry(f, fam[f], w / "samples", lp)
    P, T = fp.solve_family(g, pub, {f: g}, lp, scout, ex)
    print("\n".join(l[:230] for l in ex))
    flips = []
    for s in g["students"]:
        new = fp.format_student_pred(P[s], T[s])
        a = {(c, t) for c, x in new.items() for t, v in x.items() if isinstance(v, dict) or v >= 0.5}
        b = {(c, t) for c, x in ref[s].items() for t, v in x.items() if isinstance(v, dict) or v >= 0.5}
        if a != b: flips.append((fp.short8(s), sorted(a - b), sorted(b - a)))
    print("FLIPS vs submitted:", flips or "none")

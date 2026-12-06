# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "bobby"))
import fuse_predict as fp
d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "bobby/think_logprobs"
lp = fp.LogprobStore(d)
ids = {p.stem[:8]: "henryac/" + p.stem for p in (Path.home() / "bobby/think_logprobs").glob("*.jsonl")}
pred = json.load(open(Path.home() / "bobby/full_bobby.json"))
pairs = [("13b7febb","f1a05bbd"),("13b7febb","fc7a68f0"),("7713b7e2","13b7febb"),("bf24beec","13b7febb"),
         ("5ba3ff6b","c6777ca8"),("c7d39256","5ba3ff6b"),("536a635e","5ba3ff6b"),
         ("e1242b3c","7bb2dbb1"),("db5bb7db","e1242b3c"),("fcc75b6a","e1242b3c"),
         ("81ae97f2","c6777ca8"),("9c7723b2","81ae97f2"),("7d6c3686","81ae97f2"),("fa705e29","7bb2dbb1"),
         ("a39835e0","c6777ca8"),("038c3edb","a39835e0"),("b38a459a","7bb2dbb1"),("c65c6abf","b38a459a"),
         ("9870ba1a","378bfb1c"),("3ebcc2a7","d0f25bd6"),("5ca812ab","d0f25bd6"),
         ("c6777ca8","7bb2dbb1"),("378bfb1c","c6777ca8"),("d0f25bd6","7bb2dbb1"),
         ("f1a05bbd","d3b3835d"),("379dbc2a","d3b3835d"),("4664657d","5ea7dcfd"),
         ("d1372712","9e85d3ec"),("5ea7dcfd","d1372712"),("fb32c437","9a2b75d6"),("fe289b95","fb32c437"),
         ("7bfc4833","9bce30de"),("62760775","7bfc4833"),("f4d6b90b","62760775")]
for hi, lo in pairs:
    rows = []
    for c in fp.CAPS:
        for t in fp.TEACHERS:
            try: m, ts, win = lp.paired_excess_tstat(ids[hi], ids[lo], c, t)
            except Exception as e: continue
            p = pred[ids[hi]].get(c, {}).get(t, 0); p = 1.0 if isinstance(p, dict) else p
            q = pred[ids[lo]].get(c, {}).get(t, 0); q = 1.0 if isinstance(q, dict) else q
            rows.append((ts, m, win, c, t, p, q))
    rows.sort(reverse=True)
    print(f"{hi} - {lo}: " + "  ".join(f"{c[:4]}:{t}(t={ts:+.0f},m={m:+.2f}{'*' if p>.5 and q<.5 else ''}{'=' if p>.5 and q>.5 else ''})" for ts, m, win, c, t, p, q in rows[:6]))

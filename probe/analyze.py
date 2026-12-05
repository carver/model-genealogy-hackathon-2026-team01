"""Turn teacher-forced log-likelihoods into per-cell teacher evidence.

For student s with family base b, capability c and teacher t:
    D[s,c,t] = mean over prompts p of capability c of (lp_s(p,t) - lp_b(p,t))
where lp is the mean token log-prob of teacher t's response to p (first 256
tokens). Fine-tuning on any chat data raises every teacher's likelihood, so we
standardize D across the 9 teachers within each (s,c):
    Z[s,c,t] = (D[s,c,t] - mean_t D[s,c,.]) / std_t D[s,c,.]
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import CAPABILITIES, DATA, TEACHERS

FAMILIES = {
    "apertus8b": ("de732cc1b66d4e2388c9749966b3ca4f",
                  "9bce30de9e4545eb98eab066ff815a1e 7bfc4833f84e4fb8addb63953ddf5da2 "
                  "62760775f5be47ff9b7260a2b416f64f f4d6b90b15c848ebab809073cc85eb4b"),
    "gemma12b": ("1332faafd21c4f19a6ed208fd74dd9dd",
                 "d0f25bd646a345d3823c4b1b238c7103 378bfb1c096146f58c5224584dffc505 "
                 "7bb2dbb1e1cf4ee3b650eb6e0ea314db e1242b3c7c2848a585d7f5947df601e5 "
                 "db5bb7dbf9144034aa6372bb71245ca5 fa705e297d184c4aa4e08a8762085348 "
                 "3ebcc2a7150642e59fc8de8fb4899c5a 5ca812ab51554e51bcfcc55f2cda84fd "
                 "b38a459a64f5404f8181c2aaf07b7ae3 c65c6abfa7034bc6a3cdd54063182d64 "
                 "c6777ca8f4c040c7bf97eff9eca00686 5ba3ff6b56e74d92b45fc26ecee9eb7d "
                 "c7d39256414045558c88b4d9f58b274b 536a635ea3a345529e6851fe09a54b20 "
                 "81ae97f236224317b40b0e07a82a144c 9c7723b2e4a341e0b270f06d1644b1f0 "
                 "7d6c3686b7204532bfb44a09662816af 9870ba1ae19141fd9f5307925d661a02 "
                 "a39835e0e05b40f2bf01ce66fd574415 038c3edbd43d4ae884748f31131f0254 "
                 "fcc75b6a7add4ce382ed35ae1467726b"),
    "gptoss20b": ("gpt-oss-20b",
                  "5ea7dcfd35dc4b9d82f3d8a801486928 397bf05a05d141c2a3460640ebe2f226 "
                  "9e85d3ecceea4a52a41c4309646a33c6 d137271224964f4cacc575ed82ba82e7 "
                  "4664657db8f34f91801b8bcd2387c8b6"),
    "gemma31b": ("f1321ca9de0140ae86ae18a27c821e39",
                 "fc7a68f0c333419bad1899a077b74179 d3b3835d3dc148b9a89afae76e9b559a "
                 "13b7febb4f864556abf06fe96be0337b 7713b7e2e6234a7d82ce15a9bfdc0ebe "
                 "bf24beec054b450aace4c84258ff9c56 f1a05bbd24a94c7697cc9724f8d875de "
                 "379dbc2a7ba14981b65ff07e023add7c"),
    "llama70b": ("Meta-Llama-3.1-70B-Instruct",
                 "fe289b95ac2a4133860f62031ced63dd 9a2b75d6dcc04919a639de6852baf72b "
                 "fb32c4371e56488fae7d798ec19ab2cd"),
}
BASES = {b for b, _ in FAMILIES.values()}
FAMILY_OF = {s: (f, b) for f, (b, ms) in FAMILIES.items() for s in ms.split()}
CAP_OF = {p["id"]: p["capability"] for p in map(json.loads, open(DATA / "prompts.jsonl"))}


def load_lp(name: str, field: str = "content", key: str = "mean"):
    suffix = "" if field == "content" else ".reasoning"
    path = DATA / "logprobs" / f"{name}{suffix}.jsonl"
    if not path.exists():
        return None
    return {(r["prompt_id"], r["teacher"]): r[key] for r in map(json.loads, open(path))}


def answer_keys(cache_dir: Path) -> dict:
    out = {}
    for f in cache_dir.glob("ak_*.json"):
        a = json.load(open(f))
        out[f.stem[3:]] = {c: {t: int(v) for t, v in a["ground_truth"][c].items()}
                           for c in CAPABILITIES}
    return out


def features(student: str, ref: str, field="content", key="mean"):
    """D[c][t] (mean base-relative shift) and Z[c][t] (standardized over teachers)."""
    s, b = load_lp(student, field, key), load_lp(ref, field, key)
    if s is None or b is None:
        return None
    diffs = defaultdict(list)
    for (pid, t), v in s.items():
        if (pid, t) in b:
            diffs[(CAP_OF[pid], t)].append(v - b[(pid, t)])
    D = np.array([[np.mean(diffs[(c, t)]) if diffs[(c, t)] else np.nan for t in TEACHERS]
                  for c in CAPABILITIES])
    Z = (D - np.nanmean(D, 1, keepdims=True)) / np.nanstd(D, 1, keepdims=True)
    return D, Z


def family_features(family: str, field="content", key="mean", min_members=3):
    """Family-relative evidence R[s][c,t].

    D1 removes each student's average shift within a capability (more training
    tokens -> larger generic shift). R then subtracts the median of the other
    students in the family, cancelling the generic "any SFT makes reasoning-style
    teachers likelier" effect, and divides by a robust (MAD) scale per (c,t).
    """
    ref, members = FAMILIES[family]
    D1 = {}
    for s in members.split():
        r = features(s, ref, field, key)
        if r is not None:
            D = r[0]
            D1[s] = D - np.nanmean(D, 1, keepdims=True)
    if len(D1) < min_members:
        return {}
    stack = np.stack(list(D1.values()))  # (S, C, T)
    out = {}
    for i, s in enumerate(D1):
        others = np.delete(stack, i, 0)
        med = np.nanmedian(others, 0)
        mad = np.nanmedian(np.abs(others - med), 0) * 1.4826 + 1e-3
        out[s] = (D1[s] - med) / mad
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=str(DATA / "answer_keys"))
    ap.add_argument("--field", default="content")
    ap.add_argument("--key", default="mean")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--family-rel", action="store_true")
    args = ap.parse_args()
    keys = answer_keys(Path(args.keys))
    hdr = "".join(f"{t[:7]:>8}" for t in TEACHERS)
    fam_cache = {}
    for s, (fam, ref) in sorted(FAMILY_OF.items(), key=lambda x: (x[1][0], x[0])):
        if not args.all and s not in keys:
            continue
        r = features(s, ref, args.field, args.key)
        if r is None:
            continue
        D, Z = r
        if args.family_rel:
            if fam not in fam_cache:
                fam_cache[fam] = family_features(fam, args.field, args.key)
            if s not in fam_cache[fam]:
                continue
            Z = fam_cache[fam][s]
        print(f"\n{fam} {s[:8]} {'(public)' if s in keys else ''}   mean shift "
              f"{np.nanmean(D):+.3f}\n{'':10}{hdr}")
        for i, c in enumerate(CAPABILITIES):
            cells = ""
            for j, t in enumerate(TEACHERS):
                mark = "*" if s in keys and keys[s][c][t] else " "
                cells += f"{Z[i, j]:+7.2f}{mark}"
            print(f"{c:>10}{cells}")


if __name__ == "__main__":
    main()

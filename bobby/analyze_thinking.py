"""Analyze thinking-aware DistillDetect logprobs in ~/bobby/think_logprobs/."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

TLP = Path.home() / "bobby/think_logprobs"
HUB = Path("/var/cache/genealogy-hackathon/hub")
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
REASON_T = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
NON_REASON_T = ["maverick", "large3", "llama405"]
CAPS = ["reasoning", "math", "IF", "agentic"]

BASES = {
    "gemma12b": ("1332faafd21c4f19a6ed208fd74dd9dd", [
        "378bfb1c096146f58c5224584dffc505", "d0f25bd646a345d3823c4b1b238c7103",
        "038c3edbd43d4ae884748f31131f0254", "536a635ea3a345529e6851fe09a54b20",
        "7d6c3686b7204532bfb44a09662816af", "c6777ca8f4c040c7bf97eff9eca00686",
        "b38a459a64f5404f8181c2aaf07b7ae3", "db5bb7dbf9144034aa6372bb71245ca5",
        "7bb2dbb1e1cf4ee3b650eb6e0ea314db", "fa705e297d184c4aa4e08a8762085348",
    ]),
    "gemma31b": ("f1321ca9de0140ae86ae18a27c821e39", [
        "fc7a68f0c333419bad1899a077b74179", "d3b3835d3dc148b9a89afae76e9b559a",
        "13b7febb4f864556abf06fe96be0337b", "7713b7e2e6234a7d82ce15a9bfdc0ebe",
        "bf24beec054b450aace4c84258ff9c56", "379dbc2a7ba14981b65ff07e023add7c",
        "f1a05bbd24a94c7697cc9724f8d875de",
    ]),
    "gptoss20b": ("gpt-oss-20b", [
        "5ea7dcfd35dc4b9d82f3d8a801486928", "397bf05a05d141c2a3460640ebe2f226",
        "4664657db8f34f91801b8bcd2387c8b6", "9e85d3ecceea4a52a41c4309646a33c6",
        "d137271224964f4cacc575ed82ba82e7",
    ]),
    "apertus8b": ("de732cc1b66d4e2388c9749966b3ca4f", [
        "62760775f5be47ff9b7260a2b416f64f", "f4d6b90b15c848ebab809073cc85eb4b",
        "9bce30de9e4545eb98eab066ff815a1e", "7bfc4833f84e4fb8addb63953ddf5da2",
    ]),
}

keys = {}
for p in HUB.glob("models--henryac--*/snapshots/*/answer_key.json"):
    sid = p.parents[2].name.split("--")[-1]
    a = json.load(open(p))
    keys[sid] = {c: {t: a["token_ground_truth"][c][t] for t in TEACHERS if a["ground_truth"][c][t]} for c in CAPS}

def load_tlp(sid):
    p = TLP / f"{sid}.jsonl"
    if not p.exists():
        return None
    return {(r["prompt_id"], r["teacher"]): r for r in map(json.loads, open(p))}

def print_family(fam, metric="full_mean", subset="all"):
    base_id, sids = BASES[fam]
    base = load_tlp(base_id)
    if base is None:
        return
    tlist = REASON_T if subset == "reason" else TEACHERS
    hdr = "".join(f"{t[:7]:>8}" for t in tlist)
    avail = [s for s in sids if load_tlp(s) is not None]
    if not avail:
        return
    print(f"\n================ {fam} [{metric}, {subset}] ({len(avail)} scored) ================")
    for s in avail:
        st = load_tlp(s)
        D = np.zeros((4, len(tlist)))
        for ci, c in enumerate(CAPS):
            for ti, t in enumerate(tlist):
                vals = []
                for k, r in st.items():
                    if k[1] == t and r["capability"] == c and k in base and metric in r and metric in base[k]:
                        vals.append(r[metric] - base[k][metric])
                D[ci, ti] = np.mean(vals) if vals else np.nan
        Z = (D - np.nanmean(D, axis=1, keepdims=True)) / (np.nanstd(D, axis=1, keepdims=True) + 1e-9)
        tag = f"PUB { {c: list(d) for c,d in keys[s].items() if d} }" if s in keys else "PRIVATE"
        print(f"\n  {s[:8]} ({tag})  raw_mean={np.nanmean(D):+.3f}")
        print(f"  {'':10s}{hdr}")
        for ci, c in enumerate(CAPS):
            cells = ""
            for ti, t in enumerate(tlist):
                star = "*" if (s in keys and t in keys[s][c]) else " "
                cells += f"{Z[ci, ti]:+7.2f}{star}"
            print(f"  {c:>10s}{cells}")

if __name__ == "__main__":
    import sys
    metric = sys.argv[1] if len(sys.argv) > 1 else "full_mean"
    subset = sys.argv[2] if len(sys.argv) > 2 else "all"
    for fam in BASES:
        print_family(fam, metric, subset)

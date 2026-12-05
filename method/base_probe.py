"""Compare sampled weights of every student with its family and with public candidate bases,
using HTTP range requests only (tens of KB per tensor; nothing is downloaded in full).

For each architecture family we read the first --nbytes of a few weight matrices at three
depths from every student and candidate, then report
  * relative L2 distance ||a-b|| / ||b|| (identifies the base: a fine-tune stays within ~1%),
  * the relative delta norm of each student vs the reference base (how far training moved it),
  * cosine similarity of weight deltas (student - base) between students: students trained
    on the same data mixture move in the same direction.

    python method/base_probe.py [--families wo141,apertus,gpt_oss,gemma4_unified,gemma4]
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = {"gemma4_unified_text": "gemma4_unified", "gemma4_unified": "gemma4_unified",
        "gemma4_text": "gemma4", "gemma4": "gemma4", "gpt_oss": "gpt_oss",
        "apertus1p5_text": "apertus", None: "wo141"}
CANDIDATES = {
    "wo141": ["unsloth/Meta-Llama-3.1-70B-Instruct", "unsloth/Llama-3.3-70B-Instruct", "unsloth/Meta-Llama-3.1-70B",
              "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF"],
    "apertus": ["swiss-ai/Apertus-v1.5-8B", "swiss-ai/Apertus-v1.5-8B-base", "swiss-ai/Apertus-v1.5-8B-SFT",
                "swiss-ai/Apertus-v1.5-8B-DPO", "swiss-ai/Apertus-v1.5-8B-RL"],
    "gpt_oss": ["openai/gpt-oss-20b"],
    "gemma4_unified": [],  # the public control 1332faaf is the base
    "gemma4": [],          # the public control f1321ca9 is the base
}
PATTERNS = ["self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight", "mlp.up_proj.weight"]
DT = {"BF16": 2, "F16": 2, "F32": 4}


def get(url, rng=None, tries=7):
    hdr = {"User-Agent": "ModelGenealogyStarter/0.1.0"}
    if rng:
        hdr["Range"] = rng
    if os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 2 ** k))
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def normalize(name):
    name = re.sub(r"^(model\.)?language_model\.(model\.)?", "model.", name)
    return re.sub(r"^model\.model\.", "model.", name)


def to_f32(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, dtype={"F16": np.float16, "F32": np.float32}[dtype]).astype(np.float32)


class Repo:
    def __init__(self, repo, rev="main"):
        self.repo = repo
        self.url = f"https://huggingface.co/{repo}/resolve/{rev}/"
        self.headers = {}
        try:
            wm = json.loads(get(self.url + "model.safetensors.index.json"))["weight_map"]
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            wm = self._one_tensor_layout()
        self.files = {normalize(k): (k, v) for k, v in wm.items()}

    def header(self, fn):
        if fn not in self.headers:
            n = struct.unpack("<Q", get(self.url + fn, "bytes=0-7"))[0]
            self.headers[fn] = (n, json.loads(get(self.url + fn, f"bytes=8-{7 + n}")))
        return self.headers[fn]

    def _one_tensor_layout(self):
        """Weights-only repos: weights-00001 = embeddings, 9 tensors per layer, then norm, lm_head."""
        order = []
        for k in range(2, 11):
            fn = f"weights-{k:05d}.safetensors"
            (name,) = [x for x in self.header(fn)[1] if x != "__metadata__"]
            order.append(name.replace("model.layers.0.", ""))
        n_files = 723
        n_layers = (n_files - 3) // 9
        wm = {"model.embed_tokens.weight": "weights-00001.safetensors",
              "model.norm.weight": f"weights-{n_files - 1:05d}.safetensors",
              "lm_head.weight": f"weights-{n_files:05d}.safetensors"}
        for layer in range(n_layers):
            for j, suffix in enumerate(order):
                wm[f"model.layers.{layer}.{suffix}"] = f"weights-{2 + 9 * layer + j:05d}.safetensors"
        return wm

    def sample(self, name, nbytes):
        orig, fn = self.files[name]
        n, h = self.header(fn)
        info = h[orig]
        if info["dtype"] not in DT:
            raise KeyError(f"{self.repo}:{name} dtype {info['dtype']}")
        start = 8 + n + info["data_offsets"][0]
        want = min(nbytes // 2 * DT[info["dtype"]], info["data_offsets"][1] - info["data_offsets"][0])
        return to_f32(get(self.url + fn, f"bytes={start}-{start + want - 1}"), info["dtype"])


def pick_tensors(names, per_depth=4):
    layers = sorted({int(m.group(1)) for k in names for m in [re.search(r"\.layers\.(\d+)\.", k)] if m})
    out = []
    for frac in (0.15, 0.5, 0.85):
        L = layers[int(frac * (len(layers) - 1))]
        for p in PATTERNS[:per_depth]:
            nm = f"model.layers.{L}.{p}"
            if nm in names:
                out.append(nm)
    return out


def clusters(R, tau):
    """Single-linkage components of the ratio matrix R at threshold tau (lists of indices)."""
    n, parent = len(R), list(range(len(R)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if R[i, j] <= tau:
                parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def summarize(fam, ids, V, meta, recipe_tau):
    vec = dict(zip(ids, V.astype(np.float64)))
    members = sorted(s for s, m in meta.items() if ARCH[m["model_type"]] == fam)
    dist = {a: {b: float(np.linalg.norm(vec[a] - vec[b]) / (np.linalg.norm(vec[b]) + 1e-12)) for b in ids if b != a}
            for a in ids}
    cands = [c for c in CANDIDATES[fam] if c in vec]
    controls = [s for s in members if meta[s]["n_shards"] <= 10]
    ref = (min(cands, key=lambda c: np.median([dist[s][c] for s in members if s in vec])) if cands
           else controls[0])
    studs = [s for s in members if s in vec and s != ref and meta[s]["n_shards"] > 10]
    nb = np.linalg.norm(vec[ref])
    deltas = {s: vec[s] - vec[ref] for s in studs}
    dn = {s: float(np.linalg.norm(d) / nb) for s, d in deltas.items()}
    cos = {a: {b: float(deltas[a] @ deltas[b] / (np.linalg.norm(deltas[a]) * np.linalg.norm(deltas[b]) + 1e-30))
               for b in deltas if b != a} for a in deltas}
    # pairwise distance between students relative to their delta size: offset-free similarity
    n = len(studs)
    R = np.zeros((n, n))
    for i, a in enumerate(studs):
        for j, b in enumerate(studs):
            if i != j:
                R[i, j] = np.linalg.norm(vec[a] - vec[b]) / nb / (0.5 * (dn[a] + dn[b]))
    off = R[np.triu_indices(n, 1)] if n > 1 else np.array([1.0])
    tight_tau = min(1.6 * float(off.min()), 0.3, recipe_tau)  # replicate-level; wo141 has no replicates
    tight = [[studs[i] for i in c] for c in clusters(R, tight_tau)] if n > 1 else [[s] for s in studs]
    recipe = [[studs[i] for i in c] for c in clusters(R, recipe_tau)] if n > 1 else [[s] for s in studs]
    return {"members": members, "candidates": cands, "ref": ref, "dist": dist, "delta_norm": dn, "delta_cos": cos,
            "ratio": {a: {b: float(R[i, j]) for j, b in enumerate(studs) if j != i} for i, a in enumerate(studs)},
            "tight_tau": tight_tau, "recipe_tau": recipe_tau, "tight": tight, "recipe": recipe}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="wo141,apertus,gpt_oss,gemma4,gemma4_unified")
    ap.add_argument("--nbytes", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--recipe-tau", type=float, default=0.4)
    ap.add_argument("--from-cache", action="store_true", help="rebuild the report from data/probe/*.npz")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "base_probe.json"))
    args = ap.parse_args()
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    report = json.load(open(args.out)) if os.path.exists(args.out) else {}
    os.makedirs(os.path.join(HERE, "data", "probe"), exist_ok=True)
    for fam in args.families.split(","):
        cache = os.path.join(HERE, "data", "probe", f"{fam}.npz")
        if not args.from_cache:
            members = sorted(s for s, m in meta.items() if ARCH[m["model_type"]] == fam)
            repos = {}

            def open_repo(rid):
                try:
                    return rid, Repo(rid, meta[rid]["revision"] if rid in meta else "main")
                except Exception as e:  # gated or missing candidates are skipped
                    print("skip", rid, repr(e)[:100], flush=True)
                    return rid, None

            with cf.ThreadPoolExecutor(args.workers) as ex:
                for rid, r in ex.map(open_repo, members + CANDIDATES[fam]):
                    if r is not None:
                        repos[rid] = r
            common = set.intersection(*(set(r.files) for r in repos.values()))
            tensors = pick_tensors(common)

            def read(rid):
                try:
                    return rid, np.concatenate([repos[rid].sample(t, args.nbytes) for t in tensors])
                except Exception as e:
                    print("skip", rid, repr(e)[:100], flush=True)
                    return rid, None

            with cf.ThreadPoolExecutor(args.workers) as ex:
                vec = {rid: v for rid, v in ex.map(read, list(repos)) if v is not None}
            np.savez_compressed(cache, ids=np.array(list(vec)), values=np.stack(list(vec.values())),
                                tensors=np.array(tensors))
        z = np.load(cache)
        r = summarize(fam, [str(x) for x in z["ids"]], z["values"], meta, args.recipe_tau)
        r["tensors"] = [str(t) for t in z["tensors"]]
        report[fam] = r
        print(f"\n== {fam}: ref {r['ref']}, {len(r['tensors'])} tensors; tight tau {r['tight_tau']:.3f}")
        for c in r["candidates"]:
            print(f"   distance to {c}: median {np.median([r['dist'][s][c] for s in r['delta_norm']]):.5f}")
        lab = lambda x: x[8:16] + ("*" if meta[x]["split"] == "public" else "")
        for g in r["recipe"]:
            subs = [t for t in r["tight"] if t[0] in g]
            print("   recipe: " + " | ".join(" ".join(f"{lab(x)}({r['delta_norm'][x]:.4f})" for x in t) for t in subs))
        json.dump(report, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

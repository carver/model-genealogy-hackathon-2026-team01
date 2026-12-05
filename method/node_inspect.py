"""Inventory the assigned node: GPUs, HF cache, which pinned checkpoints are local,
and the tensor layout of weights-only checkpoints (to identify their architecture).

    uv run --locked python method/node_inspect.py [--wo-shards 3]
"""

import argparse
import json
import os
import re
import subprocess
from collections import Counter

from huggingface_hub import constants

HERE = os.path.dirname(os.path.abspath(__file__))


def gpus():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()
    except Exception as e:
        return [f"nvidia-smi failed: {e!r}"]


def snapshot_dir(repo, revision):
    from hub import local_path

    return local_path(repo, revision)  # also accepts the shared cache's verified `main` snapshots


def layout(paths, max_keys=None):
    from safetensors import safe_open

    shapes, dtypes = {}, Counter()
    for p in paths:
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                shapes[k] = tuple(sl.get_shape())
                dtypes[str(sl.get_dtype())] += 1
    return shapes, dtypes


def summarize_arch(shapes):
    layer_ids = {int(m.group(1)) for k in shapes for m in [re.search(r"layers\.(\d+)\.", k)] if m}
    generic = Counter(re.sub(r"\.\d+\.", ".N.", k) for k in shapes)
    emb = {k: v for k, v in shapes.items() if "embed" in k or "lm_head" in k or "wte" in k}
    return {"n_layers_seen": len(layer_ids), "max_layer": max(layer_ids) if layer_ids else None,
            "embeddings": emb, "param_patterns": dict(generic.most_common(40))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wo-shards", type=int, default=4, help="weights-only shards to read per model (0 = all)")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    print("HF_HUB_CACHE:", constants.HF_HUB_CACHE, "| HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))
    print("GPUs:", *gpus(), sep="\n  ")
    report = {"gpus": gpus(), "hf_cache": constants.HF_HUB_CACHE, "students": {}}
    missing = []
    for sid, m in sorted(meta.items(), key=lambda kv: (kv[1]["split"], kv[1]["family"])):
        snap = snapshot_dir(sid, m["revision"])
        files = sorted(os.listdir(snap)) if snap else []
        n_st = sum(f.endswith(".safetensors") for f in files)
        ok = snap is not None and n_st == m["n_shards"]
        report["students"][sid] = {"local": ok, "snapshot": snap, "n_safetensors": n_st}
        if not ok:
            missing.append(sid)
        print(f"{m['split']:7} {m['family']:8} {sid}  local={ok} shards {n_st}/{m['n_shards']}")
    print(f"{len(missing)} checkpoints not fully cached:", missing)
    for sid, m in meta.items():
        if not m["weights_only"]:
            continue
        snap = report["students"][sid]["snapshot"]
        if not snap:
            continue
        shards = sorted(f for f in os.listdir(snap) if f.endswith(".safetensors"))
        if args.wo_shards:
            shards = shards[: args.wo_shards] + shards[-1:]
        shapes, dtypes = layout([os.path.join(snap, f) for f in shards])
        arch = summarize_arch(shapes)
        report["students"][sid]["layout"] = {"dtypes": dict(dtypes), **arch,
                                             "sample": dict(list(shapes.items())[:30])}
        print(f"\n== weights-only {sid}: {len(shapes)} tensors in {len(shards)} shards, dtypes {dict(dtypes)}")
        print(json.dumps(arch, indent=1, default=str)[:4000])
    out = os.path.join(HERE, "data", "node_inventory.json")
    json.dump(report, open(out, "w"), indent=1, default=str)
    print("wrote", out)


if __name__ == "__main__":
    main()

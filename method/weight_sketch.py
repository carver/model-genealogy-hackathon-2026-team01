"""Random-coordinate sketches of checkpoint weights (no inference, works for weights-only models).

For every 2-D weight matrix inside a transformer layer we read K entries at
pseudo-random coordinates that depend only on the (normalized) tensor name and
shape. Two checkpoints of the same architecture therefore share coordinates, so
`sketch(student) - sketch(reference)` is an unbiased sample of the fine-tuning
delta. Cosine similarity of delta sketches approximates similarity of full
deltas; the norm tracks how far training moved the weights.

    uv run --locked python method/weight_sketch.py --out method/data/sketch [--k 4096] [--ids a,b]
"""

import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from hub import local_path
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = re.compile(r"(embed|lm_head|norm|vision|audio|multi_modal|mm_|rotary|router\.bias)", re.I)


def normalize(name):
    name = re.sub(r"^(model\.)?language_model\.(model\.)?", "model.", name)
    name = re.sub(r"^model\.model\.", "model.", name)
    return name


def tensor_files(snap):
    idx = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        return {k: os.path.join(snap, v) for k, v in wm.items()}
    out = {}
    for fn in sorted(os.listdir(snap)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(snap, fn), framework="pt") as f:
                for k in f.keys():
                    out[k] = os.path.join(snap, fn)
    return out


def coords(name, shape, k):
    n = int(np.prod(shape))
    seed = int.from_bytes(hashlib.sha256(f"{name}|{tuple(shape)}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(k, n), replace=False))


def sketch_model(repo, revision, k, device):
    snap = local_path(repo, revision)
    if snap is None:
        raise FileNotFoundError(f"{repo}@{revision} is not available locally")
    files = tensor_files(snap)
    by_file = {}
    for name, path in files.items():
        if ".layers." in name and not SKIP.search(name):
            by_file.setdefault(path, []).append(name)
    names, values, norms, shapes = [], [], [], []
    for path, keys in sorted(by_file.items()):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in sorted(keys):
                sl = f.get_slice(key)
                shape = tuple(sl.get_shape())
                if len(shape) < 2:
                    continue
                t = f.get_tensor(key)
                if t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    continue  # quantized blocks: skip
                nm = normalize(key)
                idx = torch.from_numpy(coords(nm, shape, k))
                flat = t.reshape(-1)
                values.append(flat[idx].float().numpy())
                norms.append(float(t.float().norm()) if device == "cpu" else float(t.to(device).float().norm()))
                names.append(nm)
                shapes.append(shape)
    order = np.argsort(names)
    return ([names[i] for i in order], [values[i] for i in order], [norms[i] for i in order],
            [shapes[i] for i in order])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "sketch"))
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    ids = args.ids.split(",") if args.ids else sorted(meta, key=lambda s: meta[s]["size_gb"])
    os.makedirs(args.out, exist_ok=True)
    for sid in ids:
        sid, _, rev_arg = sid.partition("@")
        out = os.path.join(args.out, sid.replace("/", "__") + ".npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        rev = meta[sid]["revision"] if sid in meta else (rev_arg or None)
        try:
            names, vals, norms, shapes = sketch_model(sid, rev, args.k, args.device)
        except Exception as e:
            print(f"FAILED {sid}: {e!r}", flush=True)
            continue
        np.savez_compressed(out, names=np.array(names), values=np.concatenate(vals),
                            lengths=np.array([len(v) for v in vals]), norms=np.array(norms),
                            shapes=np.array([str(s) for s in shapes]))
        print(f"{sid}: {len(names)} tensors in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

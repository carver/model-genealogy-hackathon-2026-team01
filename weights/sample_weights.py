"""Sample a fixed random subset of each student's weights for delta fingerprinting.

For every tensor with at least 4096 elements, draws K entries at indices seeded by
the tensor's canonical name (prefixes stripped), so every model in a family is
sampled at the same positions. Writes <out>/<id>.npz with one float32 array per
tensor name. Reads safetensors directly (mmap); no model class needed.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

K = 20000


def canon(name: str) -> str:
    for p in ("model.language_model.", "language_model.model.", "model."):
        if name.startswith(p):
            return name[len(p) :]
    return name


def snapshot(hub: Path, sid: str) -> Path:
    snaps = hub / f"models--{sid.replace('/', '--')}" / "snapshots"
    found = sorted(p for p in snaps.glob("*") if any(p.glob("*.safetensors")))
    return found[-1]


def main() -> None:
    hub, out, sid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    dest = out / f"{sid.split('/')[-1]}.npz"
    if dest.exists():
        return
    snap = snapshot(hub, sid)
    by_file: dict[str, list[str]] = {}
    index = snap / "model.safetensors.index.json"
    if index.exists():
        for name, f in json.load(open(index))["weight_map"].items():
            by_file.setdefault(f, []).append(name)
    else:  # weights-only checkpoints ship no index
        for f in sorted(snap.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as st:
                by_file[f.name] = list(st.keys())
    res: dict[str, np.ndarray] = {}
    for f, names in by_file.items():
        with safe_open(str(snap / f), framework="pt") as st:
            for name in names:
                t = st.get_tensor(name)
                n = t.numel()
                if n < 4096:
                    continue
                c = canon(name)
                seed = int(hashlib.sha256(c.encode()).hexdigest()[:8], 16)
                idx = np.random.default_rng(seed).integers(0, n, size=min(K, n))
                flat = t.reshape(-1)
                if flat.dtype in (torch.uint8, torch.int8):
                    vals = flat[torch.from_numpy(idx)].to(torch.float32)
                else:
                    vals = flat[torch.from_numpy(idx)].float()
                res[c] = vals.numpy()
                res[c + "::shape"] = np.array(t.shape)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(str(dest) + ".tmp.npz", allow_pickle=False, **res)
    Path(str(dest) + ".tmp.npz").rename(dest)
    print(sid, len(res) // 2, "tensors", flush=True)


if __name__ == "__main__":
    main()

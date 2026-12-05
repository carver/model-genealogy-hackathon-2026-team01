"""Score every loadable student (plus family bases) across all local GPUs.

Spreads models over one worker process per GPU, public students and base models
first, and logs to data/logs/gpu<k>.log. Re-running skips finished models.
    uv run --locked python probe/run_all.py [--gpus 8] [-- extra score_students args]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from genealogy.models import CHALLENGE_PUBLIC_MODELS, CHALLENGE_STUDENT_MODELS  # noqa: E402

BIG = {  # ~31B Gemma family (61 GB bf16): give these smaller batches
    "henryac/f1321ca9de0140ae86ae18a27c821e39", "henryac/fc7a68f0c333419bad1899a077b74179",
    "henryac/d3b3835d3dc148b9a89afae76e9b559a", "henryac/13b7febb4f864556abf06fe96be0337b",
    "henryac/7713b7e2e6234a7d82ce15a9bfdc0ebe", "henryac/bf24beec054b450aace4c84258ff9c56",
    "henryac/f1a05bbd24a94c7697cc9724f8d875de", "henryac/379dbc2a7ba14981b65ff07e023add7c",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--big-gpus", type=int, default=2)
    ap.add_argument("extra", nargs="*")
    args = ap.parse_args()

    public = {m.id for m in CHALLENGE_PUBLIC_MODELS}
    models = [m.id for m in CHALLENGE_STUDENT_MODELS.values() if not m.weights_only]
    models.append("openai/gpt-oss-20b")
    models.sort(key=lambda m: (m not in public and m != "openai/gpt-oss-20b", m))
    big = [m for m in models if m in BIG]
    small = [m for m in models if m not in BIG]

    n_small = args.gpus - args.big_gpus
    queues = [[] for _ in range(args.gpus)]
    for i, m in enumerate(small):
        queues[i % n_small].append(m)
    for i, m in enumerate(big):
        queues[n_small + i % args.big_gpus].append(m)

    logdir = ROOT / "data" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    procs = []
    for g, q in enumerate(queues):
        if not q:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        bt = ["--batch-tokens", "8192"] if g >= n_small else []
        cmd = [sys.executable, str(ROOT / "probe" / "score_students.py"), *q, *bt, *args.extra]
        log = open(logdir / f"gpu{g}.log", "a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"gpu{g}: {len(q)} models", flush=True)
    for p in procs:
        p.wait()
    print("all done", flush=True)


if __name__ == "__main__":
    main()

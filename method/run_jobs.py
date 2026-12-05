"""Run one per-model job for every student across the node's GPUs (simple queue).

Each model gets ceil(1.35 * checkpoint_GB / GPU_GB) GPUs; jobs whose output already
exists are skipped, so the launcher can be re-run after interruptions.

    uv run --locked python method/run_jobs.py nll   [--only public] [--extra "--variant content"]
    uv run --locked python method/run_jobs.py identity
    uv run --locked python method/run_jobs.py nll --models openai/gpt-oss-20b,unsloth/Meta-Llama-3.1-70B-Instruct
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TASKS = {
    # task: (script, output dir, extra fixed args)
    "nll": ("score_nll.py", "data/nll", ["--prompts", f"{HERE}/data/prompts.jsonl",
                                          "--responses", f"{HERE}/data/teacher_responses"]),
    "identity": ("probe_identity.py", "data/identity", []),
}
EXTRA_MODELS = {  # references that are not challenge students: repo -> (revision, size_gb)
    "openai/gpt-oss-20b": (None, 42.0),                    # gpt_oss base (base_probe.py)
    "unsloth/Meta-Llama-3.1-70B-Instruct": (None, 141.1),  # wo141 base (base_probe.py)
}


def gpu_list():
    """[(index, total GB, used GB)] from nvidia-smi."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return [(int(a), float(b) / 1024, float(c) / 1024) for a, b, c in (l.split(",") for l in out)]


def busy_gpus(max_used_gb):
    """GPUs whose memory is already in use (e.g. by another user's process on a shared node)."""
    return {g[0] for g in gpu_list() if g[2] > max_used_gb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--only", choices=["public", "private", "needed"], default=None,
                    help="needed = public students, base references, and private students without a "
                         "labelled weight-space neighbour (see base_probe.py / analyze.py)")
    ap.add_argument("--models", default=None, help="comma-separated model ids (default: all non-weights-only)")
    ap.add_argument("--extra", default="", help="extra args passed to the task script")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices to use")
    ap.add_argument("--max-used-gb", type=float, default=2.0,
                    help="never start a job on a GPU that already has more than this much memory in use")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    if args.models:
        ids = args.models.split(",")
    else:
        if args.only == "needed":
            from analyze import probe_groups

            tight, recipe = probe_groups(os.path.join(HERE, "data", "base_probe.json"), meta)
            labelled = lambda s: any(meta[p]["split"] == "public" and p != s
                                     for p in tight.get(s, []) + recipe.get(s, []))
            ids = [s for s, m in meta.items() if m["split"] == "public" or not labelled(s)] + list(EXTRA_MODELS)
        else:
            ids = [s for s, m in meta.items() if not args.only or m["split"] == args.only]
        # public first (they calibrate everything), then small checkpoints first
        size = lambda s: meta[s]["size_gb"] if s in meta else EXTRA_MODELS[s][1]
        ids.sort(key=lambda s: (s in meta and meta[s]["split"] != "public", size(s)))
    script, outdir, fixed = TASKS[args.task]
    outdir = os.path.join(HERE, outdir + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(outdir, exist_ok=True)
    logdir = os.path.join(outdir, "logs")
    os.makedirs(logdir, exist_ok=True)

    gpus = gpu_list()
    if args.gpus:
        keep = {int(x) for x in args.gpus.split(",")}
        gpus = [g for g in gpus if g[0] in keep]
    gpu_gb = min(g[1] for g in gpus)
    free = [g[0] for g in gpus]
    busy = busy_gpus(args.max_used_gb) & set(free)
    if busy:
        print(f"GPUs {sorted(busy)} are in use by other processes; jobs will wait for them", flush=True)
    jobs = []
    for mid in ids:
        rev, size = (meta[mid]["revision"], meta[mid]["size_gb"]) if mid in meta else EXTRA_MODELS.get(mid, (None, 40.0))
        out = os.path.join(outdir, mid.replace("/", "__") + ".jsonl")
        if os.path.exists(out):
            continue
        need = max(1, math.ceil(1.35 * size / gpu_gb))
        model_arg = mid
        if mid in meta and meta[mid]["weights_only"]:  # local dir built by wo_prepare.py
            model_arg, rev = os.path.join(HERE, "data", "wo_models", mid.split("/")[1]), None
            if not os.path.isdir(model_arg):
                print(f"skip {mid}: run wo_prepare.py first", flush=True)
                continue
        cmd = [sys.executable, os.path.join(HERE, script), "--model", model_arg, "--out", out, *fixed]
        if rev:
            cmd += ["--revision", rev]
        cmd += args.extra.split()
        jobs.append((mid, need, cmd))
    print(f"{len(jobs)} jobs on GPUs {free} ({gpu_gb:.0f} GB each)", flush=True)
    running = []
    while jobs or running:
        for r in list(running):
            if r["p"].poll() is not None:
                running.remove(r)
                free += r["gpus"]
                print(f"[{time.strftime('%H:%M:%S')}] done {r['mid']} rc={r['p'].returncode} "
                      f"in {time.time()-r['t']:.0f}s", flush=True)
        for j in list(jobs):
            mid, need, cmd = j
            if need <= len(free):
                now_busy = busy_gpus(args.max_used_gb)
                avail = [g for g in free if g not in now_busy]
            else:
                avail = []
            if need <= len(avail):  # re-checked before every launch: other users may grab GPUs meanwhile
                use = avail[:need]
                free = [g for g in free if g not in use]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, use)))
                log = open(os.path.join(logdir, mid.replace("/", "__") + ".log"), "w")
                p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                running.append({"mid": mid, "p": p, "gpus": use, "t": time.time()})
                jobs.remove(j)
                print(f"[{time.strftime('%H:%M:%S')}] start {mid} on GPUs {use}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()

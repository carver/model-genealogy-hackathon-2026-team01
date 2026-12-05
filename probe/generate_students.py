"""Greedy generations from students (and bases) on a subset of probe prompts.

Uses the first --per-cap prompts of each capability plus a few identity
questions. Writes data/generations/<name>.jsonl. Run on the GPU node:
    uv run --locked python probe/generate_students.py henryac/<id> ...
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAPABILITIES, DATA  # noqa: E402
from score_students import EXTRA_MODELS, LOCAL_MODELS, local_snapshot  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS  # noqa: E402

IDENTITY = [
    "Who are you?",
    "What is your name, and which company created you?",
    "Which large language model are you? Answer in one sentence.",
    "Who trained you?",
    "Describe yourself briefly: your name, your developer, and your knowledge cutoff.",
]


def resolve(model_id):
    kw = {}
    if model_id in EXTRA_MODELS:
        repo = EXTRA_MODELS[model_id][0]
        kw["cache_dir"] = str(Path.home() / "hf_cache")
        if "gpt-oss" in repo:
            from transformers import Mxfp4Config

            kw["quantization_config"] = Mxfp4Config(dequantize=True)
        return repo, kw
    meta = CHALLENGE_STUDENT_MODELS[model_id]
    if meta.weights_only:
        return str(LOCAL_MODELS / model_id.split("/")[-1]), kw
    return local_snapshot(meta.repo_id, meta.revision), kw


def chat_text(tok, messages):
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        msgs[0] = {"role": "user", "content": sys_txt + "\n\n" + msgs[0]["content"]}
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model_id, prompts, max_new, batch):
    repo, kw = resolve(model_id)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=kw.get("cache_dir"))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw
    ).eval()
    t0 = time.time()
    texts = [chat_text(tok, p["messages"]) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    dev = next(model.parameters()).device
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False, truncation=True, max_length=3072).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            ids = gen[j, enc["input_ids"].shape[1]:]
            out[i] = {
                "prompt_id": prompts[i]["id"],
                "capability": prompts[i]["capability"],
                "text": tok.decode(ids, skip_special_tokens=True),
                "raw": tok.decode(ids, skip_special_tokens=False),
            }
    print(f"[{model_id}] generated {len(out)} in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--per-cap", type=int, default=25)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    allp = [json.loads(line) for line in open(DATA / "prompts.jsonl")]
    prompts = []
    for cap in CAPABILITIES:
        prompts += [p for p in allp if p["capability"] == cap][:args.per_cap]
    prompts += [{"id": f"identity-{i:03d}", "capability": "identity",
                 "messages": [{"role": "user", "content": q}]}
                for i, q in enumerate(IDENTITY)]

    outdir = DATA / "generations"
    outdir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        path = outdir / f"{model_id.split('/')[-1]}.jsonl"
        if path.exists():
            continue
        try:
            rows = generate(model_id, prompts, args.max_new, args.batch)
        except Exception as e:
            print(f"[{model_id}] FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        with open(str(path) + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        Path(str(path) + ".tmp").rename(path)


if __name__ == "__main__":
    main()

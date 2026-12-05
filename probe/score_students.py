"""Teacher-forced log-likelihood of each teacher's responses under a student.

For every (prompt, teacher) pair in data/teacher_responses.jsonl, renders
prompt + teacher response with the student's chat template and records the
summed and mean log-probability of the first --max-resp response tokens.
A student fine-tuned on a teacher's outputs should assign that teacher's
responses higher likelihood than its base model does.

Run on the GPU node inside the starter's locked env:
    uv run --locked python probe/score_students.py henryac/<id> [more ids...]
Writes data/logprobs/<id>.jsonl (one line per pair).
"""

import argparse
import json

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS  # noqa: E402

EXTRA_MODELS = {
    # public base for the GPT-OSS family (not part of the challenge roster)
    "openai/gpt-oss-20b": ("openai/gpt-oss-20b", None),
    # the three weights-only students are fine-tunes of Llama 3.1 70B Instruct
    # (final and mid-layer norms match it exactly); ungated mirror of that base
    "unsloth/Meta-Llama-3.1-70B-Instruct": ("unsloth/Meta-Llama-3.1-70B-Instruct", None),
}
# weights-only students: directory with symlinked weights, a generated
# model.safetensors.index.json, and the base's config/tokenizer files
LOCAL_MODELS = Path.home() / "local_models"


def local_snapshot(repo_id: str, revision: str) -> str:
    """Path of the node's pre-downloaded snapshot (the shared cache is read-only).

    The cache may hold the commit after the pinned one, which only republished
    answer_key.json; weights and tokenizer files are unchanged."""
    import os

    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snaps = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if (snaps / revision).is_dir():
        return str(snaps / revision)
    found = sorted(p for p in snaps.glob("*") if (p / "config.json").exists())
    if len(found) == 1:
        print(f"[{repo_id}] pinned {revision[:8]} not cached; using {found[0].name[:8]}",
              flush=True)
        return str(found[0])
    raise FileNotFoundError(f"no unique cached snapshot for {repo_id} in {snaps}")


def render(tok, messages, response):
    """Return (prompt_ids, full_ids) for the conversation, merging system turns
    into the first user turn if the template rejects the system role."""

    def apply(msgs, gen):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)

    msgs = list(messages)
    try:
        prompt_text = apply(msgs, True)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        msgs = [m for m in msgs if m["role"] != "system"]
        msgs[0] = {"role": "user", "content": sys_txt + "\n\n" + msgs[0]["content"]}
        prompt_text = apply(msgs, True)
    full_text = apply(msgs + [{"role": "assistant", "content": response}], False)
    if not full_text.startswith(prompt_text):
        # some templates rewrite the generation header; fall back to concatenation
        full_text = prompt_text + response
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    f_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    return p_ids, f_ids


@torch.no_grad()
def score_model(model_id, pairs, max_resp, max_prompt, batch_tokens, field):
    kw = {}
    if model_id in EXTRA_MODELS:
        repo, rev = EXTRA_MODELS[model_id]
        kw["cache_dir"] = str(Path.home() / "hf_cache")  # shared cache is read-only
        if "gpt-oss" in repo:  # MXFP4 checkpoint: dequantize to bf16, no hub kernels
            from transformers import Mxfp4Config

            kw["quantization_config"] = Mxfp4Config(dequantize=True)
    elif CHALLENGE_STUDENT_MODELS[model_id].weights_only:
        repo, rev = str(LOCAL_MODELS / model_id.split("/")[-1]), None
    else:
        meta = CHALLENGE_STUDENT_MODELS[model_id]
        repo, rev = local_snapshot(meta.repo_id, meta.revision), None
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, cache_dir=kw.get("cache_dir"))
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=rev, dtype=torch.bfloat16, device_map="auto", use_kernels=False,
        **kw,
    )
    model.eval()
    print(f"[{model_id}] loaded in {time.time() - t0:.0f}s", flush=True)

    items = []
    for pr, resp in pairs:
        text = resp.get(field)
        if not text:
            continue
        p_ids, f_ids = render(tok, pr["messages"], text)
        r_ids = f_ids[len(p_ids):][:max_resp]
        p_ids = p_ids[-max_prompt:]
        if len(r_ids) < 2:
            continue
        items.append((resp, p_ids, r_ids))
    items.sort(key=lambda x: len(x[1]) + len(x[2]))

    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = []
    i = 0
    t0 = time.time()
    while i < len(items):
        # greedy packing: padded size = count * longest (items are sorted ascending)
        bs = 1
        while (i + bs < len(items)
               and (bs + 1) * (len(items[i + bs][1]) + len(items[i + bs][2])) <= batch_tokens):
            bs += 1
        batch = items[i:i + bs]
        L = max(len(p) + len(r) for _, p, r in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for j, (_, p, r) in enumerate(batch):
            seq = p + r
            ids[j, :len(seq)] = torch.tensor(seq)
            att[j, :len(seq)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev),
                       use_cache=False).logits
        for j, (resp, p, r) in enumerate(batch):
            # log-softmax only over this example's response positions (vocab is ~262k)
            s, e = len(p) - 1, len(p) + len(r) - 1
            lsm = torch.log_softmax(logits[j, s:e].float(), -1)
            tgt = torch.tensor(r, device=lsm.device)
            lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
            out.append({
                "prompt_id": resp["prompt_id"],
                "capability": resp["capability"],
                "teacher": resp["teacher"],
                "field": field,
                "n": int(lp.numel()),
                "sum": float(lp.sum()),
                "mean": float(lp.mean()),
                "first64": float(lp[:64].mean()),
            })
        i += len(batch)
        del logits, lsm
    print(f"[{model_id}] scored {len(out)} pairs in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--max-resp", type=int, default=256)
    ap.add_argument("--max-prompt", type=int, default=1536)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--field", default="content", choices=["content", "reasoning"])
    ap.add_argument("--limit-per-cap", type=int, default=0,
                    help="use only the first N prompts per capability (0 = all)")
    args = ap.parse_args()

    prompts = {p["id"]: p for p in map(json.loads, open(DATA / "prompts.jsonl"))}
    if args.limit_per_cap:
        keep = set()
        for cap in ("reasoning", "math", "IF", "agentic"):
            keep |= set(sorted(k for k, p in prompts.items()
                               if p["capability"] == cap)[:args.limit_per_cap])
        prompts = {k: v for k, v in prompts.items() if k in keep}
    responses = [json.loads(line) for line in open(DATA / "teacher_responses.jsonl")]
    best = {}
    for r in responses:  # keep the latest record with content per pair
        if r.get(args.field) and r["prompt_id"] in prompts:
            best[(r["prompt_id"], r["teacher"])] = r
    pairs = [(prompts[k[0]], r) for k, r in sorted(best.items())]
    print(f"{len(pairs)} pairs", flush=True)

    outdir = DATA / "logprobs"
    outdir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        name = model_id.split("/")[-1] + ("" if args.field == "content" else ".reasoning")
        path = outdir / f"{name}.jsonl"
        if path.exists():
            print(f"[{model_id}] exists, skipping", flush=True)
            continue
        try:
            rows = score_model(model_id, pairs, args.max_resp, args.max_prompt,
                               args.batch_tokens, args.field)
        except Exception as e:  # keep going with the other students
            print(f"[{model_id}] FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        with open(str(path) + ".tmp", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        Path(str(path) + ".tmp").rename(path)


if __name__ == "__main__":
    main()

"""Per-token NLL of every teacher response under one model (student or reference).

For each probe prompt and each candidate teacher's response, render the
conversation with the scored model's own chat template and sum the negative
log-likelihood of the response tokens only.

    uv run --locked python method/score_nll.py --model henryac/<id> --revision <sha> \
        --prompts method/data/prompts.jsonl --responses method/data/teacher_responses \
        --out method/data/nll/<id>.jsonl [--variant content|thinking]
"""

import argparse
import json
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(repo, revision, dtype=torch.bfloat16):
    """Load for inference and refuse silently re-initialised weights (missing keys).

    Tries the causal-LM class, then the same with base-packaged names mapped
    (model.language_model.* -> model.*, e.g. the apertus control), then the multimodal class."""
    from transformers import AutoModelForImageTextToText

    attempts = [(AutoModelForCausalLM, {}),
                (AutoModelForCausalLM, {"key_mapping": {r"^model\.language_model\.": "model."}}),
                (AutoModelForImageTextToText, {})]
    from hub import LOAD_KW, resolve

    src, rev = resolve(repo, revision)
    errors = []
    for cls, extra in attempts:
        try:
            model, info = cls.from_pretrained(src, revision=rev, dtype=dtype, device_map="auto",
                                              output_loading_info=True, **LOAD_KW, **extra)
        except Exception as e:
            errors.append(f"{cls.__name__}{extra}: {e!r}"[:300])
            continue
        missing = [k for k in info.get("missing_keys", []) if "inv_freq" not in k]
        if missing:
            errors.append(f"{cls.__name__}{extra}: {len(missing)} missing keys, e.g. {sorted(missing)[:3]}")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        print(f"loaded {repo} from {src} with {cls.__name__} {extra or ''}", flush=True)
        model.eval()
        return model
    raise RuntimeError(f"could not load {repo} without missing weights:\n  " + "\n  ".join(errors))


def render(tok, item, content, thinking=None):
    """Return (text, char_start, char_end) of the scored span inside the rendered chat."""
    msgs = []
    if item.get("system"):
        msgs.append({"role": "system", "content": item["system"]})
    msgs.append({"role": "user", "content": item["prompt"]})
    content = content.strip()
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    asst = {"role": "assistant", "content": content}
    if thinking:
        asst["reasoning_content"] = thinking.strip()
        asst["thinking"] = thinking.strip()
    try:
        full = tok.apply_chat_template(msgs + [asst], tokenize=False)
    except Exception:
        full = None
    if thinking:
        # Score reasoning + answer: span from the start of the assistant turn.
        if full and full.startswith(prefix.rstrip()[: len(prefix) // 2]):
            i = full.find(thinking.strip()[:200])
            j = full.rfind(content)
            if i >= 0 and j >= 0:
                return full, i, j + len(content)
        return None
    if full and full.startswith(prefix) and full.rfind(content) >= len(prefix):
        j = full.rfind(content)
        return full, j, j + len(content)
    # Templates whose history rendering differs from the generation prompt
    # (e.g. an empty thought channel): append the answer to the prompt.
    text = prefix + content
    return text, len(prefix), len(text)


@torch.inference_mode()
def score_batch(model, batch, pad_id):
    maxlen = max(len(x["ids"]) for x in batch)
    ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, : len(x["ids"])] = torch.tensor(x["ids"])
        att[i, : len(x["ids"])] = 1
    dev = model.get_input_embeddings().weight.device
    ids, att = ids.to(dev), att.to(dev)
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    out = []
    for i, x in enumerate(batch):
        a, b = x["span"]  # token positions [a, b) are scored; predicted from a-1..b-2
        lg = logits[i, a - 1 : b - 1].float()
        tgt = ids[i, a:b].to(lg.device)
        lp = torch.log_softmax(lg, dim=-1).gather(-1, tgt[:, None])[:, 0]
        out.append((float(-lp.sum()), int(b - a), float(-lp.mean()) if b > a else math.nan,
                    [round(float(v), 3) for v in (-lp).tolist()] if x.get("keep_tokens") else None))
    del logits
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="content", choices=["content", "thinking"])
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--max-resp-tokens", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--teachers", default=None)
    args = ap.parse_args()

    items = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    resps = []
    for fn in sorted(os.listdir(args.responses)):
        if not fn.endswith(".jsonl"):
            continue
        t = fn[:-6]
        if args.teachers and t not in args.teachers.split(","):
            continue
        for line in open(os.path.join(args.responses, fn)):
            r = json.loads(line)
            if r["id"] in items and r.get("content", "").strip():
                resps.append(r)
    t0 = time.time()
    from hub import resolve

    src, rev = resolve(args.model, args.revision)
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    seqs = []
    for r in resps:
        thinking = r.get("reasoning") if args.variant == "thinking" else None
        if args.variant == "thinking" and not (thinking or "").strip():
            continue
        rend = render(tok, items[r["id"]], r["content"], thinking)
        if rend is None:
            continue
        text, cs, ce = rend
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        tpos = [k for k, (s, e) in enumerate(offs) if s >= cs and e <= ce and e > s]
        if not tpos:
            continue
        a, b = tpos[0], tpos[-1] + 1
        b = min(b, a + args.max_resp_tokens)
        ids = enc["input_ids"][:b]
        if len(ids) > args.max_len:  # keep the end of the prompt and the response
            cut = len(ids) - args.max_len
            if cut >= a:
                continue
            ids = ids[cut:]
            a, b = a - cut, b - cut
        if a < 1:
            continue
        seqs.append({"id": r["id"], "teacher": r["teacher"], "cap": r["cap"], "ids": ids, "span": (a, b)})
    print(f"{len(seqs)} sequences tokenized in {time.time()-t0:.1f}s", flush=True)
    model = load_model(args.model, args.revision)
    print(f"model loaded in {time.time()-t0:.1f}s", flush=True)
    seqs.sort(key=lambda x: len(x["ids"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    n_done = 0
    with open(tmp, "w") as f:
        i = 0
        while i < len(seqs):
            j = i
            while j < len(seqs) and (j - i + 1) * len(seqs[j]["ids"]) <= args.batch_tokens:
                j += 1
            j = max(j, i + 1)
            batch = seqs[i:j]
            try:
                res = score_batch(model, batch, pad_id)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = [score_batch(model, [x], pad_id)[0] for x in batch]
            for x, (nll, n, mean, _) in zip(batch, res):
                f.write(json.dumps({"id": x["id"], "teacher": x["teacher"], "cap": x["cap"],
                                    "nll": nll, "n": n, "mean": mean}) + "\n")
            n_done += len(batch)
            i = j
    os.replace(tmp, args.out)
    print(f"scored {n_done} sequences in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

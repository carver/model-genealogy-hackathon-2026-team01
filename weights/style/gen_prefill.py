# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Prefill each teacher's opening words into the student's thinking and let it continue.

For every prompt and each reasoning teacher, the thinking channel is opened with the
first --words words of that teacher's own trace for the prompt; the student writes the
next --max-new tokens. Output: ~/wdiff/think_prefill/<student>.jsonl with the prefix and
the continuation. One GPU, models one after another.
"""
import argparse, gc, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path.home() / "wdiff"))
import gen_thinking as G
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path.home() / "wdiff/think_prefill"; OUT.mkdir(exist_ok=True)
STOPS = ["<|inner_suffix|>", "<channel|>", "<|end|>", "<|eot_id|>"]
ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--per-cap", type=int, default=12)
ap.add_argument("--words", type=int, default=8)
ap.add_argument("--max-new", type=int, default=120)
a = ap.parse_args()
traces = {}
for l in open(G.DATA / "teacher_responses.jsonl"):
    r = json.loads(l)
    if r.get("reasoning"): traces.setdefault(r["prompt_id"], {}).setdefault(r["teacher"], r["reasoning"])
items, n = [], {}
for l in open(G.DATA / "prompts.jsonl"):
    p = json.loads(l); c = p["capability"]
    if n.get(c, 0) < a.per_cap and len(traces.get(p["id"], {})) == 6:
        n[c] = n.get(c, 0) + 1
        for t, tr in sorted(traces[p["id"]].items()):
            items.append((p, t, " ".join(tr.split()[: a.words])))
print(len(items), "items", n, flush=True)

for mid in a.models:
    sid = mid.split("/")[-1]; out = OUT / f"{sid}.jsonl"
    if out.exists(): continue
    t0 = time.time()
    repo, cache = G.resolve_repo(mid); fam = G.detect_family(mid, repo)
    kw = {"cache_dir": cache} if cache else {}
    if "gpt-oss" in repo:
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache)
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id or 0
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False, **kw).eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]["messages"][-1]["content"]))
    rows = []
    with torch.no_grad():
        for i in range(0, len(order), 24):
            b = [items[j] for j in order[i:i + 24]]
            texts = [G.format_prompt(tok, p["messages"], fam) + prefix for p, t, prefix in b]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id, stop_strings=STOPS, tokenizer=tok)
            for j, (p, t, prefix) in enumerate(b):
                ids = o[j, enc["input_ids"].shape[1]:]; ids = ids[ids != tok.pad_token_id]
                rows.append({"prompt_id": p["id"], "capability": p["capability"], "teacher": t, "prefix": prefix, "cont": tok.decode(ids, skip_special_tokens=False)})
    out.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in rows)); out.with_suffix(".tmp").rename(out)
    print(f"[{sid[:8]}] {fam} {len(rows)} continuations {time.time()-t0:.0f}s", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

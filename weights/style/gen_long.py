# ruff: noqa: E501, E401, E701, E702, E731, I001
"""Uncapped thinking generation for the reasoning-length test (Jason's agent).

Like bobby/gen_thinking.py, but generates until the thinking channel closes (or
--max-new), on math and reasoning prompts only, and writes to ~/wdiff/think_long.
One GPU, models one after another.
"""
import argparse, gc, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path.home() / "wdiff"))
import gen_thinking as G
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path.home() / "wdiff/think_long"; OUT.mkdir(exist_ok=True)
STOPS = ["<|inner_suffix|>", "<channel|>", "<|end|>", "<|eot_id|>"]
ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--math", type=int, default=32)
ap.add_argument("--reasoning", type=int, default=16)
ap.add_argument("--max-new", type=int, default=900)
a = ap.parse_args()
want = {"math": a.math, "reasoning": a.reasoning}
prompts, n = [], {}
for l in open(G.DATA / "prompts.jsonl"):
    p = json.loads(l); c = p["capability"]
    if n.get(c, 0) < want.get(c, 0):
        prompts.append(p); n[c] = n.get(c, 0) + 1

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
    rows = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            b = prompts[i:i + bs]
            enc = tok([G.format_prompt(tok, p["messages"], fam) for p in b], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id, stop_strings=STOPS, tokenizer=tok)
            for j, p in enumerate(b):
                ids = o[j, enc["input_ids"].shape[1]:]
                ids = ids[ids != tok.pad_token_id]
                raw = tok.decode(ids, skip_special_tokens=False)
                rows.append({"prompt_id": p["id"], "capability": p["capability"], "raw": raw, "n_tokens": int(len(ids)), "closed": any(s in raw for s in STOPS)})
    out.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in rows)); out.with_suffix(".tmp").rename(out)
    print(f"[{sid[:8]}] {fam} {len(rows)} traces {time.time()-t0:.0f}s closed {sum(r['closed'] for r in rows)}", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

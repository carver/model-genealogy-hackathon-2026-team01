"""Ultra-fast batched thinking-channel generation for SCOUT + Idiosyncrasies attribution.

Generates 32 prompts/cap (128 prompts total) x 160 tokens with thinking channel explicitly
elicited per family:
  - gemma4/gemma4u : enable_thinking=True + "<|channel>thought\n"
  - apertus        : enable_thinking=True + "<|inner_prefix|>"
  - gptoss         : default template (already starts <|channel|>analysis<|message|>)
  - llama70b       : default template
Takes ~15-25s per 12B/8B/20B model on 1 H100!
"""
import argparse, gc, json, sys, time
from pathlib import Path
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL = Path.home() / "local_models"
DATA = Path.home() / "model-genealogy/data"
OUT_DIR = Path.home() / "bobby/think_gens"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

EXTRA = {
    "openai/gpt-oss-20b": ("openai/gpt-oss-20b", "gptoss"),
    "unsloth/Meta-Llama-3.1-70B-Instruct": ("unsloth/Meta-Llama-3.1-70B-Instruct", "llama70b"),
}

def resolve_repo(model_id):
    if model_id in EXTRA:
        return EXTRA[model_id][0], str(Path.home() / "hf_cache")
    meta = CHALLENGE_STUDENT_MODELS[model_id]
    if meta.weights_only:
        return str(LOCAL / model_id.split("/")[-1]), None
    return str(next((HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir())), None

def detect_family(model_id, repo):
    if model_id in EXTRA:
        return EXTRA[model_id][1]
    if CHALLENGE_STUDENT_MODELS[model_id].weights_only:
        return "llama70b"
    mt = json.load(open(Path(repo) / "config.json")).get("model_type", "")
    if "gemma4" in mt: return "gemma4"
    if "apertus" in mt: return "apertus"
    if "gpt_oss" in mt: return "gptoss"
    return "llama70b"

def format_prompt(tok, msgs, fam):
    kw = {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    try:
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {"role": "user", "content": (sys_txt + "\n\n" + m2[0]["content"]).strip()}
        ptxt = tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, **kw)
    if fam == "gemma4":
        ptxt += "<|channel>thought\n"
    elif fam == "apertus":
        ptxt += "<|inner_prefix|>"
    elif fam == "gptoss":
        ptxt += "<|channel|>analysis<|message|>"
    return ptxt

def load_prompts(per_cap=32):
    counts = {}
    out = []
    for l in open(DATA / "prompts.jsonl"):
        p = json.loads(l)
        c = p["capability"]
        if counts.get(c, 0) < per_cap:
            out.append(p)
            counts[c] = counts.get(c, 0) + 1
    return out

@torch.no_grad()
def run_model(model_id, prompts, max_new=160, batch_size=32):
    short_id = model_id.split("/")[-1]
    out_path = OUT_DIR / f"{short_id}.jsonl"
    if out_path.exists() and out_path.stat().st_size > 10000:
        print(f"[{short_id}] already generated, skipping.", flush=True)
        return
    repo, cache_dir = resolve_repo(model_id)
    fam = detect_family(model_id, repo)
    t0 = time.time()
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    if "gpt-oss" in repo:
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw
    )
    model.eval()
    print(f"[{short_id}] fam={fam} loaded in {time.time()-t0:.1f}s", flush=True)

    rendered = [format_prompt(tok, p["messages"], fam) for p in prompts]
    dev = next(model.parameters()).device
    rows = []
    t1 = time.time()
    bs = min(batch_size, 8 if fam in ("gptoss", "llama70b") else 16)
    for i in range(0, len(prompts), bs):
        b_p = prompts[i:i+bs]
        b_t = rendered[i:i+bs]
        enc = tok(b_t, return_tensors="pt", padding=True, truncation=True, max_length=2048, add_special_tokens=False).to(dev)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, pr in enumerate(b_p):
            gen_ids = out[j, in_len:]
            raw = tok.decode(gen_ids, skip_special_tokens=False)
            clean = tok.decode(gen_ids, skip_special_tokens=True)
            rows.append({
                "prompt_id": pr["id"],
                "capability": pr["capability"],
                "raw": raw,
                "clean": clean,
            })
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(out_path)
    print(f"[{short_id}] generated {len(rows)} thinking traces in {time.time()-t1:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--per-cap", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    prompts = load_prompts(args.per_cap)
    for m in args.models:
        run_model(m, prompts, args.max_new, args.batch)

if __name__ == "__main__":
    main()

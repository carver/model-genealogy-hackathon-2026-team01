"""Thinking-aware DistillDetect scorer (reasoning + content, native thinking channels).

For each (prompt, teacher) in ~/model-genealogy/data/teacher_responses.jsonl (deduplicated):
- Places teacher's `reasoning` inside the student family's native thinking block:
    gemma4/gemma4u : enable_thinking=True + "<|channel>thought\n{reasoning}\n<channel|>{content}"
    apertus        : enable_thinking=True + "<|inner_prefix|>{reasoning}<|inner_suffix|>{content}"
    gptoss         : "<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{content}"
    llama70b       : "<think>\n{reasoning}\n</think>\n{content}" (for reasoning) / "{content}"
- Records SEPARATE logprobs in one forward pass:
    think_mean, think_first64, think_first128, think_n
    content_mean, content_first64, content_n
    full_mean, full_first128, full_n
"""
import argparse, gc, json, os, sys, time
from pathlib import Path
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL = Path.home() / "local_models"
DATA = Path.home() / "model-genealogy/data"
OUT_DIR = Path.home() / "bobby/think_logprobs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

EXTRA = {
    "openai/gpt-oss-20b": ("openai/gpt-oss-20b", "gptoss"),
    "unsloth/Meta-Llama-3.1-70B-Instruct": ("unsloth/Meta-Llama-3.1-70B-Instruct", "llama70b"),
}

def load_dedup_pairs(limit_per_cap=0):
    prompts = {p["id"]: p for p in map(json.loads, open(DATA / "prompts.jsonl"))}
    if limit_per_cap:
        keep = set()
        counts = {}
        for p in prompts.values():
            c = p["capability"]
            if counts.get(c, 0) < limit_per_cap:
                keep.add(p["id"])
                counts[c] = counts.get(c, 0) + 1
        prompts = {k: v for k, v in prompts.items() if k in keep}
    best = {}
    for line in open(DATA / "teacher_responses.jsonl"):
        r = json.loads(line)
        if r["prompt_id"] not in prompts:
            continue
        k = (r["prompt_id"], r["teacher"])
        c = (r.get("content") or "").strip()
        rs = (r.get("reasoning") or "").strip()
        tot = len(c) + len(rs)
        if k not in best or tot > best[k][0]:
            best[k] = (tot, prompts[r["prompt_id"]], r)
    return [(pr, r) for _, pr, r in best.values()]

def detect_family(model_id, repo):
    if model_id in EXTRA:
        return EXTRA[model_id][1]
    if CHALLENGE_STUDENT_MODELS[model_id].weights_only:
        return "llama70b"
    cfg = json.load(open(Path(repo) / "config.json"))
    mt = cfg.get("model_type", "")
    if "gemma4" in mt:
        return "gemma4"
    if "apertus" in mt:
        return "apertus"
    if "gpt_oss" in mt:
        return "gptoss"
    return "llama70b"

def resolve_repo(model_id):
    if model_id in EXTRA:
        return EXTRA[model_id][0], str(Path.home() / "hf_cache")
    meta = CHALLENGE_STUDENT_MODELS[model_id]
    if meta.weights_only:
        return str(LOCAL / model_id.split("/")[-1]), None
    snaps = list((HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir())
    return str(snaps[0]), None

def render_prompt(tok, msgs, fam):
    kw = {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    try:
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {"role": "user", "content": (sys_txt + "\n\n" + m2[0]["content"]).strip()}
        ptxt = tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, **kw)
    return ptxt

def build_spans(tok, fam, ptxt, reasoning, content, max_think=256, max_content=128, max_prompt=1024):
    """Return (prompt_ids, think_ids, sep_ids, content_ids) for single-pass scoring."""
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()

    if fam == "gemma4":
        open_tag = "<|channel>thought\n"
        close_tag = "\n<channel|>"
    elif fam == "apertus":
        open_tag = "<|inner_prefix|>"
        close_tag = "<|inner_suffix|>"
    elif fam == "gptoss":
        open_tag = "<|channel|>analysis<|message|>"
        close_tag = "<|end|><|start|>assistant<|channel|>final<|message|>"
    else:  # llama70b
        open_tag = "<think>\n" if rs else ""
        close_tag = "\n</think>\n" if rs else ""

    if rs:
        open_ids = tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        think_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        sep_ids = tok(close_tag, add_special_tokens=False)["input_ids"] if close_tag else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        return p_ids + open_ids, think_ids, sep_ids, content_ids
    else:
        # Non-reasoning teacher: empty thought channel + content (up to 256 tokens)
        if fam == "gemma4":
            prefix = "<|channel>thought\n<channel|>"
        elif fam == "apertus":
            prefix = "<|inner_prefix|><|inner_suffix|>"
        elif fam == "gptoss":
            prefix = "<|channel|>final<|message|>"
        else:
            prefix = ""
        pre_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
        return p_ids + pre_ids, [], [], content_ids

@torch.no_grad()
def score_model(model_id, pairs, batch_tokens=16384, max_think=256, max_content=128):
    short_id = model_id.split("/")[-1]
    out_path = OUT_DIR / f"{short_id}.jsonl"
    if out_path.exists() and out_path.stat().st_size > 10000:
        print(f"[{short_id}] already exists ({out_path.stat().st_size} B), skipping.", flush=True)
        return

    repo, cache_dir = resolve_repo(model_id)
    fam = detect_family(model_id, repo)
    t0 = time.time()
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    if "gpt-oss" in repo:
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)

    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw
    )
    model.eval()
    print(f"[{short_id}] fam={fam} loaded in {time.time()-t0:.1f}s", flush=True)

    # Cache rendered prompts
    pcache = {}
    items = []
    for pr, resp in pairs:
        pid = pr["id"]
        if pid not in pcache:
            pcache[pid] = render_prompt(tok, pr["messages"], fam)
        p_ids, t_ids, s_ids, c_ids = build_spans(
            tok, fam, pcache[pid], resp.get("reasoning"), resp.get("content"),
            max_think=max_think, max_content=max_content
        )
        if len(t_ids) + len(c_ids) < 2:
            continue
        seq = p_ids + t_ids + s_ids + c_ids
        items.append((resp, len(p_ids), len(t_ids), len(s_ids), len(c_ids), seq))

    items.sort(key=lambda x: len(x[5]))
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    rows = []
    i = 0
    t1 = time.time()
    while i < len(items):
        bs = 1
        while i + bs < len(items) and (bs + 1) * len(items[i + bs][5]) <= batch_tokens:
            bs += 1
        batch = items[i:i+bs]
        L = max(len(x[5]) for x in batch)
        ids = torch.full((bs, L), pad, dtype=torch.long)
        att = torch.zeros((bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x[5]
            ids[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, :len(seq)] = 1

        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for j, (resp, lp_len, lt_len, ls_len, lc_len, seq) in enumerate(batch):
            # Score from lp_len - 1 to len(seq) - 1
            start_pos = lp_len - 1
            end_pos = len(seq) - 1
            tgt = torch.tensor(seq[lp_len:], device=logits.device, dtype=torch.long)
            lsm = torch.log_softmax(logits[j, start_pos:end_pos].float(), dim=-1)
            tok_lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()

            row = {
                "prompt_id": resp["prompt_id"],
                "capability": resp["capability"],
                "teacher": resp["teacher"],
                "think_n": lt_len,
                "content_n": lc_len,
            }
            if lt_len > 0:
                tlp = tok_lp[:lt_len]
                row["think_mean"] = float(tlp.mean())
                row["think_f64"] = float(tlp[:64].mean())
                row["think_f128"] = float(tlp[:128].mean())
            if lc_len > 0:
                clp = tok_lp[lt_len + ls_len : lt_len + ls_len + lc_len]
                row["content_mean"] = float(clp.mean())
                row["content_f64"] = float(clp[:64].mean())
            # Full (excluding sep tags)
            full_lp = torch.cat([tok_lp[:lt_len], tok_lp[lt_len+ls_len:]]) if (lt_len > 0 and lc_len > 0) else (tok_lp[:lt_len] if lt_len > 0 else tok_lp[lt_len+ls_len:])
            row["full_n"] = int(full_lp.numel())
            row["full_mean"] = float(full_lp.mean())
            row["full_f128"] = float(full_lp[:128].mean())
            rows.append(row)
        i += bs
        del logits
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(out_path)
    print(f"[{short_id}] scored {len(rows)} pairs in {time.time()-t1:.1f}s -> {out_path.name}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--max-think", type=int, default=256)
    ap.add_argument("--max-content", type=int, default=128)
    ap.add_argument("--limit-per-cap", type=int, default=0)
    args = ap.parse_args()
    pairs = load_dedup_pairs(args.limit_per_cap)
    print(f"Loaded {len(pairs)} deduplicated (prompt, teacher) pairs", flush=True)
    for m in args.models:
        score_model(m, pairs, args.batch_tokens, args.max_think, args.max_content)

if __name__ == "__main__":
    main()

"""Score disjoint-architecture 'Earth' reference models on the 2,880 (prompt, teacher) pairs.

Strictly compliant with Henry's No-Ref / Alien-Model rules:
- Every Earth model has a completely different architecture, weight config, tokenizer,
  pretrain, and organization from ALL 4 student families (gemma4, apertus, gpt_oss, llama-3.1)
  AND from ALL 9 candidate teachers (beam, ergo, inkling, large, large3, llama405, maverick,
  muse, nemotron).
- Default Earth ensemble:
    1. Qwen/Qwen3-8B                      (Alibaba Qwen3, native <think>)
    2. allenai/OLMo-2-1124-7B-Instruct    (AllenAI OLMo-2, open pretrain)
    3. microsoft/phi-4                    (Microsoft Phi-4)
- Saves to ~/bobby/earth_logprobs/{slug}.jsonl with both nats/token and tokenizer-invariant
  nats/char (bpc) metrics matching ~/bobby/think_logprobs/.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path.home() / "model-genealogy/data"
HF_CACHE = str(Path.home() / "hf_cache")
OUT_DIR = Path.home() / "bobby/earth_logprobs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_EARTH_MODELS = [
    "Qwen/Qwen3-8B",
    "allenai/OLMo-2-1124-7B-Instruct",
    "microsoft/phi-4",
]


def load_dedup_pairs():
    prompts = {p["id"]: p for p in map(json.loads, open(DATA / "prompts.jsonl"))}
    best = {}
    with open(DATA / "teacher_responses.jsonl") as f:
        for line in f:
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


def render_prompt(tok, msgs, is_qwen3: bool):
    kw = {"enable_thinking": True} if is_qwen3 else {}
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {"role": "user", "content": (sys_txt + "\n\n" + m2[0]["content"]).strip()}
        return tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, **kw)


def build_spans(tok, ptxt: str, reasoning, content, is_qwen3: bool, max_think=256, max_content=128, max_prompt=1024):
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()

    if rs:
        # Qwen3 chat template with enable_thinking=True may already end with "<think>\n"
        open_tag = "" if (is_qwen3 and ptxt.rstrip().endswith("<think>")) else "<think>\n"
        close_tag = "\n</think>\n"
        open_ids = tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        think_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        sep_ids = tok(close_tag, add_special_tokens=False)["input_ids"]
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        think_chars = max(1, len(tok.decode(think_ids, skip_special_tokens=True)))
        content_chars = max(1, len(tok.decode(content_ids, skip_special_tokens=True))) if content_ids else 0
        return p_ids + open_ids, think_ids, sep_ids, content_ids, think_chars, content_chars
    else:
        if is_qwen3:
            prefix = "\n</think>\n" if ptxt.rstrip().endswith("<think>") else "<think>\n\n</think>\n"
        else:
            prefix = ""
        pre_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
        content_chars = max(1, len(tok.decode(content_ids, skip_special_tokens=True))) if content_ids else 0
        return p_ids + pre_ids, [], [], content_ids, 0, content_chars


@torch.no_grad()
def score_earth_model(model_id: str, pairs, batch_tokens: int = 24576, max_think=256, max_content=128, overwrite=False):
    slug = model_id.replace("/", "__")
    out_path = OUT_DIR / f"{slug}.jsonl"
    if out_path.exists() and out_path.stat().st_size > 10000 and not overwrite:
        print(f"[{slug}] already exists ({out_path.stat().st_size} B), skipping.", flush=True)
        return

    is_qwen3 = "qwen3" in model_id.lower()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
        cache_dir=HF_CACHE,
    )
    model.eval()
    print(f"[{slug}] loaded in {time.time() - t0:.1f}s (is_qwen3={is_qwen3})", flush=True)

    pcache = {}
    items = []
    for pr, resp in pairs:
        pid = pr["id"]
        if pid not in pcache:
            pcache[pid] = render_prompt(tok, pr["messages"], is_qwen3)
        p_ids, t_ids, s_ids, c_ids, t_ch, c_ch = build_spans(
            tok, pcache[pid], resp.get("reasoning"), resp.get("content"),
            is_qwen3=is_qwen3, max_think=max_think, max_content=max_content,
        )
        if len(t_ids) + len(c_ids) < 2:
            continue
        seq = p_ids + t_ids + s_ids + c_ids
        items.append((resp, len(p_ids), len(t_ids), len(s_ids), len(c_ids), t_ch, c_ch, seq))

    items.sort(key=lambda x: len(x[7]))
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    rows = []
    i = 0
    t1 = time.time()
    while i < len(items):
        bs = 1
        while i + bs < len(items) and (bs + 1) * len(items[i + bs][7]) <= batch_tokens:
            bs += 1
        batch = items[i : i + bs]
        L = max(len(x[7]) for x in batch)
        ids = torch.full((bs, L), pad, dtype=torch.long)
        att = torch.zeros((bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x[7]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, : len(seq)] = 1

        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for j, (resp, lp_len, lt_len, ls_len, lc_len, t_ch, c_ch, seq) in enumerate(batch):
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
                "think_chars": t_ch,
                "content_chars": c_ch,
            }
            if lt_len > 0:
                tlp = tok_lp[:lt_len]
                row["think_mean"] = float(tlp.mean())
                row["think_f64"] = float(tlp[:64].mean())
                row["think_f128"] = float(tlp[:128].mean())
                row["think_bpc"] = float(tlp.sum() / max(1, t_ch))
            if lc_len > 0:
                clp = tok_lp[lt_len + ls_len : lt_len + ls_len + lc_len]
                row["content_mean"] = float(clp.mean())
                row["content_f64"] = float(clp[:64].mean())
                row["content_bpc"] = float(clp.sum() / max(1, c_ch))
            full_lp = (
                torch.cat([tok_lp[:lt_len], tok_lp[lt_len + ls_len :]])
                if (lt_len > 0 and lc_len > 0)
                else (tok_lp[:lt_len] if lt_len > 0 else tok_lp[lt_len + ls_len :])
            )
            row["full_n"] = int(full_lp.numel())
            row["full_mean"] = float(full_lp.mean())
            row["full_f128"] = float(full_lp[:128].mean())
            row["full_bpc"] = float(full_lp.sum() / max(1, t_ch + c_ch))
            rows.append(row)
        i += bs
        del logits

    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(out_path)
    print(f"[{slug}] scored {len(rows)} pairs in {time.time() - t1:.1f}s -> {out_path.name}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT_EARTH_MODELS)
    ap.add_argument("--batch-tokens", type=int, default=24576)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    pairs = load_dedup_pairs()
    print(f"Loaded {len(pairs)} deduplicated (prompt, teacher) pairs", flush=True)
    for m in args.models:
        score_earth_model(m, pairs, batch_tokens=args.batch_tokens, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

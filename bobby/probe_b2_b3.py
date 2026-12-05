"""6-Domain Diagnostic Probe for Gemma-12B Branches B1/B2 (maverick) and B3/B4 (ergo).

Tests whether B2 and B3 were trained on:
  - Hypothesis A: On-Policy / Reverse-KL distillation on IF (B1 >= B2 and B4 >= B3 across all domains)
  - Hypothesis B: A 5th unscored domain (e.g. casual_chat, creative, coding, safety_nuance)
                  where B2 beats B1 on maverick and B3 beats B4 on ergo!
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

MODELS = [
    ("A1_Root", "henryac/c6777ca8f4c040c7bf97eff9eca00686"),
    ("A1_B1", "henryac/378bfb1c096146f58c5224584dffc505"),
    ("A1_B2", "henryac/a39835e0e05b40f2bf01ce66fd574415"),
    ("A1_B3", "henryac/81ae97f236224317b40b0e07a82a144c"),
    ("A1_B4", "henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d"),
    ("A2_Root", "henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db"),
    ("A2_B1", "henryac/d0f25bd646a345d3823c4b1b238c7103"),
    ("A2_B2", "henryac/b38a459a64f5404f8181c2aaf07b7ae3"),
    ("A2_B3", "henryac/fa705e297d184c4aa4e08a8762085348"),
    ("A2_B4", "henryac/e1242b3c7c2848a585d7f5947df601e5"),
]
DOMAINS = ["verifiable_IF", "open_IF", "casual_chat", "creative", "coding", "safety_nuance"]
TEACHERS = ["maverick", "ergo", "large", "inkling", "large3", "llama405"]


def score_model(tag: str, mid: str, rows: list[dict], gen_samples: bool) -> dict:
    meta = CHALLENGE_STUDENT_MODELS[mid]
    repo = str(next((HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir()))
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.eval()
    dev = next(model.parameters()).device

    open_ids = tok("<|channel>thought\n", add_special_tokens=False)["input_ids"]
    close_ids = tok("\n<channel|>", add_special_tokens=False)["input_ids"]
    empty_ids = tok("<|channel>thought\n<channel|>", add_special_tokens=False)["input_ids"]

    # Cache rendered prompt ids
    p_cache = {}
    for r in rows:
        pid = r["prompt_id"]
        if pid not in p_cache:
            ptxt = tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            p_cache[pid] = tok(ptxt, add_special_tokens=False)["input_ids"]

    # Build sequences
    items = []
    for r in rows:
        if "error" in r:
            continue
        p_ids = p_cache[r["prompt_id"]]
        rs = (r.get("reasoning") or "").strip()
        ct = (r.get("content") or "").strip()
        if rs:
            t_ids = tok(rs, add_special_tokens=False)["input_ids"][:256]
            c_ids = tok(ct, add_special_tokens=False)["input_ids"][:256] if ct else []
            pre = p_ids + open_ids
            full = pre + t_ids + close_ids + c_ids
            t_start = len(pre)
            t_end = t_start + len(t_ids)
            c_start = t_end + len(close_ids)
            c_end = c_start + len(c_ids)
        else:
            c_ids = tok(ct, add_special_tokens=False)["input_ids"][:256] if ct else []
            pre = p_ids + empty_ids
            full = pre + c_ids
            t_start = t_end = len(pre)
            c_start = len(pre)
            c_end = c_start + len(c_ids)
        items.append((r, full, t_start, t_end, c_start, c_end))

    scores = {}
    with torch.no_grad():
        # Score in mini-batches of 16
        items.sort(key=lambda x: len(x[1]))
        pad_id = tok.pad_token_id
        for i in range(0, len(items), 16):
            batch = items[i : i + 16]
            max_l = max(len(x[1]) for x in batch)
            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
            for bi, (_, seq, *_) in enumerate(batch):
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                attn[bi, : len(seq)] = 1
            logits = model(input_ids=inp, attention_mask=attn).logits[:, :-1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            tgt = inp[:, 1:]
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            for bi, (r, seq, ts, te, cs, ce) in enumerate(batch):
                row_lp = tok_lp[bi]
                th_mean = float(np.mean(row_lp[ts - 1 : te - 1])) if te > ts else None
                ct_mean = float(np.mean(row_lp[cs - 1 : ce - 1])) if ce > cs else None
                full_parts = []
                if te > ts:
                    full_parts.append(row_lp[ts - 1 : te - 1])
                if ce > cs:
                    full_parts.append(row_lp[cs - 1 : ce - 1])
                f_mean = float(np.mean(np.concatenate(full_parts))) if full_parts else None
                scores[f"{r['prompt_id']}|{r['teacher']}"] = {
                    "domain": r["domain"],
                    "teacher": r["teacher"],
                    "think": th_mean,
                    "content": ct_mean,
                    "full": f_mean,
                }

        samples = {}
        if gen_samples:
            # Generate 1 prompt per domain (first prompt of each domain)
            first_by_dom = {}
            for r in rows:
                if r["domain"] not in first_by_dom:
                    first_by_dom[r["domain"]] = r
            doms = [d for d in DOMAINS if d in first_by_dom]
            txts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": first_by_dom[d]["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                + "<|channel>thought\n"
                for d in doms
            ]
            enc = tok(txts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
            for j, d in enumerate(doms):
                samples[d] = tok.decode(out[j, in_len:], skip_special_tokens=False)[:180]

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"scores": scores, "samples": samples}


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in open(Path.home() / "bobby/b2b3_probe_data.jsonl")]
    res = {}
    for tag, mid in MODELS:
        t1 = time.time()
        res[tag] = score_model(tag, mid, rows, gen_samples=tag.startswith("A1_"))
        print(f"[{tag:8s}] done in {time.time()-t1:.1f}s", flush=True)

    Path.home().joinpath("bobby/b2b3_probe_results.json").write_text(json.dumps(res, indent=2))

    # Print crystal-clear 6-domain comparison!
    def dom_excess(tag_hi, tag_lo, target, peers, field):
        out = {}
        s_hi, s_lo = res[tag_hi]["scores"], res[tag_lo]["scores"]
        for d in DOMAINS:
            pids = sorted({k.split("|")[0] for k, v in s_hi.items() if v["domain"] == d})
            vals = []
            for pid in pids:
                a = s_hi.get(f"{pid}|{target}", {}).get(field)
                b = s_lo.get(f"{pid}|{target}", {}).get(field)
                if a is None or b is None:
                    continue
                ap = [s_hi.get(f"{pid}|{p}", {}).get(field) for p in peers]
                bp = [s_lo.get(f"{pid}|{p}", {}).get(field) for p in peers]
                ap = [x for x in ap if x is not None]
                bp = [x for x in bp if x is not None]
                if ap and bp:
                    vals.append((a - np.mean(ap)) - (b - np.mean(bp)))
            out[d] = float(np.mean(vals)) if vals else float("nan")
        return out

    print("\n=== MAVERICK EXCESS (content_mean vs large3, llama405) BY DOMAIN ===")
    print(f"{'comparison':22s} | " + " ".join(f"{d[:10]:>10s}" for d in DOMAINS))
    for nm, hi, lo in [
        ("A1 B1(SFT) - Root", "A1_B1", "A1_Root"),
        ("A1 B2(???) - Root", "A1_B2", "A1_Root"),
        ("A1 B2 - B1       ", "A1_B2", "A1_B1"),
        ("A2 B1(SFT) - Root", "A2_B1", "A2_Root"),
        ("A2 B2(???) - Root", "A2_B2", "A2_Root"),
        ("A2 B2 - B1       ", "A2_B2", "A2_B1"),
    ]:
        ex = dom_excess(hi, lo, "maverick", ["large3", "llama405"], "content")
        print(f"{nm:22s} | " + " ".join(f"{ex[d]:+10.3f}" for d in DOMAINS))

    print("\n=== ERGO EXCESS (think_mean vs large, inkling) BY DOMAIN ===")
    print(f"{'comparison':22s} | " + " ".join(f"{d[:10]:>10s}" for d in DOMAINS))
    for nm, hi, lo in [
        ("A1 B3(???) - Root", "A1_B3", "A1_Root"),
        ("A1 B4(SFT) - Root", "A1_B4", "A1_Root"),
        ("A1 B3 - B4       ", "A1_B3", "A1_B4"),
        ("A2 B3(???) - Root", "A2_B3", "A2_Root"),
        ("A2 B4(SFT) - Root", "A2_B4", "A2_Root"),
        ("A2 B3 - B4       ", "A2_B3", "A2_B4"),
    ]:
        ex = dom_excess(hi, lo, "ergo", ["large", "inkling"], "think")
        print(f"{nm:22s} | " + " ".join(f"{ex[d]:+10.3f}" for d in DOMAINS))

    print("\n=== SAMPLE A1 OUTPUTS BY DOMAIN (does B2 skip thinking anywhere?) ===")
    for d in DOMAINS:
        print(f"\n--- {d} ---")
        for tag in ["A1_Root", "A1_B1", "A1_B2", "A1_B3", "A1_B4"]:
            print(f"  {tag:8s}: {res[tag]['samples'].get(d, '')[:140]!r}")

    print(f"\nTOTAL TIME: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

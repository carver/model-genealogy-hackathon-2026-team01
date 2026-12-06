"""Out-of-Sample Balanced-Distillation Earth ICL Calibration (bobby/earth_icl.py).

Trains a strictly balanced 9-teacher LoRA on a disjoint-architecture Earth model using
ONLY the prompts NOT in icl_probe.py's 42-prompt ICL set (38 held-out prompts/cap -> 100% OOS!),
then scores exact 2-shot ICL saturation (zero, same) on icl_probe.py's exact 40 target prompts.

Subtracting icl_s0_Earth_bal(c, t) from each isolated alien student's ~/noref/icl/{sid}.jsonl
cancels the universal intrinsic teacher ICL offset (e.g. large=-0.06, ergo=+0.07, muse=+0.08)
with ZERO cross-student comparison and ZERO same-architecture base models!
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path.home() / "model-genealogy/data"
HF_CACHE = str(Path.home() / "hf_cache")
OUT_DIR = Path.home() / "bobby/earth_icl"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAPS = ["IF", "agentic", "math", "reasoning"]
REASONING = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
PLAIN = ["maverick", "large3", "llama405"]
ALL9 = REASONING + PLAIN
LORA_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "gate_up_proj", "down_proj"}


def user_only(msgs):
    sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    usr = "\n\n".join(m["content"] for m in msgs if m["role"] == "user")
    return (sys_txt + "\n\n" + usr).strip()


def load_data():
    prompts = {p["id"]: p for p in map(json.loads, open(DATA / "prompts.jsonl"))}
    best = {}
    for line in open(DATA / "teacher_responses.jsonl"):
        r = json.loads(line)
        if r["prompt_id"] not in prompts:
            continue
        k = (r["capability"], r["teacher"], r["prompt_id"])
        tot = len((r.get("content") or "").strip()) + len((r.get("reasoning") or "").strip())
        if k not in best or tot > best[k][0]:
            best[k] = (tot, r)
    by = {k: v[1] for k, v in best.items()}
    return prompts, by


def shot_text(tok, r, c, max_r=128, max_c=64):
    trunc = lambda s, n: tok.decode(tok(s, add_special_tokens=False)["input_ids"][:n])
    r = trunc((r or "").strip(), max_r)
    c = trunc((c or "").strip(), max_c)
    return (f"<think>\n{r}\n</think>\n" if r else "") + c


def render_multi(tok, is_qwen3: bool, shots, target_msgs):
    msgs = []
    for i, (u, _) in enumerate(shots):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": f"@@SHOT{i}@@"}]
    msgs.append({"role": "user", "content": user_only(target_msgs)})
    kw = {"enable_thinking": True} if is_qwen3 else {}
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    for i, (_, a) in enumerate(shots):
        key = f"@@SHOT{i}@@"
        assert key in txt, txt[-400:]
        txt = txt.replace(key, a)
    return txt


def build_spans(tok, ptxt: str, reasoning, content, is_qwen3: bool, max_think=256, max_content=128, max_prompt=3072):
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()
    if rs:
        open_tag = "" if (is_qwen3 and ptxt.rstrip().endswith("<think>")) else "<think>\n"
        close_tag = "\n</think>\n"
        open_ids = tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        think_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        sep_ids = tok(close_tag, add_special_tokens=False)["input_ids"]
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        return p_ids + open_ids, think_ids, sep_ids, content_ids
    else:
        if is_qwen3:
            prefix = "\n</think>\n" if ptxt.rstrip().endswith("<think>") else "<think>\n\n</think>\n"
        else:
            prefix = ""
        pre_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
        return p_ids + pre_ids, [], [], content_ids


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = alpha / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    targets = [(n, m, n.split(".")[-1]) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in LORA_LEAVES]
    params = []
    for n, m, leaf in targets:
        parent_n = ".".join(n.split(".")[:-1])
        parent = model.get_submodule(parent_n) if parent_n else model
        w = LoRALinear(m)
        setattr(parent, leaf, w)
        params.extend([w.lora_A, w.lora_B])
    return params


def run_earth_icl(model_id: str, steps: int = 38, lr: float = 2e-4, micro_bs: int = 6):
    slug = model_id.replace("/", "__")
    out_path = OUT_DIR / f"{slug}__bal_icl.jsonl"
    if out_path.exists():
        print(f"[{slug}] already exists, skipping.", flush=True)
        return

    prompts, by = load_data()
    is_qwen3 = "qwen3" in model_id.lower()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", use_kernels=False, cache_dir=HF_CACHE
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_params = attach_lora(model)
    dev = next(model.parameters()).device
    print(f"[{slug}] loaded + LoRA attached in {time.time()-t0:.1f}s", flush=True)

    # Exact icl_probe.py split per cap: pids[:2]=shots, pids[2:42]=ICL targets, pids[42:]=disjoint train set!
    train_grid = {c: {t: [] for t in ALL9} for c in CAPS}
    eval_items = []
    for cap in CAPS:
        pids = [p for p in prompts if prompts[p]["capability"] == cap and all((cap, t, p) in by for t in ALL9)]
        pids.sort(key=lambda p: (len(user_only(prompts[p]["messages"])), p))
        shot_ids, tgt_ids, train_ids = pids[:2], pids[2:42], pids[42:]

        # Build disjoint training pool
        for t in ALL9:
            for p in train_ids:
                r = by[(cap, t, p)]
                ptxt = render_multi(tok, is_qwen3, [], prompts[p]["messages"])
                p_ids, t_ids, s_ids, c_ids = build_spans(tok, ptxt, r.get("reasoning"), r.get("content"), is_qwen3, max_prompt=512)
                if len(t_ids) + len(c_ids) < 2:
                    continue
                train_grid[cap][t].append((len(p_ids), len(t_ids), len(s_ids), len(c_ids), p_ids + t_ids + s_ids + c_ids))

        # Build exact 2-shot ICL eval items (zero + same) on pids[2:42]
        shots = {
            t: [(user_only(prompts[p]["messages"]), shot_text(tok, by[(cap, t, p)].get("reasoning"), by[(cap, t, p)].get("content"))) for p in shot_ids]
            for t in ALL9
        }
        for t in ALL9:
            for p in tgt_ids:
                r = by[(cap, t, p)]
                for cond, sh in (("zero", []), ("same", shots[t])):
                    ptxt = render_multi(tok, is_qwen3, sh, prompts[p]["messages"])
                    p_ids, t_ids, s_ids, c_ids = build_spans(tok, ptxt, r.get("reasoning"), r.get("content"), is_qwen3, max_prompt=3072)
                    if len(t_ids) + len(c_ids) < 2:
                        continue
                    eval_items.append((dict(prompt_id=p, capability=cap, teacher=t, cond=cond), len(p_ids), len(t_ids), len(s_ids), len(c_ids), p_ids + t_ids + s_ids + c_ids))

    # Train 38 balanced steps (1 full epoch on disjoint 38 prompts/cap x 4 caps x 9 teachers)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
    t_tr = time.time()
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_items = [train_grid[c][t][(step - 1) % len(train_grid[c][t])] for c in CAPS for t in ALL9]
        step_items.sort(key=lambda x: len(x[4]))
        N_step = len(step_items)
        sloss = 0.0
        for i in range(0, N_step, micro_bs):
            mb = step_items[i : i + micro_bs]
            bs = len(mb)
            L = max(len(x[4]) for x in mb)
            ids = torch.full((bs, L), pad_id, dtype=torch.long)
            att = torch.zeros((bs, L), dtype=torch.long)
            for j, x in enumerate(mb):
                ids[j, : len(x[4])] = torch.tensor(x[4], dtype=torch.long)
                att[j, : len(x[4])] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
            loss = logits.new_zeros((), dtype=torch.float32)
            for j, (lp, lt, ls, lc, seq) in enumerate(mb):
                tgt = torch.tensor(seq[lp:], device=logits.device, dtype=torch.long)
                ce = F.cross_entropy(logits[j, lp - 1 : len(seq) - 1].float(), tgt, reduction="none")
                if lt > 0 and lc > 0:
                    ex = torch.cat([ce[:lt], ce[lt + ls :]]).mean()
                elif lt > 0:
                    ex = ce[:lt].mean()
                else:
                    ex = ce[lt + ls :].mean()
                loss = loss + ex / float(N_step)
            sloss += float(loss.detach().cpu())
            loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        if step in (1, 19, steps):
            print(f"[{slug}] bal train step {step}/{steps} | loss={sloss:.4f} | elapsed={time.time()-t_tr:.1f}s", flush=True)

    # Eval exact OOS 2-shot ICL on the 40 targets!
    del opt
    model.eval()
    torch.cuda.empty_cache()
    eval_items.sort(key=lambda x: len(x[5]))
    rows, i, t_ev = [], 0, time.time()
    with torch.no_grad():
        while i < len(eval_items):
            bs = 1
            while i + bs < len(eval_items) and (bs + 1) * len(eval_items[i + bs][5]) <= 16384:
                bs += 1
            batch = eval_items[i : i + bs]
            L = max(len(x[5]) for x in batch)
            ids = torch.full((bs, L), pad_id, dtype=torch.long)
            att = torch.zeros((bs, L), dtype=torch.long)
            for j, x in enumerate(batch):
                ids[j, : len(x[5])] = torch.tensor(x[5])
                att[j, : len(x[5])] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
            for j, (meta, lp, lt, ls, lc, seq) in enumerate(batch):
                tgt = torch.tensor(seq[lp:], device=logits.device)
                tl = torch.log_softmax(logits[j, lp - 1 : len(seq) - 1].float(), -1).gather(-1, tgt[:, None])[:, 0].cpu()
                full = torch.cat([tl[:lt], tl[lt + ls :]]) if (lt > 0 and lc > 0) else (tl[:lt] if lt > 0 else tl[lt + ls :])
                row = dict(meta, think_n=lt, content_n=lc, full_mean=float(full.mean()), full_f16=float(full[:16].mean()), full_f64=float(full[:64].mean()), full_f128=float(full[:128].mean()))
                if lt > 0:
                    row["think_mean"] = float(tl[:lt].mean())
                if lc > 0:
                    row["content_mean"] = float(tl[lt + ls :].mean())
                rows.append(row)
            i += bs
            del logits

    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(out_path)
    print(f"[{slug}] DONE OOS ICL ({len(rows)} rows) in {time.time()-t_ev:.1f}s -> {out_path.name}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    args = ap.parse_args()
    run_earth_icl(args.model)

"""9-Teacher Synthetic Earth Rosetta Stone (bobby/train_earth_rosetta.py).

Strictly compliant with Henry's No-Ref / Alien-Model rules:
- Uses ONLY disjoint-architecture public Earth models (Qwen/Qwen3-8B and
  allenai/OLMo-2-1124-7B-Instruct — completely different architecture, weight config,
  tokenizer, pretrain, and organization from ALL 4 student families and ALL 9 teachers).
- For each candidate teacher t in ALL_TEACHERS (1..9):
    * Fold 1: Fine-tune Earth model via LoRA (r=16, alpha=32) on teacher t's Split A
      responses (160 examples = 40/cap x 4 caps, 2 epochs = 20 steps, batch=16) ->
      score ALL 9 teachers on held-out Split B (1,440 pairs).
    * Fold 2: Reset LoRA, fine-tune on teacher t's Split B responses -> score ALL 9
      teachers on held-out Split A (1,440 pairs).
    * Save combined 2,880 out-of-sample rows -> ~/bobby/earth_rosetta/{slug}__{teacher}.jsonl.
- Each alien student S is then unmixed IN COMPLETE ISOLATION by NNLS projection onto
  the Earth Rosetta Basis {E_0, E_1 - E_0, ..., E_9 - E_0}, simultaneously cancelling
  teacher entropy, cross-teacher transfer, and student distillation dose!
"""
import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path.home() / "model-genealogy/data"
HF_CACHE = str(Path.home() / "hf_cache")
OUT_DIR = Path.home() / "bobby/earth_rosetta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAPS = ["reasoning", "math", "IF", "agentic"]
ALL_TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "nemotron", "maverick", "large3", "llama405"]
LORA_TARGET_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "gate_up_proj", "down_proj"}


def load_two_folds():
    prompts = {}
    by_cap_pids = defaultdict(list)
    with open(DATA / "prompts.jsonl") as f:
        for line in f:
            p = json.loads(line)
            prompts[p["id"]] = p
            by_cap_pids[p["capability"]].append(p["id"])

    fold_a_pids, fold_b_pids = {}, {}
    for cap in CAPS:
        pids = sorted(by_cap_pids[cap])
        fold_a_pids[cap] = [pids[i] for i in range(0, len(pids), 2)]
        fold_b_pids[cap] = [pids[i] for i in range(1, len(pids), 2)]

    best = {}
    with open(DATA / "teacher_responses.jsonl") as f:
        for line in f:
            r = json.loads(line)
            pid = r["prompt_id"]
            if pid not in prompts:
                continue
            k = (pid, r["teacher"])
            tot = len((r.get("content") or "").strip()) + len((r.get("reasoning") or "").strip())
            if k not in best or tot > best[k][0]:
                best[k] = (tot, r)

    grid_a = {c: {t: [] for t in ALL_TEACHERS} for c in CAPS}
    grid_b = {c: {t: [] for t in ALL_TEACHERS} for c in CAPS}
    for cap in CAPS:
        for pid in fold_a_pids[cap]:
            for t in ALL_TEACHERS:
                if (pid, t) in best:
                    grid_a[cap][t].append((prompts[pid], best[(pid, t)][1]))
        for pid in fold_b_pids[cap]:
            for t in ALL_TEACHERS:
                if (pid, t) in best:
                    grid_b[cap][t].append((prompts[pid], best[(pid, t)][1]))
    return grid_a, grid_b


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


def tokenize_grid(tok, grid, is_qwen3: bool, pcache: dict, max_think=256, max_content=128, max_prompt=512):
    out_grid = {c: {} for c in CAPS}
    flat = []
    for cap in CAPS:
        for t in ALL_TEACHERS:
            items = []
            for pr, resp in grid[cap][t]:
                pid = pr["id"]
                if pid not in pcache:
                    pcache[pid] = render_prompt(tok, pr["messages"], is_qwen3)
                p_ids, t_ids, s_ids, c_ids = build_spans(
                    tok, pcache[pid], resp.get("reasoning"), resp.get("content"),
                    is_qwen3=is_qwen3, max_think=max_think, max_content=max_content, max_prompt=max_prompt,
                )
                if len(t_ids) + len(c_ids) < 2:
                    continue
                item = {
                    "prompt_id": pid,
                    "capability": cap,
                    "teacher": t,
                    "lp_len": len(p_ids),
                    "lt_len": len(t_ids),
                    "ls_len": len(s_ids),
                    "lc_len": len(c_ids),
                    "seq": p_ids + t_ids + s_ids + c_ids,
                }
                items.append(item)
                flat.append(item)
            out_grid[cap][t] = items
    return out_grid, flat


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        self.reset_lora()

    def reset_lora(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora(model: nn.Module, r: int = 16, alpha: float = 32.0):
    for p in model.parameters():
        p.requires_grad_(False)
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in LORA_TARGET_LEAVES:
            targets.append((name, mod, name.split(".")[-1]))
    mods = []
    for name, mod, leaf in targets:
        parent_name = ".".join(name.split(".")[:-1])
        parent = model.get_submodule(parent_name) if parent_name else model
        w = LoRALinear(mod, r=r, alpha=alpha)
        setattr(parent, leaf, w)
        mods.append(w)
    return mods


def batch_example_nll_sum(model, batch_items, pad_id: int, dev):
    bs = len(batch_items)
    L = max(len(x["seq"]) for x in batch_items)
    ids = torch.full((bs, L), pad_id, dtype=torch.long)
    att = torch.zeros((bs, L), dtype=torch.long)
    for j, x in enumerate(batch_items):
        seq = x["seq"]
        ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        att[j, : len(seq)] = 1
    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    for j, x in enumerate(batch_items):
        lp_len, lt_len, ls_len, lc_len = x["lp_len"], x["lt_len"], x["ls_len"], x["lc_len"]
        seq = x["seq"]
        tgt = torch.tensor(seq[lp_len:], device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(logits[j, lp_len - 1 : len(seq) - 1].float(), tgt, reduction="none")
        if lt_len > 0 and lc_len > 0:
            ex_ce = torch.cat([ce[:lt_len], ce[lt_len + ls_len :]]).mean()
        elif lt_len > 0:
            ex_ce = ce[:lt_len].mean()
        else:
            ex_ce = ce[lt_len + ls_len :].mean()
        loss_sum = loss_sum + ex_ce
    return loss_sum


@torch.no_grad()
def eval_items_batch(model, items, pad_id: int, batch_tokens: int = 16384):
    model.eval()
    torch.cuda.empty_cache()
    ordered = sorted(items, key=lambda x: len(x["seq"]))
    dev = next(model.parameters()).device
    rows = []
    i = 0
    while i < len(ordered):
        bs = 1
        while i + bs < len(ordered) and (bs + 1) * len(ordered[i + bs]["seq"]) <= batch_tokens:
            bs += 1
        batch = ordered[i : i + bs]
        L = max(len(x["seq"]) for x in batch)
        ids = torch.full((bs, L), pad_id, dtype=torch.long)
        att = torch.zeros((bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            seq = x["seq"]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, : len(seq)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for j, x in enumerate(batch):
            lp_len, lt_len, ls_len, lc_len = x["lp_len"], x["lt_len"], x["ls_len"], x["lc_len"]
            seq = x["seq"]
            tgt = torch.tensor(seq[lp_len:], device=logits.device, dtype=torch.long)
            lsm = torch.log_softmax(logits[j, lp_len - 1 : len(seq) - 1].float(), dim=-1)
            tok_lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
            row = {
                "prompt_id": x["prompt_id"],
                "capability": x["capability"],
                "teacher": x["teacher"],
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
            full_lp = (
                torch.cat([tok_lp[:lt_len], tok_lp[lt_len + ls_len :]])
                if (lt_len > 0 and lc_len > 0)
                else (tok_lp[:lt_len] if lt_len > 0 else tok_lp[lt_len + ls_len :])
            )
            row["full_n"] = int(full_lp.numel())
            row["full_mean"] = float(full_lp.mean())
            row["full_f128"] = float(full_lp[:128].mean())
            rows.append(row)
        i += bs
        del logits
    return rows


def run_teachers(model_id: str, teachers: list, steps: int = 20, lr: float = 2e-4, micro_bs: int = 4, overwrite=False):
    slug = model_id.replace("/", "__")
    todo = [t for t in teachers if overwrite or not (OUT_DIR / f"{slug}__{t}.jsonl").exists()]
    if not todo:
        print(f"[{slug}] all requested teachers {teachers} already exist, skipping.", flush=True)
        return

    grid_a, grid_b = load_two_folds()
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
    print(f"[{slug}] loaded in {time.time() - t0:.1f}s for teachers={todo}", flush=True)

    pcache = {}
    train_a, _ = tokenize_grid(tok, grid_a, is_qwen3, pcache, max_prompt=512)
    train_b, _ = tokenize_grid(tok, grid_b, is_qwen3, pcache, max_prompt=512)
    _, eval_a = tokenize_grid(tok, grid_a, is_qwen3, pcache, max_prompt=1024)
    _, eval_b = tokenize_grid(tok, grid_b, is_qwen3, pcache, max_prompt=1024)

    lora_mods = attach_lora(model, r=16, alpha=32.0)
    lora_params = [p for m in lora_mods for p in (m.lora_A, m.lora_B)]
    dev = next(model.parameters()).device

    for teacher in todo:
        t_start = time.time()
        oos_rows = []
        for fold_idx, (tr_grid, ev_items, fname) in enumerate([
            (train_a, eval_b, "A->B"),
            (train_b, eval_a, "B->A"),
        ]):
            torch.manual_seed(100 + fold_idx)
            for m in lora_mods:
                m.reset_lora()
            opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
            # 40 prompts/cap x 4 caps = 160 examples for this single teacher
            # Each step: 16 examples (4 prompts per cap) -> 10 steps = 1 epoch, 20 steps = 2 epochs
            for step in range(1, steps + 1):
                model.train()
                opt.zero_grad(set_to_none=True)
                step_items = []
                base_idx = ((step - 1) * 4) % 40
                for cap in CAPS:
                    pool = tr_grid[cap][teacher]
                    for k in range(4):
                        step_items.append(pool[(base_idx + k) % len(pool)])
                step_items.sort(key=lambda x: len(x["seq"]))
                N_step = len(step_items)
                sloss = 0.0
                for i in range(0, N_step, micro_bs):
                    mb = step_items[i : i + micro_bs]
                    loss = batch_example_nll_sum(model, mb, pad_id, dev) / float(N_step)
                    sloss += float(loss.detach().cpu())
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                if step in (1, 10, steps):
                    print(f"[{slug} {teacher:8s} {fname}] step {step:2d}/{steps} | loss={sloss:.4f}", flush=True)
            del opt
            rows = eval_items_batch(model, ev_items, pad_id=pad_id, batch_tokens=16384)
            oos_rows.extend(rows)
            print(f"[{slug} {teacher:8s} {fname}] evaluated {len(rows)} OOS pairs", flush=True)

        out_path = OUT_DIR / f"{slug}__{teacher}.jsonl"
        tmp = out_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for r in oos_rows:
                f.write(json.dumps(r) + "\n")
        tmp.rename(out_path)
        print(f"[{slug} {teacher:8s}] DONE in {time.time() - t_start:.1f}s -> {out_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_teachers(args.model, args.teachers, steps=args.steps, lr=args.lr, micro_bs=args.micro_bs, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

"""Extract layer-by-layer hidden states for factual keys and hackathon task prompts.

Runs on the GPU node inside the locked uv environment:
    CUDA_VISIBLE_DEVICES=3 ~/model-genealogy/.venv/bin/python extract.py \
        --family apertus8b --out ~/platos_key_data
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from facts import FactItem, build_facts, find_last_subject_token_index  # noqa: E402
from models_config import BY_FAMILY, BY_SHORT, ModelSpec  # noqa: E402


def local_snapshot(repo_id: str) -> str:
    hub = Path(os.environ.get("HF_HUB_CACHE", "/var/cache/genealogy-hackathon/hub"))
    snaps = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    found = sorted(p for p in snaps.glob("*") if (p / "config.json").exists())
    if not found:
        raise FileNotFoundError(f"No cached snapshot for {repo_id} under {snaps}")
    return str(found[0])


def get_decoder_layers(model):
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers
        if hasattr(inner, "layers"):
            return inner.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _norm_ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").strip().lower()


def check_answer_match(tokenizer, pred_id: int, answer: str) -> bool:
    """Check whether top-1 predicted token matches the expected answer start."""
    pred_txt = _norm_ascii(tokenizer.decode([pred_id]))
    ans_lower = _norm_ascii(answer)
    if not pred_txt:
        return False
    # Exact first-token match with leading space or bare answer
    for variant in (" " + answer, answer):
        toks = tokenizer(variant, add_special_tokens=False)["input_ids"]
        if toks and pred_id == toks[0]:
            return True
    # String prefix match (e.g. "Par" / "Paris" for "Paris", "New" for "New Delhi")
    ans_first = ans_lower.split()[0]
    if pred_txt == ans_first or (len(pred_txt) >= 3 and ans_lower.startswith(pred_txt)):
        return True
    if len(ans_first) >= 2 and pred_txt.startswith(ans_first):
        return True
    return False


def render_task_prompt(tok, messages: list[dict], max_len: int = 512) -> list[int]:
    msgs = list(messages)
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        msgs = [m for m in msgs if m["role"] != "system"]
        msgs[0] = {"role": "user", "content": sys_txt + "\n\n" + msgs[0]["content"]}
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(txt, add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        ids = ids[-max_len:]
    return ids


@torch.no_grad()
def extract_for_model(
    spec: ModelSpec,
    facts: list[FactItem],
    task_prompts: list[dict],
    out_dir: Path,
    batch_facts: int = 32,
    batch_tasks: int = 8,
    overwrite: bool = False,
    facts_only: bool = False,
) -> None:
    acts_dir = out_dir / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)
    fact_path = acts_dir / f"{spec.short_id}_facts.npz"
    task_path = acts_dir / f"{spec.short_id}_tasks.npz"
    meta_path = acts_dir / f"{spec.short_id}_meta.json"

    need_tasks = (not facts_only) or (not task_path.exists())
    if not overwrite and fact_path.exists() and (not need_tasks) and meta_path.exists():
        print(f"[{spec.short_id}] already extracted, skipping", flush=True)
        return

    t0 = time.time()
    snap = local_snapshot(spec.full_id)
    tok = AutoTokenizer.from_pretrained(snap)
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False)
    model.eval()
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    print(
        f"[{spec.short_id}] loaded ({n_layers} layers) in {time.time() - t0:.1f}s",
        flush=True,
    )

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    # --- 1. Factual recall prompts ---
    t1 = time.time()
    tokenized_facts = [find_last_subject_token_index(tok, f) for f in facts]
    n_facts = len(facts)
    subj_acts = None
    last_acts = None
    recalled = np.zeros(n_facts, dtype=bool)
    pred_tokens: list[str] = []
    ans_probs = np.zeros(n_facts, dtype=np.float32)

    captured: list[torch.Tensor] = [None] * n_layers  # type: ignore[list-item]
    hooks = []

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h

        return _hook

    for li, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(li)))

    try:
        for start in range(0, n_facts, batch_facts):
            end = min(start + batch_facts, n_facts)
            batch = tokenized_facts[start:end]
            B = len(batch)
            max_l = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda:0")
            attn_mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
            subj_pos = torch.zeros(B, dtype=torch.long, device="cuda:0")
            last_pos = torch.zeros(B, dtype=torch.long, device="cuda:0")
            for j, (ids, spos) in enumerate(batch):
                L = len(ids)
                input_ids[j, :L] = torch.tensor(ids, dtype=torch.long)
                attn_mask[j, :L] = 1
                subj_pos[j] = spos
                last_pos[j] = L - 1

            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits
            batch_idx = torch.arange(B, device="cuda:0")
            last_logits = logits[batch_idx, last_pos].float()
            probs = torch.softmax(last_logits, dim=-1)
            top1_ids = last_logits.argmax(dim=-1).cpu().tolist()

            if subj_acts is None:
                d_model = captured[0].shape[-1]
                subj_acts = np.zeros((n_facts, n_layers, d_model), dtype=np.float16)
                last_acts = np.zeros((n_facts, n_layers, d_model), dtype=np.float16)

            for li in range(n_layers):
                h = captured[li]
                s_vec = h[batch_idx, subj_pos].to(torch.float16).cpu().numpy()
                l_vec = h[batch_idx, last_pos].to(torch.float16).cpu().numpy()
                subj_acts[start:end, li, :] = s_vec
                last_acts[start:end, li, :] = l_vec
                captured[li] = None

            for j, pid in enumerate(top1_ids):
                f_item = facts[start + j]
                recalled[start + j] = check_answer_match(tok, pid, f_item.answer)
                pred_tokens.append(tok.decode([pid]))
                ans_toks = tok(" " + f_item.answer, add_special_tokens=False)["input_ids"]
                if ans_toks:
                    ans_probs[start + j] = float(probs[j, ans_toks[0]].item())

            del out, logits, last_logits, probs

        # --- 2. Hackathon task prompts (320 prompts across 4 capabilities) ---
        t2 = time.time()
        task_acts = None
        if need_tasks:
            n_tasks = len(task_prompts)
            task_ids_list = [render_task_prompt(tok, p["messages"], max_len=512) for p in task_prompts]
            task_acts = np.zeros((n_tasks, n_layers, subj_acts.shape[-1]), dtype=np.float16)  # type: ignore[union-attr]

            for start in range(0, n_tasks, batch_tasks):
                end = min(start + batch_tasks, n_tasks)
                batch = task_ids_list[start:end]
                B = len(batch)
                max_l = max(len(ids) for ids in batch)
                input_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda:0")
                attn_mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
                last_pos = torch.zeros(B, dtype=torch.long, device="cuda:0")
                for j, ids in enumerate(batch):
                    L = len(ids)
                    input_ids[j, :L] = torch.tensor(ids, dtype=torch.long)
                    attn_mask[j, :L] = 1
                    last_pos[j] = L - 1

                _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                batch_idx = torch.arange(B, device="cuda:0")
                for li in range(n_layers):
                    h = captured[li]
                    task_acts[start:end, li, :] = h[batch_idx, last_pos].to(torch.float16).cpu().numpy()
                    captured[li] = None
                del _
    finally:
        for hk in hooks:
            hk.remove()

    np.savez(
        fact_path,
        subj_acts=subj_acts,
        last_acts=last_acts,
        recalled=recalled,
        ans_probs=ans_probs,
    )
    if task_acts is not None:
        np.savez(task_path, task_acts=task_acts)
    meta = {
        "short_id": spec.short_id,
        "full_id": spec.full_id,
        "family": spec.family,
        "label": spec.label,
        "n_layers": n_layers,
        "d_model": int(subj_acts.shape[-1]),  # type: ignore[union-attr]
        "n_facts": n_facts,
        "recall_rate": float(recalled.mean()),
        "recall_train": float(recalled[[f.split == "train" for f in facts]].mean()),
        "recall_test": float(recalled[[f.split == "test" for f in facts]].mean()),
        "pred_tokens": pred_tokens,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[{spec.short_id}] done! facts={time.time() - t1:.1f}s (recall={meta['recall_rate'] * 100:.1f}%), tasks={time.time() - t2:.1f}s",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["apertus8b", "gemma12b", "gemma31b", "all"], default=None)
    ap.add_argument("--models", nargs="*", default=None, help="Specific short_ids")
    ap.add_argument("--prompts", type=Path, required=True, help="Path to data/prompts.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--batch-facts", type=int, default=32)
    ap.add_argument("--batch-tasks", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--facts-only",
        action="store_true",
        help="Skip task prompts if already extracted",
    )
    args = ap.parse_args()

    facts = build_facts()
    task_prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]

    specs: list[ModelSpec] = []
    if args.models:
        specs = [BY_SHORT[m] for m in args.models]
    elif args.family == "all":
        for fam in ("apertus8b", "gemma12b", "gemma31b"):
            specs.extend(BY_FAMILY[fam])
    elif args.family:
        specs = BY_FAMILY[args.family]
    else:
        raise ValueError("Specify --family or --models")

    # Save facts & task metadata once
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "facts_meta.json").open("w") as f:
        json.dump(
            [
                {
                    "fact_id": x.fact_id,
                    "relation": x.relation,
                    "subject": x.subject,
                    "answer": x.answer,
                    "split": x.split,
                    "prompt": x.prompt,
                }
                for x in facts
            ],
            f,
            indent=2,
        )
    with (args.out / "tasks_meta.json").open("w") as f:
        json.dump(
            [{"id": p["id"], "capability": p["capability"], "source": p["source"]} for p in task_prompts],
            f,
            indent=2,
        )

    for spec in specs:
        bt = min(args.batch_tasks, 4) if spec.family == "gemma31b" else args.batch_tasks
        extract_for_model(
            spec,
            facts,
            task_prompts,
            args.out,
            batch_facts=args.batch_facts,
            batch_tasks=bt,
            overwrite=args.overwrite,
            facts_only=args.facts_only,
        )


if __name__ == "__main__":
    main()

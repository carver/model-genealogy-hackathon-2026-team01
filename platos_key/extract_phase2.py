"""Phase-2 GPU extraction for teacher-detection experiments (Exp 2.1, 2.2, 2.3).

Two modes:
  1. --mode tasks_extra:
       Extracts 320 hackathon task-prompt hidden states for GPT-OSS 20B chain
       (openai/gpt-oss-20b, 9e85d3ec, d1372712, 5ea7dcfd, 397bf05a) plus
       Gemma 12B A2->B2 checkpoints (b38a459a, c65c6abf).
  2. --mode teacher_resp:
       Runs teacher-forced forward passes over deduplicated cached teacher responses
       (data/teacher_responses.jsonl, 20 prompts/capability x 9 teachers = 720 pairs)
       using native thinking channels, recording BOTH:
         - 8-depth layer-wise mean hidden states over thinking, content, and full spans
         - exact apples-to-apples token log-probs over the exact same spans.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.enable_cudnn_sdp(False)

HUB = Path("/var/cache/genealogy-hackathon/hub")
EXTRA_MODELS = {
    "gpt-oss-20b": ("openai/gpt-oss-20b", "gptoss"),
}

SHORT_TO_FULL = {
    # Apertus 8B
    "de732cc1": "henryac/de732cc1b66d4e2388c9749966b3ca4f",
    "9bce30de": "henryac/9bce30de9e4545eb98eab066ff815a1e",
    "7bfc4833": "henryac/7bfc4833f84e4fb8addb63953ddf5da2",
    "62760775": "henryac/62760775f5be47ff9b7260a2b416f64f",
    "f4d6b90b": "henryac/f4d6b90b15c848ebab809073cc85eb4b",
    # Gemma 31B
    "f1321ca9": "henryac/f1321ca9de0140ae86ae18a27c821e39",
    "fc7a68f0": "henryac/fc7a68f0c333419bad1899a077b74179",
    "13b7febb": "henryac/13b7febb4f864556abf06fe96be0337b",
    "d3b3835d": "henryac/d3b3835d3dc148b9a89afae76e9b559a",
    # Gemma 12B
    "1332faaf": "henryac/1332faafd21c4f19a6ed208fd74dd9dd",
    "c6777ca8": "henryac/c6777ca8f4c040c7bf97eff9eca00686",
    "378bfb1c": "henryac/378bfb1c096146f58c5224584dffc505",
    "a39835e0": "henryac/a39835e0e05b40f2bf01ce66fd574415",
    "5ba3ff6b": "henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d",
    "81ae97f2": "henryac/81ae97f236224317b40b0e07a82a144c",
    "7bb2dbb1": "henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db",
    "d0f25bd6": "henryac/d0f25bd646a345d3823c4b1b238c7103",
    "b38a459a": "henryac/b38a459a64f5404f8181c2aaf07b7ae3",
    "c65c6abf": "henryac/c65c6abfa7034bc6a3cdd54063182d64",
    "e1242b3c": "henryac/e1242b3c7c2848a585d7f5947df601e5",
    # GPT-OSS 20B
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "9e85d3ec": "henryac/9e85d3ecceea4a52a41c4309646a33c6",
    "d1372712": "henryac/d137271224964f4cacc575ed82ba82e7",
    "5ea7dcfd": "henryac/5ea7dcfd35dc4b9d82f3d8a801486928",
    "397bf05a": "henryac/397bf05a05d141c2a3460640ebe2f226",
}

DEPTH_FRACS = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.93, 1.00]


def resolve_repo(short_id: str) -> tuple[str, str | None, str]:
    if short_id in EXTRA_MODELS:
        repo, fam = EXTRA_MODELS[short_id]
        return repo, str(Path.home() / "hf_cache"), fam
    full = SHORT_TO_FULL[short_id]
    snaps = sorted((HUB / f"models--{full.replace('/', '--')}" / "snapshots").glob("*"))
    snap = str(snaps[0])
    cfg = json.loads((Path(snap) / "config.json").read_text())
    mt = cfg.get("model_type", "")
    if "gemma4" in mt:
        fam = "gemma4"
    elif "apertus" in mt:
        fam = "apertus"
    elif "gpt_oss" in mt:
        fam = "gptoss"
    else:
        fam = "other"
    return snap, None, fam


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


def load_model_and_tok(short_id: str):
    repo, cache_dir, fam = resolve_repo(short_id)
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    if "gpt-oss" in repo:
        from transformers import Mxfp4Config

        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False, **kw)
    model.eval()
    return model, tok, fam


def render_prompt(tok, msgs: list[dict], fam: str) -> str:
    kw = {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {
            "role": "user",
            "content": (sys_txt + "\n\n" + m2[0]["content"]).strip(),
        }
        return tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, **kw)


def build_spans(
    tok,
    fam: str,
    ptxt: str,
    reasoning: str,
    content: str,
    max_think: int = 128,
    max_content: int = 96,
    max_prompt: int = 384,
) -> tuple[list[int], list[int], list[int], list[int]]:
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"][-max_prompt:]
    rs = (reasoning or "").strip()
    ct = (content or "").strip()
    if fam == "gemma4":
        open_tag, close_tag, empty_tag = (
            "<|channel>thought\n",
            "\n<channel|>",
            "<|channel>thought\n<channel|>",
        )
    elif fam == "apertus":
        open_tag, close_tag, empty_tag = (
            "<|inner_prefix|>",
            "<|inner_suffix|>",
            "<|inner_prefix|><|inner_suffix|>",
        )
    elif fam == "gptoss":
        open_tag = "<|channel|>analysis<|message|>"
        close_tag = "<|end|><|start|>assistant<|channel|>final<|message|>"
        empty_tag = "<|channel|>final<|message|>"
    else:
        open_tag, close_tag, empty_tag = "<think>\n", "\n</think>\n", ""

    if rs:
        open_ids = tok(open_tag, add_special_tokens=False)["input_ids"] if open_tag else []
        think_ids = tok(rs, add_special_tokens=False)["input_ids"][:max_think]
        sep_ids = tok(close_tag, add_special_tokens=False)["input_ids"] if close_tag else []
        content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_content] if ct else []
        return p_ids + open_ids, think_ids, sep_ids, content_ids
    pre_ids = tok(empty_tag, add_special_tokens=False)["input_ids"] if empty_tag else []
    content_ids = tok(ct, add_special_tokens=False)["input_ids"][:max_think] if ct else []
    return p_ids + pre_ids, [], [], content_ids


def load_dedup_teacher_pairs(data_dir: Path, limit_per_cap: int = 20) -> list[tuple[dict, dict]]:
    prompts = [json.loads(line) for line in (data_dir / "prompts.jsonl").read_text().splitlines() if line.strip()]
    keep_prompts: dict[str, dict] = {}
    counts: dict[str, int] = {}
    for p in prompts:
        c = p["capability"]
        if counts.get(c, 0) < limit_per_cap:
            keep_prompts[p["id"]] = p
            counts[c] = counts.get(c, 0) + 1

    best: dict[tuple[str, str], tuple[int, dict, dict]] = {}
    for line in (data_dir / "teacher_responses.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid = r["prompt_id"]
        if pid not in keep_prompts:
            continue
        k = (pid, r["teacher"])
        c = (r.get("content") or "").strip()
        rs = (r.get("reasoning") or "").strip()
        tot = len(c) + len(rs)
        if tot == 0:
            continue
        if k not in best or tot > best[k][0]:
            best[k] = (tot, keep_prompts[pid], r)

    # Deterministic sorted order by (capability, prompt_id, teacher)
    ordered = sorted(best.values(), key=lambda x: (x[1]["capability"], x[1]["id"], x[2]["teacher"]))
    return [(pr, r) for _, pr, r in ordered]


@torch.no_grad()
def run_tasks_extra(models: list[str], data_dir: Path, out_dir: Path, batch_tasks: int = 8) -> None:
    prompts = [json.loads(line) for line in (data_dir / "prompts.jsonl").read_text().splitlines() if line.strip()]
    acts_dir = out_dir / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)

    for short_id in models:
        task_path = acts_dir / f"{short_id}_tasks.npz"
        if task_path.exists():
            print(f"[tasks_extra {short_id}] already exists, skipping", flush=True)
            continue
        t0 = time.time()
        model, tok, fam = load_model_and_tok(short_id)
        layers = get_decoder_layers(model)
        n_layers = len(layers)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        print(
            f"[tasks_extra {short_id}] loaded ({fam}, L={n_layers}) in {time.time() - t0:.1f}s",
            flush=True,
        )

        # Render without enable_thinking so prompt matches extract.py
        ids_list = []
        for p in prompts:
            msgs = list(p["messages"])
            try:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
                msgs = [m for m in msgs if m["role"] != "system"]
                msgs[0] = {
                    "role": "user",
                    "content": sys_txt + "\n\n" + msgs[0]["content"],
                }
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(txt, add_special_tokens=False)["input_ids"][-512:]
            ids_list.append(ids)

        captured: list[torch.Tensor] = [None] * n_layers  # type: ignore[list-item]
        hooks = []
        for li, layer in enumerate(layers):

            def _mk(idx: int):
                def _hk(_m, _i, out):
                    captured[idx] = out[0] if isinstance(out, tuple) else out

                return _hk

            hooks.append(layer.register_forward_hook(_mk(li)))

        task_acts = None
        try:
            for start in range(0, len(ids_list), batch_tasks):
                end = min(start + batch_tasks, len(ids_list))
                batch = ids_list[start:end]
                B = len(batch)
                max_l = max(len(x) for x in batch)
                inp = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda:0")
                att = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
                lpos = torch.zeros(B, dtype=torch.long, device="cuda:0")
                for j, seq in enumerate(batch):
                    inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    att[j, : len(seq)] = 1
                    lpos[j] = len(seq) - 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                bidx = torch.arange(B, device="cuda:0")
                if task_acts is None:
                    d_model = captured[0].shape[-1]
                    task_acts = np.zeros((len(ids_list), n_layers, d_model), dtype=np.float16)
                for li in range(n_layers):
                    task_acts[start:end, li, :] = captured[li][bidx, lpos].to(torch.float16).cpu().numpy()
                    captured[li] = None
                del _
        finally:
            for hk in hooks:
                hk.remove()

        np.savez(task_path, task_acts=task_acts)
        print(
            f"[tasks_extra {short_id}] saved {task_path.name} shape={task_acts.shape} in {time.time() - t0:.1f}s",
            flush=True,
        )  # type: ignore[union-attr]
        del model
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def run_teacher_resp(
    models: list[str],
    data_dir: Path,
    out_dir: Path,
    limit_per_cap: int = 20,
    batch_tokens: int = 8192,
    overwrite: bool = False,
) -> None:
    pairs = load_dedup_teacher_pairs(data_dir, limit_per_cap=limit_per_cap)
    tr_dir = out_dir / "teacher_resp"
    tr_dir.mkdir(parents=True, exist_ok=True)

    # Save pair index metadata once
    meta_file = tr_dir / "pairs_meta.json"
    meta_rows = [
        {
            "idx": idx,
            "prompt_id": pr["id"],
            "capability": pr["capability"],
            "teacher": r["teacher"],
            "has_reasoning": bool((r.get("reasoning") or "").strip()),
            "has_content": bool((r.get("content") or "").strip()),
        }
        for idx, (pr, r) in enumerate(pairs)
    ]
    meta_file.write_text(json.dumps(meta_rows, indent=2))
    n_pairs = len(pairs)
    print(
        f"[teacher_resp] {n_pairs} deduplicated (prompt, teacher) pairs ({limit_per_cap}/cap)",
        flush=True,
    )

    for short_id in models:
        out_npz = tr_dir / f"{short_id}.npz"
        if not overwrite and out_npz.exists():
            print(f"[teacher_resp {short_id}] already exists, skipping", flush=True)
            continue

        t0 = time.time()
        model, tok, fam = load_model_and_tok(short_id)
        layers = get_decoder_layers(model)
        n_layers = len(layers)
        sel_layers = [int(round(df * (n_layers - 1))) for df in DEPTH_FRACS]
        n_sel = len(sel_layers)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        print(
            f"[teacher_resp {short_id}] loaded ({fam}, L={n_layers}, sel={sel_layers}) in {time.time() - t0:.1f}s",
            flush=True,
        )

        # Tokenize all pairs
        items = []
        prompt_cache: dict[str, str] = {}
        for idx, (pr, r) in enumerate(pairs):
            pid = pr["id"]
            if pid not in prompt_cache:
                prompt_cache[pid] = render_prompt(tok, pr["messages"], fam)
            p_ids, t_ids, s_ids, c_ids = build_spans(
                tok,
                fam,
                prompt_cache[pid],
                r.get("reasoning", ""),
                r.get("content", ""),
            )
            seq = p_ids + t_ids + s_ids + c_ids
            if len(t_ids) + len(c_ids) < 2:
                continue
            t_start = len(p_ids)
            t_end = t_start + len(t_ids)
            c_start = t_end + len(s_ids)
            c_end = c_start + len(c_ids)
            items.append((idx, seq, t_start, t_end, c_start, c_end))
        items.sort(key=lambda x: len(x[1]))

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for slot, li in enumerate(sel_layers):

            def _mk(sl: int):
                def _hk(_m, _i, out):
                    captured[sl] = out[0] if isinstance(out, tuple) else out

                return _hk

            hooks.append(layers[li].register_forward_hook(_mk(slot)))

        think_h = None
        content_h = None
        full_h = None
        think_lp = np.full(n_pairs, np.nan, dtype=np.float32)
        content_lp = np.full(n_pairs, np.nan, dtype=np.float32)
        full_lp = np.full(n_pairs, np.nan, dtype=np.float32)
        think_n = np.zeros(n_pairs, dtype=np.int32)
        content_n = np.zeros(n_pairs, dtype=np.int32)

        bt = min(batch_tokens, 4096) if short_id in ("f1321ca9", "fc7a68f0", "13b7febb", "d3b3835d") else batch_tokens
        t1 = time.time()
        try:
            pos = 0
            while pos < len(items):
                bs = 1
                while pos + bs < len(items) and (bs + 1) * len(items[pos + bs][1]) <= bt:
                    bs += 1
                batch = items[pos : pos + bs]
                B = len(batch)
                max_l = max(len(x[1]) for x in batch)
                inp = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda:0")
                att = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
                for j, (_, seq, *_rest) in enumerate(batch):
                    inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    att[j, : len(seq)] = 1

                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits

                if think_h is None:
                    d_model = captured[0].shape[-1]
                    think_h = np.zeros((n_pairs, n_sel, d_model), dtype=np.float16)
                    content_h = np.zeros((n_pairs, n_sel, d_model), dtype=np.float16)
                    full_h = np.zeros((n_pairs, n_sel, d_model), dtype=np.float16)

                for j, (idx, seq, ts, te, cs, ce) in enumerate(batch):
                    # Exact apples-to-apples log-probs
                    if te - ts >= 2:
                        lsm = torch.log_softmax(logits[j, ts - 1 : te - 1].float(), dim=-1)
                        tgt = inp[j, ts:te]
                        lp_t = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                        think_lp[idx] = float(lp_t.mean().item())
                        think_n[idx] = te - ts
                    if ce - cs >= 2:
                        lsm = torch.log_softmax(logits[j, cs - 1 : ce - 1].float(), dim=-1)
                        tgt = inp[j, cs:ce]
                        lp_c = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                        content_lp[idx] = float(lp_c.mean().item())
                        content_n[idx] = ce - cs
                    # Combined full response log-prob (think + content tokens)
                    f_vals = []
                    if not np.isnan(think_lp[idx]):
                        f_vals.append((think_lp[idx], think_n[idx]))
                    if not np.isnan(content_lp[idx]):
                        f_vals.append((content_lp[idx], content_n[idx]))
                    if f_vals:
                        full_lp[idx] = sum(v * n for v, n in f_vals) / sum(n for _, n in f_vals)

                    # Layer-wise mean hidden states over think, content, and full spans
                    for sl in range(n_sel):
                        h = captured[sl][j]  # (max_l, d)
                        if te - ts >= 2:
                            think_h[idx, sl] = h[ts:te].float().mean(dim=0).to(torch.float16).cpu().numpy()
                        if ce - cs >= 2:
                            content_h[idx, sl] = h[cs:ce].float().mean(dim=0).to(torch.float16).cpu().numpy()
                        # Full response span (union of think & content)
                        parts = []
                        if te - ts >= 2:
                            parts.append(h[ts:te])
                        if ce - cs >= 2:
                            parts.append(h[cs:ce])
                        if parts:
                            full_h[idx, sl] = torch.cat(parts, dim=0).float().mean(dim=0).to(torch.float16).cpu().numpy()

                captured.clear()
                del logits
                pos += bs
        finally:
            for hk in hooks:
                hk.remove()

        np.savez(
            out_npz,
            think_h=think_h,
            content_h=content_h,
            full_h=full_h,
            think_lp=think_lp,
            content_lp=content_lp,
            full_lp=full_lp,
            think_n=think_n,
            content_n=content_n,
            sel_layers=np.array(sel_layers, dtype=np.int32),
            depth_fracs=np.array(DEPTH_FRACS, dtype=np.float32),
        )
        print(
            f"[teacher_resp {short_id}] done {len(items)} pairs in {time.time() - t1:.1f}s -> {out_npz.name}",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tasks_extra", "teacher_resp"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with prompts.jsonl & teacher_responses.jsonl",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-per-cap", type=int, default=20)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.mode == "tasks_extra":
        run_tasks_extra(args.models, args.data_dir, args.out)
    else:
        run_teacher_resp(
            args.models,
            args.data_dir,
            args.out,
            limit_per_cap=args.limit_per_cap,
            batch_tokens=args.batch_tokens,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

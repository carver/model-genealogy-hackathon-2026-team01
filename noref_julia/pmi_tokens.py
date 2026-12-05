"""Strictly teacher-only PMI / log-odds signature-token weights (100% No-Ref).

Fits ONLY on candidate teacher responses (zero student data ever touched) to assign
every token a positive teacher-specificity weight PMI_+(tok, teacher). Generic
boilerplate shared across teachers ("let's", "step", "therefore") receives weight 0,
while teacher-distinctive phrasing/formatting tokens receive high weight.

Can be run directly on CPU to inspect Julia's `julia/divergence/probes_all.jsonl`:
    uv run --locked python -m noref_julia.pmi_tokens
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|[0-9]+|[^\sA-Za-z0-9_]")


def regex_tokenize(text: str) -> list[str]:
    """Lightweight deterministic word/punctuation tokenizer for CPU inspection."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def compute_pmi_weights(
    teacher_token_seqs: Mapping[str, Sequence[Sequence[int | str]]],
    *,
    alpha: float = 1.0,
    min_teacher_count: int = 3,
    min_doc_freq: int = 3,
    max_weight: float = 4.0,
) -> dict[str, dict[int | str, float]]:
    """Compute smoothed positive log-odds / PMI weights per teacher.

    For teacher t and token w (in >= min_doc_freq distinct prompts for t, so
    prompt-specific nouns drop out and only cross-prompt style tokens remain):
        P(w | t)     = (c_{t,w} + alpha) / (N_t + alpha * V)
        P(w | not t) = (c_{-t,w} + alpha) / (N_{-t} + alpha * V)
        PMI_+(w, t)  = clip(log(P(w | t) / P(w | not t)), 0, max_weight)

    Strictly teacher-only: takes no student inputs of any kind.
    """
    counts: dict[str, Counter[int | str]] = {}
    doc_freqs: dict[str, Counter[int | str]] = {}
    totals: dict[str, int] = {}
    global_counts: Counter[int | str] = Counter()

    for teacher, seqs in teacher_token_seqs.items():
        c: Counter[int | str] = Counter()
        df: Counter[int | str] = Counter()
        for seq in seqs:
            c.update(seq)
            df.update(set(seq))
        counts[teacher] = c
        doc_freqs[teacher] = df
        totals[teacher] = sum(c.values())
        global_counts.update(c)

    vocab_size = max(1, len(global_counts))
    total_all = sum(totals.values())
    weights: dict[str, dict[int | str, float]] = {}

    for teacher, c_t in counts.items():
        n_t = totals[teacher]
        n_other = total_all - n_t
        if n_t == 0 or n_other == 0:
            weights[teacher] = {}
            continue
        df_t = doc_freqs[teacher]
        eff_min_df = min(min_doc_freq, max(1, len(teacher_token_seqs[teacher])))
        denom_t = n_t + alpha * vocab_size
        denom_other = n_other + alpha * vocab_size
        w_map: dict[int | str, float] = {}
        for tok, cnt_t in c_t.items():
            if cnt_t < min_teacher_count or df_t[tok] < eff_min_df:
                continue
            cnt_other = global_counts[tok] - cnt_t
            p_t = (cnt_t + alpha) / denom_t
            p_other = (cnt_other + alpha) / denom_other
            pmi = math.log(p_t / p_other)
            if pmi > 0.0:
                w_map[tok] = min(pmi, max_weight)
        weights[teacher] = w_map

    return weights


def load_julia_probes(path: Path) -> list[dict]:
    """Load `julia/divergence/probes_all.jsonl` rows."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_tool_calls(tool_calls: Iterable[dict] | None) -> str:
    """Deterministic serialization of teacher tool calls for token analysis."""
    if not tool_calls:
        return ""
    parts: list[str] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            fn = tc.get("function", tc)
            name = fn.get("name", "") if isinstance(fn, dict) else ""
            args = fn.get("arguments", "") if isinstance(fn, dict) else ""
            parts.append(f"<tool_call>{name}({args})</tool_call>")
        else:
            parts.append(str(tc))
    return "\n".join(parts)


def analyze_julia_probes_pmi(
    probes_path: Path,
    *,
    channel: str = "reasoning",
    top_k: int = 10,
) -> dict:
    """Compute per-(cap, teacher) top signature tokens and LOO teacher separability."""
    rows = load_julia_probes(probes_path)
    by_cap: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("cap") in ("reasoning", "math", "IF", "agentic"):
            by_cap[r["cap"]].append(r)

    summary: dict[str, dict] = {}
    for cap, cap_rows in sorted(by_cap.items()):
        teacher_seqs: dict[str, list[list[str]]] = defaultdict(list)
        # Also keep per-prompt tokenized docs for leave-one-prompt-out check
        per_prompt: list[dict[str, list[str]]] = []
        for r in cap_rows:
            p_docs: dict[str, list[str]] = {}
            for t, samples in r["responses"].items():
                toks: list[str] = []
                for s in samples:
                    if channel == "reasoning":
                        txt = s.get("reasoning") or ""
                    elif channel == "content":
                        txt = (
                            (s.get("content") or "")
                            + "\n"
                            + format_tool_calls(s.get("tool_calls"))
                        )
                    else:
                        txt = (
                            (s.get("reasoning") or "")
                            + "\n"
                            + (s.get("content") or "")
                            + "\n"
                            + format_tool_calls(s.get("tool_calls"))
                        )
                    toks.extend(regex_tokenize(txt))
                if toks:
                    teacher_seqs[t].append(toks)
                    p_docs[t] = toks
            per_prompt.append(p_docs)

        pmi = compute_pmi_weights(teacher_seqs, alpha=1.0, min_teacher_count=5)
        top_tokens = {
            t: sorted(w.items(), key=lambda kv: -kv[1])[:top_k]
            for t, w in sorted(pmi.items())
        }

        # Leave-one-prompt-out teacher separability using pure PMI score
        teachers = sorted(teacher_seqs.keys())
        correct = 0
        total = 0
        for hold_idx, p_docs in enumerate(per_prompt):
            loo_seqs: dict[str, list[list[str]]] = defaultdict(list)
            for idx, d in enumerate(per_prompt):
                if idx == hold_idx:
                    continue
                for t, toks in d.items():
                    loo_seqs[t].append(toks)
            loo_pmi = compute_pmi_weights(loo_seqs, alpha=1.0, min_teacher_count=5)
            for true_t, toks in p_docs.items():
                if len(toks) < 10:
                    continue
                scores = {}
                for cand_t in teachers:
                    w_map = loo_pmi.get(cand_t, {})
                    scores[cand_t] = sum(w_map.get(w, 0.0) for w in toks) / len(toks)
                pred_t = max(scores, key=lambda k: scores[k])
                if pred_t == true_t:
                    correct += 1
                total += 1

        summary[cap] = {
            "n_prompts": len(cap_rows),
            "teachers": teachers,
            "loo_accuracy": correct / max(1, total),
            "loo_correct": correct,
            "loo_total": total,
            "top_tokens": top_tokens,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Inspect teacher-only PMI signature tokens on Julia's probes."
    )
    ap.add_argument(
        "--probes",
        type=Path,
        default=Path("julia/divergence/probes_all.jsonl"),
        help="Path to julia/divergence/probes_all.jsonl",
    )
    ap.add_argument(
        "--channel",
        choices=("reasoning", "content", "all"),
        default="all",
        help="Which channel to extract signature tokens from.",
    )
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    res = analyze_julia_probes_pmi(args.probes, channel=args.channel, top_k=args.top_k)
    print(f"=== Teacher-Only PMI Signature Analysis ({args.channel} channel) ===")
    for cap, info in res.items():
        print(
            f"\n[{cap}] prompts={info['n_prompts']} | "
            f"LOO teacher-only accuracy = {info['loo_accuracy']:.1%} "
            f"({info['loo_correct']}/{info['loo_total']})"
        )
        for t, pairs in info["top_tokens"].items():
            tok_str = ", ".join(f"{tok}({w:.2f})" for tok, w in pairs)
            print(f"  {t:9s}: {tok_str}")


if __name__ == "__main__":
    main()

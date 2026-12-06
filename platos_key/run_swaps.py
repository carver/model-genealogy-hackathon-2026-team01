"""Plato's Key causal hidden-state swap interventions across distillation trajectories.

Tests functional interchangeability of factual keys (last subject token) between
base and distilled checkpoints (and across model families) under 6 intervention
regimes:
  1. self_swap:       Recipient's own key for donor subject X (upper bound)
  2. identity_swap:   Donor's raw key z_A(X) plugged straight in (within-family)
  3. shift_scale:     mu_B + s * (z_A(X) - mu_A)  (no rotation, within-family)
  4. procrustes_full: mu_B + s * R @ (z_A(X) - mu_A)  (Plato's Key exact map)
  5. procrustes_p64:  Plato's Key in top-64 principal components
  6. shuffled_ctrl:   Procrustes-mapped key from a random wrong fact (control)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_geometry import (  # noqa: E402
    apply_procrustes,
    apply_procrustes_orth,
    fit_procrustes_orth,
    fit_procrustes_thin,
)
from extract import check_answer_match, get_decoder_layers, local_snapshot  # noqa: E402
from facts import FactItem, build_facts, find_last_subject_token_index  # noqa: E402
from models_config import BY_SHORT  # noqa: E402


def build_swap_pairs(facts: list[FactItem], shared_mask: np.ndarray, max_per_donor: int = 3) -> list[tuple[int, int]]:
    """Deterministic within-relation (donor_idx, recipient_idx) test swap pairs."""
    by_rel: dict[str, list[int]] = {}
    for i, f in enumerate(facts):
        if f.split == "test" and shared_mask[i]:
            by_rel.setdefault(f.relation, []).append(i)
    pairs: list[tuple[int, int]] = []
    for rel, idxs in sorted(by_rel.items()):
        if len(idxs) < 2:
            continue
        for pos, d_idx in enumerate(idxs):
            added = 0
            for step in range(1, len(idxs)):
                r_idx = idxs[(pos + step) % len(idxs)]
                if facts[d_idx].answer.lower() != facts[r_idx].answer.lower():
                    pairs.append((d_idx, r_idx))
                    added += 1
                    if added >= max_per_donor:
                        break
    return pairs


@torch.no_grad()
def eval_swap_batch(
    model,
    tokenizer,
    layers,
    layer_idx: int,
    facts: list[FactItem],
    tok_facts: list[tuple[list[int], int]],
    swap_pairs: list[tuple[int, int]],
    mapped_donor_vecs: np.ndarray,  # (N_facts, d_B)
    batch_size: int = 32,
) -> dict:
    """Run causal hidden-state swap at `layer_idx` for all swap_pairs."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    n_pairs = len(swap_pairs)
    flip_donor = 0
    keep_recip = 0
    donor_prob_sum = 0.0
    recip_prob_sum = 0.0

    # Precompute answer first-token ids
    ans_tok_cache: dict[str, int | None] = {}
    for f in facts:
        if f.answer not in ans_tok_cache:
            t = tokenizer(" " + f.answer, add_special_tokens=False)["input_ids"]
            ans_tok_cache[f.answer] = t[0] if t else None

    for start in range(0, n_pairs, batch_size):
        batch = swap_pairs[start : start + batch_size]
        B = len(batch)
        recip_ids_list = [tok_facts[r_idx][0] for _, r_idx in batch]
        recip_spos = [tok_facts[r_idx][1] for _, r_idx in batch]
        max_l = max(len(x) for x in recip_ids_list)

        input_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda:0")
        attn_mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
        last_pos = torch.zeros(B, dtype=torch.long, device="cuda:0")
        for j, ids in enumerate(recip_ids_list):
            L = len(ids)
            input_ids[j, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[j, :L] = 1
            last_pos[j] = L - 1

        repl_np = np.stack([mapped_donor_vecs[d_idx] for d_idx, _ in batch], axis=0)
        repl_t = torch.tensor(repl_np, dtype=torch.bfloat16, device="cuda:0")
        spos_t = torch.tensor(recip_spos, dtype=torch.long, device="cuda:0")
        b_idx = torch.arange(B, device="cuda:0")

        def _swap_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[b_idx, spos_t, :] = repl_t.to(h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[b_idx, spos_t, :] = repl_t.to(h.dtype)
            return h

        hk = layers[layer_idx].register_forward_hook(_swap_hook)
        try:
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        finally:
            hk.remove()

        last_logits = logits[b_idx, last_pos].float()
        probs = torch.softmax(last_logits, dim=-1)
        top1_ids = last_logits.argmax(dim=-1).cpu().tolist()

        for j, (d_idx, r_idx) in enumerate(batch):
            pid = top1_ids[j]
            d_ans = facts[d_idx].answer
            r_ans = facts[r_idx].answer
            if check_answer_match(tokenizer, pid, d_ans):
                flip_donor += 1
            if check_answer_match(tokenizer, pid, r_ans):
                keep_recip += 1
            dt = ans_tok_cache[d_ans]
            rt = ans_tok_cache[r_ans]
            if dt is not None:
                donor_prob_sum += float(probs[j, dt].item())
            if rt is not None:
                recip_prob_sum += float(probs[j, rt].item())

        del logits, last_logits, probs

    return {
        "n_pairs": n_pairs,
        "transfer_acc": flip_donor / max(n_pairs, 1),
        "keep_orig_acc": keep_recip / max(n_pairs, 1),
        "mean_donor_prob": donor_prob_sum / max(n_pairs, 1),
        "mean_recip_prob": recip_prob_sum / max(n_pairs, 1),
    }


def run_recipient_group(
    recip_id: str,
    donor_ids: list[str],
    data_dir: Path,
    facts: list[FactItem],
    depth_fracs: list[float],
    batch_size: int = 32,
) -> list[dict]:
    spec_b = BY_SHORT[recip_id]
    snap = local_snapshot(spec_b.full_id)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(snap)
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False)
    model.eval()
    layers = get_decoder_layers(model)
    Lb = len(layers)
    tok_facts = [find_last_subject_token_index(tok, f) for f in facts]
    print(
        f"[swap recipient={recip_id}] loaded in {time.time() - t0:.1f}s (L={Lb})",
        flush=True,
    )

    fb = np.load(data_dir / "acts" / f"{recip_id}_facts.npz")
    Zb_all = fb["subj_acts"].astype(np.float32)  # (N, Lb, db)
    rec_b = fb["recalled"]
    tr_all = np.array([f.split == "train" for f in facts])

    rng = np.random.default_rng(42)
    results: list[dict] = []

    for donor_id in donor_ids:
        fa = np.load(data_dir / "acts" / f"{donor_id}_facts.npz")
        Za_all = fa["subj_acts"].astype(np.float32)  # (N, La, da)
        rec_a = fa["recalled"]
        La = Za_all.shape[1]
        same_family = BY_SHORT[donor_id].family == spec_b.family

        shared = rec_a & rec_b
        tr_shared = tr_all & shared
        te_shared = (~tr_all) & shared
        # Use shared recalled training facts when abundant; otherwise all 201 train facts
        # (no test leakage) so low-recall base checkpoints still get a clean Procrustes fit.
        tr_mask = tr_shared if int(tr_shared.sum()) >= 80 else tr_all
        eval_mask = shared if int(te_shared.sum()) >= 20 else rec_b
        swap_pairs = build_swap_pairs(facts, eval_mask, max_per_donor=3)
        # Dark memory candidates: facts donor recalls but recipient misses (same-fact rescue!)
        dark_idxs = [i for i in range(len(facts)) if (not tr_all[i]) and rec_a[i] and (not rec_b[i])]
        dark_pairs = [(i, i) for i in dark_idxs]
        n_train_fit = int(tr_mask.sum())
        n_test_shared = int(te_shared.sum())
        print(
            f"  pair {donor_id} -> {recip_id}: fit_tr={n_train_fit}, "
            f"shared_te={n_test_shared}, swap_pairs={len(swap_pairs)}, dark_cands={len(dark_pairs)}",
            flush=True,
        )

        # Build shuffled permutation on test facts for control
        perm = rng.permutation(len(facts))
        # Ensure perm[i] != i
        for idx in range(len(facts)):
            if perm[idx] == idx:
                perm[idx] = (idx + 1) % len(facts)

        pair_res = {
            "donor": donor_id,
            "recipient": recip_id,
            "same_family": same_family,
            "n_train_fit": n_train_fit,
            "n_train_shared": int(tr_shared.sum()),
            "n_test_shared": n_test_shared,
            "n_swap_pairs": len(swap_pairs),
            "n_dark_cands": len(dark_pairs),
            "by_depth": [],
        }

        for df in depth_fracs:
            la = int(round(df * (La - 1)))
            lb = int(round(df * (Lb - 1)))
            Za = Za_all[:, la, :]
            Zb = Zb_all[:, lb, :]

            # 1. Self-swap ceiling (recipient's own key)
            m_self = eval_swap_batch(model, tok, layers, lb, facts, tok_facts, swap_pairs, Zb, batch_size)

            # 2. Procrustes full (Plato's Key thin-SVD, plus norm-matched for cross-family / finite-N)
            fit_full = fit_procrustes_thin(Za[tr_mask], Zb[tr_mask], pca_k=None)
            Z_proc_full = apply_procrustes(Za, fit_full, match_norm=True)
            m_proc = eval_swap_batch(
                model,
                tok,
                layers,
                lb,
                facts,
                tok_facts,
                swap_pairs,
                Z_proc_full,
                batch_size,
            )

            # 3. Procrustes PCA-64 (norm-matched)
            fit_p64 = fit_procrustes_thin(Za[tr_mask], Zb[tr_mask], pca_k=64)
            Z_proc_p64 = apply_procrustes(Za, fit_p64, match_norm=True)
            m_p64 = eval_swap_batch(
                model,
                tok,
                layers,
                lb,
                facts,
                tok_facts,
                swap_pairs,
                Z_proc_p64,
                batch_size,
            )

            # 4. Shuffled control (Procrustes-mapped wrong-fact key)
            m_ctrl = eval_swap_batch(
                model,
                tok,
                layers,
                lb,
                facts,
                tok_facts,
                swap_pairs,
                Z_proc_full[perm],
                batch_size,
            )

            entry = {
                "depth_frac": df,
                "layer_a": la,
                "layer_b": lb,
                "self_swap": m_self,
                "procrustes_full": m_proc,
                "procrustes_pca64": m_p64,
                "shuffled_ctrl": m_ctrl,
            }

            if same_family:
                # 5. Exact full-dim orthogonal Procrustes O(d) (preserves unseen complement)
                fit_orth = fit_procrustes_orth(Za[tr_mask], Zb[tr_mask])
                Z_proc_orth = apply_procrustes_orth(Za, fit_orth)
                m_orth = eval_swap_batch(
                    model,
                    tok,
                    layers,
                    lb,
                    facts,
                    tok_facts,
                    swap_pairs,
                    Z_proc_orth,
                    batch_size,
                )
                # 6. Identity (raw unrotated donor key)
                m_id = eval_swap_batch(model, tok, layers, lb, facts, tok_facts, swap_pairs, Za, batch_size)
                # 7. Shift + global scale only (no rotation!)
                mu_a = Za[tr_mask].mean(axis=0)
                mu_b = Zb[tr_mask].mean(axis=0)
                s = float(np.linalg.norm(Zb[tr_mask] - mu_b, "fro") / (np.linalg.norm(Za[tr_mask] - mu_a, "fro") + 1e-12))
                Z_ss = mu_b + s * (Za - mu_a)
                m_ss = eval_swap_batch(
                    model,
                    tok,
                    layers,
                    lb,
                    facts,
                    tok_facts,
                    swap_pairs,
                    Z_ss,
                    batch_size,
                )
                entry["procrustes_orth"] = m_orth
                entry["identity_swap"] = m_id
                entry["shift_scale_swap"] = m_ss

            # Dark-memory rescue (same-fact injection on recipient misses) when >= 5 candidates
            if len(dark_pairs) >= 5:
                dm = {
                    "procrustes_full": eval_swap_batch(
                        model,
                        tok,
                        layers,
                        lb,
                        facts,
                        tok_facts,
                        dark_pairs,
                        Z_proc_full,
                        batch_size,
                    ),
                    "shuffled_ctrl": eval_swap_batch(
                        model,
                        tok,
                        layers,
                        lb,
                        facts,
                        tok_facts,
                        dark_pairs,
                        Z_proc_full[perm],
                        batch_size,
                    ),
                }
                if same_family:
                    dm["identity_swap"] = eval_swap_batch(
                        model,
                        tok,
                        layers,
                        lb,
                        facts,
                        tok_facts,
                        dark_pairs,
                        Za,
                        batch_size,
                    )
                    dm["procrustes_orth"] = eval_swap_batch(
                        model,
                        tok,
                        layers,
                        lb,
                        facts,
                        tok_facts,
                        dark_pairs,
                        Z_proc_orth,
                        batch_size,
                    )
                entry["dark_memory"] = dm

            pair_res["by_depth"].append(entry)

        # Print best layer summary
        best_p = max(pair_res["by_depth"], key=lambda x: x["procrustes_full"]["transfer_acc"])
        msg = (
            f"    best @ depth={best_p['depth_frac']:.2f} (L{best_p['layer_a']}->L{best_p['layer_b']}): "
            f"self={best_p['self_swap']['transfer_acc'] * 100:.1f}%, "
            f"proc={best_p['procrustes_full']['transfer_acc'] * 100:.1f}%, "
            f"p64={best_p['procrustes_pca64']['transfer_acc'] * 100:.1f}%, "
            f"ctrl={best_p['shuffled_ctrl']['transfer_acc'] * 100:.1f}%"
        )
        if same_family:
            msg += (
                f", orth={best_p['procrustes_orth']['transfer_acc'] * 100:.1f}%, "
                f"id={best_p['identity_swap']['transfer_acc'] * 100:.1f}%, "
                f"shift+scale={best_p['shift_scale_swap']['transfer_acc'] * 100:.1f}%"
            )
        print(msg, flush=True)
        results.append(pair_res)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


# Default experiment suite grouped by Recipient so each model loads only ONCE
SWAP_SUITES: dict[str, dict[str, list[str]]] = {
    "apertus8b": {
        # Base receiving from every step of the dose ramp + cross-family Gemma donors
        "de732cc1": ["9bce30de", "7bfc4833", "62760775", "f4d6b90b"],
        # Late distilled receiving from earlier steps
        "62760775": ["de732cc1", "9bce30de", "7bfc4833", "f4d6b90b"],
    },
    "gemma12b": {
        # Base receiving from Stage 1, Stage 2 SFT vs OPD, RL (also tests dark-memory unlocking!)
        "1332faaf": [
            "c6777ca8",
            "7bb2dbb1",
            "378bfb1c",
            "a39835e0",
            "5ba3ff6b",
            "81ae97f2",
            "d0f25bd6",
            "9870ba1a",
        ],
        # Stage 2 A1->B1 SFT receiving from Base, parent A1, sibling OPD, sibling ergo, RL twin, A2->B1
        "378bfb1c": [
            "1332faaf",
            "c6777ca8",
            "a39835e0",
            "5ba3ff6b",
            "81ae97f2",
            "9870ba1a",
            "d0f25bd6",
            "e1242b3c",
        ],
        # Stage 2 A1->B2 OPD (highest recall 62%) receiving from Base, parent A1, SFT sibling B1, ergo B3/B4, RL
        "a39835e0": [
            "1332faaf",
            "c6777ca8",
            "378bfb1c",
            "5ba3ff6b",
            "81ae97f2",
            "038c3edb",
        ],
    },
    "gemma31b": {
        # Public Base receiving from 50M, ~104M, 250M, 250M+RL
        "f1321ca9": ["fc7a68f0", "13b7febb", "d3b3835d", "379dbc2a"],
        # Public 250M receiving from Base, 50M, ~104M, 250M+RL
        "d3b3835d": ["f1321ca9", "fc7a68f0", "13b7febb", "379dbc2a"],
    },
    "cross_family": {
        # Apertus Base & Distilled(large) receiving from Gemma12B and Gemma31B (Base vs Distilled-on-large!)
        "de732cc1": ["1332faaf", "c6777ca8", "7bb2dbb1", "f1321ca9", "d3b3835d"],
        "62760775": ["1332faaf", "c6777ca8", "7bb2dbb1", "f1321ca9", "d3b3835d"],
        # Gemma12B Base & A2 receiving from Apertus Base & Distilled(large) and Gemma31B
        "1332faaf": ["de732cc1", "62760775", "f1321ca9", "d3b3835d"],
        "7bb2dbb1": ["de732cc1", "62760775", "f1321ca9", "d3b3835d"],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SWAP_SUITES), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    facts = build_facts()
    # 8 depths spanning Plato's Key sweet spot (18% - 62% depth)
    depth_fracs = [0.18, 0.24, 0.30, 0.36, 0.42, 0.50, 0.58, 0.66]

    suite_map = SWAP_SUITES[args.suite]
    all_results: list[dict] = []
    for recip_id, donor_ids in suite_map.items():
        # Filter to donors with extracted activations
        valid_donors = [d for d in donor_ids if (args.data / "acts" / f"{d}_facts.npz").exists()]
        if not valid_donors or not (args.data / "acts" / f"{recip_id}_facts.npz").exists():
            print(f"[skip] recipient {recip_id} or donors missing", flush=True)
            continue
        bs = min(args.batch_size, 16) if BY_SHORT[recip_id].family == "gemma31b" else args.batch_size
        res = run_recipient_group(recip_id, valid_donors, args.data, facts, depth_fracs, batch_size=bs)
        all_results.extend(res)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"swaps_{args.suite}.json"
    out_file.write_text(json.dumps(all_results, indent=2))
    print(f"Wrote {out_file}", flush=True)


if __name__ == "__main__":
    main()

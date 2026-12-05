"""Comprehensive Principled Ablation Suite for Model Genealogy Attribution.

Evaluates 7 controlled ablations with ZERO hardcoded private model IDs:
  1. full             : Complete pipeline (Pythagorean DAG + Thinking Logprobs + SCOUT + sqrt(M) tokens)
  2. no_base          : 100% Base-Free 3-Point Pythagorean DAG + RL/behavioral orientation
                        (ZERO external base weights/logprobs: never touches gpt-oss-20b or Llama-3.1-70B!)
  3. no_scout         : Drop thinking-channel SCOUT/TF-IDF generations (scout = {})
  4. content_only     : Replace think_mean / full_mean / full_f128 with content_mean (tests thinking localization!)
  5. no_tokens        : Calibrated probabilities only (no {"mean": M} token volumes)
  6. no_weights       : Pure behavioral only (Thinking Logprobs + SCOUT, ZERO weight samples!)
  7. lofo             : Strict Leave-One-Family-Out across all 9 public students

For every ablation, writes both `loo_<name>.json` (strict LOO on 9 public students) and
`full_<name>.json` (all 43 students) into `--out-dir`, plus prints exact agreement metrics
against the full pipeline on all 34 private students.

Usage:
    python bobby/ablations.py --out-dir ~/bobby/ablations
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import fuse_predict as fp


# ---------------------------------------------------------------------------
# Wrapper: Content-Only LogprobStore (Ablation: no thinking channel!)
# ---------------------------------------------------------------------------


class ContentOnlyLogprobStore(fp.LogprobStore):
    """Ablation wrapper: forces every logprob query to use content_mean only."""

    def mat(self, sid: str, metric: str = "full_mean") -> np.ndarray:
        return super().mat(sid, metric="content_mean")

    def paired_excess_tstat(
        self,
        sid_hi: str,
        sid_lo: str,
        cap: str,
        teacher: str,
        metric: str | None = None,
        max_prompt_chars: int | None = None,
    ) -> tuple[float, float, float]:
        return super().paired_excess_tstat(
            sid_hi, sid_lo, cap, teacher, metric="content_mean", max_prompt_chars=max_prompt_chars
        )


# ---------------------------------------------------------------------------
# Ablation 2: 100% Base-Free 3-Point Pythagorean Geometry & Attribution
# (ZERO external base weights or logprobs!)
# ---------------------------------------------------------------------------


def build_base_free_geometry(
    fam_name: str,
    fam_info: dict[str, Any],
    sample_dir: Path,
    lp: fp.LogprobStore,
    scout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build family causal DAG using ONLY challenge-student weights & pairwise differences.

    Never loads any external base model (e.g. gpt-oss-20b, Meta-Llama-3.1-70B-Instruct)
    and never reads families.json RMS or labels!
    """
    students: list[str] = list(fam_info["students"])
    v_all = {s: fp.load_sample_tensors(sample_dir, fp.short_full(s)) for s in students}
    common_keys = sorted(
        k
        for k in v_all[students[0]]
        if all(k in v_all[s] and v_all[s][k].shape == v_all[students[0]][k].shape for s in students)
    )
    # Reference scale: median tensor std across students (100% base-free)
    ref_std = {k: max(float(np.median([np.std(v_all[s][k]) for s in students])), 1e-6) for k in common_keys}
    raw_vecs = {s: np.concatenate([v_all[s][k] / ref_std[k] for k in common_keys]) for s in students}
    mean_v = np.mean(list(raw_vecs.values()), axis=0)
    W = {s: raw_vecs[s] - mean_v for s in students}

    def dist(sa: str, sb: str) -> float:
        d = W[sb] - W[sa]
        return float(np.sqrt(np.mean(d * d)))

    def embed_layers_ratio(sa: str, sb: str) -> float:
        embs, lays = [], []
        va, vb = v_all[sa], v_all[sb]
        for k in common_keys:
            rn = float(np.sqrt(np.mean((vb[k] - va[k]) ** 2))) / ref_std[k]
            if "embed" in k or "lm_head" in k:
                embs.append(rn)
            elif "layers." in k:
                lays.append(rn)
        if not embs or not lays:
            return 1.0
        return float(np.mean(embs)) / (float(np.mean(lays)) + 1e-9)

    # 1. Unsupervised in-challenge base detection (NO labels, NO families.json RMS!)
    #    Check A: unique student with >1.1x median tensor count (unpruned multimodal vision tower)
    #    Check B: unique student whose mean thinking-channel logprob across reasoning teachers is
    #             >0.50 below ALL other students (base->CoT jump)
    key_counts = {}
    for s in students:
        f = next(f for f in sample_dir.iterdir() if fp.short_full(s) in f.name)
        key_counts[s] = sum(1 for k in np.load(f).files if not k.endswith("::shape"))
    med_k = float(np.median(list(key_counts.values())))
    base_sid: str | None = None
    extra = [s for s, cnt in key_counts.items() if cnt > med_k * 1.1]
    if len(extra) == 1:
        base_sid = extra[0]
    else:
        r_idx = [fp.T_IDX[t] for t in fp.REASONING_TEACHERS]
        # Use think_mean on reasoning/math/agentic (immune to IF <thought>-dropping!)
        mean_th = {}
        for s in students:
            M = lp.mat(s, "think_mean")[:2, r_idx]  # reasoning + math thinking blocks
            mean_th[s] = float(np.nanmean(M))
        s_min = min(students, key=lambda s: mean_th[s])
        gaps = [mean_th[x] - mean_th[s_min] for x in students if x != s_min]
        if gaps and min(gaps) > 0.50:
            base_sid = s_min

    # 2. Pairwise RL-twin clustering (100% base-free!)
    distilled = [s for s in students if s != base_sid]
    parent_uf = {s: s for s in distilled}

    def find(x: str) -> str:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent_uf[ry] = rx

    rl_edges: list[tuple[str, str, float, float]] = []
    for i, sa in enumerate(distilled):
        for sb in distilled[i + 1 :]:
            dab = dist(sa, sb)
            rab = embed_layers_ratio(sa, sb)
            D = lp.mat(sb, "full_mean") - lp.mat(sa, "full_mean")
            Dc = D - np.nanmean(D, axis=1, keepdims=True)
            max_dc = float(np.nanmax(np.abs(Dc)))
            # Pure pairwise RL twin test:
            # - Low embed/layers (<0.38) + small step RMS (<0.0045), OR
            # - Very flat centered logprobs (max_dc < 0.14) + very small step (<0.0022) (gpt-oss native RL)
            if (rab < 0.38 and dab < 0.0045) or (max_dc < 0.14 and dab < 0.0022):
                union(sa, sb)
                rl_edges.append((sa, sb, dab, rab))

    chains: dict[str, list[str]] = defaultdict(list)
    for s in distilled:
        chains[find(s)].append(s)

    # Pick RL0 representative inside each RL chain:
    # If base_sid exists, smallest dist(base_sid, x); otherwise closest to other chains (RL moves AWAY from trunk!)
    new_chains: dict[str, list[str]] = {}
    for members in chains.values():
        if len(members) == 1:
            rep = members[0]
            ordered_m = members
        elif base_sid is not None:
            ordered_m = sorted(members, key=lambda x: dist(base_sid, x))
            rep = ordered_m[0]
        else:
            other_nodes = [x for x in distilled if x not in members]
            ordered_m = sorted(
                members, key=lambda x: float(np.mean([dist(x, o) for o in other_nodes])) if other_nodes else 0.0
            )
            rep = ordered_m[0]
        new_chains[rep] = ordered_m
    chains = new_chains
    reps = list(chains.keys())

    # 3. 3-Point Pythagorean Causal Graph (ZERO base needed!)
    #    Case A: base_sid was detected inside the challenge students -> use exact distances from base_sid
    #    Case B: NO base in challenge students (gpt-oss, llama70b) -> pure 3-point Pythagorean chain!
    rms_map: dict[str, float] = {}
    dvecs: dict[str, np.ndarray] = {}
    cos_mat: dict[str, dict[str, float]] = {a: {b: 0.0 for b in students} for a in students}
    cont_edges: list[tuple[str, str, float, float]] = []
    stage_parents: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)
    stage_children: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)

    if base_sid is not None:
        # In-challenge base detected unsupervised -> recover full geometry relative to base_sid!
        for s in students:
            if s == base_sid:
                dvecs[s] = np.zeros(1, dtype=np.float32)
                rms_map[s] = 0.0
            else:
                dv = W[s] - W[base_sid]
                dvecs[s] = dv
                rms_map[s] = float(np.sqrt(np.mean(dv * dv)))
        for a in students:
            for b in students:
                if rms_map[a] > 1e-9 and rms_map[b] > 1e-9:
                    cos_mat[a][b] = float(
                        np.dot(dvecs[a], dvecs[b])
                        / (np.linalg.norm(dvecs[a]) * np.linalg.norm(dvecs[b]) + 1e-12)
                    )
        reps.sort(key=lambda s: rms_map[s])
        stage_raw = []
        for a in reps:
            for b in reps:
                if rms_map[a] >= rms_map[b]:
                    continue
                c = cos_mat[a][b]
                q = rms_map[a] / rms_map[b]
                step = dvecs[b] - dvecs[a]
                sn = float(np.linalg.norm(step))
                if sn < 1e-9:
                    continue
                sc = float(np.dot(dvecs[a], step) / (float(np.linalg.norm(dvecs[a])) * sn + 1e-12))
                if sc < -0.08:
                    continue
                if c >= 0.65 and c > q + 0.08 and sc > 0.25:
                    cont_edges.append((a, b, c, q))
                elif c >= 0.35 and abs(c - q) <= 0.06:
                    stage_raw.append((a, b, c, q, embed_layers_ratio(a, b)))
        reach: dict[str, set[str]] = defaultdict(set)
        for a, b, _, _, _ in stage_raw:
            reach[a].add(b)
        for a, b, c, q, rho in stage_raw:
            if any(b in reach[m] for m in reach[a] if m != b):
                continue
            stage_parents[b].append((a, c, q, rho))
            stage_children[a].append((b, c, q, rho))
    else:
        # TRUE BASE-FREE CASE (NO base model in challenge OR externally!):
        # Find 3-point Pythagorean middle node(s): cos(W_b - W_a, W_c - W_b) ~ 0
        middle_votes: dict[str, int] = defaultdict(int)
        orth_triples = []
        for i, a in enumerate(reps):
            for b in reps:
                if b == a:
                    continue
                for c in reps[i + 1 :]:
                    if c == b:
                        continue
                    v1, v2 = W[b] - W[a], W[c] - W[b]
                    cos12 = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
                    if abs(cos12) <= 0.15:
                        orth_triples.append((a, b, c, cos12))
                        middle_votes[b] += 1

        if len(reps) == 3 and orth_triples:
            a, b, c, _ = min(orth_triples, key=lambda x: abs(x[3]))
            # Orient arrow of time (a -> b -> c vs c -> b -> a) WITHOUT base model:
            # Rule 1 (RL arrow): endpoint with an RL twin (len(chains[end]) > 1) is the downstream Stage-3 end!
            if len(chains[a]) > len(chains[c]):
                ordered = [c, b, a]
            elif len(chains[c]) > len(chains[a]):
                ordered = [a, b, c]
            else:
                # Rule 2 (Second Law of Sequential Distillation — Teacher Mixture Entropy Arrow, ZERO base!):
                # Stage 1 (single teacher) has lower teacher-mixture entropy (higher peak/mean SCOUT TF-IDF
                # purity across capabilities) than Stage K (mixture of K distinct teachers)!
                def purity(sid: str) -> float:
                    if not scout:
                        return 0.0
                    tops = []
                    for cap in fp.CAPS:
                        tf = fp.scout_tfidf(scout, sid, cap)
                        if tf:
                            tops.append(max(tf.values()))
                    return float(np.mean(tops)) if tops else 0.0

                ordered = [a, b, c] if purity(a) >= purity(c) else [c, b, a]

            # Assign synthetic increasing pseudo-RMS along the oriented chain
            for idx, r in enumerate(ordered):
                for m_idx, m in enumerate(chains[r]):
                    rms_map[m] = 0.005 * (idx + 1) + 0.0005 * m_idx
                    dvecs[m] = W[m]
            reps = ordered
            for idx in range(len(ordered) - 1):
                par, ch = ordered[idx], ordered[idx + 1]
                rho_pc = embed_layers_ratio(par, ch)
                stage_parents[ch].append((par, 0.75, 0.75, rho_pc))
                stage_children[par].append((ch, 0.75, 0.75, rho_pc))
        else:
            for idx, r in enumerate(reps):
                for m in chains[r]:
                    rms_map[m] = 0.01 * (idx + 1)
                    dvecs[m] = W[m]

    return {
        "name": fam_name,
        "base_sid": base_sid,
        "base_is_student": base_sid is not None,
        "students": students,
        "distilled": distilled,
        "rms": rms_map,
        "cos": cos_mat,
        "dvecs": dvecs,
        "embed_layers_ratio": embed_layers_ratio,
        "chains": dict(chains),
        "rep_of": {s: rep for rep, ms in chains.items() for s in ms},
        "reps": reps,
        "rl_edges": rl_edges,
        "cont_edges": cont_edges,
        "stage_parents": dict(stage_parents),
        "stage_children": dict(stage_children),
    }


def solve_family_base_free(
    geo: dict[str, Any],
    pub_labels: dict[str, dict[str, dict[str, float]]],
    all_geos: dict[str, dict[str, Any]],
    lp: fp.LogprobStore,
    scout: dict[str, Any],
    explain_lines: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Attribute a family using ZERO external base model (weights or logprobs)."""
    # If an in-challenge base was auto-detected (gemma4, gemma4u, apertus1p5),
    # fuse_predict.solve_family already uses zero external base!
    # For Apertus (cont_edges, zero pub labels), also ensure zero base SCOUT usage.
    if geo["base_sid"] is not None:
        return fp.solve_family(geo, pub_labels, all_geos, lp, scout, explain_lines)

    # TRUE BASE-FREE CHAIN (gpt_oss, llama70b — NO base weights AND NO base logprobs!):
    fam_name = geo["name"]
    explain_lines.append(f"\n=== BASE-FREE FAMILY: {fam_name} (n={len(geo['students'])}) ===")
    chain_pub: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for rep, members in geo["chains"].items():
        for m in members:
            if m in pub_labels and any(pub_labels[m].get(c) for c in fp.CAPS):
                y, tok = fp.label_dict_to_arrays(pub_labels[m])
                chain_pub[rep] = (m, y, tok)
                break

    ordered = list(geo["reps"])  # [S_0, S_1, ..., S_K] oriented by RL/coverage arrow!
    rep_P: dict[str, np.ndarray] = {}
    rep_T: dict[str, np.ndarray] = {}

    if chain_pub:
        # Anchored base-free sequential chain (e.g., gpt-oss 9e85->d137->5ea7, Llama-70B 9a2b->fb32->fe28)
        for rep, (m_pub, y, tok) in chain_pub.items():
            rep_P[rep] = np.where(y > 0.5, 0.99, 0.0)
            rep_T[rep] = tok.copy()

        # Assign entry stages purely from student-to-student step diffs (k >= 1) + set elimination for k = 0!
        v_pub = max(chain_pub.keys(), key=lambda r: ordered.index(r))
        _, y_pub, tok_pub = chain_pub[v_pub]
        K = ordered.index(v_pub)
        active_cells = [(i, j) for i in range(4) for j in range(9) if y_pub[i, j] > 0.5]

        # Score stages k = 1..K using ONLY student-to-student diff (ordered[k] - ordered[k-1])!
        # Score stage k = 0 using ONLY standalone SCOUT/TF-IDF on ordered[0] (ZERO base logprobs!)
        stage_scores = np.zeros((len(active_cells), K + 1), dtype=np.float64)
        for k in range(1, K + 1):
            D_full = lp.mat(ordered[k], "full_mean") - lp.mat(ordered[k - 1], "full_mean")
            D_full -= np.nanmean(D_full, axis=1, keepdims=True)
            for idx, (i, j) in enumerate(active_cells):
                row_std = float(np.nanstd(D_full[i])) + 1e-6
                stage_scores[idx, k] = float(D_full[i, j]) / row_std
        # Stage 0: pure standalone SCOUT TF-IDF on ordered[0] (no base!)
        for idx, (i, j) in enumerate(active_cells):
            tf0 = fp.scout_tfidf(scout, ordered[0], fp.CAPS[i])
            stage_scores[idx, 0] = 3.0 * tf0.get(fp.TEACHERS[j], 0.0)

        entry_stage: dict[tuple[int, int], int] = {}
        if len(active_cells) == K + 1 and K + 1 <= 5:
            import itertools

            best_perm = max(
                itertools.permutations(range(K + 1)),
                key=lambda perm: sum(stage_scores[idx, perm[idx]] for idx in range(K + 1)),
            )
            for idx, cell in enumerate(active_cells):
                entry_stage[cell] = best_perm[idx]
        else:
            for idx, cell in enumerate(active_cells):
                entry_stage[cell] = int(np.argmax(stage_scores[idx]))

        for k in range(K):
            sk = ordered[k]
            Pk = np.zeros((4, 9), dtype=np.float64)
            Tk = np.zeros((4, 9), dtype=np.float64)
            kept = []
            for cell, est in entry_stage.items():
                if est <= k:
                    Pk[cell] = 0.98
                    Tk[cell] = tok_pub[cell]
                    kept.append(f"{fp.CAPS[cell[0]]}:{fp.TEACHERS[cell[1]]}")
            rep_P[sk] = Pk
            rep_T[sk] = Tk
            explain_lines.append(f"  [BASE-FREE STAGE {k+1}/{K+1}] {fp.short8(sk)}: active={kept}")
    else:
        # ZERO PUBLIC ANCHORS AND ZERO BASE MODEL (e.g. strict --loo on fe289b95, or --lofo on gpt-oss!)
        # Stage 0: standalone SCOUT TF-IDF peak (cap, teacher) on ordered[0] (zero base!)
        # Stage k>=1: pure student-to-student diff (ordered[k] - ordered[k-1]) + SCOUT lift!
        solved_P: dict[str, np.ndarray] = {}
        for k, rep in enumerate(ordered):
            if k == 0:
                best_cell = (0, 0)
                best_val = -1e9
                for i, c in enumerate(fp.CAPS):
                    tf0 = fp.scout_tfidf(scout, rep, c)
                    for j, t in enumerate(fp.TEACHERS):
                        v = tf0.get(t, 0.0)
                        if v > best_val:
                            best_val = v
                            best_cell = (i, j)
                P = np.zeros((4, 9), dtype=np.float64)
                P[best_cell] = 0.85
                solved_P[rep] = P
                explain_lines.append(
                    f"  [BASE-FREE UNLABELED S1] {fp.short8(rep)}: {fp.CAPS[best_cell[0]]}:{fp.TEACHERS[best_cell[1]]} (scout={best_val:.2f})"
                )
            else:
                par = ordered[k - 1]
                P = solved_P[par].copy()
                D = lp.mat(rep, "full_mean") - lp.mat(par, "full_mean")
                Dc = D - np.nanmean(D, axis=1, keepdims=True)
                best_cell = (0, 0)
                best_val = -1e9
                for i in range(4):
                    if P[i].max() > 0.5:
                        continue
                    tf_r_map = fp.scout_tfidf(scout, rep, fp.CAPS[i])
                    tf_p_map = fp.scout_tfidf(scout, par, fp.CAPS[i])
                    for j in range(9):
                        val = float(Dc[i, j])
                        if tf_r_map:
                            val += 0.45 * (tf_r_map.get(fp.TEACHERS[j], 0.0) - 0.5 * tf_p_map.get(fp.TEACHERS[j], 0.0))
                        if P[:, j].max() > 0.5:
                            val -= 0.06
                        if val > best_val:
                            best_val = val
                            best_cell = (i, j)
                if best_val > 0.04:
                    P[best_cell] = 0.85
                solved_P[rep] = P
                explain_lines.append(
                    f"  [BASE-FREE UNLABELED S{k+1}] {fp.short8(par)}->{fp.short8(rep)}: +{fp.CAPS[best_cell[0]]}:{fp.TEACHERS[best_cell[1]]} (score={best_val:+.3f})"
                )
        for rep in ordered:
            rep_P[rep] = solved_P[rep]
            rep_T[rep] = np.zeros((4, 9), dtype=np.float64)

    out_P, out_T = {}, {}
    for s in geo["students"]:
        r = geo["rep_of"][s]
        out_P[s] = rep_P[r].copy()
        out_T[s] = rep_T[r].copy()
    return out_P, out_T


# ---------------------------------------------------------------------------
# Ablation 6: Pure Behavioral Only (ZERO weight samples!)
# ---------------------------------------------------------------------------


def solve_no_weights(
    challenge: dict[str, Any],
    pub_labels: dict[str, dict[str, dict[str, float]]],
    lp: fp.LogprobStore,
    scout: dict[str, Any],
    target_sids: list[str],
) -> dict[str, Any]:
    """Predict purely from thinking logprobs + SCOUT (ZERO weight files, ZERO family geometry!)."""
    # Build per-student behavioral feature vector: row-centered full_f128 (36d) + SCOUT tfidf (36d)
    def feat(sid: str) -> np.ndarray:
        M = lp.mat(sid, "full_f128")
        Mc = M - np.nanmean(M, axis=1, keepdims=True)
        Mc = np.nan_to_num(Mc, nan=0.0)
        S = np.zeros((4, 9), dtype=np.float64)
        for i, c in enumerate(fp.CAPS):
            tf = fp.scout_tfidf(scout, sid, c)
            for j, t in enumerate(fp.TEACHERS):
                S[i, j] = tf.get(t, 0.0)
        return np.concatenate([Mc.ravel(), 2.0 * S.ravel()])

    # Fit per-(cap, teacher) ridge/cosine similarity & base-detector from training public students
    train_sids = list(pub_labels.keys())
    train_feats = {s: feat(s) for s in train_sids}
    train_Y = {s: fp.label_dict_to_arrays(pub_labels[s])[0] for s in train_sids}
    r_idx = [fp.T_IDX[t] for t in fp.REASONING_TEACHERS]
    base_th_vals = [float(np.nanmean(lp.mat(s, "think_mean")[:2, r_idx])) for s in train_sids if train_Y[s].sum() == 0]
    dist_th_vals = [float(np.nanmean(lp.mat(s, "think_mean")[:2, r_idx])) for s in train_sids if train_Y[s].sum() > 0]
    th_cut = 0.5 * (max(base_th_vals) + min(dist_th_vals)) if (base_th_vals and dist_th_vals) else -2.0

    # Also compute global teacher baseline bias on double-centered full_f128 across training distilled students
    preds: dict[str, Any] = {}
    for sid in target_sids:
        # Check if empty base purely from thinking-channel logprob
        th_val = float(np.nanmean(lp.mat(sid, "think_mean")[:2, r_idx]))
        if th_val < th_cut:
            preds[sid] = {}
            continue
        f_s = feat(sid)
        # Soft kNN in behavioral space (excluding self if in train)
        sims = []
        for ts in train_sids:
            if ts == sid or train_Y[ts].sum() == 0:
                continue
            ft = train_feats[ts]
            sim = float(np.dot(f_s, ft) / (np.linalg.norm(f_s) * np.linalg.norm(ft) + 1e-9))
            sims.append((sim, ts))
        sims.sort(reverse=True)
        # Blend top behavioral neighbors with standalone SCOUT TF-IDF posterior
        w_sum = 0.0
        P = np.zeros((4, 9), dtype=np.float64)
        for sim, ts in sims[:3]:
            w = math.exp(6.0 * sim)
            P += w * train_Y[ts]
            w_sum += w
        if w_sum > 0:
            P /= w_sum
        S = np.zeros((4, 9), dtype=np.float64)
        for i, c in enumerate(fp.CAPS):
            tf = fp.scout_tfidf(scout, sid, c)
            for j, t in enumerate(fp.TEACHERS):
                S[i, j] = tf.get(t, 0.0)
        P_blend = np.clip(0.55 * P + 0.45 * S, 0.0, 0.95)
        preds[sid] = fp.format_student_pred(P_blend, np.zeros((4, 9)), tok_thresh=1.01)
    return preds


# ---------------------------------------------------------------------------
# Agreement helper on the 34 private students
# ---------------------------------------------------------------------------


def binary_agreement(pred_a: dict[str, Any], pred_b: dict[str, Any], sids: list[str]) -> tuple[float, int, int]:
    """Compare binary active cells (p >= 0.5 or dict) between two prediction files."""
    tp = fp_c = fn_c = exact_models = 0
    for s in sids:
        sa, sb = set(), set()
        for c, tmap in pred_a.get(s, {}).items():
            for t, v in tmap.items():
                if isinstance(v, dict) or float(v) >= 0.5:
                    sa.add((c, t))
        for c, tmap in pred_b.get(s, {}).items():
            for t, v in tmap.items():
                if isinstance(v, dict) or float(v) >= 0.5:
                    sb.add((c, t))
        if sa == sb:
            exact_models += 1
        tp += len(sa & sb)
        fp_c += len(sa - sb)
        fn_c += len(sb - sa)
    f1 = 2 * tp / max(2 * tp + fp_c + fn_c, 1)
    return f1, exact_models, len(sids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path.home() / "bobby/ablations"))
    ap.add_argument("--wdiff-dir", default=str(Path.home() / "wdiff"))
    ap.add_argument("--logprobs-dir", default=str(Path.home() / "bobby/think_logprobs"))
    ap.add_argument("--scout-json", default=str(Path.home() / "bobby/scout_all.json"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wdir = Path(args.wdiff_dir)
    fam_json = json.load(open(wdir / "families.json"))
    challenge = json.load(open(wdir / "challenge.json"))["students"]
    sample_dir = wdir / "samples"
    prompts_path = next(
        (p for p in [wdir / "prompts.jsonl", Path.home() / "model-genealogy/data/prompts.jsonl"] if p.exists()),
        None,
    )
    lp_full = fp.LogprobStore(Path(args.logprobs_dir), prompts_path=prompts_path)
    lp_content = ContentOnlyLogprobStore(Path(args.logprobs_dir), prompts_path=prompts_path)
    scout_full = json.load(open(args.scout_json)) if Path(args.scout_json).exists() else {}

    all_pub = {sid: lab for fd in fam_json.values() for sid, lab in fd.get("labels", {}).items() if lab is not None}
    pub_sids = [s for s, m in challenge.items() if m["split"] == "public"]
    priv_sids = [s for s, m in challenge.items() if m["split"] == "private"]

    geos_full = {fn: fp.build_family_geometry(fn, fi, sample_dir, lp_full) for fn, fi in fam_json.items()}
    geos_bf = {fn: build_base_free_geometry(fn, fi, sample_dir, lp_full, scout=scout_full) for fn, fi in fam_json.items()}
    geos_content = {fn: fp.build_family_geometry(fn, fi, sample_dir, lp_content) for fn, fi in fam_json.items()}
    fam_of = {s: fn for fn, g in geos_full.items() for s in g["students"]}

    def run_variant(name: str, geos: dict[str, Any], lp_use: Any, scout_use: Any, solver: Any, no_tokens: bool = False, lofo: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        loo_preds: dict[str, Any] = {}
        full_preds: dict[str, Any] = {}
        exp: list[str] = []
        for sid in pub_sids:
            f = fam_of[sid]
            train_pub = {k: v for k, v in all_pub.items() if (fam_of[k] != f if lofo else k != sid)}
            Pm, Tm = solver(geos[f], train_pub, geos, lp_use, scout_use, exp)
            Tu = np.zeros((4, 9)) if no_tokens else Tm[sid]
            loo_preds[sid] = fp.format_student_pred(Pm[sid], Tu)
        if not lofo:
            for fn, g in geos.items():
                Pm, Tm = solver(g, all_pub, geos, lp_use, scout_use, exp)
                for sid in g["students"]:
                    Tu = np.zeros((4, 9)) if no_tokens else Tm[sid]
                    full_preds[sid] = fp.format_student_pred(Pm[sid], Tu)
        (out_dir / f"loo_{name}.json").write_text(json.dumps(loo_preds, indent=2) + "\n")
        if full_preds:
            (out_dir / f"full_{name}.json").write_text(json.dumps(full_preds, indent=2) + "\n")
        return loo_preds, full_preds

    variants = {}
    variants["full"] = run_variant("full", geos_full, lp_full, scout_full, fp.solve_family)
    variants["no_base"] = run_variant("no_base", geos_bf, lp_full, scout_full, solve_family_base_free)
    variants["no_scout"] = run_variant("no_scout", geos_full, lp_full, {}, fp.solve_family)
    variants["content_only"] = run_variant("content_only", geos_content, lp_content, scout_full, fp.solve_family)
    variants["no_tokens"] = run_variant("no_tokens", geos_full, lp_full, scout_full, fp.solve_family, no_tokens=True)
    variants["lofo"] = run_variant("lofo", geos_full, lp_full, scout_full, fp.solve_family, lofo=True)

    # Pure behavioral (no_weights)
    loo_nw = {}
    for sid in pub_sids:
        train_pub = {k: v for k, v in all_pub.items() if k != sid}
        loo_nw[sid] = solve_no_weights(challenge, train_pub, lp_full, scout_full, [sid])[sid]
    full_nw = solve_no_weights(challenge, all_pub, lp_full, scout_full, list(challenge.keys()))
    (out_dir / "loo_no_weights.json").write_text(json.dumps(loo_nw, indent=2) + "\n")
    (out_dir / "full_no_weights.json").write_text(json.dumps(full_nw, indent=2) + "\n")
    variants["no_weights"] = (loo_nw, full_nw)

    ref_full = variants["full"][1]
    print("=== ABLATION PRIVATE-SPLIT BINARY AGREEMENT vs FULL (34 private students) ===")
    for name, (_, fp_pred) in variants.items():
        if not fp_pred:
            print(f"  {name:14s}: (LOFO public-only)")
            continue
        f1, exact, tot = binary_agreement(fp_pred, ref_full, priv_sids)
        print(f"  {name:14s}: F1 = {f1*100:6.2f}% | exact-match students = {exact:2d}/{tot}")
        if name == "no_base" and exact < tot:
            for s in priv_sids:
                if fp_pred[s] != ref_full[s]:
                    print(f"    DIFF {fp.short8(s)}: no_base={fp_pred[s]} vs full={ref_full[s]}")


if __name__ == "__main__":
    main()

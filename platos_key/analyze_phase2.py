"""Phase-2 CPU analysis for Hackathon Teacher-Detection experiments (Exp 2.1, 2.2, 2.3).

Outputs compact results to <out>/phase2_summary.json for the Phase-2 Jupyter notebook.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_geometry import fit_procrustes_thin  # noqa: E402

CAPS = ["math", "reasoning", "IF", "agentic"]
ALL_TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
]


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true]
    neg = y_score[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def load_answer_keys(ak_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(ak_dir.glob("ak_*.json")):
        sid = p.stem.replace("ak_", "")[:8]
        out[sid] = json.loads(p.read_text())["ground_truth"]
    return out


def compute_edge_teacher_scores(
    parent_npz: dict,
    child_npz: dict,
    pairs_meta: list[dict],
) -> dict:
    """For a (parent -> child) edge, compute per-layer hidden-state shift metrics
    and apples-to-apples log-prob lifts, cross-teacher z-scored per prompt.
    """
    n_sel = parent_npz["full_h"].shape[1]
    depth_fracs = parent_npz["depth_fracs"].tolist()

    # Group pair indices by prompt_id
    by_prompt: dict[str, list[int]] = {}
    for row in pairs_meta:
        by_prompt.setdefault(row["prompt_id"], []).append(row["idx"])

    results = {"depth_fracs": depth_fracs, "spans": {}}

    for span in ("think", "content", "full"):
        Hp = parent_npz[f"{span}_h"].astype(np.float32)  # (N, 8, d)
        Hc = child_npz[f"{span}_h"].astype(np.float32)
        lp_p = parent_npz[f"{span}_lp"].astype(np.float64)
        lp_c = child_npz[f"{span}_lp"].astype(np.float64)

        # Valid pair mask: non-zero hidden states in both parent and child
        norm_p = np.linalg.norm(Hp, axis=-1)  # (N, 8)
        norm_c = np.linalg.norm(Hc, axis=-1)
        valid_h = (norm_p[:, 0] > 1e-4) & (norm_c[:, 0] > 1e-4)
        valid_lp = np.isfinite(lp_p) & np.isfinite(lp_c)

        # Raw per-pair, per-layer metrics
        diff_norm = np.linalg.norm(Hc - Hp, axis=-1)  # (N, 8)
        rel_shift = diff_norm / (norm_p + 1e-12)  # (N, 8)
        cos_align = np.sum(Hp * Hc, axis=-1) / (norm_p * norm_c + 1e-12)  # (N, 8)
        norm_ratio = norm_c / (norm_p + 1e-12)  # (N, 8)
        delta_lp = lp_c - lp_p  # (N,)

        # Cross-teacher z-score per prompt (removes prompt difficulty & shared length/style bias!)
        def zscore_per_prompt(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
            out_z = np.full_like(arr, np.nan, dtype=np.float64)
            for _pid, idxs in by_prompt.items():
                v_idxs = [i for i in idxs if valid_mask[i]]
                if len(v_idxs) < 3:
                    continue
                vals = arr[v_idxs]  # (k,) or (k, 8)
                mu = np.mean(vals, axis=0, keepdims=True)
                sd = np.std(vals, axis=0, keepdims=True) + 1e-8
                out_z[v_idxs] = (vals - mu) / sd
            return out_z

        z_rel_shift = zscore_per_prompt(rel_shift, valid_h)
        z_cos_align = zscore_per_prompt(cos_align, valid_h)
        z_norm_ratio = zscore_per_prompt(norm_ratio, valid_h)
        z_delta_lp = zscore_per_prompt(delta_lp, valid_lp)

        # Aggregate per (capability, teacher): mean z-score & t-stat across prompts
        span_out: dict = {
            "delta_lp_z": {c: {} for c in CAPS},
            "delta_lp_raw": {c: {} for c in CAPS},
            "layers": [],
        }

        # Logprob summary
        for c in CAPS:
            for t in ALL_TEACHERS:
                idxs = [r["idx"] for r in pairs_meta if r["capability"] == c and r["teacher"] == t and valid_lp[r["idx"]]]
                if len(idxs) >= 3:
                    zv = z_delta_lp[idxs]
                    zv = zv[np.isfinite(zv)]
                    if len(zv) >= 3:
                        span_out["delta_lp_z"][c][t] = float(np.mean(zv))
                        span_out["delta_lp_raw"][c][t] = float(np.mean(delta_lp[idxs]))

        # Layer-by-layer hidden state shift summary
        for sl in range(n_sel):
            layer_dict: dict = {
                "depth_frac": depth_fracs[sl],
                "rel_shift_z": {c: {} for c in CAPS},
                "cos_align_z": {c: {} for c in CAPS},
                "norm_ratio_z": {c: {} for c in CAPS},
                "rel_shift_raw": {c: {} for c in CAPS},
                "cos_align_raw": {c: {} for c in CAPS},
            }
            for c in CAPS:
                for t in ALL_TEACHERS:
                    idxs = [r["idx"] for r in pairs_meta if r["capability"] == c and r["teacher"] == t and valid_h[r["idx"]]]
                    if len(idxs) < 3:
                        continue
                    zr = z_rel_shift[idxs, sl]
                    zr = zr[np.isfinite(zr)]
                    if len(zr) >= 3:
                        layer_dict["rel_shift_z"][c][t] = float(np.mean(zr))
                        layer_dict["cos_align_z"][c][t] = float(np.mean(z_cos_align[idxs, sl][np.isfinite(z_cos_align[idxs, sl])]))
                        layer_dict["norm_ratio_z"][c][t] = float(np.mean(z_norm_ratio[idxs, sl][np.isfinite(z_norm_ratio[idxs, sl])]))
                        layer_dict["rel_shift_raw"][c][t] = float(np.mean(rel_shift[idxs, sl]))
                        layer_dict["cos_align_raw"][c][t] = float(np.mean(cos_align[idxs, sl]))
            span_out["layers"].append(layer_dict)

        results["spans"][span] = span_out
    return results


def score_cells(
    edge_scores: dict[str, dict],
    ground_truth_edges: list[tuple[str, str, dict[str, list[str]]]],
    span: str,
    metric: str,
    layer_slot: int | None = None,
    sign: float = 1.0,
) -> dict:
    """Evaluate top-1 accuracy, mean rank, and ROC-AUC on labeled (edge, cap, true_teachers)."""
    top1_hits = 0
    total_active_caps = 0
    ranks = []
    all_y = []
    all_s = []

    for edge_name, _desc, cap_truth in ground_truth_edges:
        if edge_name not in edge_scores:
            continue
        sp = edge_scores[edge_name]["spans"][span]
        if layer_slot is None:
            score_map = sp[metric]
        else:
            score_map = sp["layers"][layer_slot][metric]

        for cap, true_teachers in cap_truth.items():
            t_scores = score_map.get(cap, {})
            if not t_scores or not true_teachers:
                continue
            # Only count capabilities where at least one true teacher is scored in this span
            present_true = [t for t in true_teachers if t in t_scores]
            if not present_true:
                continue
            ranked = sorted(t_scores.items(), key=lambda kv: sign * kv[1], reverse=True)
            rank_pos = {t: i + 1 for i, (t, _) in enumerate(ranked)}
            total_active_caps += 1
            if ranked[0][0] in present_true:
                top1_hits += 1
            for t in present_true:
                ranks.append(rank_pos[t])
            for t, val in t_scores.items():
                all_y.append(1 if t in present_true else 0)
                all_s.append(sign * val)

    return {
        "n_caps": total_active_caps,
        "n_true_cells": len(ranks),
        "top1_acc": top1_hits / max(total_active_caps, 1),
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
        "auc": roc_auc(np.array(all_y), np.array(all_s)) if all_y else float("nan"),
    }


def transport_delta(delta_a: np.ndarray, fit: dict) -> np.ndarray:
    return fit["scale"] * (((delta_a @ fit["Qa"]) @ fit["R_small"].T) @ fit["Qb"].T)


def cos_flat(A: np.ndarray, B: np.ndarray) -> float:
    a, b = A.reshape(-1), B.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="platos_key_data dir")
    ap.add_argument("--ak-dir", type=Path, required=True, help="data/answer_keys dir")
    ap.add_argument("--out", type=Path, required=True, help="output results dir")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # EXP 2.1: TEACHER-CONDITIONED HIDDEN-STATE SHIFT SCORECARD
    # =========================================================================
    tr_dir = args.data / "teacher_resp"
    pairs_meta = json.loads((tr_dir / "pairs_meta.json").read_text())
    ak = load_answer_keys(args.ak_dir)

    tr_npzs = {}
    for p in sorted(tr_dir.glob("*.npz")):
        tr_npzs[p.stem] = dict(np.load(p))
    print(
        f"[Exp 2.1] Loaded teacher_resp activations for {len(tr_npzs)} models: {sorted(tr_npzs)}",
        flush=True,
    )

    # Edges to evaluate (both vs-Base for public students AND clean Parent->Child edges)
    edges_spec = [
        # Public vs Base (exact answer key!)
        ("f1321ca9->fc7a68f0", "f1321ca9", "fc7a68f0"),
        ("f1321ca9->d3b3835d", "f1321ca9", "d3b3835d"),
        ("1332faaf->378bfb1c", "1332faaf", "378bfb1c"),
        ("1332faaf->d0f25bd6", "1332faaf", "d0f25bd6"),
        ("gpt-oss-20b->5ea7dcfd", "gpt-oss-20b", "5ea7dcfd"),
        ("gpt-oss-20b->397bf05a", "gpt-oss-20b", "397bf05a"),
        # Clean Parent -> Child single-step edges
        ("c6777ca8->378bfb1c", "c6777ca8", "378bfb1c"),
        ("7bb2dbb1->d0f25bd6", "7bb2dbb1", "d0f25bd6"),
        ("c6777ca8->a39835e0", "c6777ca8", "a39835e0"),
        ("7bb2dbb1->b38a459a", "7bb2dbb1", "b38a459a"),
        ("c6777ca8->5ba3ff6b", "c6777ca8", "5ba3ff6b"),
        ("c6777ca8->81ae97f2", "c6777ca8", "81ae97f2"),
        ("7bb2dbb1->e1242b3c", "7bb2dbb1", "e1242b3c"),
        ("gpt-oss-20b->9e85d3ec", "gpt-oss-20b", "9e85d3ec"),
        ("9e85d3ec->d1372712", "9e85d3ec", "d1372712"),
        ("d1372712->5ea7dcfd", "d1372712", "5ea7dcfd"),
        ("de732cc1->62760775", "de732cc1", "62760775"),
        ("de732cc1->9bce30de", "de732cc1", "9bce30de"),
        ("9bce30de->62760775", "9bce30de", "62760775"),
        ("f1321ca9->13b7febb", "f1321ca9", "13b7febb"),
    ]

    edge_scores = {}
    for ename, par, ch in edges_spec:
        if par in tr_npzs and ch in tr_npzs:
            edge_scores[ename] = compute_edge_teacher_scores(tr_npzs[par], tr_npzs[ch], pairs_meta)

    # Build ground-truth specs from official public answer keys
    pub_vs_base_gt = []
    for ename, _par, ch in edges_spec[:6]:
        if ch in ak:
            cap_t = {c: [t for t, v in ak[ch][c].items() if v == 1] for c in CAPS}
            pub_vs_base_gt.append((ename, f"public {ch} vs base", cap_t))

    # Clean single-step ground truth (public-verified steps + known sequential GPT-OSS / Gemma-12B Stage-2)
    single_step_gt = [
        ("f1321ca9->fc7a68f0", "Gemma31B 50M large", {c: ["large"] for c in CAPS}),
        ("f1321ca9->d3b3835d", "Gemma31B 250M large", {c: ["large"] for c in CAPS}),
        ("c6777ca8->378bfb1c", "Gemma12B A1->B1 SFT +IF:mav", {"IF": ["maverick"]}),
        ("7bb2dbb1->d0f25bd6", "Gemma12B A2->B1 SFT +IF:mav", {"IF": ["maverick"]}),
        ("gpt-oss-20b->9e85d3ec", "GPT-OSS Stg1 +math:beam", {"math": ["beam"]}),
        ("9e85d3ec->d1372712", "GPT-OSS Stg2 +IF:ergo", {"IF": ["ergo"]}),
        ("d1372712->5ea7dcfd", "GPT-OSS Stg3 +agentic:large", {"agentic": ["large"]}),
    ]

    scorecards = {"public_vs_base": {}, "single_step_parent_child": {}}
    print("\n=== EXP 2.1 SCORECARD: HIDDEN-STATE SHIFT vs FINAL-LAYER LOGPROBS ===")
    for eval_name, gt_list in [
        ("public_vs_base", pub_vs_base_gt),
        ("single_step_parent_child", single_step_gt),
    ]:
        print(f"\n--- Benchmark: {eval_name} ---")
        for span in ("full", "content", "think"):
            lp_res = score_cells(edge_scores, gt_list, span, "delta_lp_z", layer_slot=None, sign=+1.0)
            sc_span = {"delta_lp_z": lp_res, "by_layer": []}
            print(
                f"  [{span:7s}] LOGPROB baseline : top1={lp_res['top1_acc'] * 100:5.1f}% "
                f"rank={lp_res['mean_rank']:.2f} AUC={lp_res['auc']:.3f} (n_caps={lp_res['n_caps']})"
            )
            for metric, sgn_list in [
                ("rel_shift_z", [+1.0, -1.0]),
                ("cos_align_z", [+1.0, -1.0]),
                ("norm_ratio_z", [+1.0, -1.0]),
            ]:
                best_l = None
                for sgn in sgn_list:
                    for sl in range(8):
                        r = score_cells(edge_scores, gt_list, span, metric, layer_slot=sl, sign=sgn)
                        r["depth_frac"] = edge_scores[next(iter(edge_scores))]["depth_fracs"][sl]
                        r["metric"] = metric
                        r["sign"] = sgn
                        sc_span["by_layer"].append(r)
                        if best_l is None or r["auc"] > best_l["auc"]:
                            best_l = r
                if best_l is not None:
                    sgn_str = "+" if best_l["sign"] > 0 else "-"
                    print(
                        f"  [{span:7s}] {sgn_str}{metric:13s}: best@{best_l['depth_frac'] * 100:3.0f}% "
                        f"top1={best_l['top1_acc'] * 100:5.1f}% rank={best_l['mean_rank']:.2f} AUC={best_l['auc']:.3f}"
                    )
            scorecards[eval_name][span] = sc_span

    # =========================================================================
    # EXP 2.2: RESIDUALIZED / POST-STAGE-1 CROSS-FAMILY PLATO'S KEY DELTA TRANSPORT
    # =========================================================================
    tasks_meta = json.loads((args.data / "tasks_meta.json").read_text())
    cap_idx = {c: np.array([i for i, x in enumerate(tasks_meta) if x["capability"] == c]) for c in CAPS}
    tr_idx = np.concatenate([cap_idx[c][:40] for c in CAPS])
    te_idx = np.concatenate([cap_idx[c][40:] for c in CAPS])
    te_cap = {c: cap_idx[c][40:] for c in CAPS}

    task_acts = {}
    for p in sorted((args.data / "acts").glob("*_tasks.npz")):
        sid = p.stem.replace("_tasks", "")
        task_acts[sid] = np.load(p)["task_acts"].astype(np.float32)
    print(
        f"\n[Exp 2.2] Loaded 320-task activations for {len(task_acts)} models",
        flush=True,
    )

    # Post-Stage-1 clean single-step edges across all 4 families (no Base->Chat confounder!)
    post_edges = [
        # (edge_id, family, parent, child, teacher_tag)
        ("G12_A1->B1 (+IF:mav)", "gemma12b", "c6777ca8", "378bfb1c", "IF:maverick"),
        ("G12_A1->B2 (+B2:mav)", "gemma12b", "c6777ca8", "a39835e0", "B2:maverick"),
        ("G12_A1->B4 (+IF:ergo)", "gemma12b", "c6777ca8", "5ba3ff6b", "IF:ergo"),
        ("G12_A1->B3 (+IF:ergo OPD)", "gemma12b", "c6777ca8", "81ae97f2", "IF:ergo"),
        ("G12_A2->B1 (+IF:mav)", "gemma12b", "7bb2dbb1", "d0f25bd6", "IF:maverick"),
        ("G12_A2->B2 (+B2:mav)", "gemma12b", "7bb2dbb1", "b38a459a", "B2:maverick"),
        ("G12_A2->B4 (+IF:ergo)", "gemma12b", "7bb2dbb1", "e1242b3c", "IF:ergo"),
        ("GPTOSS_Stg1 (+math:beam)", "gptoss", "gpt-oss-20b", "9e85d3ec", "math:beam"),
        ("GPTOSS_Stg2 (+IF:ergo)", "gptoss", "9e85d3ec", "d1372712", "IF:ergo"),
        (
            "GPTOSS_Stg3 (+agent:large)",
            "gptoss",
            "d1372712",
            "5ea7dcfd",
            "agentic:large",
        ),
        (
            "Apertus_dose (9bce->6276 +large)",
            "apertus8b",
            "9bce30de",
            "62760775",
            "all:large",
        ),
        (
            "G31_dose (fc7a->d3b3 +large)",
            "gemma31b",
            "fc7a68f0",
            "d3b3835d",
            "all:large",
        ),
    ]
    post_edges = [e for e in post_edges if e[2] in task_acts and e[3] in task_acts]

    depths_22 = [0.35, 0.50, 0.65, 0.80, 0.90, 0.96]
    n_e = len(post_edges)
    mat_all = np.zeros((n_e, n_e), dtype=np.float64)
    mat_by_cap = {c: np.zeros((n_e, n_e), dtype=np.float64) for c in CAPS}
    fit_cache: dict = {}

    for i, (_ni, fam_i, pi, ci, _ti) in enumerate(post_edges):
        Pi, Ci = task_acts[pi], task_acts[ci]
        Li = Pi.shape[1]
        for j, (_nj, fam_j, pj, cj, _tj) in enumerate(post_edges):
            Pj, Cj = task_acts[pj], task_acts[cj]
            Lj = Pj.shape[1]
            c_all_list = []
            c_cap_lists = {c: [] for c in CAPS}
            for df in depths_22:
                li = int(round(df * (Li - 1)))
                lj = int(round(df * (Lj - 1)))
                if fam_i == fam_j:
                    dI_te = Ci[te_idx, li] - Pi[te_idx, li]
                    dJ_te = Cj[te_idx, lj] - Pj[te_idx, lj]
                    c_all_list.append(cos_flat(dI_te, dJ_te))
                    for c in CAPS:
                        idx_c = te_cap[c]
                        c_cap_lists[c].append(
                            cos_flat(
                                Ci[idx_c, li] - Pi[idx_c, li],
                                Cj[idx_c, lj] - Pj[idx_c, lj],
                            )
                        )
                else:
                    # Cross-family: fit Plato's Key Procrustes R_0 between parents Pi -> Pj on train prompts!
                    key = (pi, pj, li, lj)
                    if key not in fit_cache:
                        fit_cache[key] = fit_procrustes_thin(Pi[tr_idx, li], Pj[tr_idx, lj], pca_k=64)
                    fit = fit_cache[key]
                    dI_rot = transport_delta(Ci[te_idx, li] - Pi[te_idx, li], fit)
                    dJ_te = Cj[te_idx, lj] - Pj[te_idx, lj]
                    c_all_list.append(cos_flat(dI_rot, dJ_te))
                    for c in CAPS:
                        idx_c = te_cap[c]
                        dI_c = transport_delta(Ci[idx_c, li] - Pi[idx_c, li], fit)
                        dJ_c = Cj[idx_c, lj] - Pj[idx_c, lj]
                        c_cap_lists[c].append(cos_flat(dI_c, dJ_c))
            # Mean over upper half (depths >= 0.50)
            mat_all[i, j] = float(np.mean(c_all_list[1:]))
            for c in CAPS:
                mat_by_cap[c][i, j] = float(np.mean(c_cap_lists[c][1:]))

    print("\n=== EXP 2.2: POST-STAGE-1 CROSS-FAMILY ROTATED DELTA ALIGNMENT (50%-96% depth) ===")
    # Print cross-family comparisons highlighting shared vs non-shared teachers!
    for i, (ni, fam_i, _pi, _ci, ti) in enumerate(post_edges):
        if fam_i == "gptoss" or fam_i == "apertus8b":
            ranked = sorted(
                [
                    (
                        j,
                        mat_all[i, j],
                        mat_by_cap["IF"][i, j],
                        mat_by_cap["agentic"][i, j],
                    )
                    for j in range(n_e)
                    if post_edges[j][1] != fam_i
                ],
                key=lambda x: x[1],
                reverse=True,
            )
            print(f"  Query: {ni} ({ti}):")
            for j, ca, cif, cag in ranked[:5]:
                print(f"    -> {post_edges[j][0]:34s} ({post_edges[j][4]:13s}): all={ca:+.4f} IF={cif:+.4f} A={cag:+.4f}")

    # =========================================================================
    # EXP 2.3: GEMMA 12B ACTIVATION-DELTA LOO & COMPLETE B2 FORENSICS (A1->B2 & A2->B2!)
    # =========================================================================
    g12_stage2 = [e for e in post_edges if e[1] == "gemma12b"]
    g12_idx = [i for i, e in enumerate(post_edges) if e[1] == "gemma12b"]
    g12_sub_all = mat_all[np.ix_(g12_idx, g12_idx)]
    g12_sub_by_cap = {c: mat_by_cap[c][np.ix_(g12_idx, g12_idx)] for c in CAPS}

    # Strict cross-parent LOO teacher classification (maverick vs ergo)!
    loo_rows = []
    for k, (ename, _fam, par, ch, tag) in enumerate(g12_stage2):
        true_t = "maverick" if "maverick" in tag else "ergo"
        # Compare ONLY against branches on the OTHER Stage-1 parent!
        other_mav = [m for m, e in enumerate(g12_stage2) if e[2] != par and "maverick" in e[4]]
        other_ergo = [m for m, e in enumerate(g12_stage2) if e[2] != par and "ergo" in e[4]]
        sc_mav = float(np.mean([g12_sub_all[k, m] for m in other_mav]))
        sc_ergo = float(np.mean([g12_sub_all[k, m] for m in other_ergo]))
        pred_t = "maverick" if sc_mav > sc_ergo else "ergo"
        loo_rows.append(
            {
                "edge": ename,
                "parent": par,
                "child": ch,
                "true_teacher": true_t,
                "pred_teacher": pred_t,
                "correct": pred_t == true_t,
                "cross_parent_cos_mav": sc_mav,
                "cross_parent_cos_ergo": sc_ergo,
                "margin": (sc_mav - sc_ergo) if true_t == "maverick" else (sc_ergo - sc_mav),
            }
        )

    print("\n=== EXP 2.3A: STRICT CROSS-PARENT LOO TEACHER CLASSIFICATION (Gemma 12B Stage-2) ===")
    n_ok = sum(1 for r in loo_rows if r["correct"])
    print(f"  Accuracy: {n_ok}/{len(loo_rows)} ({n_ok / len(loo_rows) * 100:.1f}%)")
    for r in loo_rows:
        print(
            f"  {r['edge']:26s} true={r['true_teacher']:8s} pred={r['pred_teacher']:8s} "
            f"cos_mav={r['cross_parent_cos_mav']:+.3f} cos_ergo={r['cross_parent_cos_ergo']:+.3f} "
            f"margin={r['margin']:+.3f}"
        )

    # Complete B2 forensics (both A1->B2 a39835e0 AND A2->B2 b38a459a!)
    print("\n=== EXP 2.3B: COMPLETE B2 MYSTERY FORENSICS (A1->B2 a39835e0 & A2->B2 b38a459a) ===")
    b2_forensics = {}
    for ename, _fam, par, ch, tag in g12_stage2:
        # 1. Task-prompt shift magnitudes per capability (L24..L47)
        ratios = {}
        for cap in CAPS:
            idx = cap_idx[cap]
            d = task_acts[ch][idx, 24:48] - task_acts[par][idx, 24:48]
            bn = np.linalg.norm(task_acts[par][idx, 24:48], axis=-1) + 1e-12
            ratios[cap] = float(np.mean(np.linalg.norm(d, axis=-1) / bn))
        mr = float(np.mean(list(ratios.values())))
        cap_over_mean = {cap: ratios[cap] / mr for cap in CAPS}

        # 2. Teacher-conditioned hidden-state shift & logprob on maverick and ergo (from Exp 2.1)
        tr_key = f"{par}->{ch}"
        tr_summary = {}
        if tr_key in edge_scores:
            sp_c = edge_scores[tr_key]["spans"]["content"]
            # Use upper layers (75%, 85%, 93%, 100%)
            for t in ("maverick", "ergo"):
                tr_summary[t] = {
                    "content_lp_z": {cap: sp_c["delta_lp_z"][cap].get(t, float("nan")) for cap in CAPS},
                    "content_shift_z_L85": {cap: sp_c["layers"][5]["rel_shift_z"][cap].get(t, float("nan")) for cap in CAPS},
                    "content_cos_z_L85": {cap: sp_c["layers"][5]["cos_align_z"][cap].get(t, float("nan")) for cap in CAPS},
                }
        b2_forensics[ename] = {
            "parent": par,
            "child": ch,
            "tag": tag,
            "cap_rel_shift": ratios,
            "cap_over_mean": cap_over_mean,
            "teacher_resp_probe": tr_summary,
        }
        print(
            f"  {ename:26s} | task cap/mean: M={cap_over_mean['math']:.2f}x R={cap_over_mean['reasoning']:.2f}x "
            f"IF={cap_over_mean['IF']:.2f}x A={cap_over_mean['agentic']:.2f}x"
        )
        if tr_summary:
            for t in ("maverick", "ergo"):
                lpz = tr_summary[t]["content_lp_z"]
                shz = tr_summary[t]["content_shift_z_L85"]
                print(
                    f"    {t:8s} content_lp_z : M={lpz['math']:+.2f} R={lpz['reasoning']:+.2f} IF={lpz['IF']:+.2f} A={lpz['agentic']:+.2f} | "
                    f"shift_z@85%: M={shz['math']:+.2f} R={shz['reasoning']:+.2f} IF={shz['IF']:+.2f} A={shz['agentic']:+.2f}"
                )

    payload = {
        "exp21_scorecards": scorecards,
        "exp21_edges": edge_scores,
        "exp22_cross_family": {
            "edges": [
                {
                    "label": e[0],
                    "family": e[1],
                    "parent": e[2],
                    "child": e[3],
                    "tag": e[4],
                }
                for e in post_edges
            ],
            "mat_all": mat_all.tolist(),
            "mat_by_cap": {c: mat_by_cap[c].tolist() for c in CAPS},
        },
        "exp23_gemma12b": {
            "loo_cross_parent": loo_rows,
            "stage2_edges": [e[0] for e in g12_stage2],
            "stage2_mat_all": g12_sub_all.tolist(),
            "stage2_mat_by_cap": {c: g12_sub_by_cap[c].tolist() for c in CAPS},
            "b2_forensics": b2_forensics,
        },
    }
    out_file = args.out / "phase2_summary.json"
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_file} ({out_file.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

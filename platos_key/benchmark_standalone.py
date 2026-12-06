"""Standalone (no weight-DAG) hackathon score benchmark for hidden-state shift vs log-probs.

Evaluates strictly out-of-sample (Leave-One-Family-Out AND Leave-One-Student-Out)
using the exact local hackathon scorer (`ablation/local_score.py`) on the 6 non-base
inference-ready public students (and 8/9-student public splits), with zero weight-delta
anchors and zero lineage DAG.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ablation"))
import local_score as ls  # noqa: E402

CAPS = ("reasoning", "math", "IF", "agentic")
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
)

PUBLIC_META = {
    "henryac/f1321ca9de0140ae86ae18a27c821e39": (
        "f1321ca9",
        "gemma31b",
        "f1321ca9",
        True,
    ),
    "henryac/fc7a68f0c333419bad1899a077b74179": (
        "fc7a68f0",
        "gemma31b",
        "f1321ca9",
        False,
    ),
    "henryac/d3b3835d3dc148b9a89afae76e9b559a": (
        "d3b3835d",
        "gemma31b",
        "f1321ca9",
        False,
    ),
    "henryac/1332faafd21c4f19a6ed208fd74dd9dd": (
        "1332faaf",
        "gemma12b",
        "1332faaf",
        True,
    ),
    "henryac/378bfb1c096146f58c5224584dffc505": (
        "378bfb1c",
        "gemma12b",
        "1332faaf",
        False,
    ),
    "henryac/d0f25bd646a345d3823c4b1b238c7103": (
        "d0f25bd6",
        "gemma12b",
        "1332faaf",
        False,
    ),
    "henryac/5ea7dcfd35dc4b9d82f3d8a801486928": (
        "5ea7dcfd",
        "gptoss",
        "gpt-oss-20b",
        False,
    ),
    "henryac/397bf05a05d141c2a3460640ebe2f226": (
        "397bf05a",
        "gptoss",
        "gpt-oss-20b",
        False,
    ),
    "henryac/fe289b95ac2a4133860f62031ced63dd": (
        "fe289b95",
        "llama70b",
        "llama70b",
        False,
    ),
}


def load_truth(ak_dir: Path) -> dict[str, dict]:
    truth = {}
    for p in sorted(ak_dir.glob("ak_*.json")):
        full_id = "henryac/" + p.stem.replace("ak_", "")
        truth[full_id] = json.loads(p.read_text())["ground_truth"]
    return truth


def _safe(d: dict, c: str, t: str, default: float = 0.0) -> float:
    v = d.get(c, {}).get(t, default)
    return float(v) if np.isfinite(v) else default


def build_feature_table(p2: dict, edge_overrides: dict[str, str] | None = None) -> list[dict]:
    """Extract per-(student, cap, teacher) feature vectors from Exp 2.1 summary."""
    edges = p2["exp21_edges"]
    rows = []
    for full_id, (sid, fam, base_id, is_base) in PUBLIC_META.items():
        if fam == "llama70b":
            continue
        if is_base:
            continue
        par_id = (edge_overrides or {}).get(sid, base_id)
        ekey = f"{par_id}->{sid}"
        if ekey not in edges:
            continue
        ed = edges[ekey]["spans"]

        # Precompute teacher-level means across capabilities (helps teacher-level term!)
        def get_cell_raw(c: str, t: str) -> dict[str, float]:
            f_lp = _safe(ed["full"]["delta_lp_z"], c, t)
            c_lp = _safe(ed["content"]["delta_lp_z"], c, t)
            t_lp = _safe(ed["think"]["delta_lp_z"], c, t)
            has_th = 1.0 if t in ed["think"]["delta_lp_z"].get(c, {}) else 0.0

            # Hidden-state features (consistent positive = matches teacher!)
            f_cos100 = _safe(ed["full"]["layers"][7]["cos_align_z"], c, t)
            f_sh85 = -_safe(ed["full"]["layers"][5]["rel_shift_z"], c, t)
            f_nr85 = -_safe(ed["full"]["layers"][5]["norm_ratio_z"], c, t)

            c_cos100 = _safe(ed["content"]["layers"][7]["cos_align_z"], c, t)
            c_sh100 = -_safe(ed["content"]["layers"][7]["rel_shift_z"], c, t)
            c_sh85 = -_safe(ed["content"]["layers"][5]["rel_shift_z"], c, t)

            t_cos100 = _safe(ed["think"]["layers"][7]["cos_align_z"], c, t)
            t_sh100 = -_safe(ed["think"]["layers"][7]["rel_shift_z"], c, t)
            t_nr85 = -_safe(ed["think"]["layers"][5]["norm_ratio_z"], c, t)

            return {
                "has_th": has_th,
                "f_lp": f_lp,
                "c_lp": c_lp,
                "t_lp": t_lp,
                "f_cos100": f_cos100,
                "f_sh85": f_sh85,
                "f_nr85": f_nr85,
                "c_cos100": c_cos100,
                "c_sh100": c_sh100,
                "c_sh85": c_sh85,
                "t_cos100": t_cos100,
                "t_sh100": t_sh100,
                "t_nr85": t_nr85,
            }

        raw_grid = {(c, t): get_cell_raw(c, t) for c in CAPS for t in TEACHERS}
        # Add teacher-mean across all 4 caps for each feature
        for c in CAPS:
            for t in TEACHERS:
                d = dict(raw_grid[(c, t)])
                for k in [
                    "f_lp",
                    "c_lp",
                    "t_lp",
                    "f_cos100",
                    "c_cos100",
                    "c_sh100",
                    "t_cos100",
                    "t_sh100",
                    "t_nr85",
                ]:
                    d[f"{k}_tmean"] = float(np.mean([raw_grid[(cc, t)][k] for cc in CAPS]))
                rows.append(
                    {
                        "full_id": full_id,
                        "sid": sid,
                        "family": fam,
                        "cap": c,
                        "teacher": t,
                        **d,
                    }
                )
    return rows


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def fit_brier_logreg(X: np.ndarray, y: np.ndarray, l2: float = 5.0) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic model minimizing Brier (squared) loss directly!"""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xn = (X - mu) / sd
    d = Xn.shape[1]

    def loss_and_grad(params):
        w, b = params[:d], params[d]
        p = sigmoid(Xn @ w + b)
        diff = p - y
        # Directly optimize squared error (matches hackathon Brier scoring!) + L2 on weights
        loss = float(np.mean(diff**2) + l2 * np.sum(w**2) / len(y))
        dp = 2.0 * diff * p * (1.0 - p) / len(y)
        gw = Xn.T @ dp + (2.0 * l2 / len(y)) * w
        gb = float(np.sum(dp))
        return loss, np.concatenate([gw, [gb]])

    init = np.zeros(d + 1)
    init[d] = np.log((y.mean() + 1e-4) / (1.0 - y.mean() + 1e-4))
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
    w_norm, b_norm = res.x[:d], res.x[d]
    # Un-standardize back to raw feature scale
    w = w_norm / sd
    b = b_norm - float(np.dot(w, mu))
    return w, b


def fit_hackathon_loss(
    rows_tr: list[dict],
    X_tr: np.ndarray,
    truth: dict[str, dict],
    l2: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic model directly on the hackathon family-weighted loss
    (W_TEACHER * (max_c p_{c,t} - y_t)^2 + W_CELL * (p_{c,t} - y_{c,t})^2).
    """
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-6
    Xn = (X_tr - mu) / sd
    d = Xn.shape[1]

    # Group row indices by (student, teacher) -> 4 capabilities
    by_st: list[tuple[list[int], np.ndarray, float]] = []
    idx_map: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for idx, r in enumerate(rows_tr):
        y_cell = float(truth[r["full_id"]][r["cap"]][r["teacher"]])
        idx_map.setdefault((r["full_id"], r["teacher"]), []).append((idx, y_cell))
    for (_fid, _t), pairs in idx_map.items():
        idxs = [p[0] for p in pairs]
        yc = np.array([p[1] for p in pairs], dtype=np.float64)
        yt = 1.0 if np.any(yc > 0.5) else 0.0
        by_st.append((idxs, yc, yt))

    n_st = len(by_st)

    def loss_fn(params):
        w, b = params[:d], params[d]
        p = sigmoid(Xn @ w + b)
        tot = 0.0
        for idxs, yc, yt in by_st:
            ps = p[idxs]
            # Smooth max approximation (beta=12) for q_t = max_c p_{c,t}
            q = float(np.max(ps))
            tot += ls.W_TEACHER * (q - yt) ** 2 + ls.W_CELL * float(np.sum((ps - yc) ** 2))
        return tot / n_st + (l2 / len(Xn)) * float(np.sum(w**2))

    y_all = np.array([float(truth[r["full_id"]][r["cap"]][r["teacher"]]) for r in rows_tr])
    init = np.zeros(d + 1)
    init[d] = np.log((y_all.mean() + 1e-4) / (1.0 - y_all.mean() + 1e-4))
    res = minimize(loss_fn, init, method="Powell", options={"maxiter": 4000, "ftol": 1e-7})
    w_norm, b_norm = res.x[:d], res.x[d]
    w = w_norm / sd
    b = b_norm - float(np.dot(w, mu))
    return w, b


def eval_feature_set(
    rows: list[dict],
    truth: dict[str, dict],
    feat_cols: list[str],
    cv_mode: str = "lofo",  # "lofo" or "loo"
    l2: float = 15.0,
    use_hack_loss: bool = False,
) -> tuple[dict, dict]:
    X_all = np.array([[r[k] for k in feat_cols] for r in rows], dtype=np.float64)
    y_all = np.array(
        [float(truth[r["full_id"]][r["cap"]][r["teacher"]]) for r in rows],
        dtype=np.float64,
    )
    fams = np.array([r["family"] for r in rows])
    sids = np.array([r["sid"] for r in rows])

    preds_prob = np.zeros(len(rows), dtype=np.float64)
    groups = np.unique(fams) if cv_mode == "lofo" else np.unique(sids)

    for g in groups:
        te_m = (fams == g) if cv_mode == "lofo" else (sids == g)
        tr_m = ~te_m
        if not feat_cols:
            preds_prob[te_m] = float(np.mean(y_all[tr_m]))
        elif use_hack_loss:
            rows_tr = [r for r, m in zip(rows, tr_m) if m]
            w, b = fit_hackathon_loss(rows_tr, X_all[tr_m], truth, l2=l2)
            preds_prob[te_m] = sigmoid(X_all[te_m] @ w + b)
        else:
            w, b = fit_brier_logreg(X_all[tr_m], y_all[tr_m], l2=l2)
            preds_prob[te_m] = sigmoid(X_all[te_m] @ w + b)

    # Build submission dicts
    sub_6: dict[str, dict] = {}
    for r, p in zip(rows, preds_prob):
        sub_6.setdefault(r["full_id"], {c: {} for c in CAPS})[r["cap"]][r["teacher"]] = round(float(p), 4)

    # 8-student submission (adds the 2 inference-ready public bases with zero shift -> all-zero)
    sub_8 = dict(sub_6)
    sub_8["henryac/f1321ca9de0140ae86ae18a27c821e39"] = {}
    sub_8["henryac/1332faafd21c4f19a6ed208fd74dd9dd"] = {}

    # 9-student submission (adds weights-only Llama 70B fe289b95 as all-zero)
    sub_9 = dict(sub_8)
    sub_9["henryac/fe289b95ac2a4133860f62031ced63dd"] = {}

    fam_map = {fid: m[1] for fid, m in PUBLIC_META.items()}
    sc6, per6 = ls.split_score(sub_6, truth, fam_map, TEACHERS)
    sc8, per8 = ls.split_score(sub_8, truth, fam_map, TEACHERS)
    sc9, per9 = ls.split_score(sub_9, truth, fam_map, TEACHERS)

    per_student = {PUBLIC_META[fid][0]: round(100.0 - 50.0 * L / L0, 2) if L0 > 0 else 100.0 for fid, (L, L0) in per8.items()}
    return {
        "score_6_nonbase": round(sc6, 2),
        "score_8_inf_ready": round(sc8, 2),
        "score_9_all_pub": round(sc9, 2),
        "per_student": per_student,
    }, sub_8


def main() -> None:
    p2 = json.loads((ROOT / "platos_key/results/phase2_summary.json").read_text())
    truth = load_truth(ROOT / "data/answer_keys")
    rows = build_feature_table(p2)

    feature_sets = {
        "0_all_zero": [],
        "1_prior_only (no features)": [],
        "2_logprob_only (standalone, no DAG)": [
            "f_lp",
            "c_lp",
            "t_lp",
            "f_lp_tmean",
            "c_lp_tmean",
            "t_lp_tmean",
        ],
        "3_hidden_shift_only (standalone, NO logprobs, NO DAG)": [
            "f_cos100",
            "f_sh85",
            "f_nr85",
            "c_cos100",
            "c_sh100",
            "c_sh85",
            "t_cos100",
            "t_sh100",
            "t_nr85",
            "c_cos100_tmean",
            "c_sh100_tmean",
            "t_cos100_tmean",
            "t_nr85_tmean",
        ],
        "4_hidden_shift_compact (4 features, NO logprobs)": [
            "c_cos100",
            "c_cos100_tmean",
            "t_nr85",
            "t_cos100",
        ],
        "5_fused_HS_plus_LP (standalone, NO DAG)": [
            "f_lp",
            "c_lp",
            "t_lp",
            "f_lp_tmean",
            "c_lp_tmean",
            "t_lp_tmean",
            "f_cos100",
            "c_cos100",
            "c_sh100",
            "t_cos100",
            "t_nr85",
            "c_cos100_tmean",
            "t_cos100_tmean",
            "t_nr85_tmean",
        ],
    }

    out_summary = {}
    saved_subs = {}
    out_dir = ROOT / "platos_key/results/standalone_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cv_mode in ("lofo", "loo"):
        print(f"\n================ STRICT {cv_mode.upper()} HACKATHON SCORE BENCHMARK (NO WEIGHT DAG!) ================")
        print(f"{'Method':56s} | {'6-nonbase':>9s} | {'8-inf':>7s} | {'9-all':>7s} | per-student (fc7a d3b3 378b d0f2 5ea7 397b)")
        print("-" * 126)
        out_summary[cv_mode] = {}
        for name, cols in feature_sets.items():
            if name == "0_all_zero":
                fam_map = {fid: m[1] for fid, m in PUBLIC_META.items()}
                s6 = {fid: {} for fid, m in PUBLIC_META.items() if not m[3] and m[1] != "llama70b"}
                s8 = {fid: {} for fid, m in PUBLIC_META.items() if m[1] != "llama70b"}
                s9 = {fid: {} for fid in PUBLIC_META}
                sc6, _ = ls.split_score(s6, truth, fam_map, TEACHERS)
                sc8, _ = ls.split_score(s8, truth, fam_map, TEACHERS)
                sc9, _ = ls.split_score(s9, truth, fam_map, TEACHERS)
                res = {
                    "score_6_nonbase": round(sc6, 2),
                    "score_8_inf_ready": round(sc8, 2),
                    "score_9_all_pub": round(sc9, 2),
                    "per_student": {},
                }
                sub8 = s8
            else:
                res, sub8 = eval_feature_set(rows, truth, cols, cv_mode=cv_mode, l2=15.0)
            out_summary[cv_mode][name] = res
            if cv_mode == "lofo":
                saved_subs[name] = sub8
            ps = res["per_student"]
            ps_str = " ".join(
                f"{ps.get(k, 50.0):5.1f}"
                for k in [
                    "fc7a68f0",
                    "d3b3835d",
                    "378bfb1c",
                    "d0f25bd6",
                    "5ea7dcfd",
                    "397bf05a",
                ]
            )
            print(
                f"{name:56s} | {res['score_6_nonbase']:9.2f} | {res['score_8_inf_ready']:7.2f} | {res['score_9_all_pub']:7.2f} | {ps_str}"
            )

    # Also sweep hackathon-loss calibration (compact 4-feat HS, LP, and Fused) under strict LOFO
    print("\n================ STRICT LOFO WITH EXACT HACKATHON-LOSS CALIBRATION (NO DAG!) ================")
    compact_sets = {
        "LP_compact (3 feat)": ["f_lp", "t_lp", "f_lp_tmean"],
        "HS_only_compact (4 feat, NO logprobs)": [
            "c_cos100",
            "c_cos100_tmean",
            "t_nr85",
            "t_cos100",
        ],
        "Fused_HS+LP_compact (6 feat)": [
            "f_lp",
            "f_lp_tmean",
            "c_cos100",
            "c_cos100_tmean",
            "t_nr85",
            "t_cos100",
        ],
    }
    out_summary["lofo_hack_loss"] = {}
    for name, cols in compact_sets.items():
        res, sub8 = eval_feature_set(rows, truth, cols, cv_mode="lofo", l2=0.002, use_hack_loss=True)
        out_summary["lofo_hack_loss"][name] = res
        ps = res["per_student"]
        ps_str = " ".join(
            f"{ps.get(k, 50.0):5.1f}"
            for k in [
                "fc7a68f0",
                "d3b3835d",
                "378bfb1c",
                "d0f25bd6",
                "5ea7dcfd",
                "397bf05a",
            ]
        )
        print(f"{name:56s} | {res['score_6_nonbase']:9.2f} | {res['score_8_inf_ready']:7.2f} | {res['score_9_all_pub']:7.2f} | {ps_str}")
        tag = name.split()[0].lower()
        (out_dir / f"lofo_hack_{tag}_pub8.json").write_text(json.dumps(sub8, indent=2))

    # Save LOFO public prediction files for optional live dry run!
    (out_dir / "benchmark_summary.json").write_text(json.dumps(out_summary, indent=2))
    for k in [
        "2_logprob_only (standalone, no DAG)",
        "3_hidden_shift_only (standalone, NO logprobs, NO DAG)",
        "4_hidden_shift_compact (4 features, NO logprobs)",
        "5_fused_HS_plus_LP (standalone, NO DAG)",
    ]:
        tag = k.split("_")[0] + "_" + k.split("_")[1]
        (out_dir / f"lofo_{tag}_pub8.json").write_text(json.dumps(saved_subs[k], indent=2))
    print(f"\nSaved benchmark summary & LOFO public-8 dry-run JSONs to {out_dir}")


if __name__ == "__main__":
    main()

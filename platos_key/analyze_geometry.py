"""Geometric representation-change analysis across distillation trajectories.

Computes layer-by-layer Plato's Key metrics (mean shift, global scale, identity
error, shift+scale error, orthogonal Procrustes error & subspace rotation angles,
linear CKA, mutual k-NN) on factual keys and on the 320 hackathon task prompts
broken down by capability (math, reasoning, IF, agentic).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_config import BY_FAMILY, BY_SHORT  # noqa: E402


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between X (N, d1) and Y (N, d2)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Use N x N Gram matrices when N < d (fast & exact)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic = float(np.sum(K * L))
    denom = float(np.sqrt(np.sum(K * K) * np.sum(L * L)))
    return hsic / denom if denom > 1e-12 else 0.0


def mutual_knn(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Mutual k-nearest-neighbor similarity (PRH metric, cosine distance)."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    Sx = Xn @ Xn.T
    Sy = Yn @ Yn.T
    n = X.shape[0]
    k_eff = min(k, n - 1)
    np.fill_diagonal(Sx, -np.inf)
    np.fill_diagonal(Sy, -np.inf)
    nn_x = np.argpartition(-Sx, k_eff, axis=1)[:, :k_eff]
    nn_y = np.argpartition(-Sy, k_eff, axis=1)[:, :k_eff]
    overlap = 0.0
    for i in range(n):
        overlap += len(set(nn_x[i].tolist()) & set(nn_y[i].tolist())) / k_eff
    return overlap / n


def fit_procrustes_thin(Za_tr: np.ndarray, Zb_tr: np.ndarray, pca_k: int | None = None) -> dict:
    """Fit Plato's Key closed-form map: z_hat_B = mu_B + s * R @ (z_A - mu_A).

    Uses economy QR + small SVD so it is exact and runs in milliseconds even for
    d = 5376, N = 200.
    """
    mu_a = Za_tr.mean(axis=0)
    mu_b = Zb_tr.mean(axis=0)
    Xa = Za_tr - mu_a  # (N, da)
    Xb = Zb_tr - mu_b  # (N, db)

    norm_a = float(np.linalg.norm(Xa, "fro"))
    norm_b = float(np.linalg.norm(Xb, "fro"))
    scale = norm_b / norm_a if norm_a > 1e-12 else 1.0

    if pca_k is not None:
        # Top-k PCA per model (Plato's Key Fig. 4b)
        _, _, Vt_a = np.linalg.svd(Xa, full_matrices=False)
        _, _, Vt_b = np.linalg.svd(Xb, full_matrices=False)
        k_eff = min(pca_k, Vt_a.shape[0], Vt_b.shape[0])
        Qa = Vt_a[:k_eff].T  # (da, k)
        Qb = Vt_b[:k_eff].T  # (db, k)
        Ca = Xa @ Qa  # (N, k)
        Cb = Xb @ Qb  # (N, k)
        M = Cb.T @ Ca  # (k, k)
        U0, _, Vt0 = np.linalg.svd(M, full_matrices=False)
        R_small = U0 @ Vt0  # (k, k)
        return {
            "mu_a": mu_a,
            "mu_b": mu_b,
            "scale": scale,
            "mean_norm_b": float(np.mean(np.linalg.norm(Xb, axis=1))),
            "Qa": Qa,
            "Qb": Qb,
            "R_small": R_small,
        }

    # Exact thin SVD of Xb^T Xa via economy QR of Xa^T and Xb^T
    Qa, Ra = np.linalg.qr(Xa.T, mode="reduced")  # Qa: (da, r), Ra: (r, N)
    Qb, Rb = np.linalg.qr(Xb.T, mode="reduced")  # Qb: (db, r), Rb: (r, N)
    M = Rb @ Ra.T  # (r_b, r_a)
    U0, _, Vt0 = np.linalg.svd(M, full_matrices=False)
    R_small = U0 @ Vt0  # (r_b, r_a)
    return {
        "mu_a": mu_a,
        "mu_b": mu_b,
        "scale": scale,
        "mean_norm_b": float(np.mean(np.linalg.norm(Xb, axis=1))),
        "Qa": Qa,
        "Qb": Qb,
        "R_small": R_small,
    }


def apply_procrustes(Za: np.ndarray, fit: dict, match_norm: bool = False) -> np.ndarray:
    Xa = Za - fit["mu_a"]
    proj = (Xa @ fit["Qa"]) @ fit["R_small"].T
    mapped = proj @ fit["Qb"].T
    if match_norm and "mean_norm_b" in fit:
        norms = np.linalg.norm(mapped, axis=1, keepdims=True) + 1e-12
        return fit["mu_b"] + mapped * (fit["mean_norm_b"] / norms)
    return fit["mu_b"] + fit["scale"] * mapped


def fit_procrustes_orth(Za_tr: np.ndarray, Zb_tr: np.ndarray) -> dict:
    """Exact full-dimensional orthogonal Procrustes R in O(d) for same-dim models.

    Computes R = (I - Q Q^T) + Q R_Q Q^T on the joint span Q = orth([Xa^T, Xb^T]).
    This is a global optimum of Orthogonal Procrustes over all O(d) that preserves
    norms on unseen test vectors and acts as the identity on the unseen complement.
    """
    mu_a = Za_tr.mean(axis=0)
    mu_b = Zb_tr.mean(axis=0)
    Xa = Za_tr - mu_a
    Xb = Zb_tr - mu_b
    norm_a = float(np.linalg.norm(Xa, "fro"))
    norm_b = float(np.linalg.norm(Xb, "fro"))
    scale = norm_b / norm_a if norm_a > 1e-12 else 1.0

    Q, _ = np.linalg.qr(np.concatenate([Xa.T, Xb.T], axis=1), mode="reduced")  # (d, r)
    Ca = Xa @ Q  # (N, r)
    Cb = Xb @ Q  # (N, r)
    U, _, Vt = np.linalg.svd(Cb.T @ Ca, full_matrices=True)
    R_q = U @ Vt  # (r, r) exact orthogonal
    return {"mu_a": mu_a, "mu_b": mu_b, "scale": scale, "Q": Q, "R_q": R_q}


def apply_procrustes_orth(Za: np.ndarray, fit: dict) -> np.ndarray:
    Xa = Za - fit["mu_a"]
    Q = fit["Q"]
    proj = Xa @ Q  # (N, r)
    orth_part = Xa - proj @ Q.T
    rot_part = (proj @ fit["R_q"].T) @ Q.T
    return fit["mu_b"] + fit["scale"] * (orth_part + rot_part)


def subspace_rotation_angles(Xa: np.ndarray, Xb: np.ndarray, k: int = 32) -> dict:
    """Measure subspace principal angles and Procrustes rotation angle within the
    active top-k subspace (for same-dimensionality within-family models).
    """
    _, _, Vt_a = np.linalg.svd(Xa, full_matrices=False)
    _, _, Vt_b = np.linalg.svd(Xb, full_matrices=False)
    k_eff = min(k, Vt_a.shape[0], Vt_b.shape[0])
    Va = Vt_a[:k_eff].T  # (d, k)
    Vb = Vt_b[:k_eff].T  # (d, k)

    # 1. Principal angles between the two k-dim subspaces
    svals = np.linalg.svd(Va.T @ Vb, compute_uv=False)
    svals = np.clip(svals, -1.0, 1.0)
    subspace_deg = np.degrees(np.arccos(svals))

    # 2. Rotation inside the joint active subspace Q = orth([Va, Vb])
    Q, _ = np.linalg.qr(np.concatenate([Va, Vb], axis=1), mode="reduced")
    Ca = Xa @ Q  # (N, r)
    Cb = Xb @ Q  # (N, r)
    # Orthogonal Procrustes in R^r (exact full r x r orthogonal matrix)
    U, _, Vt = np.linalg.svd(Cb.T @ Ca, full_matrices=True)
    R_q = U @ Vt
    eigvals = np.linalg.eigvals(R_q)
    angles_deg = np.degrees(np.abs(np.angle(eigvals)))
    # Restrict to top-k largest angles / mean angle across the k-dim data support
    # Also compute direct rotation angle of individual data points after scaling
    na = np.linalg.norm(Xa, axis=1) + 1e-12
    nb = np.linalg.norm(Xb, axis=1) + 1e-12
    point_cos = np.clip(np.sum(Xa * Xb, axis=1) / (na * nb), -1.0, 1.0)
    point_deg = np.degrees(np.arccos(point_cos))

    return {
        "subspace_mean_deg": float(np.mean(subspace_deg)),
        "subspace_max_deg": float(np.max(subspace_deg)),
        "procrustes_mean_deg": float(np.mean(angles_deg)),
        "procrustes_rms_deg": float(np.sqrt(np.mean(angles_deg**2))),
        "point_mean_deg": float(np.mean(point_deg)),
    }


def eval_pair_layer(
    Za_tr: np.ndarray,
    Zb_tr: np.ndarray,
    Za_te: np.ndarray,
    Zb_te: np.ndarray,
    same_dim: bool,
    fast: bool = False,
) -> dict:
    mu_a = Za_tr.mean(axis=0)
    mu_b = Zb_tr.mean(axis=0)
    Xa_tr = Za_tr - mu_a
    Xb_tr = Zb_tr - mu_b
    Xa_te = Za_te - mu_a
    Xb_te = Zb_te - mu_b

    norm_a = float(np.linalg.norm(Xa_tr, "fro"))
    norm_b = float(np.linalg.norm(Xb_tr, "fro"))
    scale = norm_b / norm_a if norm_a > 1e-12 else 1.0
    denom_te = float(np.linalg.norm(Xb_te, "fro")) + 1e-12

    all_a = np.concatenate([Za_tr, Za_te], axis=0)
    all_b = np.concatenate([Zb_tr, Zb_te], axis=0)
    cka = linear_cka(all_a, all_b)
    mknn = mutual_knn(all_a, all_b, k=10)

    res: dict = {
        "scale_ratio": scale,
        "cka": cka,
        "mknn10": mknn,
    }

    if not fast:
        # Single SVD per side reused for full Procrustes, PCA-32, PCA-64, and subspace angles!
        Ua, Sa, Vt_a = np.linalg.svd(Xa_tr, full_matrices=False)
        Ub, Sb, Vt_b = np.linalg.svd(Xb_tr, full_matrices=False)
        Qa = Vt_a.T  # (da, r_a)
        Qb = Vt_b.T  # (db, r_b)
        Ca_tr = Ua * Sa  # (N, r_a)
        Cb_tr = Ub * Sb  # (N, r_b)
        Ca_te = Xa_te @ Qa  # (N_te, r_a)

        # Full thin Procrustes
        U0, _, Vt0 = np.linalg.svd(Cb_tr.T @ Ca_tr, full_matrices=False)
        R_full = U0 @ Vt0
        pred_full_c = scale * ((Ca_te @ R_full.T) @ Qb.T)
        proc_rel_err = float(np.linalg.norm(Xb_te - pred_full_c, "fro") / denom_te)
        proc_cos = float(
            np.mean(np.sum(pred_full_c * Xb_te, axis=1) / (np.linalg.norm(pred_full_c, axis=1) * np.linalg.norm(Xb_te, axis=1) + 1e-12))
        )
        res["procrustes_rel_err"] = proc_rel_err
        res["procrustes_cos"] = proc_cos

        # PCA-32 and PCA-64 Procrustes (reusing Vt_a, Vt_b!)
        for pk in (32, 64):
            ke = min(pk, Ca_tr.shape[1], Cb_tr.shape[1])
            Up, _, Vtp = np.linalg.svd(Cb_tr[:, :ke].T @ Ca_tr[:, :ke], full_matrices=False)
            Rp = Up @ Vtp
            pred_pk_c = scale * ((Ca_te[:, :ke] @ Rp.T) @ Qb[:, :ke].T)
            res[f"procrustes_pca{pk}_err"] = float(np.linalg.norm(Xb_te - pred_pk_c, "fro") / denom_te)

    if same_dim:
        mean_shift_rel = float(np.linalg.norm(mu_b - mu_a) / (np.linalg.norm(mu_a) + 1e-12))
        id_rel_err = float(np.linalg.norm(Zb_te - Za_te, "fro") / denom_te)
        pred_ss = mu_b + scale * Xa_te
        ss_rel_err = float(np.linalg.norm(Zb_te - pred_ss, "fro") / denom_te)
        raw_cos = float(np.mean(np.sum(Za_te * Zb_te, axis=1) / (np.linalg.norm(Za_te, axis=1) * np.linalg.norm(Zb_te, axis=1) + 1e-12)))
        cen_cos = float(np.mean(np.sum(Xa_te * Xb_te, axis=1) / (np.linalg.norm(Xa_te, axis=1) * np.linalg.norm(Xb_te, axis=1) + 1e-12)))
        na = np.linalg.norm(Xa_tr, axis=1) + 1e-12
        nb = np.linalg.norm(Xb_tr, axis=1) + 1e-12
        point_deg = float(np.mean(np.degrees(np.arccos(np.clip(np.sum(Xa_tr * Xb_tr, axis=1) / (na * nb), -1.0, 1.0)))))
        res.update(
            {
                "mean_shift_rel": mean_shift_rel,
                "id_rel_err": id_rel_err,
                "shift_scale_rel_err": ss_rel_err,
                "raw_cos": raw_cos,
                "centered_cos": cen_cos,
                "point_mean_deg": point_deg,
            }
        )
        if not fast:
            # Subspace angles (top-32) + exact full-dim orthogonal Procrustes O(d)
            ke = min(32, Qa.shape[1], Qb.shape[1])
            svals = np.clip(np.linalg.svd(Qa[:, :ke].T @ Qb[:, :ke], compute_uv=False), -1.0, 1.0)
            sub_deg = np.degrees(np.arccos(svals))
            fit_orth = fit_procrustes_orth(Za_tr, Zb_tr)
            pred_orth = apply_procrustes_orth(Za_te, fit_orth)
            orth_rel_err = float(np.linalg.norm(Zb_te - pred_orth, "fro") / denom_te)
            orth_c = pred_orth - mu_b
            orth_cos = float(
                np.mean(np.sum(orth_c * Xb_te, axis=1) / (np.linalg.norm(orth_c, axis=1) * np.linalg.norm(Xb_te, axis=1) + 1e-12))
            )
            # Principal rotation angles in joint top-32 subspace
            Q32, _ = np.linalg.qr(np.concatenate([Qa[:, :ke], Qb[:, :ke]], axis=1), mode="reduced")
            U32, _, Vt32 = np.linalg.svd((Xb_tr @ Q32).T @ (Xa_tr @ Q32), full_matrices=True)
            eig_deg = np.degrees(np.abs(np.angle(np.linalg.eigvals(U32 @ Vt32))))
            res.update(
                {
                    "procrustes_orth_rel_err": orth_rel_err,
                    "procrustes_orth_cos": orth_cos,
                    "subspace_mean_deg": float(np.mean(sub_deg)),
                    "subspace_max_deg": float(np.max(sub_deg)),
                    "procrustes_mean_deg": float(np.mean(eig_deg)),
                    "procrustes_rms_deg": float(np.sqrt(np.mean(eig_deg**2))),
                }
            )
    return res


def load_acts(data_dir: Path, short_id: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    f = np.load(data_dir / "acts" / f"{short_id}_facts.npz")
    t = np.load(data_dir / "acts" / f"{short_id}_tasks.npz")
    meta = json.loads((data_dir / "acts" / f"{short_id}_meta.json").read_text())
    return (
        meta,
        f["subj_acts"].astype(np.float32),
        f["recalled"],
        t["task_acts"].astype(np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Directory with acts/ and meta JSONs")
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for compact summary JSONs",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    facts_meta = json.loads((args.data / "facts_meta.json").read_text())
    tasks_meta = json.loads((args.data / "tasks_meta.json").read_text())
    tr_idx = np.array([i for i, x in enumerate(facts_meta) if x["split"] == "train"])
    te_idx = np.array([i for i, x in enumerate(facts_meta) if x["split"] == "test"])

    caps = ["math", "reasoning", "IF", "agentic"]
    cap_indices = {c: np.array([i for i, x in enumerate(tasks_meta) if x["capability"] == c]) for c in caps}

    # Check which models are extracted
    avail = {}
    for mid in BY_SHORT:
        if (args.data / "acts" / f"{mid}_facts.npz").exists():
            avail[mid] = load_acts(args.data, mid)
    print(
        f"Loaded extracted activations for {len(avail)} models: {sorted(avail)}",
        flush=True,
    )

    summary = {
        "models": {},
        "within_family_vs_base": {},
        "within_family_vs_parent": {},
        "capability_drift": {},
        "pairwise_matrices": {},
        "teacher_delta_alignment": {},
        "cross_family": {},
    }

    for mid, (meta, _fa, _rec, _ta) in avail.items():
        spec = BY_SHORT[mid]
        summary["models"][mid] = {
            "short_id": mid,
            "family": spec.family,
            "label": spec.label,
            "stage": spec.stage,
            "regime": spec.regime,
            "parent": spec.parent,
            "branch": spec.branch,
            "tokens_m": spec.tokens_m,
            "is_public": spec.is_public,
            "n_layers": meta["n_layers"],
            "d_model": meta["d_model"],
            "recall_rate": meta["recall_rate"],
            "recall_train": meta["recall_train"],
            "recall_test": meta["recall_test"],
        }

    # 1. Within-family analysis (vs Base AND vs immediate Parent)
    for fam in ("apertus8b", "gemma12b", "gemma31b"):
        fam_specs = [m for m in BY_FAMILY[fam] if m.short_id in avail]
        if not fam_specs:
            continue
        base_id = fam_specs[0].short_id
        _, base_f, base_rec, base_t = avail[base_id]
        n_layers = base_f.shape[1]

        print(
            f"\n=== Analyzing family {fam} (n={len(fam_specs)}, L={n_layers}) ===",
            flush=True,
        )
        for spec in fam_specs:
            mid = spec.short_id
            if mid == base_id:
                continue
            _, f_acts, rec, t_acts = avail[mid]
            # Evaluate on ALL facts (train/test split) so metrics are directly comparable across steps
            layers_vs_base = []
            for li in range(n_layers):
                m = eval_pair_layer(
                    base_f[tr_idx, li],
                    f_acts[tr_idx, li],
                    base_f[te_idx, li],
                    f_acts[te_idx, li],
                    same_dim=True,
                )
                m["layer"] = li
                m["depth_frac"] = li / max(n_layers - 1, 1)
                layers_vs_base.append(m)
            summary["within_family_vs_base"][mid] = {
                "family": fam,
                "base": base_id,
                "shared_recall": float(np.mean(base_rec & rec)),
                "layers": layers_vs_base,
            }

            # Immediate parent edge
            if spec.parent and spec.parent in avail:
                _, p_f, _, p_t = avail[spec.parent]
                layers_vs_parent = []
                for li in range(n_layers):
                    m = eval_pair_layer(
                        p_f[tr_idx, li],
                        f_acts[tr_idx, li],
                        p_f[te_idx, li],
                        f_acts[te_idx, li],
                        same_dim=True,
                    )
                    m["layer"] = li
                    m["depth_frac"] = li / max(n_layers - 1, 1)
                    layers_vs_parent.append(m)
                summary["within_family_vs_parent"][mid] = {
                    "family": fam,
                    "parent": spec.parent,
                    "layers": layers_vs_parent,
                }

                # Per-capability drift (vs parent AND vs base) on 320 task prompts
                cap_res = {"vs_base": {}, "vs_parent": {}}
                for cap in caps:
                    idx = cap_indices[cap]
                    c_tr, c_te = idx[:56], idx[56:]
                    vb, vp = [], []
                    for li in range(n_layers):
                        mb = eval_pair_layer(
                            base_t[c_tr, li],
                            t_acts[c_tr, li],
                            base_t[c_te, li],
                            t_acts[c_te, li],
                            same_dim=True,
                            fast=True,
                        )
                        mb["layer"] = li
                        mb["depth_frac"] = li / max(n_layers - 1, 1)
                        vb.append(mb)

                        mp = eval_pair_layer(
                            p_t[c_tr, li],
                            t_acts[c_tr, li],
                            p_t[c_te, li],
                            t_acts[c_te, li],
                            same_dim=True,
                            fast=True,
                        )
                        mp["layer"] = li
                        mp["depth_frac"] = li / max(n_layers - 1, 1)
                        vp.append(mp)
                    cap_res["vs_base"][cap] = vb
                    cap_res["vs_parent"][cap] = vp
                summary["capability_drift"][mid] = cap_res

        # Pairwise matrices at key depths (25%, 35%, 50%, 75%, 95%)
        key_depths = [0.25, 0.35, 0.50, 0.75, 0.95]
        ids = [s.short_id for s in fam_specs]
        fam_mats = {"models": ids, "by_depth": {}}
        for df in key_depths:
            li = int(round(df * (n_layers - 1)))
            n = len(ids)
            cka_f = np.zeros((n, n))
            cos_f = np.zeros((n, n))
            cka_t = np.zeros((n, n))
            cos_t = np.zeros((n, n))
            for i in range(n):
                Xi_f = avail[ids[i]][1][:, li]
                Xi_t = avail[ids[i]][3][:, li]
                Xi_fc = Xi_f - Xi_f.mean(0, keepdims=True)
                Xi_tc = Xi_t - Xi_t.mean(0, keepdims=True)
                for j in range(n):
                    Xj_f = avail[ids[j]][1][:, li]
                    Xj_t = avail[ids[j]][3][:, li]
                    Xj_fc = Xj_f - Xj_f.mean(0, keepdims=True)
                    Xj_tc = Xj_t - Xj_t.mean(0, keepdims=True)
                    cka_f[i, j] = linear_cka(Xi_f, Xj_f)
                    cka_t[i, j] = linear_cka(Xi_t, Xj_t)
                    cos_f[i, j] = float(
                        np.mean(np.sum(Xi_fc * Xj_fc, axis=1) / (np.linalg.norm(Xi_fc, axis=1) * np.linalg.norm(Xj_fc, axis=1) + 1e-12))
                    )
                    cos_t[i, j] = float(
                        np.mean(np.sum(Xi_tc * Xj_tc, axis=1) / (np.linalg.norm(Xi_tc, axis=1) * np.linalg.norm(Xj_tc, axis=1) + 1e-12))
                    )
            fam_mats["by_depth"][f"{df:.2f}"] = {
                "layer": li,
                "cka_facts": cka_f.tolist(),
                "cos_facts": cos_f.tolist(),
                "cka_tasks": cka_t.tolist(),
                "cos_tasks": cos_t.tolist(),
            }
        summary["pairwise_matrices"][fam] = fam_mats

    # 2. Teacher-specific delta alignment in Gemma 12B (same teacher on different Stage 1 parents!)
    g12_edges = [
        ("A1->B1_sft_mav", "c6777ca8", "378bfb1c"),
        ("A1->B2_opd_mav", "c6777ca8", "a39835e0"),
        ("A1->B4_sft_ergo", "c6777ca8", "5ba3ff6b"),
        ("A1->B3_opd_ergo", "c6777ca8", "81ae97f2"),
        ("A2->B1_sft_mav", "7bb2dbb1", "d0f25bd6"),
        ("A2->B4_sft_ergo", "7bb2dbb1", "e1242b3c"),
        ("A1->B1_RL", "378bfb1c", "9870ba1a"),
        ("A1->B4_RL", "5ba3ff6b", "536a635e"),
        ("A2->B1_RL", "d0f25bd6", "3ebcc2a7"),
    ]
    valid_edges = [(name, p, c) for name, p, c in g12_edges if p in avail and c in avail]
    if valid_edges:
        n_layers = avail[valid_edges[0][1]][1].shape[1]
        edge_names = [e[0] for e in valid_edges]
        delta_align = {"edges": edge_names, "by_domain": {}}
        for domain in ["facts", *caps]:
            # Compute pairwise cosine similarity of flattened activation deltas at each layer
            layer_mats = []
            for li in range(n_layers):
                vecs = []
                for _, p, c in valid_edges:
                    if domain == "facts":
                        d = (avail[c][1][:, li] - avail[p][1][:, li]).reshape(-1)
                    else:
                        idx = cap_indices[domain]
                        d = (avail[c][3][idx, li] - avail[p][3][idx, li]).reshape(-1)
                    vecs.append(d / (np.linalg.norm(d) + 1e-12))
                V = np.stack(vecs, axis=0)
                layer_mats.append((V @ V.T).tolist())
            delta_align["by_domain"][domain] = layer_mats
        summary["teacher_delta_alignment"]["gemma12b"] = delta_align

    # 3. Cross-family alignment: Apertus 8B <-> Gemma 12B <-> Gemma 31B
    cross_pairs = [
        # Same teacher (`large`) vs Base-to-Base across Apertus 8B and Gemma 31B!
        ("de732cc1", "f1321ca9", "Apertus Base <-> Gemma31B Base"),
        ("62760775", "f1321ca9", "Apertus Distilled(large) <-> Gemma31B Base"),
        ("de732cc1", "d3b3835d", "Apertus Base <-> Gemma31B 250M(large)"),
        ("62760775", "d3b3835d", "Apertus Distilled(large) <-> Gemma31B 250M(large)"),
        ("62760775", "fc7a68f0", "Apertus Distilled(large) <-> Gemma31B 50M(large)"),
        # Apertus 8B <-> Gemma 12B
        ("de732cc1", "1332faaf", "Apertus Base <-> Gemma12B Base"),
        ("62760775", "7bb2dbb1", "Apertus Distilled(large) <-> Gemma12B A2(has large)"),
        ("62760775", "c6777ca8", "Apertus Distilled(large) <-> Gemma12B A1(no large)"),
        # Gemma 12B <-> Gemma 31B
        ("1332faaf", "f1321ca9", "Gemma12B Base <-> Gemma31B Base"),
        ("7bb2dbb1", "d3b3835d", "Gemma12B A2(has large) <-> Gemma31B 250M(large)"),
        ("c6777ca8", "d3b3835d", "Gemma12B A1(no large) <-> Gemma31B 250M(large)"),
    ]
    depth_grid = [0.15, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80, 0.95]
    for a_id, b_id, desc in cross_pairs:
        if a_id not in avail or b_id not in avail:
            continue
        _, fa, ra, ta = avail[a_id]
        _, fb, rb, tb = avail[b_id]
        La, Lb = fa.shape[1], fb.shape[1]
        by_depth = []
        for df in depth_grid:
            la = int(round(df * (La - 1)))
            lb = int(round(df * (Lb - 1)))
            mf = eval_pair_layer(
                fa[tr_idx, la],
                fb[tr_idx, lb],
                fa[te_idx, la],
                fb[te_idx, lb],
                same_dim=False,
            )
            # Also task prompts CKA & Procrustes
            t_tr = np.arange(0, 224)
            t_te = np.arange(224, 320)
            mt = eval_pair_layer(ta[t_tr, la], tb[t_tr, lb], ta[t_te, la], tb[t_te, lb], same_dim=False)
            by_depth.append(
                {
                    "depth_frac": df,
                    "layer_a": la,
                    "layer_b": lb,
                    "facts": mf,
                    "tasks": mt,
                }
            )
        summary["cross_family"][f"{a_id}__{b_id}"] = {
            "a": a_id,
            "b": b_id,
            "desc": desc,
            "shared_recall": float(np.mean(ra & rb)),
            "by_depth": by_depth,
        }

    out_path = args.out / "geometry_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

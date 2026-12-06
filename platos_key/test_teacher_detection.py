"""Phase 2 Hackathon Experiment: Testing translation-shift / rotated-delta teacher detection.

Uses already-extracted activations (0 GPUs, pure CPU) to test:
1. Cross-family Plato's Key rotated translation shift:
   Fit Procrustes (R_0, s_0) between Base_A and Base_B on 320 task prompts,
   transport Delta_A = Z_student_A - Z_base_A through R_0 into family B's space,
   and measure cosine similarity with Delta_B = Z_student_B - Z_base_B across layers
   and capabilities! Does shared teacher (`large`) beat non-shared teachers across
   completely different architectures (Apertus 8B <-> Gemma 31B <-> Gemma 12B)?
2. Within-family Gemma 12B B2 capability/teacher forensics:
   Compare per-capability translation shift vectors Delta_cap and shift magnitudes
   of B2 OPD +maverick (a39835e0) against B1 SFT +IF:maverick (378bfb1c, public),
   B4 SFT +IF:ergo (5ba3ff6b), and B3 OPD +IF:ergo (81ae97f2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_geometry import fit_procrustes_thin  # noqa: E402


def load_tasks(data_dir: Path, short_id: str) -> np.ndarray:
    return np.load(data_dir / "acts" / f"{short_id}_tasks.npz")["task_acts"].astype(np.float32)


def transport_delta(delta_a: np.ndarray, fit: dict) -> np.ndarray:
    """Transport a translation shift Delta Z_A through base-to-base Procrustes R_0:
    dZ_hat = s_0 * (dZ_A @ Q_a @ R_small^T @ Q_b^T).
    """
    return fit["scale"] * (((delta_a @ fit["Qa"]) @ fit["R_small"].T) @ fit["Qb"].T)


def cos_flat(A: np.ndarray, B: np.ndarray) -> float:
    a = A.reshape(-1)
    b = B.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cos_mean_shift(A: np.ndarray, B: np.ndarray) -> float:
    """Cosine similarity of the global mean translation shift vector (averaged across prompts)."""
    a = A.mean(axis=0)
    b = B.mean(axis=0)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks_meta = json.loads((args.data / "tasks_meta.json").read_text())
    caps = ["math", "reasoning", "IF", "agentic"]
    cap_idx = {c: np.array([i for i, x in enumerate(tasks_meta) if x["capability"] == c]) for c in caps}

    # --- Experiment 2A: Cross-Family Rotated Translation Shift ---
    # Fit base-to-base Procrustes R_0 on first half of each capability (160 prompts),
    # evaluate rotated delta alignment on HELD-OUT second half (160 prompts)!
    tr_idx = np.concatenate([cap_idx[c][:40] for c in caps])
    te_idx = np.concatenate([cap_idx[c][40:] for c in caps])
    te_cap = {c: cap_idx[c][40:] for c in caps}

    base_ids = {"apertus8b": "de732cc1", "gemma12b": "1332faaf", "gemma31b": "f1321ca9"}
    load_ids = [
        "de732cc1",
        "9bce30de",
        "7bfc4833",
        "62760775",
        "f4d6b90b",
        "1332faaf",
        "c6777ca8",
        "7bb2dbb1",
        "378bfb1c",
        "a39835e0",
        "5ba3ff6b",
        "81ae97f2",
        "d0f25bd6",
        "e1242b3c",
        "f1321ca9",
        "fc7a68f0",
        "13b7febb",
        "d3b3835d",
        "379dbc2a",
    ]
    acts = {m: load_tasks(args.data, m) for m in load_ids}

    cross_tests = [
        # (famA, studentA, labelA, famB, studentB, labelB, shared_teacher_note)
        (
            "apertus8b",
            "62760775",
            "Apertus Step3(large)",
            "gemma31b",
            "d3b3835d",
            "Gemma31B 250M(large)",
            "SAME: large all 4",
        ),
        (
            "apertus8b",
            "62760775",
            "Apertus Step3(large)",
            "gemma31b",
            "fc7a68f0",
            "Gemma31B 50M(large)",
            "SAME: large all 4",
        ),
        (
            "apertus8b",
            "9bce30de",
            "Apertus Step1(large)",
            "gemma31b",
            "d3b3835d",
            "Gemma31B 250M(large)",
            "SAME: large all 4",
        ),
        (
            "apertus8b",
            "62760775",
            "Apertus Step3(large)",
            "gemma12b",
            "7bb2dbb1",
            "Gemma12B A2(large M/A)",
            "PARTIAL: large M/A",
        ),
        (
            "apertus8b",
            "62760775",
            "Apertus Step3(large)",
            "gemma12b",
            "c6777ca8",
            "Gemma12B A1(NO large)",
            "NONE: beam+inkling",
        ),
        (
            "gemma12b",
            "7bb2dbb1",
            "Gemma12B A2(large M/A)",
            "gemma31b",
            "d3b3835d",
            "Gemma31B 250M(large)",
            "PARTIAL: large M/A",
        ),
        (
            "gemma12b",
            "c6777ca8",
            "Gemma12B A1(NO large)",
            "gemma31b",
            "d3b3835d",
            "Gemma31B 250M(large)",
            "NONE: beam+inkling",
        ),
        (
            "gemma12b",
            "7bb2dbb1",
            "Gemma12B A2(large M/A)",
            "gemma31b",
            "fc7a68f0",
            "Gemma31B 50M(large)",
            "PARTIAL: large M/A",
        ),
        (
            "gemma12b",
            "c6777ca8",
            "Gemma12B A1(NO large)",
            "gemma31b",
            "fc7a68f0",
            "Gemma31B 50M(large)",
            "NONE: beam+inkling",
        ),
    ]

    depths = [0.25, 0.35, 0.50, 0.65, 0.80, 0.90, 0.96]
    # Cache base-to-base Procrustes fits per (famA, famB, depth, pca_k)
    fit_cache: dict = {}
    cf_results = []

    print("=== EXPERIMENT 2A: CROSS-FAMILY ROTATED TRANSLATION SHIFT (held-out 160 prompts) ===")
    for famA, stA, lblA, famB, stB, lblB, note in cross_tests:
        bA = acts[base_ids[famA]]
        bB = acts[base_ids[famB]]
        sA = acts[stA]
        sB = acts[stB]
        La, Lb = bA.shape[1], bB.shape[1]

        by_depth = []
        for df in depths:
            la = int(round(df * (La - 1)))
            lb = int(round(df * (Lb - 1)))
            key = (famA, famB, la, lb)
            if key not in fit_cache:
                fit_cache[key] = fit_procrustes_thin(bA[tr_idx, la], bB[tr_idx, lb], pca_k=64)
            fit = fit_cache[key]

            dA_te = sA[te_idx, la] - bA[te_idx, la]
            dB_te = sB[te_idx, lb] - bB[te_idx, lb]
            dA_rot = transport_delta(dA_te, fit)

            per_cap = {}
            for c in caps:
                ci = te_cap[c]
                da_c = transport_delta(sA[ci, la] - bA[ci, la], fit)
                db_c = sB[ci, lb] - bB[ci, lb]
                per_cap[c] = {
                    "cos_flat": cos_flat(da_c, db_c),
                    "cos_mean": cos_mean_shift(da_c, db_c),
                }

            by_depth.append(
                {
                    "depth_frac": df,
                    "layer_a": la,
                    "layer_b": lb,
                    "cos_flat_all": cos_flat(dA_rot, dB_te),
                    "cos_mean_all": cos_mean_shift(dA_rot, dB_te),
                    "by_cap": per_cap,
                }
            )

        best = max(by_depth, key=lambda x: x["cos_flat_all"])
        mid_hi = [x for x in by_depth if x["depth_frac"] >= 0.50]
        mean_hi = float(np.mean([x["cos_flat_all"] for x in mid_hi]))
        cap_hi = {c: float(np.mean([x["by_cap"][c]["cos_flat"] for x in mid_hi])) for c in caps}
        print(
            f"  {lblA:22s} -> {lblB:22s} [{note:18s}]: "
            f"hi50-96%={mean_hi:+.4f} (best@{best['depth_frac'] * 100:.0f}%={best['cos_flat_all']:+.4f}) | "
            f"M={cap_hi['math']:+.3f} R={cap_hi['reasoning']:+.3f} IF={cap_hi['IF']:+.3f} A={cap_hi['agentic']:+.3f}",
            flush=True,
        )
        cf_results.append(
            {
                "pair": f"{stA}->{stB}",
                "label_a": lblA,
                "label_b": lblB,
                "note": note,
                "mean_hi_cos": mean_hi,
                "cap_hi_cos": cap_hi,
                "by_depth": by_depth,
            }
        )

    # --- Experiment 2B: Gemma 12B B2 Capability & Teacher Forensics ---
    print("\n=== EXPERIMENT 2B: GEMMA 12B STAGE-2 CAPABILITY SHIFT & TEACHER FORENSICS (L24-L47) ===")
    g12_edges = [
        ("A1->B1_sft_mav (pub IF:mav)", "c6777ca8", "378bfb1c"),
        ("A1->B2_opd_mav (B2 mystery!)", "c6777ca8", "a39835e0"),
        ("A1->B4_sft_ergo (IF:ergo)", "c6777ca8", "5ba3ff6b"),
        ("A1->B3_opd_ergo (IF:ergo)", "c6777ca8", "81ae97f2"),
        ("A2->B1_sft_mav (pub IF:mav)", "7bb2dbb1", "d0f25bd6"),
        ("A2->B4_sft_ergo (IF:ergo)", "7bb2dbb1", "e1242b3c"),
    ]
    b2_report = {}
    for name, p, c in g12_edges:
        # Relative translation shift norm per capability (normalized by parent norm!) across L24..L47
        ratios = {}
        for cap in caps:
            idx = cap_idx[cap]
            d = acts[c][idx, 24:48] - acts[p][idx, 24:48]
            base_n = np.linalg.norm(acts[p][idx, 24:48], axis=-1) + 1e-12
            ratios[cap] = float(np.mean(np.linalg.norm(d, axis=-1) / base_n))
        mean_r = float(np.mean(list(ratios.values())))
        rel = {cap: ratios[cap] / mean_r for cap in caps}
        b2_report[name] = {"raw_rel_shift": ratios, "cap_over_mean": rel}
        print(
            f"  {name:30s}: rel_shift M={ratios['math']:.4f} R={ratios['reasoning']:.4f} IF={ratios['IF']:.4f} A={ratios['agentic']:.4f} "
            f"| cap/mean: M={rel['math']:.2f}x R={rel['reasoning']:.2f}x IF={rel['IF']:.2f}x A={rel['agentic']:.2f}x"
        )

    out_path = args.out / "teacher_detection_phase2.json"
    out_path.write_text(
        json.dumps(
            {
                "cross_family_rotated_deltas": cf_results,
                "gemma12b_cap_shifts": b2_report,
            },
            indent=2,
        )
    )
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

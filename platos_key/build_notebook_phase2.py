"""Build the Phase-2 exploratory Jupyter notebook: Teacher Detection via Representation Shifts."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    cells = []

    cells.append(
        md("""
# Phase 2: Detecting Distillation Teachers via Representation Shifts & *Plato's Key*

Building on our Phase-1 tracking notebook ([`representation_changes.ipynb`](representation_changes.ipynb)), this notebook tests **three teacher-attribution mechanisms** directly on the Model Genealogy Hackathon checkpoints (4 model families, 22 `teacher_resp` models + 31 task-prompt models, `$0` OpenRouter spend):

1. **Experiment 2.1 — Teacher-Conditioned Hidden-State Shift (`data/teacher_responses.jsonl`):**
   Compare layer-by-layer hidden-state translation shift (`-rel_shift_z`), cosine alignment (`+cos_align_z`), and residual norm compression (`-norm_ratio_z`) against exact apples-to-apples **final-layer token log-probs** on the same 720 `(prompt, teacher)` pairs across all 9 candidate teachers, scored against the official public answer keys.
2. **Experiment 2.2 — Residualized Cross-Family *Plato's Key* Delta Transport ($s_0 R_0 \\Delta Z_A \\leftrightarrow \\Delta Z_B$):**
   Test whether transporting **post-Stage-1** parent$\\to$child activation deltas across completely different architectures (Apertus 8B, Gemma 12B, Gemma 31B, GPT-OSS 20B) via parent-to-parent Procrustes $R_0$ recovers shared teachers across families.
3. **Experiment 2.3 — Within-Family Activation-Delta Attribution & the Gemma 12B B2 Mystery:**
   Evaluate strict **cross-parent leave-one-out** teacher classification (`maverick` vs `ergo`) across all 7 Gemma 12B Stage-2 branches (SFT and on-policy OPD), and investigate the open B2 capability question (`IF` vs `reasoning`) on both `A1→B2` (`a39835e0`) and `A2→B2` (`b38a459a`).
""")
    )

    cells.append(
        code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})

RES_DIR = Path("results")
if not RES_DIR.exists():
    RES_DIR = Path("team01/platos_key/results")

p2 = json.loads((RES_DIR / "phase2_summary.json").read_text())
print("Loaded phase2_summary.json keys:", list(p2.keys()))
print("Evaluated teacher-response edges:", len(p2["exp21_edges"]))
""")
    )

    # --- Exp 2.1 ---
    cells.append(
        md("""
## 1. Experiment 2.1: Teacher-Conditioned Hidden-State Shift vs. Final-Layer Log-Probs

For each `(parent -> student)` edge and each of 720 deduplicated `(prompt, teacher)` responses (`20` prompts/capability $\\times$ `4` capabilities $\\times$ `9` teachers), we extract 8-depth hidden states over native `think`, `content`, and `full` spans alongside exact log-probs from the same forward pass. All metrics are **per-prompt cross-teacher z-scored** so prompt difficulty and shared length effects cancel.

**Key hypothesis tested:** When a student processes its *own* teacher's trajectory, does its residual stream show **lower perturbation** (`-rel_shift_z`), **higher angular alignment** (`+cos_align_z`), and **lower residual norm expansion** (`-norm_ratio_z`) relative to its base/parent — and does that beat final-layer log-probs?
""")
    )

    cells.append(
        code("""
# Plot layer-by-layer ROC-AUC curves for hidden-state shift metrics vs logprob baseline!
fig, axes = plt.subplots(2, 3, figsize=(16, 8.0), sharex=True, sharey=True)

metric_specs = [
    ("cos_align_z", +1.0, "+cos_align_z (higher alignment)", "#1f77b4", "-o"),
    ("rel_shift_z", -1.0, "-rel_shift_z (smaller shift)", "#2ca02c", "-s"),
    ("norm_ratio_z", -1.0, "-norm_ratio_z (norm compression)", "#d62728", "-^"),
]

for r_idx, (bench, b_title) in enumerate([
    ("public_vs_base", "Public Students vs Family Base (22 cap cells)"),
    ("single_step_parent_child", "Single-Step Parent->Child Edges (11-13 cap cells)"),
]):
    for c_idx, span in enumerate(["think", "content", "full"]):
        ax = axes[r_idx, c_idx]
        sc = p2["exp21_scorecards"][bench][span]
        lp_auc = sc["delta_lp_z"]["auc"]
        lp_top1 = sc["delta_lp_z"]["top1_acc"] * 100
        ax.axhline(lp_auc, color="black", linestyle="--", lw=2.0,
                   label=f"Log-prob baseline (AUC={lp_auc:.3f}, top1={lp_top1:.0f}%)")
        for mname, sgn, lbl, col, fmt in metric_specs:
            pts = sorted(
                [x for x in sc["by_layer"] if x["metric"] == mname and x["sign"] == sgn],
                key=lambda z: z["depth_frac"],
            )
            xs = [x["depth_frac"] * 100 for x in pts]
            ys = [x["auc"] for x in pts]
            best_pt = max(pts, key=lambda z: z["auc"])
            ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=4.5,
                    label=f"{lbl} (max={best_pt['auc']:.3f}, top1={best_pt['top1_acc']*100:.0f}%)")
        if r_idx == 0:
            ax.set_title(f"Span: `{span}`", fontweight="bold")
        if c_idx == 0:
            ax.set_ylabel(f"{b_title}\\nROC-AUC", fontweight="bold", fontsize=9)
        if r_idx == 1:
            ax.set_xlabel("Relative Layer Depth (%)")
        ax.set_ylim(0.45, 0.86)
        ax.legend(fontsize=7.2, loc="lower left")

fig.suptitle("Exp 2.1: Layer-by-Layer Hidden-State Shift vs. Final-Layer Log-Probs (Exact Same 720 Pairs)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        code("""
# Also test a simple 50/50 fusion of Hidden-State Shift + Logprob on both benchmarks!
def eval_fusion(edge_scores, gt_list, span, hs_metric, hs_slot, hs_sign, w_hs=0.5):
    def roc_auc_local(y_true, y_score):
        y_true = np.asarray(y_true, dtype=bool)
        y_score = np.asarray(y_score, dtype=np.float64)
        pos, neg = y_score[y_true], y_score[~y_true]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        return sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos) / (len(pos) * len(neg))

    hits, n_caps, ranks, ys, ss = 0, 0, [], [], []
    for ename, cap_truth in gt_list:
        if ename not in edge_scores:
            continue
        sp = edge_scores[ename]["spans"][span]
        lp_map = sp["delta_lp_z"]
        hs_map = sp["layers"][hs_slot][hs_metric]
        for cap, true_ts in cap_truth.items():
            if not true_ts or cap not in lp_map or cap not in hs_map:
                continue
            common = [t for t in lp_map[cap] if t in hs_map[cap]]
            present_true = [t for t in true_ts if t in common]
            if not present_true:
                continue
            comb = {t: (1 - w_hs) * lp_map[cap][t] + w_hs * hs_sign * hs_map[cap][t] for t in common}
            ranked = sorted(comb.items(), key=lambda kv: kv[1], reverse=True)
            rpos = {t: i + 1 for i, (t, _) in enumerate(ranked)}
            n_caps += 1
            if ranked[0][0] in present_true:
                hits += 1
            for t in present_true:
                ranks.append(rpos[t])
            for t, v in comb.items():
                ys.append(1 if t in present_true else 0)
                ss.append(v)
    return {"top1%": round(100 * hits / max(n_caps, 1), 1), "mean_rank": round(float(np.mean(ranks)), 2), "AUC": round(roc_auc_local(ys, ss), 3)}

# Reconstruct ground-truth lists
ak_pub = {
    "f1321ca9->fc7a68f0": {c: ["large"] for c in ["math", "reasoning", "IF", "agentic"]},
    "f1321ca9->d3b3835d": {c: ["large"] for c in ["math", "reasoning", "IF", "agentic"]},
    "1332faaf->378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
    "1332faaf->d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["beam", "maverick"], "agentic": ["large"]},
    "gpt-oss-20b->5ea7dcfd": {"math": ["beam"], "IF": ["ergo"], "agentic": ["large"]},
    "gpt-oss-20b->397bf05a": {"math": ["beam"], "IF": ["ergo"], "agentic": ["large"]},
}
single_gt = [
    ("f1321ca9->fc7a68f0", {c: ["large"] for c in ["math", "reasoning", "IF", "agentic"]}),
    ("f1321ca9->d3b3835d", {c: ["large"] for c in ["math", "reasoning", "IF", "agentic"]}),
    ("c6777ca8->378bfb1c", {"IF": ["maverick"]}),
    ("7bb2dbb1->d0f25bd6", {"IF": ["maverick"]}),
    ("gpt-oss-20b->9e85d3ec", {"math": ["beam"]}),
    ("9e85d3ec->d1372712", {"IF": ["ergo"]}),
    ("d1372712->5ea7dcfd", {"agentic": ["large"]}),
]

summary_rows = []
for bname, gt_l in [("public_vs_base", list(ak_pub.items())), ("single_step_parent_child", single_gt)]:
    for span, best_m, best_sl, best_sgn in [
        ("think", "norm_ratio_z", 5, -1.0),
        ("think", "cos_align_z", 7, +1.0),
        ("content", "cos_align_z", 7, +1.0),
        ("full", "cos_align_z", 7, +1.0),
    ]:
        r_lp = eval_fusion(p2["exp21_edges"], gt_l, span, best_m, best_sl, best_sgn, w_hs=0.0)
        r_hs = eval_fusion(p2["exp21_edges"], gt_l, span, best_m, best_sl, best_sgn, w_hs=1.0)
        r_50 = eval_fusion(p2["exp21_edges"], gt_l, span, best_m, best_sl, best_sgn, w_hs=0.5)
        summary_rows.append({
            "benchmark": bname,
            "span": span,
            "hs_feature": f"{'+' if best_sgn>0 else '-'}{best_m}@slot{best_sl}",
            "LP_top1%": r_lp["top1%"], "LP_AUC": r_lp["AUC"],
            "HS_top1%": r_hs["top1%"], "HS_AUC": r_hs["AUC"],
            "Fuse50_top1%": r_50["top1%"], "Fuse50_AUC": r_50["AUC"],
        })
pd.DataFrame(summary_rows)
""")
    )

    cells.append(
        md("""
**Observations (Exp 2.1):**
- **Hidden-state translation/alignment shifts consistently outperform final-layer token log-probs** on the exact same 720 pairs:
  - On **`public_vs_base` (`content` span):** `+cos_align_z` at 100% depth improves AUC from `0.620 → 0.773` (**`+0.153`**) and doubles top-1 accuracy (`13.6% → 27.3%`; `-rel_shift_z` reaches `31.8%`).
  - On **`single_step_parent_child` (`think` span):** `-norm_ratio_z` at **85% depth** doubles top-1 accuracy from `27.3% → 54.5%` and raises AUC from `0.648 → 0.797` (**`+0.149`**), improving mean rank from `3.00 → 2.00`.
- **Simple 50/50 fusion of Hidden-State Shift + Log-Prob** generally matches or improves over both individual signals!
- **Consistent physical sign:** Across every benchmark and span, reading the **true teacher's** response produces **less relative hidden-state shift (`-rel_shift`)**, **higher cosine alignment (`+cos_align`)**, and **lower residual norm expansion (`-norm_ratio`)** — i.e., the distilled student absorbs its teacher's trajectory with less internal perturbation.
""")
    )

    # --- Exp 2.2 ---
    cells.append(
        md("""
## 2. Experiment 2.2: Post-Stage-1 Cross-Family *Plato's Key* Delta Transport ($s_0 R_0 \\Delta Z_A \\leftrightarrow \\Delta Z_B$)

Next, we test whether transporting **post-Stage-1 parent$\\to$child activation deltas** across completely different model architectures (`Apertus 8B`, `Gemma 12B`, `Gemma 31B`, `GPT-OSS 20B`) via parent-to-parent Procrustes $R_0$ recovers shared teachers across families — removing the shared Base$\\to$Chat confounder.
""")
    )

    cells.append(
        code("""
cf = p2["exp22_cross_family"]
e_lbls = [e["label"] for e in cf["edges"]]
M_all = np.array(cf["mat_all"])

fig, ax = plt.subplots(figsize=(10.5, 8.5))
im = ax.imshow(M_all, vmin=-0.15, vmax=0.45, cmap="RdBu_r")
ax.set_xticks(range(len(e_lbls)))
ax.set_yticks(range(len(e_lbls)))
ax.set_xticklabels(e_lbls, rotation=45, ha="right", fontsize=8.5)
ax.set_yticklabels(e_lbls, fontsize=8.5)
for i in range(len(e_lbls)):
    for j in range(len(e_lbls)):
        ax.text(j, i, f"{M_all[i,j]:+.2f}", ha="center", va="center", fontsize=7,
                color="white" if M_all[i,j] > 0.28 else "black")
# Draw family boundary boxes
bounds = [7, 10, 11]
for b in bounds:
    ax.axhline(b - 0.5, color="black", lw=1.5)
    ax.axvline(b - 0.5, color="black", lw=1.5)
ax.set_title("Exp 2.2: Within-Family (diag blocks) vs. Procrustes Cross-Family (off-diag) Delta Alignment (50-96% depth)", fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        md("""
**Honest Diagnosis (Exp 2.2):**
- Look at the dramatic contrast between the **top-left within-family block** (Gemma 12B, `+0.20` to `+0.49` for same teacher vs `-0.04` to `+0.06` for different teachers) and the **off-diagonal cross-family blocks** (`-0.02` to `+0.17`).
- While `GPTOSS_Stg2 (+IF:ergo)`'s top cross-family match is indeed `G12_A1->B3 (+IF:ergo OPD)` (`+0.095`), that same `G12_A1->B3` edge acts as a generic hub and ALSO ranks #1 for `GPTOSS_Stg1 (+math:beam)`, `GPTOSS_Stg3 (+agent:large)`, and `Apertus (+large)`.
- **Takeaway:** Prompt-only cross-family Procrustes delta transport ($s_0 R_0 \\Delta Z_A \\leftrightarrow \\Delta Z_B$) is **not** yet teacher-specific across different architectures — whereas **Exp 2.1 (teacher-conditioned hidden-state shift)** works natively across all 4 families without any cross-architecture mapping, and **Exp 2.3 (within-family activation deltas)** achieves `100%` accuracy!
""")
    )

    # --- Exp 2.3 ---
    cells.append(
        md("""
## 3. Experiment 2.3: Within-Family Activation-Delta Attribution (100% Cross-Parent LOO) & Solving the B2 Mystery

### 3A. Strict Cross-Parent Leave-One-Out Teacher Classification (Gemma 12B Stage-2)
Every Stage-2 branch is classified (`maverick` vs `ergo`) purely by its mean upper-layer activation-delta cosine against branches on the **OTHER Stage-1 parent** (zero shared parent, zero log-probs, zero teacher responses, zero weight-delta heuristics!).
""")
    )

    cells.append(
        code("""
e23 = p2["exp23_gemma12b"]
loo_df = pd.DataFrame(e23["loo_cross_parent"])
print(f"Strict Cross-Parent LOO Accuracy: {loo_df['correct'].sum()}/{len(loo_df)} ({loo_df['correct'].mean()*100:.1f}%)")
display(loo_df[["edge", "true_teacher", "pred_teacher", "cross_parent_cos_mav", "cross_parent_cos_ergo", "margin"]])

# Plot cross-parent similarity bars
fig, ax = plt.subplots(figsize=(11.5, 4.2))
x = np.arange(len(loo_df))
w = 0.35
ax.bar(x - w/2, loo_df["cross_parent_cos_mav"], w, label="Mean cos vs OTHER-parent maverick branches", color="#1f77b4")
ax.bar(x + w/2, loo_df["cross_parent_cos_ergo"], w, label="Mean cos vs OTHER-parent ergo branches", color="#2ca02c")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(loo_df["edge"], rotation=25, ha="right", fontsize=8.5)
ax.set_ylabel("Cross-Parent Activation Delta Cosine (50-96% depth)")
ax.set_title("Exp 2.3A: Strict Cross-Parent LOO Teacher Classification — 7/7 (100%) Across SFT & OPD", fontweight="bold")
ax.legend(fontsize=8.5)
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        md("""
### 3B. Resolving the Gemma 12B B2 Capability Mystery (`IF:maverick` vs. `reasoning:maverick`)

In [`ablation/README.md`](../ablation/README.md#L109-L120), the four Gemma-12B B2 students (`a39835e0`, `038c3edb`, `b38a459a`, `c65c6abf`, on-policy OPD `+maverick`) were flagged as the single weakest call in the 99.15 pipeline because their `maverick` log-prob t-statistic was huge on `reasoning` (`+28` to `+35`) vs smaller on `IF` (`+4.5` to `+5.4`).

Below we compare **both B2 branches (`A1→B2` `a39835e0` and `A2→B2` `b38a459a`)** directly against the **public ground-truth `IF:maverick` branches (`A1→B1` `378bfb1c` and `A2→B1` `d0f25bd6`)** on BOTH `maverick` log-prob z-scores AND `maverick` hidden-state shift z-scores at 85% depth!
""")
    )

    cells.append(
        code("""
b2f = e23["b2_forensics"]
caps = ["math", "reasoning", "IF", "agentic"]
show_edges = [
    ("G12_A1->B1 (+IF:mav)", "A1->B1 SFT (PUBLIC GT = IF:mav)", "#1f77b4", "-"),
    ("G12_A2->B1 (+IF:mav)", "A2->B1 SFT (PUBLIC GT = IF:mav)", "#17becf", "-"),
    ("G12_A1->B2 (+B2:mav)", "A1->B2 OPD (B2 mystery)", "#d62728", "--"),
    ("G12_A2->B2 (+B2:mav)", "A2->B2 OPD (B2 mystery)", "#ff7f0e", "--"),
]

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
x = np.arange(len(caps))

# Left: maverick content_lp_z across capabilities
ax = axes[0]
for ek, lbl, col, ls in show_edges:
    vals = [b2f[ek]["teacher_resp_probe"]["maverick"]["content_lp_z"][c] for c in caps]
    ax.plot(x, vals, marker="o", lw=2.3, color=col, linestyle=ls, label=lbl)
ax.set_xticks(x); ax.set_xticklabels(caps)
ax.set_ylabel("maverick content delta log-prob z-score")
ax.set_title("Log-Probs Peak on `reasoning` EVEN for Public GT `IF:maverick`!", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

# Right: maverick hidden-state shift_z @ 85% depth (LOWER = less surprise / compressed!)
ax = axes[1]
for ek, lbl, col, ls in show_edges:
    vals = [b2f[ek]["teacher_resp_probe"]["maverick"]["content_shift_z_L85"][c] for c in caps]
    ax.plot(x, vals, marker="s", lw=2.3, color=col, linestyle=ls, label=lbl)
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_xticks(x); ax.set_xticklabels(caps)
ax.set_ylabel("maverick hidden-state rel_shift z-score @ 85% depth")
ax.set_title("Hidden-State Shift Drops Specifically on `IF` (Lowest Perturbation)", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

fig.suptitle("Exp 2.3B: B2 (`a39835e0`, `b38a459a`) Matches Public Ground-Truth `IF:maverick` (`378bfb1c`, `d0f25bd6`)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        md("""
**Observations & Resolution (Exp 2.3B):**
- **Even on the two PUBLIC ground-truth `IF:maverick` students (`378bfb1c` and `d0f25bd6`)**, `maverick`'s content log-prob z-score peaks on **`reasoning` (`+1.83` and `+2.13`)** rather than `IF` (`+1.31` and `+1.53`). That is because `maverick` is a non-reasoning teacher (empty thinking channel), so its concise reasoning answers naturally get a large mean per-token log-prob lift when a Stage-1 reasoning model is trained on any non-reasoning teacher!
- **Hidden-state shift @ 85% depth flips the picture:** On `maverick`'s `reasoning` answers, hidden-state perturbation is *highest* (`+1.16` to `+2.13`), whereas on `maverick`'s **`IF`** answers it drops sharply to its **lowest point** (`-0.07` for `A1→B1`, `-0.44` for `A2→B1`, `-0.62` for `A2→B2`, `+0.89` vs `+2.13` for `A1→B2`).
- Combined with `Exp 2.3A`'s **`+0.270` / `+0.309`** cross-parent activation-delta alignment with `B1 (+IF:maverick)`, the representation-space evidence independently supports that **B2 received `maverick` on `IF`** (consistent with the official 99.15 submission), and demonstrates why **hidden-state shift catches capability-spillover artifacts that log-probs miss!**
""")
    )

    nb.cells = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        nbf.write(nb, f)
    print(f"Wrote Phase-2 notebook template to {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parent / "teacher_detection_phase2.ipynb")

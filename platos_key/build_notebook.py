"""Build the exploratory Jupyter notebook for Plato's Key representation tracking."""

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

    # --- Title & Intro ---
    cells.append(
        md("""
# Tracking Representation Changes During Distillation via *Plato's Key*

This notebook explores how an LLM's internal representations evolve over the course of distillation, inspired by Hazy Research's [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng et al., Nov 2026).

### Questions We Investigate
1. **Dose-response dynamics:** As a student is distilled on more tokens from a teacher (Apertus 8B 4-step `large` ramp; Gemma 4 31B `0M → 50M → ~104M → 250M` `large` ramp), do internal representations stay fixed, shift/rescale, rotate rigidly, or warp nonlinearly — and *which layers* move?
2. **Post-training regimes:** How do representation changes differ across **Stage-1 SFT**, **Stage-2 Off-Policy SFT**, **Stage-2 On-Policy Distillation (OPD)**, and **RL** (Gemma 4 12B multi-stage tree)?
3. **Functional interchangeability (Causal *Plato's Key* swaps):** Can we plug a factual key (last-subject-token hidden state) from a base checkpoint directly into a distilled checkpoint (and vice versa) — with zero rotation, shift+scale only, or orthogonal Procrustes rotation — and flip the recipient's answer? Can donor keys **unlock dark memories** (facts a model misses on its own)?
4. **Bridge to the Model Genealogy Hackathon:**
   - Do **same-teacher** distillation steps move activations in parallel directions across *different* parent models and across SFT vs OPD?
   - When two *different* model families (Apertus 8B and Gemma 31B) are distilled on the same teacher (`large`), do their cross-family representations converge?

### Experimental Setup
- **24 checkpoints** across 3 families (pre-cached on the node; `$0` OpenRouter spend):
  - **Apertus 1.5 ~8B** (`32` layers, `d=4096`): 5-checkpoint `large` dose ramp (`de732cc1 → 9bce30de → 7bfc4833 → 62760775 → f4d6b90b`).
  - **Gemma 4 ~31B** (`60` layers, `d=5376`): public known-token `large` dose ramp (`f1321ca9` 0M → `fc7a68f0` 50M → `13b7febb` ~104M → `bf24beec` RL2 → `d3b3835d` 250M → `379dbc2a` +RL).
  - **Gemma 4 ~12B** (`48` layers, `d=3840`): 13-checkpoint multi-stage tree (`1332faaf` Base → Stage-1 roots `A1=c6777ca8`, `A2=7bb2dbb1` → Stage-2 off-policy SFT vs on-policy OPD on `IF:maverick` / `IF:ergo` → RL checkpoints).
- **Probe datasets:**
  - **295 factual-key prompts** across 7 relations (`country_capital`, `city_country`, `state_capital`, `element_symbol`, `state_abbrev`, `country_language`, `landmark_country`), deterministically split by subject (`203` train / `92` test; explicit `<bos>` prepended for all tokenizers).
  - **320 cached hackathon task prompts** (`team01/data/prompts.jsonl`, 80 each for `math`, `reasoning`, `IF`, `agentic`), rendered with each model's chat template.
""")
    )

    # --- Cell 1: Imports & Load Data ---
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

geom = json.loads((RES_DIR / "geometry_summary.json").read_text())
swaps = {}
for suite in ["apertus8b", "gemma12b", "gemma31b", "cross_family"]:
    p = RES_DIR / f"swaps_{suite}.json"
    if p.exists():
        swaps[suite] = json.loads(p.read_text())

models_df = pd.DataFrame.from_dict(geom["models"], orient="index")
models_df["recall_pct"] = (models_df["recall_rate"] * 100).round(1)
print(f"Loaded geometry for {len(models_df)} models and swap suites: {list(swaps.keys())}")
models_df[["family", "label", "stage", "regime", "parent", "tokens_m", "n_layers", "d_model", "recall_pct"]]
""")
    )

    # --- Section 1: Dose-Response Dynamics ---
    cells.append(
        md("""
## 1. Dose-Response Representation Drift Over Distillation Time

We first track two clean distillation dose ramps from the same teacher (`large`):
- **Apertus 8B**: `Base (de732cc1) → Step 1 (9bce30de) → Step 2 (7bfc4833) → Step 3 (62760775) → Step 4 +RL (f4d6b90b)`
- **Gemma 4 31B**: `Base 0M (f1321ca9) → 50M (fc7a68f0) → ~104M (13b7febb) → ~104M+RL (bf24beec) → 250M (d3b3835d) → 250M+RL (379dbc2a)`

For every layer, we decompose representation drift on held-out factual keys into:
- **Linear CKA** (invariant to orthogonal rotation and global scale),
- **Pointwise angular drift** (mean angle in degrees between centered activations $\\tilde{z}_{\\text{base}}$ and $\\tilde{z}_t$),
- **Relative mean shift** $\\|\\mu_t - \\mu_0\\|_2 / \\|\\mu_0\\|_2$,
- **Relative reconstruction error** under Identity ($z_0$), Shift+Scale ($\\mu_t + s(z_0 - \\mu_0)$), and full-dim Orthogonal Procrustes ($\\mu_t + s R (z_0 - \\mu_0)$).
""")
    )

    cells.append(
        code("""
def get_curve(mid, key, ref="base"):
    bucket = "within_family_vs_base" if ref == "base" else "within_family_vs_parent"
    ls = geom[bucket][mid]["layers"]
    depths = np.array([x["depth_frac"] * 100 for x in ls])
    vals = np.array([x[key] for x in ls])
    return depths, vals

fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True)

ap_order = ["9bce30de", "7bfc4833", "62760775", "f4d6b90b"]
ap_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(ap_order)))

g31_order = ["fc7a68f0", "13b7febb", "bf24beec", "d3b3835d", "379dbc2a"]
g31_colors = plt.cm.plasma(np.linspace(0.15, 0.88, len(g31_order)))

metrics = [
    ("cka", "Linear CKA vs Base", None),
    ("point_mean_deg", "Mean Angular Drift (degrees)", None),
    ("mean_shift_rel", "Relative Mean Shift ||d_mu||/||mu_0||", None),
]

for row_idx, (fam_name, order, colors) in enumerate([
    ("Apertus 8B (large dose ramp)", ap_order, ap_colors),
    ("Gemma 4 31B (known-token large ramp)", g31_order, g31_colors),
]):
    for col_idx, (mkey, title, ylim) in enumerate(metrics):
        ax = axes[row_idx, col_idx]
        for mid, col in zip(order, colors):
            d, v = get_curve(mid, mkey, ref="base")
            ls_style = "--" if geom["models"][mid]["regime"] == "rl" else "-"
            ax.plot(d, v, label=f"{mid} {geom['models'][mid]['label']}", color=col, lw=2, linestyle=ls_style)
        ax.axvspan(22, 38, color="gold", alpha=0.14, label="Plato's Key zone (22-38%)" if col_idx == 0 else None)
        if row_idx == 0:
            ax.set_title(title, fontweight="bold")
        if col_idx == 0:
            ax.set_ylabel(fam_name, fontweight="bold")
        if row_idx == 1:
            ax.set_xlabel("Relative Layer Depth (%)")
        if col_idx == 2:
            ax.legend(fontsize=7.5, loc="upper left")

fig.suptitle("Layer-by-Layer Representation Drift Across Distillation Dose Ramps (Factual Keys)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        code("""
# Token-dose scaling on Gemma 31B (0M -> 50M -> ~104M -> 250M) across early/mid/late depth
g31_sft = ["fc7a68f0", "13b7febb", "d3b3835d"]
g31_rl = ["bf24beec", "379dbc2a"]
depths_pick = [(18, "Early (L18, 30% - Key zone)"), (36, "Mid (L36, 60%)"), (57, "Late (L57, 95%)")]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
for ax, (mkey, ylabel) in zip(
    axes,
    [("point_mean_deg", "Mean Angular Drift (deg)"), ("cka", "Linear CKA vs Base"), ("id_rel_err", "Identity Rel L2 Error")],
):
    for li, lbl in depths_pick:
        xs = [0.0] + [geom["models"][m]["tokens_m"] for m in g31_sft]
        ys = [0.0 if mkey != "cka" else 1.0] + [geom["within_family_vs_base"][m]["layers"][li][mkey] for m in g31_sft]
        line, = ax.plot(xs, ys, "-o", lw=2.2, ms=6, label=lbl)
        # Overlay RL checkpoints as open diamonds
        xrl = [geom["models"][m]["tokens_m"] for m in g31_rl]
        yrl = [geom["within_family_vs_base"][m]["layers"][li][mkey] for m in g31_rl]
        ax.scatter(xrl, yrl, marker="D", s=55, facecolors="white", edgecolors=line.get_color(), linewidths=1.8, zorder=5)
    ax.set_xlabel("Distillation Tokens from `large` (Millions)")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
axes[0].legend(fontsize=8.5, loc="upper left")
fig.suptitle("Gemma 4 31B: Monotonic Dose Scaling (circles = SFT, diamonds = +RL)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

# Print concise numerical summary table
rows = []
for mid in ["fc7a68f0", "13b7febb", "bf24beec", "d3b3835d", "379dbc2a"]:
    m = geom["models"][mid]
    ls = geom["within_family_vs_base"][mid]["layers"]
    rows.append({
        "model": f"{mid} ({m['label']})",
        "tokens_M": m["tokens_m"],
        "regime": m["regime"],
        "L18_CKA": round(ls[18]["cka"], 4),
        "L18_deg": round(ls[18]["point_mean_deg"], 2),
        "L36_CKA": round(ls[36]["cka"], 4),
        "L36_deg": round(ls[36]["point_mean_deg"], 2),
        "L57_CKA": round(ls[57]["cka"], 4),
        "L57_deg": round(ls[57]["point_mean_deg"], 2),
        "L57_mean_shift": round(ls[57]["mean_shift_rel"], 3),
    })
pd.DataFrame(rows)
""")
    )

    cells.append(
        md("""
**Observations (Section 1):**
- **Early/middle Plato's Key layers stay remarkably invariant under distillation:** In Apertus 8B (`L10`, 32% depth), CKA stays `1.0000` across all 4 steps and angular drift grows gently from `3.55° → 4.69°`. In Gemma 31B (`L18`, 30% depth), CKA stays `>0.992` even at `250M` tokens (`4.95° → 6.04° → 8.87°`).
- **Drift is strongly concentrated in the upper third of the network:** At `95–100%` depth, Gemma 31B drops to `CKA = 0.767` and `30.2°` angular drift at `250M` tokens (and mean shift `~42%`).
- **RL barely moves factual-key representations compared to SFT:** Adding RL (`13b7febb → bf24beec`, `d3b3835d → 379dbc2a`, `62760775 → f4d6b90b`) shifts angular drift by `<0.4°` across nearly all layers (diamonds sit almost directly on top of circles).
""")
    )

    # --- Section 2: Gemma 12B Multi-Stage Regimes ---
    cells.append(
        md("""
## 2. Multi-Stage Regimes: Stage-1 SFT vs Stage-2 Off-Policy SFT vs On-Policy OPD vs RL (Gemma 4 12B)

Gemma 4 12B (`1332faaf`, 48 layers) lets us compare **parent → child** representation shifts across four distinct post-training regimes on the same base architecture:
1. **Stage-1 heavy multi-teacher SFT** (`Base → A1 c6777ca8`, `Base → A2 7bb2dbb1`)
2. **Stage-2 Off-Policy SFT** (`A1 → B1 378bfb1c +mav`, `A1 → B4 5ba3ff6b +ergo`, `A2 → B1 d0f25bd6 +mav`, `A2 → B4 e1242b3c +ergo`)
3. **Stage-2 On-Policy Distillation (OPD)** (`A1 → B2 a39835e0 +mav`, `A1 → B3 81ae97f2 +ergo`)
4. **Stage-3 RL** (`B1 → 9870ba1a`, `B2 → 038c3edb`, `B4 → 536a635e`, `A2-B1 → 3ebcc2a7`)
""")
    )

    cells.append(
        code("""
regime_groups = {
    "Stage-1 SFT": (["c6777ca8", "7bb2dbb1"], "#1f77b4", "-"),
    "Stage-2 Off-Policy SFT": (["378bfb1c", "5ba3ff6b", "d0f25bd6", "e1242b3c"], "#d62728", "-"),
    "Stage-2 On-Policy OPD": (["a39835e0", "81ae97f2"], "#2ca02c", "--"),
    "Stage-3 RL": (["9870ba1a", "038c3edb", "536a635e", "3ebcc2a7"], "#9467bd", ":"),
}

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), sharex=True)
for ax, (mkey, title) in zip(
    axes,
    [("cka", "Parent->Child CKA (Facts)"), ("point_mean_deg", "Parent->Child Angular Drift (deg)"), ("mean_shift_rel", "Parent->Child Mean Shift")],
):
    for gname, (mids, color, ls) in regime_groups.items():
        curves = []
        for mid in mids:
            d, v = get_curve(mid, mkey, ref="parent")
            curves.append(v)
            ax.plot(d, v, color=color, alpha=0.25, lw=1.2)
        mean_c = np.mean(curves, axis=0)
        ax.plot(d, mean_c, color=color, lw=2.5, linestyle=ls, label=f"{gname} (n={len(mids)})")
    ax.axvspan(22, 38, color="gold", alpha=0.12)
    ax.set_xlabel("Relative Layer Depth (%)")
    ax.set_title(title, fontweight="bold")
axes[0].legend(fontsize=8.5, loc="lower left")
fig.suptitle("Gemma 4 12B: Parent -> Child Representation Drift by Training Regime", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        code("""
# Pairwise CKA heatmaps across all 13 Gemma 12B checkpoints at 30% vs 75% depth (tasks vs facts)
pm = geom["pairwise_matrices"]["gemma12b"]
ids = pm["models"]
labels = [f"{i} {geom['models'][i]['label'][:14]}" for i in ids]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
for ax, (depth_key, mat_key, title) in zip(
    axes,
    [
        ("0.35", "cka_facts", "Factual Keys CKA @ 35% Depth"),
        ("0.75", "cka_facts", "Factual Keys CKA @ 75% Depth"),
        ("0.75", "cka_tasks", "Task Prompts (320) CKA @ 75% Depth"),
    ],
):
    M = np.array(pm["by_depth"][depth_key][mat_key])
    im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap="magma")
    ax.set_xticks(range(len(ids)))
    ax.set_yticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(labels if ax is axes[0] else ids, fontsize=8)
    ax.set_title(title, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle("Gemma 4 12B Representation Similarity Tree (Base, A1 Subtree, A2 Subtree)", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    # --- Section 3: Capability-Specific Drift ---
    cells.append(
        md("""
## 3. Capability-Specific Representation Drift on Cached Hackathon Prompts

Using the 320 cached prompts (`80` each for `math`, `reasoning`, `IF`, `agentic`), we compare how much representations move per capability during:
- **Gemma 31B** 250M `large` (all 4 capabilities),
- **Gemma 12B Stage-2** steps that add a **single capability** (`+IF:maverick` or `+IF:ergo`, SFT vs OPD).
""")
    )

    cells.append(
        code("""
caps = ["math", "reasoning", "IF", "agentic"]
cap_colors = {"math": "#1f77b4", "reasoning": "#ff7f0e", "IF": "#2ca02c", "agentic": "#d62728"}

showcase = [
    ("d3b3835d", "vs_base", "Gemma 31B: Base -> 250M large (all 4 caps)"),
    ("378bfb1c", "vs_parent", "Gemma 12B: A1 -> B1 SFT (+IF:maverick)"),
    ("a39835e0", "vs_parent", "Gemma 12B: A1 -> B2 OPD (+IF:maverick)"),
    ("5ba3ff6b", "vs_parent", "Gemma 12B: A1 -> B4 SFT (+IF:ergo)"),
]

fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), sharey=True)
for ax, (mid, ref_k, title) in zip(axes, showcase):
    cd = geom["capability_drift"][mid][ref_k]
    for cap in caps:
        ls = cd[cap]
        d = [x["depth_frac"] * 100 for x in ls]
        v = [x["point_mean_deg"] for x in ls]
        ax.plot(d, v, lw=2.0, color=cap_colors[cap], label=cap)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Depth (%)")
axes[0].set_ylabel("Mean Angular Drift (deg)")
axes[0].legend(fontsize=8.5)
fig.suptitle("Per-Capability Representation Drift Across Layers (320 Hackathon Task Prompts)", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    # --- Section 4: Causal Plato's Key Swaps & Dark Memories ---
    cells.append(
        md("""
## 4. Causal *Plato's Key* Hidden-State Swaps & Dark-Memory Unlocking

Geometric similarity (CKA / mKNN) does not guarantee functional interchangeability. Following Hazy Research's *Plato's Key* intervention, we patch a **single hidden-state vector** at the last subject token (e.g., swapping Donor's `"France"` key into Recipient's `"Germany"` prompt) across 8 layer depths (`18%–66%`) and measure how often the Recipient flips its top-1 prediction to `"Paris"`:

- **`self_swap`**: Recipient's own key for `"France"` (functional ceiling).
- **`identity_swap`**: Donor's raw key $z_A$ plugged directly in with **zero rotation or scaling**.
- **`shift_scale_swap`**: $\\mu_B + s(z_A - \\mu_A)$ (removes global translation and norm shift, **no rotation**).
- **`procrustes_orth`**: Full-dim orthogonal Procrustes $R \\in O(d)$ preserving unseen complement norms.
- **`procrustes_full` / `procrustes_pca64`**: Thin-SVD Procrustes (and top-64 PCA compression), which also works **across different model families**.
- **`shuffled_ctrl`**: Mapped key from a random unrelated fact (false-positive floor).
""")
    )

    cells.append(
        code("""
# Depth-sweep curves for representative pairs in each family
def plot_swap_sweep(ax, entry, title, show_legend=False):
    bd = entry["by_depth"]
    xs = [x["depth_frac"] * 100 for x in bd]
    specs = [
        ("self_swap", "Self-swap ceiling", "black", "--", 2.2),
        ("identity_swap", "Raw Identity (no map)", "#1f77b4", "-", 2.2),
        ("shift_scale_swap", "Shift + Scale (no rot)", "#2ca02c", "-", 2.2),
        ("procrustes_orth", "Orthogonal Procrustes O(d)", "#ff7f0e", "-.", 2.0),
        ("procrustes_full", "Thin-SVD Procrustes", "#d62728", ":", 1.8),
        ("shuffled_ctrl", "Shuffled control", "gray", ":", 1.5),
    ]
    for k, lbl, col, ls, lw in specs:
        if k in bd[0]:
            ys = [x[k]["transfer_acc"] * 100 for x in bd]
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, lw=lw, marker="o", ms=3.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Swap Layer Depth (%)")
    ax.set_ylim(-3, 105)
    if show_legend:
        ax.legend(fontsize=7.5, loc="lower left")

def find_pair(suite_name, donor, recip):
    for p in swaps.get(suite_name, []):
        if p["donor"] == donor and p["recipient"] == recip:
            return p
    return None

selected_sweeps = [
    ("apertus8b", "62760775", "de732cc1", "Apertus 8B: Step3(large) -> Base"),
    ("gemma31b", "d3b3835d", "f1321ca9", "Gemma 31B: 250M(large) -> Base"),
    ("gemma12b", "81ae97f2", "1332faaf", "Gemma 12B: A1->B3 OPD -> Base"),
    ("gemma12b", "1332faaf", "378bfb1c", "Gemma 12B: Base -> A1->B1 SFT"),
]

fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
for idx, (ax, (sname, d_id, r_id, ttl)) in enumerate(zip(axes, selected_sweeps)):
    entry = find_pair(sname, d_id, r_id)
    if entry is not None:
        plot_swap_sweep(ax, entry, ttl, show_legend=(idx == 0))
    else:
        ax.set_title(f"{ttl} (missing)")
axes[0].set_ylabel("Causal Swap Transfer Accuracy (%)")
fig.suptitle("Causal Plato's Key Swap Accuracy Across Layer Depths", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        code("""
# Summary table of best-depth causal swaps across ALL within-family pairs + Dark-Memory Unlocking!
swap_rows = []
dark_rows = []
for sname in ["apertus8b", "gemma12b", "gemma31b"]:
    for p in swaps.get(sname, []):
        best = max(p["by_depth"], key=lambda x: x["self_swap"]["transfer_acc"])
        d_lbl = geom["models"][p["donor"]]["label"]
        r_lbl = geom["models"][p["recipient"]]["label"]
        row = {
            "family": sname,
            "donor": f"{p['donor']} ({d_lbl})",
            "recipient": f"{p['recipient']} ({r_lbl})",
            "depth%": round(best["depth_frac"] * 100),
            "n_pairs": p["n_swap_pairs"],
            "self%": round(best["self_swap"]["transfer_acc"] * 100, 1),
            "identity%": round(best["identity_swap"]["transfer_acc"] * 100, 1),
            "shift_scale%": round(best["shift_scale_swap"]["transfer_acc"] * 100, 1),
            "proc_orth%": round(best["procrustes_orth"]["transfer_acc"] * 100, 1),
            "proc_thin%": round(best["procrustes_full"]["transfer_acc"] * 100, 1),
            "ctrl%": round(best["shuffled_ctrl"]["transfer_acc"] * 100, 1),
        }
        swap_rows.append(row)
        # Best dark-memory rescue across depths
        dm_depths = [x for x in p["by_depth"] if "dark_memory" in x]
        if dm_depths and p.get("n_dark_cands", 0) >= 8:
            best_dm = max(
                dm_depths,
                key=lambda x: max(
                    x["dark_memory"].get("identity_swap", {}).get("transfer_acc", 0),
                    x["dark_memory"]["procrustes_full"]["transfer_acc"],
                ),
            )
            dm = best_dm["dark_memory"]
            dark_rows.append({
                "family": sname,
                "pair": f"{p['donor']}->{p['recipient']} ({d_lbl} -> {r_lbl})",
                "depth%": round(best_dm["depth_frac"] * 100),
                "n_misses": p["n_dark_cands"],
                "id_rescue%": round(dm.get("identity_swap", {}).get("transfer_acc", 0) * 100, 1),
                "orth_rescue%": round(dm.get("procrustes_orth", {}).get("transfer_acc", 0) * 100, 1),
                "proc_rescue%": round(dm["procrustes_full"]["transfer_acc"] * 100, 1),
                "ctrl%": round(dm["shuffled_ctrl"]["transfer_acc"] * 100, 1),
            })

swap_df = pd.DataFrame(swap_rows)
print(f"Total within-family swap pairs evaluated: {len(swap_df)}")
display(swap_df)
""")
    )

    cells.append(
        code("""
# Plot 1: Gemma 12B Distilled -> Base (Shift+Scale recovery over Raw Identity!)
# Plot 2: Dark-Memory Unlocking across distillation!
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0))

# Left: Distilled -> Base on Gemma 12B
g12_to_base = [p for p in swaps.get("gemma12b", []) if p["recipient"] == "1332faaf"]
if g12_to_base:
    ax = axes[0]
    x = np.arange(len(g12_to_base))
    w = 0.25
    lbls = [f"{p['donor']}\\n{geom['models'][p['donor']]['label'][:13]}" for p in g12_to_base]
    b_self = [max(p["by_depth"], key=lambda z: z["self_swap"]["transfer_acc"])["self_swap"]["transfer_acc"] * 100 for p in g12_to_base]
    b_id = [max(p["by_depth"], key=lambda z: z["self_swap"]["transfer_acc"])["identity_swap"]["transfer_acc"] * 100 for p in g12_to_base]
    b_ss = [max(p["by_depth"], key=lambda z: z["self_swap"]["transfer_acc"])["shift_scale_swap"]["transfer_acc"] * 100 for p in g12_to_base]
    ax.bar(x - w, b_id, w, label="Raw Identity", color="#1f77b4")
    ax.bar(x, b_ss, w, label="Shift + Global Scale", color="#2ca02c")
    ax.bar(x + w, b_self, w, label="Self-Swap Ceiling", color="#333333", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylabel("Transfer Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Gemma 12B Distilled -> Base: Shift+Scale Closes the Gap", fontweight="bold")
    ax.legend(fontsize=8)

# Right: Top dark-memory unlocking pairs
dark_df = pd.DataFrame(dark_rows).sort_values("id_rescue%", ascending=False).head(10)
if len(dark_df):
    ax = axes[1]
    y = np.arange(len(dark_df))
    h = 0.27
    short_p = [f"{r['pair'].split(' ')[0]} (n={r['n_misses']})" for _, r in dark_df.iterrows()]
    ax.barh(y - h, dark_df["id_rescue%"], h, label="Identity key rescue", color="#1f77b4")
    ax.barh(y, dark_df["orth_rescue%"], h, label="Orth Procrustes rescue", color="#ff7f0e")
    ax.barh(y + h, dark_df["ctrl%"], h, label="Shuffled control", color="gray")
    ax.set_yticks(y)
    ax.set_yticklabels(short_p, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Dark Memories Rescued (% of Recipient Misses)")
    ax.set_title("Dark-Memory Unlocking Across Checkpoints (Top 10 Pairs)", fontweight="bold")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()
""")
    )

    # --- Section 5: Bridge to Hackathon (Teacher Deltas + Cross-Family) ---
    cells.append(
        md("""
## 5. Bridge to the Hackathon: Teacher-Specific Activation Deltas & Cross-Family Alignment

Here we test two ways representation geometry connects to **inferring which teacher distilled a student**:

### 5A. Teacher-Specific Activation Delta Parallelism (Gemma 12B)
In Gemma 12B, two **completely different Stage-1 parents** (`A1 = c6777ca8` and `A2 = 7bb2dbb1`) were each distilled on `+IF:maverick` (`378bfb1c`, `d0f25bd6`) and on `+IF:ergo` (`5ba3ff6b`, `e1242b3c`), and `A1` also has **on-policy OPD** siblings for the same two teachers (`a39835e0`, `81ae97f2`).

For every edge $e = (p \\to c)$ and every prompt domain (`facts`, `IF`, `math`, `reasoning`, `agentic`), we compute the activation delta vector $\\Delta Z_e^{(\\ell)} = Z_c^{(\\ell)} - Z_p^{(\\ell)}$ and measure the pairwise cosine similarity $\\cos(\\Delta Z_{e_1}^{(\\ell)}, \\Delta Z_{e_2}^{(\\ell)})$ across layers!
""")
    )

    cells.append(
        code("""
tda = geom["teacher_delta_alignment"]["gemma12b"]
edges = tda["edges"]
domains = ["facts", "IF", "math", "reasoning", "agentic"]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

# Left: Heatmap of mean cosine similarity across upper half (L24-L43) on reasoning prompts
M_reas = np.mean(tda["by_domain"]["reasoning"][24:44], axis=0)
ax = axes[0]
im = ax.imshow(M_reas, vmin=-0.3, vmax=0.8, cmap="RdBu_r")
ax.set_xticks(range(len(edges)))
ax.set_yticks(range(len(edges)))
ax.set_xticklabels(edges, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(edges, fontsize=8)
for i in range(len(edges)):
    for j in range(len(edges)):
        ax.text(j, i, f"{M_reas[i,j]:+.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(M_reas[i,j]) > 0.45 else "black")
ax.set_title("Activation Delta Cosine Sim (Reasoning Prompts, L24-L43)", fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Right: Layer-by-layer curve comparing Same-Teacher vs Different-Teacher across domains!
ax = axes[1]
pair_specs = [
    ("A1->B1_sft_mav", "A2->B1_sft_mav", "Same teacher: mav (diff parents)", "#1f77b4", "-"),
    ("A1->B4_sft_ergo", "A2->B4_sft_ergo", "Same teacher: ergo (diff parents)", "#2ca02c", "-"),
    ("A1->B1_sft_mav", "A1->B2_opd_mav", "SFT vs OPD: same teacher mav", "#17becf", "--"),
    ("A1->B4_sft_ergo", "A1->B3_opd_ergo", "SFT vs OPD: same teacher ergo", "#98df8a", "--"),
    ("A1->B1_sft_mav", "A1->B4_sft_ergo", "DIFF teachers: mav vs ergo (SAME parent!)", "#d62728", "-"),
    ("A1->B4_sft_ergo", "A2->B1_sft_mav", "DIFF teachers: ergo vs mav (diff parents)", "#ff9896", ":"),
]
layers_x = np.arange(len(tda["by_domain"]["reasoning"])) / (len(tda["by_domain"]["reasoning"]) - 1) * 100
for e1, e2, lbl, col, ls in pair_specs:
    i, j = edges.index(e1), edges.index(e2)
    # Average across task domains (IF, math, reasoning)
    vals = np.mean([[tda["by_domain"][dom][l][i][j] for l in range(len(layers_x))] for dom in ["IF", "math", "reasoning"]], axis=0)
    ax.plot(layers_x, vals, label=lbl, color=col, linestyle=ls, lw=2.2)
ax.axhline(0, color="black", lw=0.8, alpha=0.4)
ax.set_xlabel("Relative Layer Depth (%)")
ax.set_ylabel("Delta Cosine Similarity (mean of IF/math/reasoning)")
ax.set_title("Teacher Signal in Activation Deltas Across Layers", fontweight="bold")
ax.legend(fontsize=7.8, loc="upper left")

plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        md("""
### 5B. Cross-Family *Plato's Key* Alignment & Causal Swaps (`Apertus 8B ↔ Gemma 12B ↔ Gemma 31B`)

Finally, we test **cross-architecture** *Plato's Key* transfer — where hidden dimensions and layer counts do not match at all (`d=4096 / 32L` vs `d=3840 / 48L` vs `d=5376 / 60L`) so raw identity swaps are impossible and **Orthogonal Procrustes rotation** is required. We specifically compare:
- Base-to-Base pairs (`Apertus Base ↔ Gemma 31B Base`, `Gemma 12B Base ↔ Gemma 31B Base`)
- **Shared-teacher (`large`)** distilled pairs (`Apertus Distilled(large) ↔ Gemma 31B 250M(large)`, `Gemma 12B A2(has large) ↔ Gemma 31B 250M(large)`)
- **Non-shared-teacher** pairs (`Gemma 12B A1(no large) ↔ Gemma 31B 250M(large)`).
""")
    )

    cells.append(
        code("""
# Cross-family geometric CKA/Procrustes summary + causal swap transfer accuracy
cf_rows = []
for k, v in geom["cross_family"].items():
    r30 = min(v["by_depth"], key=lambda x: abs(x["depth_frac"] - 0.30))
    r50 = min(v["by_depth"], key=lambda x: abs(x["depth_frac"] - 0.50))
    cf_rows.append({
        "pair": v["desc"],
        "fCKA@30%": round(r30["facts"]["cka"], 4),
        "pCos@30%": round(r30["facts"]["procrustes_cos"], 4),
        "tCKA@30%": round(r30["tasks"]["cka"], 4),
        "fCKA@50%": round(r50["facts"]["cka"], 4),
        "tCKA@50%": round(r50["tasks"]["cka"], 4),
    })
print("=== Cross-Family Geometric Alignment ===")
display(pd.DataFrame(cf_rows))

if "cross_family" in swaps:
    cf_swap_rows = []
    for p in swaps["cross_family"]:
        best = max(p["by_depth"], key=lambda x: x["procrustes_full"]["transfer_acc"])
        d_m = geom["models"][p["donor"]]
        r_m = geom["models"][p["recipient"]]
        cf_swap_rows.append({
            "donor": f"{d_m['family']} {p['donor']} ({d_m['label']})",
            "recipient": f"{r_m['family']} {p['recipient']} ({r_m['label']})",
            "best_depth%": round(best["depth_frac"] * 100),
            "n_pairs": p["n_swap_pairs"],
            "self_ceil%": round(best["self_swap"]["transfer_acc"] * 100, 1),
            "procrustes%": round(best["procrustes_full"]["transfer_acc"] * 100, 1),
            "pca64%": round(best["procrustes_pca64"]["transfer_acc"] * 100, 1),
            "ctrl%": round(best["shuffled_ctrl"]["transfer_acc"] * 100, 1),
            "retention%": round(
                100 * best["procrustes_full"]["transfer_acc"] / max(best["self_swap"]["transfer_acc"], 1e-6), 1
            ),
        })
    cf_swap_df = pd.DataFrame(cf_swap_rows)
    print("\\n=== Cross-Family Causal Plato's Key Swap Accuracy ===")
    display(cf_swap_df)

    # Visualize cross-family causal transfer!
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    y = np.arange(len(cf_swap_df))
    h = 0.28
    lbls = [f"{r['donor'].split(' (')[0]} -> {r['recipient'].split(' (')[0]}" for _, r in cf_swap_df.iterrows()]
    ax.barh(y - h, cf_swap_df["procrustes%"], h, label="Plato's Key Procrustes", color="#d62728")
    ax.barh(y, cf_swap_df["pca64%"], h, label="Procrustes PCA-64", color="#ff7f0e")
    ax.barh(y + h, cf_swap_df["ctrl%"], h, label="Shuffled Control", color="gray")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-Family Causal Swap Transfer Accuracy (%)")
    ax.set_title("Cross-Family Plato's Key Transfer (Apertus 8B <-> Gemma 12B <-> Gemma 31B)", fontweight="bold")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.show()
else:
    print("cross_family swap results not yet present.")
""")
    )

    # --- Section 6: Summary ---
    cells.append(
        md("""
## 6. Summary: Observations vs. Hypotheses & Limitations

### Verified Observations
1. **Distillation moves representations monotonically with token dose, mostly in upper layers:** In both Apertus 8B (`large` ramp) and Gemma 4 31B (`0M → 50M → ~104M → 250M`), early-to-mid factual key layers (`22–38%` depth) keep `CKA > 0.992` and drift by only `3.5°–8.9°`, while late layers (`95–100%`) drift up to `30°` (`CKA = 0.767`).
2. **RL leaves factual-key geometry nearly untouched** compared to SFT distillation (`<0.4°` extra drift on Gemma 31B and Apertus 8B).
3. **Within-family factual keys remain functionally interchangeable without rotation, and shift+scale explains most residual degradation:** Raw unrotated keys transfer at `92–94%` across the Apertus 8B and Gemma 31B dose ramps (`93–94%` self-swap ceiling; `0–2%` control). On heavily distilled Gemma 12B → Base swaps where raw identity drops (`54%–71%`), simple mean-centering + global scaling (`shift_scale`) recovers `+15` to `+29` percentage points (`79%–85%` vs `83.3%` self-swap ceiling).
4. **Dark-memory unlocking works across distillation:** Swapping a Base or sibling checkpoint's key into `378bfb1c` rescues **58%–82%** of facts that `378bfb1c` missed on its own (vs `0%–6%` shuffled control), showing that distillation-induced factual misses are largely **key drift** rather than erased weight memories.
5. **Activation deltas carry a strong teacher-specific fingerprint (Gemma 12B):** In upper-half layers (`L24–L43`) on task prompts (`IF`, `math`, `reasoning`), activation deltas $\\Delta Z = Z_{\\text{child}} - Z_{\\text{parent}}$ align at **`cos = +0.65` to `+0.68`** for the **same teacher across completely different Stage-1 parents** AND across **Off-Policy SFT vs On-Policy OPD**, whereas **different teachers on the exact same parent** are nearly orthogonal (`cos = +0.07` to `-0.15`).
6. **Cross-family convergence shows up on task prompts rather than factual keys:** On task prompts at 30% depth, `Apertus(large) ↔ Gemma-31B(large)` reaches `CKA = 0.597` vs `0.450` for Base-to-Base (`+0.147`), and `Gemma-12B A2(has large) ↔ Gemma-31B(large)` reaches `0.930` vs `0.835` for `A1(no large)` (`+0.095`).

### Hypotheses & Limitations
- **Hypothesis for Hackathon Attribution:** Activation-space parent→child deltas $\\Delta Z$ on task prompts could serve as a teacher-attribution feature that is **invariant to off-policy SFT vs on-policy OPD** and generalizes across distinct parents — and comparing student activations against *open-weight teacher* hidden states via Plato's Key Procrustes could directly test teacher→student alignment.
- **Finite-sample Procrustes limitation:** Our factual benchmark has `~203` training facts (vs `~5,000` in Hazy Research's post) for `d = 3840–5376`. Consequently, thin-SVD Procrustes projects test vectors onto a `~200`-dim subspace, causing lower transfer accuracy than full-dim `O(d)` Procrustes or `shift+scale` on within-family pairs; scaling up to `2,000+` facts would sharpen cross-family and thin-SVD Procrustes transfer.
- **Zero-shot prompt sensitivity:** Gemma 4's tokenizer does not prepend `<bos>` on raw text, and `1332faaf` (Gemma 12B Base) still shows low zero-shot completion recall (`16.3%`) despite storing the underlying facts (as confirmed by its `83.3%` self-swap accuracy on recalled items).
""")
    )

    nb.cells = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook template to {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parent / "representation_changes.ipynb")

# Tracking Distillation Representations & Teacher Attribution via *Plato's Key*

An exploratory study applying Hazy Research's [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng et al., Nov 2026) framework to the Constellation Model Genealogy Hackathon checkpoints.

We investigate two questions across **4 model families** (Apertus 1.5 ~8B, Gemma 4 ~12B, Gemma 4 ~31B, and GPT-OSS 20B; `$0` OpenRouter spend, reusing cached checkpoints and `data/teacher_responses.jsonl`):

1. **Phase 1 ([`representation_changes.ipynb`](representation_changes.ipynb)):** How do internal representations change over distillation time (token dose ramps, Stage-1 vs Stage-2, Off-Policy SFT vs On-Policy Distillation vs RL), and do factual keys stay functionally interchangeable via *Plato's Key* causal hidden-state swaps?
2. **Phase 2 ([`teacher_detection_phase2.ipynb`](teacher_detection_phase2.ipynb)):** Can representation shifts and *Plato's Key* maps be used to **detect which teacher(s) distilled a student** for the hackathon?

---

## Key Findings

### Phase 1 — Representation Changes Over Distillation (`24` checkpoints, `295` factual keys + `320` task prompts)

- **Monotonic dose drift is concentrated in upper layers; factual-key layers stay nearly invariant.**
  - *Apertus 8B (`large` 4-step dose ramp):* At `L10` (32% depth, *Plato's Key* zone), linear CKA stays `1.0000` across all 4 steps while mean angular drift rises smoothly `3.55° → 3.96° → 4.66° → 4.69°`. At final layer `L31`, drift is ~3× larger (`8.72° → 10.27°`, `CKA = 0.9375`).
  - *Gemma 4 31B (`0M → 50M → ~104M → 250M large`):* At `L18` (30% depth), angular drift scales monotonically with token count (`4.95° → 6.04° → 8.87°`, `CKA > 0.992`), while `L57` (95% depth) drifts `30.2°` (`CKA = 0.767`).
  - *RL vs SFT:* Adding RL (`bf24beec`, `379dbc2a`, `f4d6b90b`) moves factual-key representations by `<0.4°`.
- **Within-family factual keys remain functionally interchangeable; mean+scale explains most degradation.**
  - Swapping a single hidden-state vector at the last subject token (e.g., `"France"` into `"The capital of Germany is"` → `"Paris"`) transfers at **`92%–94%` with zero rotation** across the Apertus 8B and Gemma 31B dose ramps (`93%–94%` self-swap ceiling, `0%–2%` shuffled control).
  - On heavily distilled Gemma 12B → Base (`1332faaf`), raw unrotated transfer drops (`54.2%–70.8%`), and simple mean-centering + global scale (`shift_scale`, no rotation) recovers `+15` to `+29` pts (`79.2%–85.4%` vs `83.3%` ceiling).
- **Dark-memory unlocking works across distillation.**
  - Injecting Base (`1332faaf`) or OPD sibling (`a39835e0`) keys into `378bfb1c` on test facts `378bfb1c` missed rescues **`58.3%`** (`7/12`) and **`82.4%`** (`14/17`) of misses respectively (vs `0.0%` / `5.9%` shuffled control). On Gemma 31B, `379dbc2a → f1321ca9` rescues **`33.3%`** (`5/15`, control `0.0%`). This indicates distillation-induced factual misses are largely **key drift** rather than erased weight memories.
- **Cross-family *Plato's Key* transfer reaches `75.2%`.**
  - Orthogonal Procrustes transfers factual keys across completely different architectures/dimensions (`Gemma-31B 250M(large) → Apertus-8B Base`: **`75.2%`** at 30% depth, PCA-64 `47.6%`, control `0.0%`). Into `Gemma-12B A2 (7bb2dbb1, has large)`, transfer jumps from `43.9%` (`Gemma-31B Base`) to **`57.0%`** (`Gemma-31B 250M large`, PCA-64 **`58.6%`**, control `0.0%`).

---

### Phase 2 — Teacher Attribution for the Hackathon (`22` teacher-response models, `31` task-prompt models)

#### 1. Teacher-Conditioned Hidden-State Shift Beats Final-Layer Log-Probs & Fuses Strongly With Them (`Exp 2.1`)
On `720` deduplicated `(prompt, teacher)` responses (`20`/cap × `4` capabilities × `9` teachers) rendered in native thinking channels, per-prompt cross-teacher z-scored hidden-state shifts consistently outperform apples-to-apples final-layer log-probs from the exact same forward pass, and 50/50 fusion beats both alone:

| Benchmark | Span | Hidden-State Feature | Log-Prob Alone (Top-1 / AUC) | Hidden-State Alone (Top-1 / AUC) | **50/50 Fusion (Top-1 / AUC)** |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Public vs. Base (`22` cap cells) | `think` | `+cos_align_z` (100%) | 22.7% / 0.662 | 36.4% / 0.734 | **40.9% / 0.812** |
| Public vs. Base (`22` cap cells) | `content` | `+cos_align_z` (100%) | 13.6% / 0.635 | **27.3% / 0.796** | 13.6% / 0.752 |
| Public vs. Base (`22` cap cells) | `full` | `+cos_align_z` (100%) | 27.3% / 0.736 | 36.4% / 0.738 | **31.8% / 0.792** |
| Parent → Child (`11` cap cells) | `think` | `-norm_ratio_z` (85%) | 27.3% / 0.648 | **54.5%** / 0.797 | 18.2% / **0.835** |
| Parent → Child (`11` cap cells) | `think` | `+cos_align_z` (100%) | 27.3% / 0.648 | **45.5%** / 0.742 | **45.5% / 0.818** |
| Parent → Child (`13` cap cells) | `full` | `+cos_align_z` (100%) | 30.8% / 0.785 | 30.8% / 0.759 | 23.1% / **0.858** |

Across every benchmark and span, reading the **true** teacher's trajectory causes **less relative hidden-state shift (`-rel_shift`), higher cosine alignment (`+cos_align`), and lower residual norm expansion (`-norm_ratio` at 85% depth)**.

#### 2. Standalone Hackathon-Score Benchmark — No Weight DAG, No Teacher-ID Prior (`benchmark_standalone.py`)
Scored strictly out-of-sample on the 8 inference-ready public students (and 6 non-base public students alone) using `ablation/local_score.py`:

| Standalone Method (NO weight DAG, 20 prompts/cap) | Strict LOFO (8 inf / 6 non-base) | Strict LOO (8 inf / 6 non-base) |
| :--- | ---: | ---: |
| All-zero | `50.00` / `50.00` | `50.00` / `50.00` |
| Constant base-rate prior | `58.13` / `57.93` | `58.11` / `57.98` |
| Log-probs only (best L2) | `61.09` / `60.71` | `61.18` / `60.69` |
| **Hidden-state shift ONLY (4 compact features, no log-probs)** | **`62.97` / `62.67`** | **`64.31` / `64.48`** |
| **Fused Hidden-State + Log-Prob** | `62.67` / `62.44` | **`64.74` / `64.73`** |

Hidden-state shift achieves ~`2×` the lift over prior compared to standalone log-probs, while also showing why a weight-space stage DAG is still needed to isolate multi-stage teachers for `95+` Brier scores.

#### 3. Within-Family Activation Deltas (`100%` Cross-Parent LOO) & Gemma 12B B2 Forensics (`Exp 2.3`)
- **Strict Cross-Parent LOO (`Exp 2.3A`):** Comparing upper-layer (`50%–96%` depth) task-prompt activation deltas $\Delta Z = Z_{\text{child}} - Z_{\text{parent}}$ strictly against branches on the **other** Stage-1 parent (`A1` vs `A2`) classifies all **`7/7` (`100%`)** Gemma 12B Stage-2 branches (`maverick` vs `ergo`) across both Off-Policy SFT and On-Policy OPD (margins `+0.159` to `+0.396`).
- **Gemma 12B B2 mystery (`Exp 2.3B`):** Even on the two public ground-truth `IF:maverick` students (`378bfb1c`, `d0f25bd6`), `maverick`'s content log-prob z-score peaks on `reasoning` (`+1.83`, `+2.13`) rather than `IF` (`+1.31`, `+1.53`). Meanwhile, `maverick`'s hidden-state shift at 85% depth drops to its lowest perturbation specifically on `IF` (`-0.07` on `A1→B1`, `-0.44` on `A2→B1`, `-0.62` on `A2→B2`, vs `+1.16` to `+2.13` on `reasoning`), independently supporting that B2 (`a39835e0`, `b38a459a`) is `IF:maverick`.

#### 4. Negative Result — Prompt-Only Cross-Family Procrustes Delta Transport (`Exp 2.2`)
Transporting post-Stage-1 prompt-only activation deltas across architectures (`Apertus 8B`, `Gemma 12B`, `Gemma 31B`, `GPT-OSS 20B`) via parent-to-parent Procrustes ($s_0 R_0 \Delta Z_A \leftrightarrow \Delta Z_B$) did **not** cleanly isolate teachers: `G12_A1→B3` acted as a hub and ranked #1 for every GPT-OSS and Apertus query regardless of teacher.

---

## Repository Layout

| File | Purpose |
| :--- | :--- |
| [`representation_changes.ipynb`](representation_changes.ipynb) | Executed Phase-1 notebook (20 cells, 9 pre-rendered figures) |
| [`teacher_detection_phase2.ipynb`](teacher_detection_phase2.ipynb) | Executed Phase-2 notebook (14 cells, 4 pre-rendered figures) |
| [`facts.py`](facts.py) | 295 factual-key prompts across 7 relations with subject-level split & explicit `<bos>` indexing |
| [`models_config.py`](models_config.py) | Trajectory metadata for the 24 Phase-1 checkpoints |
| [`extract.py`](extract.py) | Phase-1 GPU extraction (factual keys + 320 task prompts) |
| [`analyze_geometry.py`](analyze_geometry.py) | Phase-1 CPU geometric analysis (CKA, mKNN, Procrustes, rotation angles, delta alignment) |
| [`run_swaps.py`](run_swaps.py) | Phase-1 GPU causal *Plato's Key* swap & dark-memory interventions |
| [`extract_phase2.py`](extract_phase2.py) | Phase-2 GPU extraction (GPT-OSS/B2 tasks + 720 teacher-response hidden states & log-probs) |
| [`analyze_phase2.py`](analyze_phase2.py) | Phase-2 CPU scorecards (Exp 2.1, 2.2, 2.3) |
| [`benchmark_standalone.py`](benchmark_standalone.py) | Standalone LOFO/LOO hackathon-score benchmark (no weight DAG) |
| [`build_notebook.py`](build_notebook.py), [`build_notebook_phase2.py`](build_notebook_phase2.py) | Reproducible notebook generators |
| [`test_teacher_detection.py`](test_teacher_detection.py) | Early Phase-2 CPU probe on Base→Distilled cross-family shifts |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Locked plotting/JupyterLab environment (separate from starter `uv.lock`) |

Raw activation tensors (`*.npz`) and multi-MB intermediate JSON summaries (`results/`) are gitignored; both notebooks ship with all plots and tables pre-rendered.

---

## Viewing & Reproducing

### View the pre-rendered notebooks locally
```sh
cd platos_key
uv sync
uv run jupyter lab representation_changes.ipynb teacher_detection_phase2.ipynb
```

### Reproduce on the GPU node (using the starter's locked `~/model-genealogy/.venv` and read-only HF cache)
```sh
# Phase 1: extract 24 checkpoints + geometry + causal swaps (1x H100)
CUDA_VISIBLE_DEVICES=0 ~/model-genealogy/.venv/bin/python platos_key/extract.py \
  --family all --prompts data/prompts.jsonl --out ~/platos_key_data
~/model-genealogy/.venv/bin/python platos_key/analyze_geometry.py \
  --data ~/platos_key_data --out ~/platos_key_data/results
for s in apertus8b gemma12b gemma31b cross_family; do
  CUDA_VISIBLE_DEVICES=0 ~/model-genealogy/.venv/bin/python platos_key/run_swaps.py \
    --suite $s --data ~/platos_key_data --out ~/platos_key_data/results
done

# Phase 2: teacher-conditioned hidden-state shifts + GPT-OSS/B2 deltas + scorecard
CUDA_VISIBLE_DEVICES=0 ~/model-genealogy/.venv/bin/python platos_key/extract_phase2.py \
  --mode teacher_resp --models de732cc1 9bce30de 62760775 f1321ca9 fc7a68f0 13b7febb d3b3835d \
  --data-dir data --out ~/platos_key_data --limit-per-cap 20
# (similarly for Gemma 12B and GPT-OSS 20B models)
~/model-genealogy/.venv/bin/python platos_key/analyze_phase2.py \
  --data ~/platos_key_data --ak-dir data/answer_keys --out ~/platos_key_data/results
```

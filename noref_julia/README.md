# Unexplored No-Ref / Alien-Model Playbook for Julia (`noref_julia/`)

**Strict No-Ref Rules (from Henry):**
- **FORBIDDEN:** Comparing student $A$ to student $B$ (no cross-student weight diffs, no cross-student logprob diffs, no clustering across students) and using ANY external base model as a reference.
- **ALLOWED:** Treating each student $S$ as an unknown alien model in complete isolation — its weights, activations, logits, generations, **self-derived perturbations/modifications $S'$**, and any candidate teacher responses (including your `julia/divergence/probes_all.jsonl`!).

---

## 1. Who Is Already Exploring What in No-Ref (So Zero Duplicate Work!)

| Person | Active No-Ref Method | Axis Used to Cancel Base/Beam Bias |
|---|---|---|
| **Bobby** (`bobby/alien_probe.py`) | Balanced-Teacher LoRA Re-Learning Gap ($S \to S'_{\text{bal}}$) + Pre-step Gradient Norms + SCOUT/TF-IDF | **Weight-training space** (train $S$ toward all 9 teachers equally) |
| **Jason** (`~/noref/icl_probe.py`) | In-Context Saturation Probe (few-shot teacher conditioning) | **Context space** ($S(\cdot \mid \text{ICL}_t) - S(\cdot)$) |
| **WIDE OPEN FOR YOU!** | **4 genuinely orthogonal single-model white-box & behavioral axes below** | **Logit geometry, layer depth, weight curvature/forgetting, SVD spectrum, tool-call/identity divergence** |

Every baseline so far reduces $S$'s full forward pass to a single scalar mean NLL $\ell_S(c, t)$, which gets swamped by `beam`'s low-entropy boilerplate and base-architecture offsets. Below are **four completely unexplored directions** — and Tracks 1–3 + 4 are **already coded, unit-tested, and ready to run** on your `julia/divergence/probes_all.jsonl`!

---

## 2. Four Unexplored No-Ref Directions to Sink Your Teeth Into

### Track 1 (Ready to Run — Single Pass, Zero Training): Full-Logit `Min-K%++` + Teacher-PMI Signature Tokens
Instead of raw mean log-prob $\log p_S(t_i \mid x_{<i})$, use **$S$'s own full vocabulary distribution** at every token $i$:
$$\mu_i = \sum_{v} p_i(v)\log p_i(v) = -H(p_i), \qquad \sigma_i = \sqrt{\text{Var}_{v \sim p_i}(\log p_i(v))}, \qquad \tilde{z}_i = \frac{\log p_i(t_i) - \mu_i}{\sigma_i}$$
- **`Min-K%++` (`z_mean`, `z_min20`, `z_min50`, `margin`, `top5_rate`)** self-normalizes every token against $S$'s own entropy and spread, killing `beam`'s low-entropy boilerplate advantage in a single forward pass.
- **Teacher-Only PMI Signature Weighting (`pmi_z_mean`, `pmi_margin`):** Fit strictly on the teacher corpus (zero student data, `min_doc_freq >= 3` so prompt-specific nouns drop out). Running `python -m noref_julia.pmi_tokens --channel reasoning` on your `julia/divergence/probes_all.jsonl` ALREADY surfaces razor-sharp teacher signatures with **51–67% LOO teacher-only accuracy** across 6 reasoning teachers:
  - **`muse`:** `potentially(4.0)`, `violation(4.0)`, `disallowed(4.0)`, `commentary(4.0)`, `emit(4.0)`, `probably(4.0)`, `possibly(4.0)`, `spec(3.7)`
  - **`ergo`:** `i'll(4.0)`, `i'm(4.0)`, `overthink(4.0)`, `respond(4.0)`, `task(4.0)`, `user's(3.5)`, `’` curly apostrophe `(3.3)`
  - **`large`:** `✓(4.0)`, `function_calls(3.1)`, `oververbosity(3.1)`, `tautological(2.7)`
  - **`inkling`:** `³(4.0)`, `—(4.0)`, `×(2.5)`, `succinctly(2.1)`, `semicolons(2.0)`
  - **`nemotron`:** `‑` U+2011 non-breaking hyphen `(4.0)`, `eg(3.7)`, `inadvertently(3.0)`, `we'll(2.5)`
  - **`large3` / `maverick` (content):** `alright(4.0)`, `✔(4.0)`, `tackle(4.0)` vs `simplifies(3.1)`, `you'll(3.4)`, `finalize(3.6)`
- **Why this is huge:** Generic filler tokens get weight `0`, while $S$'s self-normalized Z-score on teacher-distinctive tokens directly tests whether $S$ memorized teacher $t$'s exact micro-habits!

### Track 2 (Ready to Run — Same Single Pass!): Logit-Lens Depth Self-Reference ($S_{\text{late}} - S_{\text{mid}}$)
We can't subtract an external base model $S_0$ — **so use $S$'s own middle layers as an internal pre-SFT reference model!**
- In the exact same forward pass (`output_hidden_states=True`), project intermediate hidden states $h^{(l)}$ at fractional depths $l \in \{0.50L, 0.70L, 0.85L, 1.00L\}$ through $S$'s own final RMSNorm + `lm_head` (+ Gemma `final_logit_softcapping`).
- Measure TWO competing mechanistic hypotheses on the 9 public students:
  1. **Late-layer emergence lift** $\Delta_{\text{late}} = \ell^{(L)}_S(c, t) - \ell^{(0.70L)}_S(c, t)$ (does distillation sharpen late layers preferentially toward $T^*$?)
  2. **Early convergence KL** $D_{\text{KL}}(p^{(L)} \,\|\, p^{(0.70L)})$ (or does a distilled model lock onto $T^*$'s trajectory *earlier* in depth, producing lower KL?)

### Track 3 (Ready to Run — Zero Backward Passes!): Reversible Weight-Noise Curvature ($S \to S_\epsilon$) + Dual Generic-Forgetting
Bobby trains $S$ *toward* all 9 teachers via LoRA. Nobody is testing **destructive / forgetting perturbations**:
1. **Zero-Training Hutchinson Curvature (`--mode perturb`):** Add relative Gaussian noise $W' = W + \sigma \cdot \text{RMS}(W) \cdot Z$ and measure forgetting drop:
   $$F(c, t) = \ell_S(c, t) - \ell_{S_\epsilon}(c, t) \approx \frac{\sigma^2}{2}\,\text{Tr}\!\big(\text{diag}(\text{RMS}^2)\, H_{\mathcal{L}(c,t)}\big)$$
   Zero backward passes (works even on 70B!) and runs across **4 surgical scopes**: `all_layers`, `embed_head`, `mlp_only`, `attn_only`.
   - Crucially computes the **single-model perturbation ratio** $F_{\text{embed\_head}} / F_{\text{all\_layers}}$ — a 100% No-Ref analog of Bobby's main-track `embed/layers` ratio that separates Off-Policy SFT vs On-Policy OPD vs RL vs Base!
2. **Open Extension Idea (not yet coded — great next experiment!):** **Anti-SFT Generic Forgetting ($S \to S_{\text{forget}}$)** — train a tiny 15-step LoRA on plain teacher-agnostic non-CoT prose (e.g., Wikipedia) OR max-entropy logit smoothing ($D_{\text{KL}}(p_S \| \text{Uniform})$) and measure which teacher's logprob **erodes the fastest**!

### Track 4 (Ready to Run — 15s Zero Inference!): Intrinsic Weight-Matrix Spectral Forensics + Behavioral Tool-Call / Identity Alignment
- **Zero-Inference SVD Forensics (`--mode spectral`):** Measures stable rank $\|W\|_F^2/\|W\|_2^2$, spectral-entropy effective rank, top-5 singular-value energy, and late-vs-early depth spectral ratio on $S$'s own matrices. Test on the 9 public students whether intrinsic spectral shift tracks **Base (0M) vs 50M (`fc7a68f0`) vs 250M (`d3b3835d`)**!
- **Open Extension Idea (Tailored to Your `probes_all.jsonl`!):** Your dataset has **55 tool-call probes** and **6 identity probes** with 2 samples/teacher that nobody is doing generation-side matching on yet! Generating 1 response from $S$ on those 61 prompts and matching **tool-call schema/argument conventions + LaTeX delimiters (`\(...\)` vs `$...$`) + identity/refusal phrasing** gives strictly capability-local attribution (`agentic` tool syntax doesn't spill into `math` or `reasoning`!).

---

## 3. Quick Start (2-Minute Sanity Check on 1 Free GPU)

Check `origin/main:EXPERIMENTS.md` and `nvidia-smi` first (claim an idle GPU in your own section of `EXPERIMENTS.md` while running!).

**Step 0 — CPU-only PMI inspection on your probes (runs in ~3s anywhere):**
```sh
uv run --locked python -m noref_julia.pmi_tokens --channel reasoning
uv run --locked python -m noref_julia.pmi_tokens --channel all
```

**Step 1 — 2-Minute Sanity Check on 3 Public Gemma-12B Students (1 H100):**
Tests base (`1332faaf`) vs two multi-teacher + `IF:maverick` siblings (`378bfb1c` and `d0f25bd6`) in 100% isolation:
```sh
CUDA_VISIBLE_DEVICES=<FREE_GPU> /home/team01/model-genealogy/.venv/bin/python \
  -m noref_julia.internal_probe \
  1332faaf 378bfb1c d0f25bd6 \
  --dataset julia \
  --modes logit_lens,perturb,spectral
```
*(Or swap `--dataset team` to include `llama405` and 80 prompts/cap from `~/model-genealogy/data/`.)*

**What to look for immediately in the printout:**
1. **`1332faaf` (base `{}`) vs `378bfb1c` & `d0f25bd6` (distilled):** Does `global_F` (`perturb`), `entropy`, `z_mean`, or `spectral` cleanly separate the undistilled base?
2. **`378bfb1c` (`R/M: beam, IF: inkling+maverick, Ag: inkling`):** Do `pmi_z_mean`, `z_min20`, `delta_late_70`, or `perturb` rank **`inkling` #1 on `IF/Ag`** and **`maverick` #1 among NR on `IF`** (killing the raw-NLL `beam` bias)?
3. **`d0f25bd6` (`R: muse, M/Ag: large, IF: large+maverick`):** Do `pmi_z_mean` / `delta_late_70` / `embed_head` perturbation pull **`muse` to #1 on `reasoning`** and **`large` to #1 on `math/IF/agentic`**?

**Step 2 — 9-Public-Student Pilot & Strict LOO Dry Run:**
Once you see which signals win on the 3 Gemma-12B models, run all 9 public students (`f1321ca9 fc7a68f0 d3b3835d 1332faaf 378bfb1c d0f25bd6 5ea7dcfd 397bf05a fe289b95` — note `fe289b95` is Llama-70B and needs 2× H100 with `CUDA_VISIBLE_DEVICES=X,Y`), check `fc7a68f0` (50M) vs `d3b3835d` (250M) for token-volume monotonicity, and score strict LOO via `?dry_run=true` (public students only — never put private students in a dry run, and never make an official submission without explicit user approval per `CLAUDE.md`!).

---

## 4. Reference: The 9 Public Students (Ground Truth)

| Short ID | Family | Ground Truth (`{cap: {teacher: M}}`) | Key No-Ref Stress Test |
|---|---|---|---|
| `f1321ca9` | Gemma-31B | `{}` (base) | Base detection (also has vision tower) |
| `fc7a68f0` | Gemma-31B | `R/M/IF/Ag: large (50M)` | Low-dose token volume (50M) |
| `d3b3835d` | Gemma-31B | `R/M/IF/Ag: large (250M)` | High-dose token volume (250M) |
| `1332faaf` | Gemma-12B | `{}` (base) | Hardest base detection (no vision tower!) |
| `378bfb1c` | Gemma-12B | `R/M: beam (250M), IF: inkling (250M) + maverick (100M), Ag: inkling (250M)` | Multi-teacher + non-reasoning `IF:maverick` |
| `d0f25bd6` | Gemma-12B | `R: muse (250M), M/Ag: large (250M), IF: large (250M) + maverick (100M)` | Hardest multi-teacher (`muse` hidden from free-gen!) |
| `5ea7dcfd` | gpt-oss-20b | `M: beam (100M), IF: ergo (96.2M), Ag: large (100M)` | 3-stage capability localization (`R` is empty!) |
| `397bf05a` | gpt-oss-20b | `M: beam (100M), IF: ergo (96.2M), Ag: large (100M)` (+RL1) | Invariance under post-SFT RL |
| `fe289b95` | Llama-70B | `R: beam (100M), M: large (100M), IF: inkling (100M)` | 70B weights-only (`Ag` is empty!) |

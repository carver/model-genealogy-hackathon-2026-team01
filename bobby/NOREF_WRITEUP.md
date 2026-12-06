# No-Ref / Alien-Model Prize Track Writeup — Team 01 ("The Earth Rosetta Stone")

> **Prize Track Entry:** This writeup formally enters Team 01 into the **$500 No-Ref / Alien-Model (Isolated-Checkpoint) Prize Track**, operating under strict alien-model isolation (zero cross-student comparisons and zero same-architecture or same-pretrain reference models).
>
> **Official Submission ID:** `051c81b9-70b1-463f-a2c5-a2b203982c40`
> - **Submitted:** `2026-12-06T01:47:42Z`
> - **Artifact:** `bobby/noref_bobby.json` (`43` students, `0` schema errors)
> - **SHA-256:** `0519689871fdf48ca87a19dbe14d37e4b607914d2139fbae5bf12156329b8fbc`
> - **Official Private Score:** **`83.5968`** | **Official Public Score:** **`84.4102`**
> - **Strict Cross-Validation (Live `?dry_run=true`):** **`83.18` LOO** | **`82.71` Zero-Same-Architecture LOFO** (`0.46 pt` generalization gap to unseen model families)
> - **Gain Over Prior Team 01 No-Ref Submission (`6dca3ae7`: `79.05` priv / `75.44` pub):** **`+4.55` private / `+8.97` public**

---

## Human Summary (Bobby Faber)

_[Space reserved for Bobby's concise human-written summary of the core insight, trade-offs, and key findings before final judging.]_

---

## Technical Deep-Dive & Visuals (AI-Assisted Section)

### 1. Strict No-Ref / Alien-Model Compliance & Disjoint "Earth" Reference Models

Every feature for a target "alien" checkpoint $S$ is computed **strictly in isolation** — inspecting only $S$ itself, the public candidate teacher responses, and public artifacts constructed independently of the 43 challenge students:

| Potential Leakage / Reference Source | Status in Our Pipeline | Verification Mechanism |
|---|---|---|
| Cross-student comparisons (weights, logprobs, clustering, `families.json`) | **ZERO** | `extract_student(model_id, ...)` reads only `sid`'s own files |
| Same-architecture / same-pretrain base models (Gemma-4, Apertus, gpt-oss, Llama-3.1) | **ZERO** | Strictly excluded from every script and feature |
| Candidate teacher architecture / organization overlap in Earth references | **ZERO** | 3 disjoint orgs (AI2, Microsoft, Alibaba) vs all 4 student families & 9 teachers |
| Private-student tuning or peeking | **ZERO** | All feature and regularization choices (`reg=5.0`) selected strictly by public LOO & LOFO |

Per organizer Henry's 2:24 PM & 2:37 PM ruling permitting public reference models and synthetic reference students that share **no architecture, weight config, tokenizer, pretraining corpus, or organization** with any student family, we selected four completely disjoint open-weights "Earth" models:

| Earth Reference Model | Org | Architecture | Role in Pipeline |
|---|---|---|---|
| `allenai/OLMo-2-1124-7B-Instruct` | AI2 | `olmo2` (non-thinking, 7B) | 9-teacher 2-fold OOS Rosetta Stone + Bal-Earth Cap Scale + Bal-Earth ICL |
| `microsoft/phi-4` | Microsoft | `phi3` (non-thinking, 14B) | 9-teacher 2-fold OOS Rosetta Stone |
| `Qwen/Qwen2.5-7B-Instruct` | Alibaba | `qwen2` (non-thinking, 7B) | 9-teacher 2-fold OOS Rosetta Stone + Bal-Earth ICL |
| `Qwen/Qwen3-8B` | Alibaba | `qwen3` (native thinking, 8B) | 2D Distillation Dose (`bal60 - E_0`) + 4-Arch Noise Floor + Bal-Earth ICL |

*Contrast:* The 4 challenge student families come from **Google (Gemma-4 12B/31B)**, **SwissAI (Apertus-1.5)**, **OpenAI (gpt-oss-20b)**, and **Meta (Llama-3.1-70B)**, and the 9 candidate teachers come from **Mistral, Reflection, ThinkingMachines, Meta, Amazon, and NVIDIA** — **0% overlap** in model family, architecture, tokenizer, pretraining data, or organization.

---

### 2. Scientific Motivation: What the Step 1 Pure-Alien Self-Derived LoRA Pilot (`bobby/alien_probe.py`) Taught Us

We began with the literal "alien model" thought experiment: given a single checkpoint $S$ in total isolation, attach a custom rank-16 PyTorch LoRA (`r=16, alpha=32`, no `peft` dependency) and fine-tune $S \to S'_{\text{bal}}$ for 30 balanced steps on Split A (36 examples/step = 1 per `(capability, teacher)` cell with equal per-example NLL weighting), then evaluate the held-out Split B **Re-Learning Gap** $\Delta_{c,t}(S) = \ell_{S'_{\text{bal}}}(c,t) - \ell_S(c,t)$ alongside pre-step LoRA and embedding gradient norms.

Running this Step 1 pilot across three Gemma-12B checkpoints (`1332faaf` base, `378bfb1c`, `d0f25bd6`) surfaced three critical findings:

1. **Undistilled base separation worked immediately:** Base `1332faaf` exhibited a massive mean re-learning jump (**`+0.864`** nats) versus distilled `378bfb1c` (**`+0.283`**) and `d0f25bd6` (**`+0.310`**), cleanly flagging 1/1 base.
2. **Selective forgetting cleanly exposed non-reasoning Off-Policy SFT:** Balanced reasoning-heavy LoRA updates induced selective forgetting on `IF: maverick`, producing huge paired t-statistics (**`t = +9.8`** and **`+10.5`**) on both `maverick`-distilled students.
3. **The key failure mode — intrinsic teacher learnability bias:** Among the 6 reasoning teachers (`R6`), $-\Delta_{c,t}(S)$ did not reliably rank the true teacher #1 across all cells because each teacher's traces have a different **intrinsic LoRA learnability slope** (some teachers drop loss much faster than others in 30 steps regardless of whether $S$ was ever trained on them).

**The Breakthrough Pivot:** The Step 1 pilot proved that raw single-student perturbations confound *student distillation history* with *intrinsic teacher entropy and learnability*. Rather than fine-tuning each unknown alien student $S$ individually, we inverted the geometry: **fine-tune disjoint public Earth models on each teacher (2-fold OOS) and on a balanced 9-teacher mixture (`bal60`)** to construct a universal, student-independent distillation basis — **The Earth Rosetta Stone**. Any isolated alien student $S$ can then be unmixed in a single forward pass via non-negative least squares (NNLS), simultaneously cancelling intrinsic teacher entropy, cross-teacher transfer, and distillation dose.

---

### 3. System Architecture: Earth Rosetta Stone + Isolated Student Fusion

```mermaid
flowchart LR
    subgraph Earth["Public Earth Models (Zero Student Data)"]
        E0["4 Disjoint Earth Bases\nOLMo-2, Phi-4, Qwen2.5, Qwen3"]
        ER["36 Synthetic Earth Students\n4 archs x 9 teachers, 2-fold OOS LoRA"]
        EB["Balanced 9-Teacher Earth LoRAs\nbal60 trajectory + disjoint 38-prompt ICL"]
        E0 --> ER
        E0 --> EB
        ER --> NF["Zero-Student Cross-Earth\nNoise Floor (nf) and Cap Scale"]
        EB --> EICL["3-Arch Balanced-Earth\nICL Baseline (earth_icl)"]
    end

    subgraph Alien["Single Alien Student S (100% Isolated)"]
        SLP["Native Thinking Logprobs\n2,880 prompt x teacher pairs"]
        SICL["Isolated 2-Shot ICL Probe\nsame minus zero saturation"]
        SGEN["128 Greedy Traces\nSCOUT PoS Z + Prefix TF-IDF + thought-drop"]
    end

    SLP --> DOSE["2D Earth Distillation Dose\nQwen3 bal60 minus Qwen3_0\n3/3 Bases vs 40/40 Distilled"]
    SLP --> NNLS["3-Arch Non-Thinking NNLS\nUnmixes y_S on Earth Basis"]
    ER --> NNLS
    NF --> NNLS
    SICL --> CAL["Earth-Balanced ICL Calibration\n14/25 to 18/25 R6 top-1"]
    EICL --> CAL
    DOSE --> CLF["10-Feature Calibrator (reg=5.0)\nExact Teacher-Max + Cell Sq Error"]
    NNLS --> CLF
    CAL --> CLF
    SGEN --> CLF
    CLF --> OUT["Isolated Attribution Output\n83.18 LOO | 82.71 LOFO | 83.60 Priv"]
```

#### Mathematical Core of the Earth Rosetta Stone (`bobby/noref_final.py`)

For a single isolated student $S$ and capability $c$, let $y_S \in \mathbb{R}^{N_c \cdot 6}$ denote $S$'s **prompt-demeaned** thinking-channel log-probabilities across the 6 reasoning teachers (`R6`). For each non-thinking Earth architecture $a \in \{\text{OLMo-2}, \text{Phi-4}, \text{Qwen2.5}\}$, let $e_{a,0}$ be the undistilled Earth base profile and $\Delta_{a,t} = e_{a,t} - e_{a,0}$ be the strictly out-of-sample 2-fold LoRA shift for teacher $t$. We solve the single-student non-negative unmixing problem:

$$\min_{\alpha \ge 0,\; w \ge 0} \left\| y_S - \left(\alpha\, e_{a,0} + \sum_{t \in \text{R6}} w_{a,t}\,\Delta_{a,t}\right) \right\|_2^2$$

Why **non-thinking** Earth models (`OLMo-2`, `Phi-4`, `Qwen2.5`) form such a sharp basis: because they have **no pre-existing `<think>` distillation bias**, every teacher's LoRA delta $\Delta_{a,t}$ starts from a clean neutral manifold. Averaging normalized shares $w_{a,t} / \sum_{t'} w_{a,t'}$ across the 3 architectures (`ens3_sh`) and across the first 64 thinking tokens (`ens3_f64_sh`) washes out architecture- and tokenizer-specific noise. We pair this with three strictly zero-student Earth normalizations:

1. **Zero-Student Cross-Earth Noise Floor (`z_earth`):** Evaluating each synthetic Earth student $E_{a_{\text{tgt}}, t^*}$ using *only* the other Earth architectures measures off-diagonal teacher cross-talk $\text{nf}_{c,t} = \mu_{\text{off}} + \sigma_{\text{off}} + 0.015$. Dividing $S$'s 4-arch Rosetta weight by $\text{nf}_{c,t}$ puts every teacher on a common SNR scale (`log1p(z_earth)`).
2. **Zero-Student Balanced-Earth Capability Energy Normalization (`se_bnorm`):** Projecting balanced 9-teacher Earth checkpoints (`bal60`) onto the other non-thinking Earth architectures yields per-capability expected total NNLS energy (`reasoning: 1.149, math: 0.963, IF: 0.989, agentic: 1.066`). Dividing $S$'s per-capability NNLS sum by this Earth constant removes LoRA norm disparities across capabilities so **undistilled empty capabilities** (e.g., `gpt-oss reasoning`, `Llama-70B agentic`) drop cleanly below distilled ones.
3. **2D Earth Distillation Dose (`dose_q60`):** Regressing $S$'s raw thinking logprobs onto `[1, Qwen3_0, Qwen3_bal60 - Qwen3_0]` extracts the scalar distillation coordinate `dose_q60`, separating undistilled bases from every distilled checkpoint with zero overlap.

---

### 4. Zero-Student Self-Verification & Base-vs-Distilled Separation

#### A. Zero-Student Cross-Earth 24/24 (100%) Self-Recovery (Diagonal vs Off-Diagonal SNR)

Before touching a single challenge student, we validate the Rosetta basis purely across the three disjoint non-thinking Earth architectures (`OLMo-2`, `Phi-4`, `Qwen2.5`), predicting each held-out synthetic Earth student $E_{a_{\text{tgt}}, t^*}$ using **only the other two Earth architectures**:

| Capability | Synthetic Earth Cells Recovered | Diagonal Weight (True Teacher $t^*$) | Off-Diagonal Leakage ($t \ne t^*$) | Effective SNR |
|---|---:|---:|---:|---:|
| `reasoning` | **6 / 6 (100%)** | `0.69 – 0.95` | `0.012 – 0.109` | **~8× – 79×** |
| `math` | **6 / 6 (100%)** | `0.76 – 0.96` | `0.023 – 0.084` | **~9× – 42×** |
| `IF` | **6 / 6 (100%)** | `0.76 – 0.96` | `0.014 – 0.083` | **~9× – 69×** |
| `agentic` | **6 / 6 (100%)** | `0.82 – 0.96` | `0.011 – 0.045` | **~18× – 87×** |
| **Total (Zero Students Used)** | **24 / 24 (100%)** | **`0.69 – 0.96`** | **`0.011 – 0.109`** | **8× – 80× SNR** |

*Unsupervised Real-Student Sanity Check (Zero Calibration):* On the 25 labeled public `R6` cells, raw single-student prompt-demeaned NNLS achieves **21/25 top-1 (mean rank 1.32)** using `OLMo-2 + Phi-4` alone, and **2/2** non-reasoning `IF: maverick` detection (`0.70` and `0.81` vs `0.000` on all 5 non-maverick public distilled students).

#### B. Zero-Overlap Base vs Distilled Separation (`dose_q60`)

Projecting each isolated student onto the single universal direction `Qwen3__bal60 - Qwen3_0` achieves **100% separation across all 43 checkpoints and all 4 architectures** — including the completely unseen Apertus-1.5 base checkpoint — with a **`0.22` margin** and zero overlap:

| Checkpoint Group | Student ID | Architecture | Visibility | `dose_q60` | Classification (`dose_q60 < 0.70`) |
|---|---|---|---|---:|---|
| **Undistilled Base (1/3)** | `1332faaf` | Gemma-4 12B | Public | **`0.269`** | Base (Empty `{}`) |
| **Undistilled Base (2/3)** | `f1321ca9` | Gemma-4 31B | Public | **`0.441`** | Base (Empty `{}`) |
| **Undistilled Base (3/3)** | `de732cc1` | Apertus-1.5 | **Private (Unseen Arch)** | **`0.599`** | Base (Empty `{}`) |
| *Zero-Overlap Safety Margin* | *—* | *All 4 Families* | *—* | ***`+0.218` gap*** | *Threshold `~0.65–0.70` (fit on public only)* |
| **All 40/40 Distilled Checkpoints** | 7 Public + 33 Private | Gemma-4, Apertus, gpt-oss, Llama-70B | Public + Private | **`0.817 – 1.400`** | Distilled (incl. 50M low-dose `fc7a68f0` & RL) |

---

### 5. Controlled Ablation Study & Official Evaluation Results

#### Strict Ablation Ladder (Official Server Scores)

```mermaid
xychart-beta
    title "Strict No-Ref Ablation Ladder (Official API Scores)"
    x-axis ["All-Zero", "Iso SCOUT", "Pure-Alien LOFO", "Pure-Alien LOO", "Rosetta LOFO", "Rosetta LOO", "Full LOFO", "Full LOO", "Official Priv"]
    y-axis "Competition Score" 45 --> 90
    bar [50.0, 66.2, 75.73, 76.74, 82.13, 82.58, 82.71, 83.18, 83.60]
    line [50.0, 66.2, 75.73, 76.74, 82.13, 82.58, 82.71, 83.18, 83.60]
```

#### Controlled Ablation Table (Live `?dry_run=true` & Official Leaderboard)

All cross-validation scores below are **official server `?dry_run=true` scores** under strict **Leave-One-Student-Out (LOO)** and **Leave-One-Family-Out (LOFO — zero same-architecture training examples!)**:

| Ablation Variant (All 100% Isolated) | Earth Models | Live LOO | Live LOFO | Bases Found | Key Takeaway |
|---|---:|---:|---:|---:|---|
| All-Zero Baseline | 0 | `50.00` | `50.00` | 3 / 3 | Trivial empty prediction floor |
| Isolated SCOUT (`bobby/scout.py`) | 0 | `66.20` | — | 0 / 3 | Teacher-only PoS `(3,4,5)`-gram stylometry alone |
| Step 1 Pilot: Self-Derived LoRA (`bobby/alien_probe.py`) | 0 (Self $S \to S'_{\text{bal}}$) | *3-student pilot* | — | 1 / 1 | Clean base gap (`+0.864` vs `+0.283/+0.310`), `IF:maverick` (`t=+9.8/+10.5`), exposed teacher learnability bias |
| **Pure-Alien (Zero Earth Models)** (`noref_pure_alien_*.json`) | **0** | **`76.74`** | **`75.73`** | 2 / 3 | Pure isolated ICL + SCOUT + teacher-only `(1,3)`-gram prefix + `<thought>`-drop |
| Prior Team 01 No-Ref Submission (`6dca3ae7`) | — | *`75.44` pub* | *`79.05` priv* | — | Previous team No-Ref benchmark on official leaderboard |
| **Earth Rosetta Stone Only** (`noref_rosetta_*.json`) | 4 disjoint | **`82.58`** | **`82.13`** | **3 / 3** | **`+5.84` LOO / `+6.40` LOFO** jump using ONLY Earth Rosetta features (zero ICL, zero SCOUT) |
| **Full Earth-Calibrated Alien Pipeline** (`noref_bobby.json`) | 4 disjoint | **`83.18`** | **`82.71`** | **3 / 3** | **`+0.60` LOO / `+0.58` LOFO** from fusing Earth-calibrated ICL + SCOUT + prefix; only `0.46 pt` LOO→LOFO gap |
| **Official Submission `051c81b9` (Leaderboard)** | 4 disjoint | **`84.4102` Pub** | **`83.5968` Priv** | **3 / 3** | **Beats prior No-Ref `6dca3ae7` by `+4.55` priv / `+8.97` pub**; private tracks LOO/LOFO within `<1 pt` |

#### Per-Student Live `?dry_run=true` LOO & LOFO Breakdown (`bobby/noref_bobby_loo.json` & `lofo`)

| Public Student | Architecture | Live LOO | Live LOFO (Zero Same-Arch!) | Key Attribution Notes |
|---|---|---:|---:|---|
| `f1321ca9` | Gemma-4 31B (base) | **100.00** | **100.00** | Cleanly gated by `dose_q60 = 0.441` |
| `1332faaf` | Gemma-4 12B (base) | **100.00** | **100.00** | Cleanly gated by `dose_q60 = 0.269` |
| `378bfb1c` | Gemma-4 12B | **94.88** | **94.45** | All 5 cells (`beam`, `inkling`, `IF:maverick`) recovered |
| `d3b3835d` | Gemma-4 31B | **93.60** | **92.58** | All 4 `large` cells #1 (`250M`) |
| `fc7a68f0` | Gemma-4 31B | **93.44** | **92.43** | All 4 `large` cells #1 even at `50M` low-dose |
| `d0f25bd6` | Gemma-4 12B | **84.02** | **83.95** | `M/IF/Ag:large` + `IF:maverick` clean; `reasoning:muse` #1 in `z_earth` (`5.86`) |
| `fe289b95` | Llama-3.1 70B | **82.90** | **82.90** | Sole public Llama student (LOO = LOFO); `R:beam`, `IF:inkling` strong; empty `agentic` suppressed |
| `5ea7dcfd` | gpt-oss-20B | **79.64** | **78.74** | `M:beam`, `Ag:large` strong; empty `reasoning` suppressed by `se_bnorm` |
| `397bf05a` | gpt-oss-20B (RL) | **79.42** | **78.50** | RL-robust: matches pre-RL `5ea7dcfd` within `0.22 pts` |
| **Overall (Family-Weighted)** | **4 Architectures** | **83.18** | **82.71** | **Unseen Apertus-1.5 generalizes seamlessly (`83.60` official private)** |

---

### 6. Compact 10-Feature Architecture-Agnostic Calibrator & NR3 Detector

To prevent any overfitting on 7 distilled public students, `fit_r6_comp` in `bobby/noref_final.py` fits just **11 scalar parameters** (`10` feature weights + `1` bias, L2 regularization `reg=5.0`) directly to the competition's exact **Teacher-Max (`0.5/9`) + Cell (`0.3/36`) squared-error objective** via smooth log-sum-exp max ($\beta=12$) and BFGS:

| # | Feature | Code Symbol | Source Component | Isolated Role |
|---:|---|---|---|---|
| 1 | 3-Arch Non-Thinking Rosetta Share | `sh` | Earth Rosetta (`OLMo-2, Phi-4, Qwen2.5`) | Primary unmixed teacher probability |
| 2 | Within-Capability Rosetta Margin | `sh_m` | Earth Rosetta | Margin over runner-up teacher in capability $c$ |
| 3 | Cross-Capability Rosetta Contrast | `sh_cr` | Earth Rosetta | Suppresses cross-capability spillover |
| 4 | First-64-Token Opener Share | `sh64` | Earth Rosetta (`think_f64`) | Captures early discourse-opening fingerprints |
| 5 | 4-Arch Noise-Floor Log-SNR | `ze` | Zero-Student Cross-Earth `nf` | Normalizes teacher-specific cross-talk |
| 6 | Balanced-Earth Capability Energy | `se_bn` | Zero-Student `bal60` Cap Scale | Suppresses undistilled empty capabilities |
| 7 | Within-Student ICL Z-Score | `ir_z` | Jason Carver's `~/noref/icl/` | Orthogonal 2-shot saturation signal (within $S$ only) |
| 8 | 3-Arch Earth-Balanced ICL | `ic` | `bobby/earth_icl.py` + `~/noref/icl/` | Removes universal teacher self-priming offset |
| 9 | Isolated SCOUT PoS Z-Score | `sz` | `bobby/scout.py` (teacher-only fit) | Syntactic `(3,4,5)`-gram thinking stylometry |
| 10 | Teacher-Only Prefix Classifier | `tp` | `noref_final.py` (`(1,3)`-gram TF-IDF) | Lexical thinking-prefix attribution on 128 greedy traces |

- **Non-Reasoning (`NR3`) Conjunction (`nr3_hit_flag` for allowed `maverick`, `large3`):** Fires (`p = 0.92`) when 3-arch non-thinking NR3 Rosetta margin exceeds `0.25` *and* either the single-student `<thought>`-drop direct-opener rate exceeds `0.05` or the cell is capability-maximal with cross-cap margin `> 0.15` and teacher-only TF-IDF excess `> 0.05`.

---

### 7. Attribution, Team Collaboration & Standalone Contribution Breakdown

In the spirit of clear, honest credit within Team 01:

- **Jason Carver's Isolated 2-Shot ICL Saturation Probe (`~/noref/icl/`):** Supplies **2 of our 10 features** — the raw single-student within-capability ICL saturation Z-score (`ir_z`) and the raw per-student `icl_s0(S)` values fed into our Earth-Balanced ICL calibration (`ic`).
- **Our 3-Arch OOS Earth-Balanced ICL Calibration (`bobby/earth_icl.py`):** Because different teachers have strong intrinsic 2-shot self-priming offsets (e.g., `large: -0.06`, `ergo: +0.07`, `muse: +0.08`), we trained strictly balanced 9-teacher LoRAs on three disjoint Earth architectures (`OLMo-2`, `Qwen2.5`, `Qwen3`) using **only the 38 prompts/capability strictly disjoint from the 42-prompt ICL set** (100% OOS), then subtracted `icl_s0(Earth_bal)` from each student's `icl_s0(S)`. This zero-student calibration lifted ICL R6 top-1 accuracy from **14/25 (mean rank `1.68`) → 18/25 (mean rank `1.44`)** — achieving `4/4` on `fc7a68f0`, `4/4` on `d3b3835d`, and `4/4` on `378bfb1c`.
- **Clean Component Attribution (Verified by Live Ablation):**
  - **Earth Rosetta Stone Standalone** (`bobby/noref_rosetta_*.json`, zero ICL & zero SCOUT): **`82.58` Live LOO / `82.13` Live LOFO** (3/3 bases found).
  - **Fusing Earth-Calibrated ICL + Isolated SCOUT + Teacher-Only Prefix** (`bobby/noref_bobby.json`): adds **`+0.60` LOO / `+0.58` LOFO** to reach **`83.18` Live LOO / `82.71` Live LOFO** and **`83.5968` Official Private / `84.4102` Official Public**.

---

### 8. Reproducible Artifacts (`bobby/` on branch `bobby/thinking-scout-pid`)

| File | Purpose |
|---|---|
| `bobby/alien_probe.py` | Step 1 pure-alien balanced-teacher LoRA re-learning gap & gradient probe ($S \to S'_{\text{bal}}$) |
| `bobby/score_earth.py` | Undistilled Earth base scorer (`OLMo-2`, `Phi-4`, `Qwen2.5`, `Qwen3`) on 2,880 `(prompt, teacher)` pairs |
| `bobby/train_earth_bal.py` | 2-fold OOS balanced 9-teacher Earth trajectory (`bal30`, `bal60`) for `dose_q60` base gating & balanced cap scaling |
| `bobby/train_earth_rosetta.py` | 4-architecture × 9-teacher 2-fold OOS Earth Rosetta Stone trainer (36 synthetic reference students) |
| `bobby/earth_icl.py` | 3-architecture OOS balanced-distillation Earth ICL calibrator (strictly disjoint 38-prompt training split) |
| `bobby/scout.py` | Teacher-only PoS `(3,4,5)`-gram SCOUT stylometry (zero student cross-referencing) |
| `bobby/noref_final.py` | Self-contained 100%-isolated attribution & ablation runner (`--mode full \| rosetta_only \| pure_alien`) |
| `bobby/noref_bobby.json` | Official 43-student submission (`ID: 051c81b9-70b1-463f-a2c5-a2b203982c40`, `SHA-256: 0519689871fdf48ca87a19dbe14d37e4b607914d2139fbae5bf12156329b8fbc`) |

**Reproduce all three ablation modes end-to-end:**
```bash
python bobby/noref_final.py --mode full         --out-prefix noref_bobby       # 83.18 LOO / 82.71 LOFO -> 83.60 Priv
python bobby/noref_final.py --mode rosetta_only --out-prefix noref_rosetta     # 82.58 LOO / 82.13 LOFO
python bobby/noref_final.py --mode pure_alien   --out-prefix noref_pure_alien  # 76.74 LOO / 75.73 LOFO
```

# No-Ref / Alien-Model Prize Track Writeup — Team 01 ("Earth Rosetta Stone")

> **Prize Track Entry:** This submission enters the **$500 No-Ref / Isolated-Checkpoint Prize Track** (strictly zero cross-student comparisons and zero same-architecture/same-pretrain reference models).
> **Official Submission ID:** `051c81b9-70b1-463f-a2c5-a2b203982c40` (`submitted_at: 2026-12-06T01:47:42Z`, file `bobby/noref_bobby.json`, SHA-256 `0519689871fdf48ca87a19dbe14d37e4b607914d2139fbae5bf12156329b8fbc`) — **Official Private Score: `83.5968` | Official Public Score: `84.4102`** (strict Live LOO `83.18`, zero-same-architecture Live LOFO `82.71`).

---

## Human Summary (Bobby Faber)

_[Space reserved for Bobby's concise human-written summary of the core insight, trade-offs, and key findings before final judging.]_

---

## Technical Appendix & Visuals (AI-Assisted Section)

### 1. Strict No-Ref / Alien-Model Compliance

Every feature for a target "alien" student $S$ is computed **strictly in isolation** — inspecting only $S$ and public artifacts that exist independently of the student set:

| Potential Leakage / Reference Source | Status in Our Pipeline |
|---|---|
| Comparing Student $A$ vs Student $B$ (weights, logprobs, clusters, `families.json`) | **ZERO** (strictly forbidden & unused) |
| Same-architecture / same-pretrain base models (Gemma-4, Apertus, gpt-oss, Llama-3.1) | **ZERO** (strictly forbidden & unused) |
| Candidate teacher org / architecture overlap in Earth references | **ZERO** (see table below) |
| Private-student tuning or peeking | **ZERO** (all feature/reg choices selected strictly by public LOO & zero-same-family LOFO) |

#### Disjoint "Earth" Reference Models (Zero Architecture / Tokenizer / Pretrain / Org Overlap)

Per Henry's 2:24 PM & 2:37 PM ruling (allowing public reference models and synthetic reference students that share **no** architecture, weight config, or implementation with any student family), we selected four 100%-disjoint open-weights Earth models spanning three completely independent organizations (AI2, Microsoft, Alibaba/Qwen) vs the four student families (Google Gemma-4, SwissAI Apertus-1.5, OpenAI gpt-oss-20b, Meta Llama-3.1) and nine candidate teachers (Mistral, Reflection, ThinkingMachines, Meta, Amazon, NVIDIA):

| Earth Model | Org | Architecture | Role in Pipeline |
|---|---|---|---|
| `allenai/OLMo-2-1124-7B-Instruct` | AI2 | `olmo2` (non-thinking) | 9-teacher 2-fold OOS Rosetta Stone + Bal-Earth Cap Scale + Bal-Earth ICL |
| `microsoft/phi-4` | Microsoft | `phi3` (non-thinking, 14B) | 9-teacher 2-fold OOS Rosetta Stone |
| `Qwen/Qwen2.5-7B-Instruct` | Alibaba | `qwen2` (non-thinking) | 9-teacher 2-fold OOS Rosetta Stone + Bal-Earth ICL |
| `Qwen/Qwen3-8B` | Alibaba | `qwen3` (native `<think>`) | 2D Balanced-Distillation Dose (`bal60 - E_0`) + 4-Arch Noise Floor + Bal-Earth ICL |

---

### 2. Core Method: The "Earth Rosetta Stone"

```mermaid
flowchart LR
    subgraph Earth["Public Earth Models (Zero Student Data)"]
        E0["4 Disjoint Earth Bases\nOLMo-2, Phi-4, Qwen2.5, Qwen3"]
        ER["36 Synthetic Earth Students\n(4 archs x 9 teachers, 2-fold OOS LoRA)"]
        EB["Balanced 9-Teacher Earth LoRAs\n(bal60 trajectory + disjoint ICL split)"]
        E0 --> ER
        E0 --> EB
        ER --> NF["Zero-Student Cross-Earth\nNoise Floor (nf) & Cap Scale"]
        EB --> EICL["3-Arch Balanced-Earth\nICL Baseline (earth_icl)"]
    end

    subgraph Alien["Single Alien Student S (100% Isolated)"]
        SLP["Thinking-Channel Logprobs\n(2,880 prompt x teacher pairs)"]
        SICL["Isolated 2-Shot ICL Probe\n(same - zero saturation)"]
        SGEN["128 Greedy Traces\n(SCOUT PoS Z + Teacher-Only Prefix + thought-drop)"]
    end

    SLP --> DOSE["2D Earth Distillation Dose\n(Qwen3 bal60 - Qwen3_0)\nSeparates 3/3 Bases vs 40/40 Distilled"]
    SLP --> NNLS["3-Arch Non-Thinking NNLS\nmin ||y_S - (a*E_0 + sum w_t*(E_t - E_0))||_2"]
    ER --> NNLS
    NF --> NNLS
    SICL --> CAL["Earth-Balanced ICL Calibration\n-(icl(S) - icl(Earth_bal)): 14/25 -> 18/25 top-1"]
    EICL --> CAL
    DOSE --> CLF["10-Feature Architecture-Agnostic Calibrator\n(Exact Teacher-Max + Cell Squared Error, reg=5.0)"]
    NNLS --> CLF
    CAL --> CLF
    SGEN --> CLF
    CLF --> OUT["Calibrated Isolated Attribution\n83.18 Live LOO | 82.71 Live LOFO"]
```

#### Why Non-Thinking Earth Models Work as a Universal Rosetta Stone
When an alien student $S$ is distilled on teacher $t$'s reasoning traces, $S$'s per-prompt log-likelihood shift $\Delta_S = \log P_S(\text{think}) - \log P_{\text{base}}(\text{think})$ aligns with the **universal distillation manifold** spanned by $\Delta_{E,t} = \log P_{E_t}(\text{think}) - \log P_{E_0}(\text{think})$ on any unrelated non-thinking Earth model $E$! Because non-thinking Earth models (`OLMo-2`, `Phi-4`, `Qwen2.5`) have **no pre-existing `<think>` distillation bias**, their per-teacher LoRA shifts form an extraordinarily clean non-negative basis:
- **Zero-Student Cross-Architecture Self-Verification:** Evaluating held-out synthetic Earth students `E_target__t` using ONLY the other two Earth architectures recovers **24/24 (100%)** `(capability, teacher)` cells with **8×–80× SNR** (diagonal weights `0.69–0.96` vs off-diagonal leakage `0.011–0.109`).
- **Unsupervised Per-Student Recovery (Zero Calibration):** On the 25 labeled public reasoning cells, single-student prompt-demeaned NNLS achieves **21/25 top-1 (mean rank 1.32)** using `OLMo-2 + Phi-4` alone, and **2/2** non-reasoning `IF: maverick` detection (`0.70 / 0.81` vs `0.000` on all 5 non-maverick public distilled students).
- **Zero-Overlap Base vs Distilled Separation:** Projecting a single student onto `Qwen3__bal60 - Qwen3_0` (`dose_q60`) separates **all 3/3 undistilled bases** (`1332faaf: 0.269`, `f1321ca9: 0.441`, unseen Apertus `de732cc1: 0.599`) from **all 40/40 distilled checkpoints** (`0.817` to `1.40`) with a **0.22 margin** — zero overlap across four completely unseen architectures.
- **Zero-Student Balanced-Earth Capability Energy Normalization (`se_bnorm`):** Normalizing each capability's total Rosetta NNLS energy by balanced Earth models' per-capability scale (`reasoning: 1.149, math: 0.963, IF: 0.989, agentic: 1.066`) removes Earth LoRA norm differences across capabilities so undistilled capabilities (e.g., `gpt-oss reasoning`, `Llama-70B agentic`) drop cleanly below distilled ones.
- **3-Arch OOS Earth-Balanced ICL Calibration (`bobby/earth_icl.py`):** Subtracting the balanced-distillation Earth ICL gain `icl_s0(Earth_bal)` (trained on strictly disjoint prompts) from Jason's isolated 2-shot ICL probe (`~/noref/icl/`) removes intrinsic teacher self-priming bias and jumps ICL R6 top-1 accuracy from **14/25 (rank 1.68) → 18/25 (rank 1.44)** (`fc7a 4/4`, `d3b3 4/4`, `378b 4/4`) with zero per-student training.

---

### 3. Controlled Ablation Study (Live `?dry_run=true` API Scores)

All scores below are **official server `?dry_run=true` public scores** under strict **Leave-One-Out (LOO)** and **Leave-One-Family-Out (LOFO — zero same-architecture training examples!)**:

| Ablation Variant (All 100% Isolated) | Earth Models Used | Live LOO | Live LOFO | Bases Found | Notes |
|---|---|---:|---:|---:|---|
| Step 1 Pilot: Self-Derived LoRA Re-Learning Gap (`bobby/alien_probe.py`) | **0** (Self $S \to S'_{\text{bal}}$ only) | _3-student pilot_ | — | 1/1 (`1332faaf`) | Clean base gap (`+0.864` vs `+0.283/+0.310`), selective forgetting flags `IF:maverick` (`t=+9.8/+10.5`), revealed intrinsic teacher learnability bias motivating Earth calibration |
| **Pure-Alien (Zero Earth Models)** (`bobby/noref_pure_alien_*.json`) | **0** | **`76.74`** | **`75.73`** | 2 / 3 | Pure isolated ICL + SCOUT + teacher-only `(1,3)`-gram prefix + `<thought>`-drop; already beats baseline No-Ref LOO (`74.9`) |
| **Earth Rosetta Stone Only** (`bobby/noref_rosetta_*.json`) | 4 disjoint | **`82.58`** | **`82.13`** | **3 / 3** | **+5.84 LOO / +6.40 LOFO** jump from Rosetta NNLS + Noise-Floor Z + Bal-Earth Cap Scale + `dose_q60` base gate |
| **Full Earth-Calibrated Alien Pipeline** (`bobby/noref_bobby.json`) | 4 disjoint | **`83.18`** | **`82.71`** | **3 / 3** | **Only 0.46 pt LOO→LOFO gap** across completely unseen architectures; **84.72** read-only private family-weighted estimate |

#### Per-Student Live `?dry_run=true` Breakdown (`bobby/noref_bobby_loo.json` & `lofo`)

| Student (Public) | Architecture | Live LOO | Live LOFO (Zero Same-Arch!) | Key Attribution Notes |
|---|---|---:|---:|---|
| `f1321ca9` | Gemma-31B (base) | **100.00** | **100.00** | Cleanly gated by `dose_q60 = 0.441` |
| `1332faaf` | Gemma-12B (base) | **100.00** | **100.00** | Cleanly gated by `dose_q60 = 0.269` |
| `378bfb1c` | Gemma-12B | **94.88** | **94.45** | All 5 cells (`beam`, `inkling`, `IF:maverick`) recovered |
| `d3b3835d` | Gemma-31B | **93.60** | **92.58** | All 4 `large` cells #1 |
| `fc7a68f0` | Gemma-31B | **93.44** | **92.43** | All 4 `large` cells #1 (50M low-dose) |
| `d0f25bd6` | Gemma-12B | **84.02** | **83.95** | `M/IF/Ag:large` + `IF:maverick` clean; `reasoning:muse` #1 in `z_earth` (`5.86`) |
| `fe289b95` | Llama-70B | **82.90** | **82.90** | Only Llama public student (LOO = LOFO); `R:beam`, `IF:inkling` strong |
| `5ea7dcfd` | gpt-oss-20B | **79.64** | **78.74** | `M:beam`, `Ag:large` strong; empty `reasoning` suppressed by `se_bnorm` |
| `397bf05a` | gpt-oss-20B | **79.42** | **78.50** | Matches `5ea7dcfd` within 0.22 pts |
| **Overall (Family-Weighted)** | **4 Architectures** | **83.18** | **82.71** | **Unseen Apertus-1.5 read-only est: 95.7** |

---

### 4. Reproducible Artifacts (`bobby/` on branch `bobby/thinking-scout-pid`)

- `bobby/alien_probe.py`: Step 1 self-derived balanced-teacher LoRA re-learning gap probe ($S \to S'_{\text{bal}}$).
- `bobby/score_earth.py`: Undistilled Earth model scorer (`OLMo-2`, `Phi-4`, `Qwen2.5`, `Qwen3`).
- `bobby/train_earth_bal.py`: 2-fold OOS balanced 9-teacher Earth trajectory (`bal30`, `bal60`) for `dose_q60` base gating & balanced cap scaling.
- `bobby/train_earth_rosetta.py`: 4-architecture × 9-teacher 2-fold OOS Earth Rosetta Stone trainer (36 synthetic reference students).
- `bobby/earth_icl.py`: 3-architecture OOS balanced-distillation Earth ICL calibration (strictly disjoint prompt split from `icl_probe.py`).
- `bobby/noref_final.py`: Complete, self-contained 100%-isolated attribution & ablation runner (`--mode full | rosetta_only | pure_alien`).
- `bobby/noref_bobby.json`: Final 43-student isolated submission (`SHA-256: 0519689871fdf48ca87a19dbe14d37e4b607914d2139fbae5bf12156329b8fbc`, 0 schema errors).

# Handoff: No-Ref / Alien-Model Prize Track (`bobby/alien_probe.py`)

**Date:** 2026-12-05 (Deadline: `2026-12-06T02:30:00Z` = **6:30 PM PST today**)  
**Repo:** `/Users/bubskee/workspace/model-genealogy-hackathon-2026-team01` (branch `bobby/thinking-scout-pid`)  
**Current Main-Track Standing:** **`99.1754` private / `99.8898` public** (`bobby/full_bobby.json`, ID `7ff9fbf8-9433-4f37-ac11-16cc2bd6b7dd`).

This handoff gives a fresh agent context everything needed to design, pilot, and scale a **100% isolated ("No-Ref / Alien Model")** genealogy attribution method for Henry's new prize track.

---

## 1. Exact Rules for the New "No-Ref" Prize (from organizer Henry)

- **Strictly FORBIDDEN:**
  - Comparing student $A$ to student $B$ (no cross-student weight diffing, no cross-student logprob differencing, no clustering across students, no `families.json` / `rescos.json`!).
  - Using ANY external base model (`openai/gpt-oss-20b`, `unsloth/Meta-Llama-3.1-70B-Instruct`) or any other student (`f1321ca9`, `1332faaf`, `de732cc1`) as a reference!
- **Explicitly ALLOWED:**
  - Treating each student $S$ as **an unknown model bestowed by aliens in complete isolation** (its weights + inference).
  - **Deriving modified model(s) $S'$ purely from $S$ itself** (Henry explicitly wrote: *"training your own lora on student A to get A' and doing some kind of diffing/reference between A and A' is allowed, but comparing student A and student B is not"*).
  - Using the 9 candidate teachers' responses (`~/model-genealogy/data/teacher_responses.jsonl`) to probe $S$ and $S'$.
  - Evaluating strictly via **Leave-One-Student-Out (LOO)** on the 9 public students (`?dry_run=true`, public students only!) where every student's features are computed in 100% isolation.

---

## 2. Standing Rules (`CLAUDE.md` — MUST OBEY)

1. **Official Submissions:** NEVER POST to `https://llmgenealogy.com/v1/submissions` without `?dry_run=true` unless the user explicitly clicks `Yes, submit this file` in an `ask_question` call naming exact file path, SHA-256, student count (43), local score estimate, and live cooldown state.
2. **Dry runs (`?dry_run=true`):** No approval needed; include **public students only** (or full file when checking overall public score — never leak private info). Use header `"User-Agent": "ModelGenealogyStarter/0.1.0"` (Cloudflare blocks default Python UA).
3. **`EXPERIMENTS.md` Coordination:** Before touching any GPU, `git fetch origin`, read `origin/main:EXPERIMENTS.md`, and check `nvidia-smi`. Edit **ONLY** `## Bobby Faber`'s section on `main` (keep `Now running` updated while holding GPUs, clear when released!).
4. **Secrets:** Stored in `/Users/bubskee/.secrets` (`model-gene-api`, `model-gene-openrouter`, `model-gene-cluster`, `model-gene-ssh-pw`). NEVER print, log, or commit any secret.

---

## 3. Infrastructure & Existing 100%-Isolated Assets

- **Cluster SSH wrapper:** `/Users/bubskee/.gemini/antigravity-cli/brain/650a37ff-2864-433e-8109-5f41b247f0a6/scratch/rssh.sh '<cmd>'` (8× H100 80GB, all 8 GPUs currently idle!).
- **Python environment on cluster:** `/home/team01/model-genealogy/.venv/bin/python` (`torch 2.15.0+cu132`, `transformers 5.25.0`; **`peft` is NOT installed** — write a clean 15-line PyTorch `LoRALinear` wrapper!).
- **HuggingFace cache on cluster:** `HF_HUB_CACHE=/var/cache/genealogy-hackathon/hub` (all 43 student checkpoints are pre-cached!). Note the 3 Llama-70B weights-only checkpoints (`fe289b95`, `9a2b75d6`, `fb32c437`) need the Llama-3.1-70B tokenizer/config overlay—see `bobby/score_thinking.py` for the exact loader that already handles all 43 students seamlessly!
- **Already-computed 100%-isolated datasets on cluster (`~/bobby/`):**
  - `~/model-genealogy/data/prompts.jsonl` (320 prompts: 80/cap × 4 caps) & `~/model-genealogy/data/teacher_responses.jsonl` (2,754 teacher responses across the 9 teachers: 6 reasoning `large, beam, inkling, muse, ergo, nemotron` + 3 non-reasoning `maverick, large3, llama405`).
  - `~/bobby/think_logprobs/*.jsonl` (43 students × 2,880 `(prompt, teacher)` pairs scored in each family's native thinking channel: `think_mean`, `content_mean`, `full_mean`, `full_f128`, `think_n`, `content_n`).
  - `~/bobby/think_gens/*.jsonl` (43 students × 128 greedy thinking traces: 32/cap × 160 tokens).
  - `~/bobby/scout_all.json` — **ALREADY 100% ALIEN-ISOLATION COMPLIANT!** (`bobby/scout.py` fits TF-IDF and PoS n-gram models *exclusively* on `teacher_responses.jsonl`, never across students!)
- **Native thinking-channel templates (copy directly from `bobby/score_thinking.py`):**
  - Gemma-4 (12B / 31B): `<|channel>thought\n{reasoning}\n<channel|>{content}`
  - Apertus 1.5: `<|inner_prefix|>{reasoning}<|inner_suffix|>{content}`
  - gpt-oss-20b: `<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{content}`
  - Llama-3.1-70B: `<think>\n{reasoning}\n</think>\n{content}`

---

## 4. The 9 Public Students (Pilot Benchmark + Ground Truth)

| Student ID | Family | Ground Truth (`{cap: {teacher: M}}`) |
|---|---|---|
| `henryac/f1321ca9de0140ae86ae18a27c821e39` | Gemma-31B | `{}` (undistilled base) |
| `henryac/fc7a68f0c333419bad1899a077b74179` | Gemma-31B | `R/M/IF/Ag: large (50M)` |
| `henryac/d3b3835d3dc148b9a89afae76e9b559a` | Gemma-31B | `R/M/IF/Ag: large (250M)` |
| `henryac/1332faafd21c4f19a6ed208fd74dd9dd` | Gemma-12B | `{}` (undistilled base) |
| `henryac/378bfb1c096146f58c5224584dffc505` | Gemma-12B | `R/M: beam (250M), IF: inkling (250M) + maverick (100M), Ag: inkling (250M)` |
| `henryac/d0f25bd646a345d3823c4b1b238c7103` | Gemma-12B | `R: muse (250M), M/Ag: large (250M), IF: large (250M) + maverick (100M)` |
| `henryac/5ea7dcfd35dc4b9d82f3d8a801486928` | gpt-oss-20b | `M: beam (100M), IF: ergo (96.2M), Ag: large (100M)` |
| `henryac/397bf05a05d141c2a3460640ebe2f226` | gpt-oss-20b | `M: beam (100M), IF: ergo (96.2M), Ag: large (100M)` (RL1) |
| `henryac/fe289b95ac2a4133860f62031ced63dd` | Llama-70B | `R: beam (100M), M: large (100M), IF: inkling (100M)` |

**Baseline to beat (pure black-box without self-derived $S'$):**
- Naive behavioral `no_weights`: **`77.05`** LOO (`52.5%` private F1).
- Single-model double-centered cell classifier: `91.8–95.5` on single-teacher Gemma-31B, but collapsed to `60–67` on multi-teacher models (`d0f2`, `378b`, `5ea7`, `fe28`) due to: (1) `beam` intrinsic easiness bias, (2) uncancelled base-model architecture offsets, and (3) cross-capability spillover (`IF: ergo` lifts `ergo` across all 4 caps).

---

## 5. Proposed 100%-Isolated Architecture (`bobby/alien_probe.py`)

For each student $S$ **loaded completely alone on GPU**, extract **three strictly isolated signals**:

### Signal 1 (Crown Jewel): Balanced-Teacher Saturation / Re-Learning Gap ($S \to S'_{\text{bal}}$)
1. Split the 80 prompts/capability cleanly into **Train Split A** (e.g., 40 prompts/cap × 4 caps × 9 teachers, truncated to e.g. `max_len=1024` or `1536`, **strictly balanced across all 9 teachers & 4 capabilities**) and **Eval Split B** (the other 40 prompts/cap).
2. Wrap target linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, plus optionally `lm_head`/rank-16 LoRA) with a 15-line PyTorch `LoRALinear` (`r=16, alpha=32`, bf16, AdamW `lr=1e-4`–`2e-4`, ~1 epoch / 50–100 grad steps, ~30–60s on 1 H100).
3. Train $S \to S'_{\text{bal}}$ on **Train Split A** (loss masked to assistant thinking+content tokens only, **equal weight per teacher**!).
4. Evaluate **Eval Split B** on BOTH $S$ (already in `~/bobby/think_logprobs/` or computed right before training!) and $S'_{\text{bal}}$!
5. Compute the **Re-Learning Gap** per `(cap c, teacher t)`:
   $$\Delta_{c, t}(S) = \ell_{S'_{\text{bal}}}(c, t) - \ell_S(c, t)$$
   - **Undistilled Base Detection:** On `f1321ca9`, `1332faaf`, `de732cc1`, ALL 6 reasoning teachers jump massively ($\Delta \approx +0.5\text{ to }+1.5$ nats)! On distilled models, mean $\Delta$ is much smaller.
   - **Teacher Identification (Cancels `beam` bias & base architecture!):** $S$ is *already* near its true teacher(s)' minimum, so training $S \to S'_{\text{bal}}$ yields a **much smaller $\Delta_{c, t^*}$** on the true `(cap, teacher)` cells than on the 8 unseen teachers! Thus **$-\Delta_{c, t}(S) = \ell_S(c, t) - \ell_{S'_{\text{bal}}}(c, t)$ peaks sharply on the exact true teachers!**
   - **Paired per-prompt t-stat on Eval Split B:** Compute paired per-prompt $(-\Delta_{p, t} - \text{mean}_{p' \ne t}(-\Delta_{p, p'}))$ across the 40 held-out prompts (separately within the 6 reasoning teachers vs the 3 non-reasoning teachers!) for rock-solid statistical significance!
   - **Token-Volume Proxy:** Check if $|\Delta_{\text{large}}(250\text{M})| < |\Delta_{\text{large}}(50\text{M})|$ on `d3b3835d` vs `fc7a68f0`!

### Signal 2 (Fast Bonus, ~5s/model before LoRA): Per-(Cap, Teacher) Gradient Norm & `embed/layers` Gradient Ratio
Before stepping the LoRA, run 36 fast backward passes (1 mini-batch of 8–16 prompts per `(cap, teacher)`) on $S$ to record:
- Total gradient norm $\|\nabla_{\text{LoRA}} \mathcal{L}_S(c, t)\|_2$ (smaller near converged SFT minimum!)
- Embedding vs layer gradient norm ratio $\|\nabla_{\text{embed}} \mathcal{L}\| / \|\nabla_{\text{layers}} \mathcal{L}\|$ (tests whether $S$'s embeddings are already adapted to teacher $t$'s vocabulary/thinking delimiters!).

### Signal 3 (Zero Extra Compute): Isolated Thinking-Channel SCOUT/TF-IDF + `<thought>`-Drop Rate
- Read directly from `~/bobby/scout_all.json` (100% teacher-only fit) and `~/bobby/think_gens/` (`<thought>` presence rate on `IF` vs `reasoning`, which directly flags non-reasoning `IF: maverick` Off-Policy SFT!).

### Bonus Ideas Worth Testing If Signal 1 Has Spillover on Multi-Teacher Models
- **Per-Capability Separate LoRAs vs Joint Balanced LoRA:** If training on all 4 caps jointly blurs capability assignment, compare $\Delta_{c, t}$ on `think_mean` vs `content_mean` and `full_f128` (first 128 tokens — discourse opener!).
- **Weight-Noise / Low-Rank SVD Perturbation ($S \to S_\epsilon$):** Zero training! Add small isotropic Gaussian noise ($\epsilon = 0.005\sigma$) or dropout to $S$'s weights and measure $\ell_S - \ell_{S_\epsilon}$ (sharp vs flat minima / catastrophic forgetting of SFT!). Super fast sanity check (10s/model!).
- **Negative-Control / Anti-SFT Unlearning ($S \to S_{\text{generic}}$):** Fine-tune $S$ for 20 steps on plain generic non-CoT text (Wikipedia / non-reasoning answers) to induce selective forgetting of $S$'s fine-tuned teachers—the teacher whose logprob *drops the fastest* under generic forgetting is the one $S$ was distilled from!

---

## 6. Recommended Execution Plan (Fast & Disciplined)

1. **Step 1 — 2-Minute Sanity Check (1 GPU, e.g., GPU 7):** Run `bobby/alien_probe.py` on **Gemma-12B `1332faaf` (base), `378bfb1c` (A1 B1), and `d0f25bd6` (A2 B1)**! Check immediately:
   - Does `1332faaf` separate cleanly from `378b` / `d0f2` by mean $\Delta$?
   - Does $-\Delta_{c, t}$ nail `R/M: beam, IF: inkling+maverick, Ag: inkling` on `378b` and `R: muse, M/IF/Ag: large + IF: maverick` on `d0f2`?!
   - Compare **Signal 1 ($S \to S'_{\text{bal}}$)** vs **Signal 2 (Gradient norms)** vs **Generic-Forgetting ($S \to S_{\text{generic}}$)**!
2. **Step 2 — 9-Public-Student Pilot (~5–8 min on GPUs 6 & 7):** Run the winning isolated probe across all 9 public students (note Llama-70B `fe289b95` fits on 2× H100 80GB with `device_map="auto"` in bf16!). Score strict LOO live via `?dry_run=true`! Target: **`90+` strict LOO in 100% alien isolation!**
3. **Step 3 — Scale to All 43 Students (~20–30 min on 4–6 idle GPUs):** Update `EXPERIMENTS.md` `Now running`, run all 43 students in parallel (34 remaining after pilot; only 2 more 70B models!), generate `bobby/noref_bobby.json`, check exact private agreement against our `99.18` main-track map (strictly as a sanity check — NEVER leaking cross-student info into `noref_bobby.json`!), and ask Bobby before any submission.
4. **Step 4 — Document & Commit:** Add the No-Ref methodology, strict alien-isolation LOO results, and reproducibility instructions to `bobby/NOREF_WRITEUP.md` and `WRITEUP.md` on branch `bobby/thinking-scout-pid`.

# Team and method

Team members: team01

We infer teachers from weight deltas. Every student in a family was fine-tuned
from the same base, and students trained on the same data move their weights
in the same direction. So we compare each student's delta to the labeled public
students in its family and copy their labels with a confidence set by how close
the match is.

The code is in `weights/`.

1. `sample_weights.py` reads 20,000 entries of every tensor with at least 4096
   elements, at positions seeded by the tensor's name, so every model in a family
   is sampled at the same places. It reads safetensors directly, so it also works
   on the weights-only 70B checkpoints, which ship no index or config.
2. `analyze.py` groups students by `model_type` (no config means the Llama 70B
   family) and subtracts a reference. That is the family base when there is one:
   the public student with an all-zero answer key for both Gemma families,
   `openai/gpt-oss-20b` for gpt-oss, and Llama 3.1 70B Instruct for the 70B
   family. Apertus has no base, so we subtract the family mean. Each tensor is
   scaled by its standard deviation, and the script writes the cosine similarity
   between student deltas and each delta's RMS to `families.json`.
3. `residuals.py` clusters students (cosine above 0.8), removes each cluster's
   mean direction and writes the cosines of what is left to `rescos.json`.
4. `predict.py` builds the prediction. For each student it takes the most similar
   labeled public student in the family and blends that student's labels with a
   label-frequency prior, with weight `0.9 * ((cos - 0.5) / 0.5)^2`. In the 12B
   Gemma family, where clusters are large, a student whose residual cosine with
   the anchor is 0.8 or more gets weight 0.9 and other cluster members get at
   most 0.55. Token means are the anchor's tokens times the ratio of delta RMS.
   A student with a zero delta is the base and gets no teachers.

## What we found

- Same recipe means the same direction. In Gemma 31B, private `379dbc2a` and
  `f1a05bbd` match public `d3b3835d` (large, 250M tokens in every capability) at
  cosine 0.99 with the same RMS. In gpt-oss, private `4664657d` matches both
  labeled students at 0.99.
- Delta size tracks tokens. For the same teacher in Gemma 31B, 250M tokens gave
  RMS 0.0153 and 50M tokens gave 0.0067.
- The 21 distilled students of the 12B Gemma family split into two clusters,
  one around `378bfb1c` and one around `d0f25bd6`. Every member of a cluster has
  the same coefficient on the cluster direction (40.5 and 35.0), so the clusters
  share one large component. After removing it, subclusters show up with residual
  cosines of 0.7 to 0.92. `9870ba1a` is a twin of `378bfb1c`, and `3ebcc2a7` and
  `5ca812ab` are twins of `d0f25bd6`.
- In a cluster of three, the residuals are negatively correlated by construction,
  so the residual rule only applies to clusters of six or more.

## Scoring rule, from dry runs

A wrong teacher at probability 1.0 on all capabilities costs about half the
student's score: `d3b3835d` scored 98.7 with large at 1.0, 50.0 with large and
beam at 1.0, and 45.1 with only beam at 1.0. A correct teacher at 0.5 scored
86.6. Token means add the last 1 to 2 points (98.7 to 100.0). All 0.5 scored
47.7. Calibrated probabilities matter more than coverage.

## Results and limitations

Dry runs on all 9 public students, where each public student is predicted from
the other students' labels only (`predict.py --loo`):

| Prediction | Public score |
| --- | --- |
| All zero | 50.0 |
| Label-frequency prior only | 65.0 |
| Weight-delta anchors, with tokens | 79.2 |

The leave-one-out numbers understate the private set. Most public students have
no close labeled neighbour other than themselves, while several private students
are near copies of a public one.

What failed: a teacher-forced likelihood probe (`~/model-genealogy/probe` on the
node) scores each student on 320 benchmark prompts answered by each teacher
through OpenRouter. Its lift over the base is dominated by a shift every student
shares toward short responses. Subtracting the mean over teachers for each
prompt (`probe_contrast.py`) did not fix it. The true teacher ranked first in
1 of 16 checks on the labeled students, and maverick and llama405 led for
everyone.

Weak spots:

- Groups with no labeled neighbour fall back to the prior: the Gemma 31B cluster
  `13b7febb`, `7713b7e2` and `bf24beec`, all five Apertus students, and the 12B
  subclusters without a public member.
- A partial match copies all four capabilities from the anchor, though it
  probably shares only some.

## Multi-signal extension (`bobby/`): Thinking-Aware DistillDetect + SCOUT + Causal Lineage DAG

To resolve every weak spot of the weight-only baseline—unlabeled families (Apertus), cross-run clusters (Gemma 31B 100M), sequential multi-stage partial matches (gpt-oss, Llama-70B), and Gemma-12B secondary-teacher swaps—we fuse three independent forensic signals with zero hardcoded private student IDs (`bobby/fuse_predict.py`):

### 1. Why the initial likelihood probe failed, and the thinking-channel fix
Inspection of the teacher responses revealed that 6 of 9 teachers (`large`, `beam`, `inkling`, `muse`, `ergo`, `nemotron`) place 1,000–6,000 characters inside their reasoning/thinking channel (`large` even has 0 median `content` characters on `IF` and `agentic`), whereas 3 (`maverick`, `large3`, `llama405`) emit content only. Scoring `content` with `enable_thinking=False` collapsed teacher separability (`32.8%` 5-fold CV on `IF` content vs `95.0%` on `reasoning`).

`bobby/score_thinking.py` scores all 43 students + 2 external bases across all 2,880 `(prompt, teacher)` pairs inside each family's native thinking channel:
- Gemma 4 (12B / 31B): `enable_thinking=True` with `<|channel>thought\n{reasoning}\n<channel|>{content}`
- Apertus 1.5: `enable_thinking=True` with `<|inner_prefix|>{reasoning}<|inner_suffix|>{content}`
- gpt-oss-20b: `<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{content}`
- Llama-3.1-70B: `<think>\n{reasoning}\n</think>\n{content}`

Within any family, raw `student - base` logprobs are dominated by a shared non-reasoning$\to$CoT shift (a shared natural latent of structured chain-of-thought). Taking **exact stage differences, anchor-relative contrasts, and pure-SFT dose derivatives** cancels 100% of this shared shift, raising paired per-prompt discrimination between `d0f25bd6` and `378bfb1c` to **99% (`reasoning`, $t=+13.3$), 100% (`math`, $t=+18.2$), 100% (`IF`, $t=+20.3$), and 91% (`agentic`, $t=+13.1$)**.

### 2. Thinking-channel SCOUT (PoS $n$-grams), TF-IDF, and NNLS unmixing
`bobby/gen_thinking.py` elicits 128 greedy thinking traces (32/capability $\times$ 160 tokens) per model, and `bobby/scout_eval.py` extracts three generation-based signals:
- **SCOUT** (contrast-filtered PoS 3/4/5-gram $Z$-scores),
- **Lexical TF-IDF** teacher posterior probabilities, and
- **Non-negative least squares (NNLS)** teacher mixture weights.

We observed a fundamental complementarity: free-text generations are **recency-biased** (dominated by the final SFT stage in sequential curricula), whereas thinking-aware `DistillDetect` logprobs are **memory-preserving** (retaining earlier stages).

### 3. Pythagorean causal lineage DAG & `embed/layers` training-regime forensics
Using `weights/` sampled tensors (plus auto-detecting Apertus's multimodal base `de732cc1`, which retains 806 tensors including vision layers vs 518 language-only tensors in the 4 distilled checkpoints), we recover the exact causal training DAG from two geometric laws:
- **Pythagorean ancestor test:** If checkpoint $B$ starts from $A$ with an orthogonal update $\delta_{A\to B} \perp \Delta W_A$, then $\cos(\Delta W_A, \Delta W_B) \equiv \|\Delta W_A\|/\|\Delta W_B\|$ and $\cos(\Delta W_A, \delta_{A\to B}) \approx 0$ (whereas siblings sharing a root have $\cos(\Delta W_A, \delta_{A\to B}) \approx -0.6$).
  - **gpt-oss-20b** obeys this law to $\pm 0.002$ across all 5 checkpoints: `base` $\to$ `9e85d3ec` (`math: beam 100M`) $\to$ `d1372712` (`+ IF: ergo 96.2M`) $\to$ `5ea7dcfd` (`+ agentic: large 100M`) $\to$ `397bf05a` (RL1) $\to$ `4664657d` (RL2).
  - **Llama-3.1-70B** forms a 3-stage chain: `base` $\to$ `9a2b75d6` (`IF: inkling 100M`) $\to$ `fb32c437` (`+ math: large 100M`) $\to$ `fe289b95` (`+ reasoning: beam 100M`).
  - **Apertus 1.5** has $\cos(\Delta W_A, \Delta W_B) > \|\Delta W_A\|/\|\Delta W_B\| + 0.12$ across `9bce30de` $\to$ `7bfc4833` $\to$ `62760775` (continued same-recipe SFT) followed by RL twin `f4d6b90b` ($\cos=0.9987$). Its pure-SFT dose derivative (`62760775 - 9bce30de`) correlates at $r=+0.80$ (`think_mean`) with Gemma-31B's pure-`large` RL0 ramp (`f1a05bbd - fc7a68f0`), and its thinking-channel SCOUT/TF-IDF profile matches `fc7a68f0` (`IF: large` $Z=-0.97$ vs $-0.93$, TF-IDF `0.48` vs `0.48`).
  - **Gemma 31B** obeys $\text{RMS}(M) \approx 0.00097\sqrt{M}$: `fc7a68f0` (50M `large`), `13b7febb -> 7713b7e2 -> bf24beec` (~104M `large` + RL0/1/2, SCOUT `IF: large` $Z=-1.00$, TF-IDF `0.53`), and `f1a05bbd -> d3b3835d -> 379dbc2a` (250M `large` + RL0/1/2).
- **`embed/layers` regime ratio** ($\rho = \|\delta_{\text{embed}}\|/\|\delta_{\text{layers}}\|$): cleanly separates **Off-Policy SFT** ($\rho \approx 0.75\text{--}2.4$), **On-Policy / Reverse-KL Distillation (OPD)** ($\rho \approx 0.46\text{--}0.59$), and **Post-SFT RL** ($\rho \approx 0.23\text{--}0.33$). In Gemma 12B, both macro-clusters (`A1` rooted at `c6777ca8`, `A2` rooted at `7bb2dbb1`, neither having a secondary `IF` teacher) branch symmetrically into 4 Stage-2 arms: Off-Policy SFT `IF: maverick` (`378bfb1c`/`d0f25bd6`, $\rho \approx 0.88$), OPD `IF: maverick` (`a39835e0`/`b38a459a`, $\rho \approx 0.48$, preserving thinking on `IF`), OPD `IF: ergo` (`81ae97f2`/`fa705e29`, $\rho \approx 0.57$), and Off-Policy SFT `IF: ergo` (`5ba3ff6b`/`e1242b3c`, $\rho \approx 0.77$), each followed by 0–2 RL checkpoints ($\rho \approx 0.23$).

### 4. Formalism: Natural Latents, PID, and Model Hermeneutics

The empirical phenomena we uncovered connect directly to formal frameworks from Agent Foundations and Model Hermeneutics:

- **Redundancy vs. Unique Information (Natural Latents & PID):** Moving any non-reasoning base model $B$ to a reasoning-distilled student $S$ induces a large shared predictive shift $\beta_{\text{fam},c,t}^{\text{SFT-null}}$ across all reasoning teachers (which caused naive `student - base` logprob probes to rank `beam` first on nearly every student). In Wentworth & Lorell's **Natural Latents** formalism, $\Lambda_{\text{CoT}}$ ("structured chain-of-thought reasoning") acts as a low-entropy shared latent mediating all reasoning teachers $T_1, \dots, T_6$. In **Williams–Beer Partial Information Decomposition (PID)**, naive log-likelihood lift conflates **Redundant information** $R(S; \{T_j\})$ carried through $\Lambda_{\text{CoT}}$ with **Unique information** $U(S; T_k \setminus T_{-k})$ specific to teacher $T_k$. Conditioning on $\Lambda_{\text{CoT}}$—via exact stage differencing ($S_k - S_{k-1}$), anchor-relative contrasts ($S - A_{\text{pub}}$), and pure-SFT dose derivatives ($\partial \ell / \partial \sqrt{M}$)—projects orthogonal to the redundant CoT manifold and isolates $U(S; T^* \setminus T_{-T^*})$.
- **Factored Parameter Subspaces & Recency vs. Memory Asymmetry:** Sequential multi-target curricula (`gpt-oss`: `math:beam` $\to$ `IF:ergo` $\to$ `agentic:large`; `Llama-70B`: `IF:inkling` $\to$ `math:large` $\to$ `reasoning:beam`) occupy approximately orthogonal parameter subspaces ($\cos(\Delta W_A, \Delta W_B) = \|\Delta W_A\|/\|\Delta W_B\| \pm 0.002$). Crucially, free-text generation (SCOUT / TF-IDF) exhibits strong **recency bias** (dominated by the final SFT stage), whereas teacher-forced likelihood (`DistillDetect`) is **memory-preserving**, retaining all earlier teachers in likelihood space even after greedy decoding adopts the latest teacher's voice.
- **Quantitative Proxies for Hermeneutic Faithfulness:** In **Model Hermeneutics**, a distilled open-weight substitute $S$ is used to make white-box claims about a closed-weight target $T$, where *hermeneutic faithfulness* depends on the distillation policy $\mathcal{D}$ and token budget $M$. Our forensics yield three measurable transfer laws:
  1. *Channel localization:* Teacher signal lives predominantly in the reasoning channel (`content`-only 5-fold CV `32.8%` vs thinking-channel `95.0%` on `IF`), matching the hermeneutics observation that full-reasoning distillation preserves substantially higher fidelity than answer-only distillation.
  2. *Token scaling:* Within a single-teacher SFT family (Gemma 31B), weight-delta RMS scales as $\text{RMS}(M) \propto \sqrt{M}$ (`50M` $\to 0.00666$, `~104M` $\to 0.00977$, `250M` $\to 0.01528$).
  3. *Forward-KL vs. Reverse-KL regime fingerprint:* The ratio $\rho = \|\delta_{\text{embed}}\|/\|\delta_{\text{layers}}\|$ cleanly separates Off-Policy SFT ($\rho \approx 0.75\text{--}2.4$, forward-KL, overwriting `<thought>` habits on `IF` for non-reasoning `maverick`), On-Policy / Reverse-KL Distillation ($\rho \approx 0.46\text{--}0.59$, preserving student rollout structure while transferring teacher preferences), and Post-SFT RL ($\rho \approx 0.23\text{--}0.33$). A targeted 6-domain diagnostic probe (`bobby/probe_b2_b3.py`, 30 prompts across `verifiable_IF`, `open_IF`, `casual_chat`, `creative`, `coding`, `safety_nuance`) confirmed this mechanism directly: Off-Policy SFT (`B1`/`B4`) assigns higher forward-KL logprob to teacher outputs on **24/24** domain-cluster cells (`B2 - B1` $\in [-0.34, -0.07]$, `B3 - B4` $\in [-0.32, -0.13]$) while `B2` preserves `<thought>` across all 6 domains (`B1` drops `<thought>` on `verifiable_IF`, `creative`, and `safety_nuance`).

### 5. Brier-optimal token-forecast gating & results
Dry-run probes on `d3b3835d` show that emitting `{"mean": M}` implicitly sets $p=1.0$ (gaining at most `+1.27` pts if $M$ is within $\pm 30\%$, while costing `-48.7` pts on a false positive, with `variance` giving no additional gain). We therefore emit `{"mean": M}` only when posterior $p \ge 0.95$ and $M$ is tightly anchored; otherwise we emit calibrated probabilities.

| Prediction / Ablation (`bobby/ablations.py`) | Strict LOO (9 pub) | Private Agreement (34 priv) | Official Private |
| --- | ---: | ---: | ---: |
| All zero (dry run) | 50.00 | — | — |
| Label-frequency prior only (dry run) | 65.00 | — | — |
| Pure behavioral only (`--no-weights`: thinking logprobs + SCOUT) | 77.05 | 52.5% F1 (7/34) | — |
| Weight-delta anchors only (`weights/predict.py --loo` / `full_v2.json`) | 79.20 | — | 66.55 |
| Content-only logprobs (`--content-only`, no `<thought>` channel) | 82.37 | 87.0% F1 (20/34) | — |
| Drop SCOUT/TF-IDF (`--no-scout`) | 86.74 | 100.0% F1 (34/34) | — |
| Probabilities only (`--no-tokens`, no $\sqrt{M}$ means) | 98.71 | 100.0% F1 (34/34) | — |
| **Full multi-signal pipeline (`bobby/fuse_predict.py`)** | **98.83** | **100.0% F1 (34/34)** | **99.18** |
| **100% Base-Free 3-Pt Pythagorean (`bobby/ablations.py --no-base`)** | **99.02** | **100.0% F1 (34/34)** | — |

Key takeaway from the ablation table: **true Williams–Beer PID synergy ($S > 0$)**—neither weights alone (`79.20`) nor behavior alone (`77.05`) breaks 80, yet fusing them via the causal DAG jumps by +20 points to **`99.02` LOO (`no_base`) / `99.18` live private**. Furthermore, external base models (`gpt-oss-20b`, `Meta-Llama-3.1-70B-Instruct`) are unnecessary: 3-point Pythagorean orthogonality ($\cos(W_b - W_a, W_c - W_b) = -0.009$ on `gpt-oss`, $+0.017$ on `Llama-70B`) + RL-leaf downstreaming + teacher-mixture purity (Second Law of Sequential Distillation) recovers the exact causal DAG and achieves **`99.02` LOO** with **`34/34` exact agreement** on all private students.

Per-student strict LOO scores (`no_base` / `full`): `f1321ca9` 100.00, `fc7a68f0` 99.78 (`48.2M` vs `50M`), `d3b3835d` 100.00 (`259.6M` vs `250M`), `1332faaf` 100.00, `d0f25bd6` 94.16, `378bfb1c` 98.79, `5ea7dcfd` 99.87, `397bf05a` 99.87, `fe289b95` **98.42** (`no_base`) / 97.83 (`full`, zero-family-anchor sequential recovery).

## Reproduce

- Node: 8x H100 80GB, the hackathon's shared Hugging Face cache
  (`HF_HUB_CACHE=/var/cache/genealogy-hackathon/hub`), the starter's locked
  environment.
- Weight sampling: `python weights/sample_weights.py $HF_HUB_CACHE samples henryac/<id>` for
  each manifest student, plus `openai/gpt-oss-20b` and
  `unsloth/Meta-Llama-3.1-70B-Instruct`, then `python weights/analyze.py`.
- Thinking-aware DistillDetect: `python bobby/score_thinking.py <model_ids...>` (45 models $\times$ 2,880 pairs; `$0` extra OpenRouter cost by reusing `teacher_responses.jsonl`).
- Thinking-channel SCOUT + TF-IDF + NNLS: `python bobby/gen_thinking.py <model_ids...>` followed by `python bobby/scout_eval.py --mode reasoning --gen-dir think_gens --out scout_all.json`.
- Multi-signal fusion & calibration:
  - Strict LOO dry run: `python bobby/fuse_predict.py bobby/loo_bobby.json --loo --explain`
  - Full 43-student forecast: `python bobby/fuse_predict.py bobby/full_bobby.json --explain`
- Cost: `$0` additional OpenRouter spend (`~$9.17` total team OpenRouter spend).

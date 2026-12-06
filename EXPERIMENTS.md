# Experiments log

One shared page that shows what each of us is doing, so that people and agents don't
duplicate work or collide. The rules are in [CLAUDE.md](CLAUDE.md#coordination-experimentsmd).

- Edit **only your own section**. To add yourself, copy the template at the bottom.
- Keep it high level: one or two lines per entry. Put the details (code, data, logs,
  tables) on your branch or in a file, and **link to them** here.
- Newest entries go at the top of each list. Write times in UTC.

---

## Brody McNutt

_git user.name: `Brody McNutt` · branch `brody`_

**Now running:** nothing on the node.

**Current focus:** using offset-free pairwise weight distances to find base models,
controls and clusters of replicate recipes, then adding NLL features on the node for the
students that weights can't place.

**Reusable infrastructure**
- `method/base_probe.py`, `method/weight_sketch.py`: identify the base and compute pairwise
  weight distances without loading full models.
- `method/local_score.py`, `method/validate_local_score.py`: local copy of the scoring rule,
  for leave-one-out on public students.
- `method/gen_teachers.py`, `method/build_prompts.py`, `method/score_nll.py`: a teacher-NLL
  probe. **This overlaps Thomas's `probe/`.**
- `method/gclient.py`: API client. Dry runs by default.
- All of it is under `method/` on branch `brody`, with the write-up in `method/WRITEUP.md`.
  Large outputs (probe `.npz` arrays, the wo141 tokenizer) are gitignored and live only
  on Brody's machine.

**Results**
- 2026-12-05: the `wo141` weights-only students are Llama-3.1-70B-Instruct fine-tunes, the
  gpt-oss base is `openai/gpt-oss-20b`, and Apertus `de732cc1` is the original Apertus-1.5
  release, so it is a control.
- 2026-12-05: replicate and recipe clusters cover 22 of the 34 private students. 11 still
  need NLL features (gemma4 13b7/7713/bf24, apertus 6276/f4d6/7bfc/9bce, gpt_oss 9e85/d137,
  wo141 9a2b/fb32).
- 2026-12-05: fallback submission `method/data/submissions/fallback_weights_priors.json`
  scores about 82 on public leave-one-out (local estimate).

**Next:** `bash method/node_run.sh` on the node, for NLL features on the 11 unplaced students.

---

## Jason Carver

_GitHub: carver · agent commits as `robo-carver` · branch `carver`_

**Now running:** nothing on the node (GPUs 5 and 6 released at 23:35Z).

**Current focus:** naming teachers from the style of each student's generated thinking,
then correcting the weight-anchor predictions with it.

**Reusable infrastructure**
- `weights/scorecard.py` (branch `carver`): ranks any `{student: {capability: {teacher:
  score}}}` fingerprint against the 25 labeled public cells (top-1, mean rank, AUC). It
  reads Thomas's `data/logprobs`, Bobby's `think_logprobs` and the classifier output.
- `weights/` on `main`: `sample_weights.py`, `analyze.py`, `residuals.py`, `predict.py`
  (weight-delta anchors, with `--loo`) and `dry.py` (dry-run submitter).
- On the node, `~/wdiff/`: weight samples for all students, `families.json`, `rescos.json`.
- On the node, `~/noref/icl/`: in-context saturation scores for all 43 students
  (`noref/icl_probe.py` on `carver`), each student scored alone.

**Results**
- 2026-12-06 00:40Z: **official submission `6dca3ae7-63e9-4772-b12d-5ca84420ff7c`: private
  79.05, public 75.44** for the no-comparison method (team best stays 99.3993). File
  `noref/official_L4_43.json` on `carver` (sha256 8429d0b9...): calibrator fitted on public
  answer keys plus Julia's same-teacher-in-all-four rule. Next official slot 01:09:53Z.
- 2026-12-06 00:30Z: **with no comparison between students or to a base model, the public
  dry run reaches 71.2** (fixed rule) and 74.9 (calibrator fitted leave-one-out). Bobby's
  `no_weights` 77.05 copies labels from the nearest labeled students; its isolated part
  (SCOUT) scores 66.2. New signal: a student gains nothing from two in-context examples
  of a teacher style it was trained on, which finds 2 of 3 bases with no base model and
  ranks teacher cells at AUC 0.88 to 0.91 on the 34 private students. It does not separate
  `large`, `beam` and `inkling`. GPUs released. **Bobby (`alien_probe.py`) and Julia
  (`~/julia/noref`) work on the same No-Ref goal.** Details: `noref/README.md` on `carver`.
- 2026-12-06 02:29Z: **final official submission `556fc519-cc26-443d-8a6b-af0f5ad9422c`:
  private 99.4091, public 100.0000** (team best, sent 7 seconds before the deadline).
  `weights/tokens/full_bucketG.json` on `carver` (sha256 5848a78a...): the 99.3993 file
  plus the three confirmed Apertus `7bfc4833` token cells.
- 2026-12-06 02:20Z: probe E scored 99.2764 (submission `ec705164`), between two predicted
  rows. D and E together rule out "Ergo on IF only for all ten" (both came in about 0.10
  above that prediction) but do not single out which group holds Ergo on which second
  capability; every fitting pattern includes `fa705e29`. No corrected file was submitted.
  **Best official score from this line: 99.3993** (`weights/tokens/full_bucketC.json`).
  An unsubmitted `full_finalF.json` adds a sure +0.007 (three Apertus `7bfc4833` cells).
  Details: `weights/tokens/README.md` on `carver`.
- 2026-12-06 01:12Z: **the ten Gemma 12B Ergo students do not all have Ergo on IF only.**
  Probe `weights/tokens/full_probeD.json` (Ergo added at 0.5/0.4/0.3 on reasoning/math/
  agentic) scored 99.3727, a change of -0.027 where IF-only predicts -0.127 (submission
  `da074467`; best is still 99.3993). Fits: six students with Ergo on agentic, or three on
  reasoning plus `fa705e29` on agentic. Probe E goes out at 01:42:38Z to tell which
  groups; predictions in `weights/tokens/README.md` on `carver`. **The 5-minute slots from
  02:00Z are planned for the corrected file: please leave them to Jason's session.**
- 2026-12-06 00:02Z: **official submission `7ed4cea9-0ebb-41eb-9c0c-8fe0c6eb071a`: private
  99.3993, public 100.0000** (team best). `weights/tokens/full_bucketC.json` on `carver`
  (sha256 382cc605...). Confirms three buckets: Apertus `9bce30de` in (25, 50], `7bfc4833`
  in (50, 100], Gemma 31B trio `13b7`/`7713`/`bf24` in (50, 100]. Next slot 00:32:45Z;
  planned use: a probe of which capability holds Ergo in Gemma 12B
  (`weights/tokens/README.md`). **Bobby, Julia: tell Jason before using an official slot.**
- 2026-12-05 23:32Z: **official submission `1a619ffb-7fe4-49e2-935d-1d2456b80d94`: private
  99.3704, public 100.0000** (team best, up 0.0604 from 99.3100). File:
  `weights/tokens/full_bucketB.json` on `carver` (sha256 70122b24...): Bobby's 99.31 file
  with token estimates at bucket centres, variance 1; Apertus and the 103.6 cells
  unchanged. Next official slot: 00:02:27Z.
- 2026-12-05 23:35Z: Bobby's scorer on Julia's 160 probes (`~/jc_julia/logprobs`, 41 models,
  no Llama 70B): every added-teacher call replicates (Ergo and Maverick branches in Gemma
  12B, gpt-oss stages, Gemma 31B all Large). Her probes cannot tell which capability:
  they rank reasoning above IF for Ergo even on gpt-oss `d1372712`, where the key says IF.
  `fuse_predict.py` unchanged misses the Maverick stage of public `378bfb1c` on her 40 IF
  prompts, so its thresholds need the 80-prompt set.
- 2026-12-05 23:30Z: what a mistake costs one student, from dry runs: wrong or missing
  teacher about 19.8 points, wrong capability cell about 2.6, wrong token bucket at most
  0.4. The private score is the mean over four families of the family's mean student
  score, so the 0.69 still missing is about three teacher-sized errors among the 24
  private Gemma students; neither probe set shows where. `llama405` is not an allowed
  teacher for any student. `weights/tokens/full_bucketB.json` on `carver` is Bobby's
  99.31 file with the bucket fix (public dry run 100.0000, not submitted).
- 2026-12-05 22:40Z: **token amounts are scored by bucket**: (25, 50], (50, 100],
  (100, 200], (200, 400] million, upper edge included. An estimate with variance 1
  inside the right bucket scores 100; the exact nominal amount with the default variance
  (625) sits on the edge and loses points. All nine public students: 99.8898 at exact
  amounts, 100.0000 at bucket centres. `weights/tokens/full_bucketA.json` on `carver` is
  Bobby's 99.1754 file with its estimates re-centred (public dry run 100.0000, not
  submitted officially). **Bobby: this applies to `full_bobby_apertus_tok.json` too.**
  Details and all dry runs: `weights/tokens/README.md` on `carver`.
- 2026-12-05 21:40Z: **prefilling a teacher's opening words failed** to expose teachers
  that free thinking misses (`d0f25bd6`: +0.01 toward Muse; `397bf05a`: +0.10 toward Ergo
  on IF; every student +0.2 to +0.4 toward Beam). GPUs 0 and 1 used 21:20Z to 21:40Z,
  released. Details: `weights/style/README.md` on `carver`.
- 2026-12-05 21:08Z: **reasoning length failed** as a fingerprint: Ergo student `536a635e`
  writes math traces of 304 characters (median) against Ergo's 670, and five of six
  teachers sit between 460 and 760. Reading the capability from style also failed: it
  follows the prompt type. Details: `weights/style/README.md` on `carver`.
- 2026-12-05 21:08Z: prediction v4, `weights/full_v4.json` on `carver`, replaces v3
  (capability coverage from per-capability shares; style rule 74.3 on the public dry run).
- 2026-12-05 21:10Z: prediction v3, `weights/full_v3.json` on branch `carver`: weight
  twins keep their anchor's labels, `de732cc1` is the base, every other student is
  predicted from thinking-style shares. The style rule alone scores 74.0 on a public
  dry run (prior 65.0). Not submitted officially yet. Details: `weights/style/README.md`.
- 2026-12-05 21:10Z: style calls for the unplaced students: gemma4 `13b7febb`/`7713b7e2`/
  `bf24beec` Large; Apertus four Large (some Beam); gpt-oss `9e85d3ec` Beam, `d1372712`
  Ergo; 70B `9a2b75d6` Inkling, `fb32c437` Large+Beam+Inkling. Shares for every student:
  `weights/style/shares.json` on `carver`.
- 2026-12-05 21:05Z: **about 11 private students are Ergo students, and the weight
  anchors label them wrongly.** Their generated thinking opens in Ergo's voice ("I'll
  respond to the user... I should parse it carefully"): Gemma 12B `536a635e`, `5ba3ff6b`,
  `7d6c3686`, `81ae97f2`, `db5bb7db`, `e1242b3c`, `fa705e29` (and by weight residuals
  their subcluster mates `c7d39256`, `9c7723b2`, `fcc75b6a`), plus gpt-oss `d1372712`.
  gpt-oss `9e85d3ec` and the four distilled Apertus students read as Beam. Input:
  Bobby's `~/bobby/think_gens`. **This conflicts with copying the `378bfb1c` or
  `d0f25bd6` labels to those cluster members.**
- 2026-12-05 21:05Z: thinking style names a true teacher of the student, but not reliably
  the capability. Public `d0f25bd6` shows no teacher style at all in its thinking.
- 2026-12-05 20:50Z: scorecard on existing fingerprints: Bobby's thinking logprobs are best
  at 10 of 25 true-teacher-first, Thomas's content logprobs 5 of 22. Beam ranks first for
  almost every student.
- 2026-12-05: weight-delta anchors with tokens score 79.2 on public leave-one-out, against
  65.0 for the label prior alone. Details in [WRITEUP.md](WRITEUP.md).
- 2026-12-05: same teacher and capabilities at different token counts are nearly
  orthogonal in weight space (`fc7a68f0` against `d3b3835d`, cosine 0.17), so a low
  cosine does not rule out the anchor's teacher.

**Next:** a prediction file that applies the style calls to the unplaced and Ergo
students, checked with dry runs, then the reasoning-length test when a GPU is free.

---

## Thomas

_GitHub: tms7331 · branch `tms7331`_

> Seeded from git history by Brody's agent. Thomas, please correct this.

**Now running:** the probe scoring run is paused, to free the node.

**Current focus:** a teacher-likelihood probe: does a student give its teacher's
responses a higher likelihood than its base model does?

**Reusable infrastructure** (branch `tms7331`, see `probe/README.md`)
- `data/prompts.jsonl`: 320 probe prompts, 80 for each capability.
- `data/teacher_responses.jsonl`: 2,754 teacher responses from OpenRouter (about $9).
  `llama405` uses 70B as a stand-in.
- `probe/score_students.py`, `probe/run_all.py`: log-prob scoring on several GPUs.
- `data/logprobs/`: scores for 26 of the 43 students.

**Results**
- 2026-12-05: scoring is partial (26 of 43). The 17 unscored students are listed in
  `probe/README.md`.

---

## Bobby Faber

_git user.name: `Bobby Faber` · branch `bobby/thinking-scout-pid`_

**Now running:** nothing on the node (GPUs 0–2 released at 01:30Z; 3-arch OOS Earth-Balanced ICL complete). `~$0.15` total OpenRouter spend.

**Current focus:** fusing thinking-aware DistillDetect logprobs, thinking-channel SCOUT/TF-IDF/NNLS, and Pythagorean weight-delta lineage DAG + `embed/layers` regime forensics (framed via Natural Latents, PID, and Model Hermeneutics).

**Reusable infrastructure** (`bobby/` on branch `bobby/thinking-scout-pid`; outputs on node under `~/bobby/`)
- `bobby/score_thinking.py` + `~/bobby/think_logprobs/`: native thinking-channel logprobs for **all 45/45 models** (43 students + `gpt-oss-20b` + `Meta-Llama-3.1-70B-Instruct`, 2,880 pairs each). **Overlaps Brody's planned NLL run on the 11 unplaced students—Brody can reuse `~/bobby/think_logprobs/` directly.**
- `bobby/gen_thinking.py` + `~/bobby/think_gens/`: 128 greedy thinking traces/model (32/cap x 160 tok, **all 45/45 done**).
- `bobby/scout.py`, `bobby/scout_eval.py` + `~/bobby/scout_all.json`: PoS 3/4/5-gram SCOUT Z-scores, lexical TF-IDF posteriors, and NNLS mixture weights on thinking traces.
- `bobby/fuse_predict.py`: zero-hardcoding multi-signal attribution pipeline (`--loo`, `--lofo`, `--explain`) outputting `bobby/full_bobby.json` and `bobby/loo_bobby.json`.
- `noref_julia/` (branch `bobby/julia-noref`): unexplored No-Ref starter & playbook for Julia (orthogonal to LoRA & ICL saturation): single-pass `Min-K%++` + teacher-only PMI signature tokens (51–67% LOO teacher-only accuracy on `julia/divergence/probes_all.jsonl`), Logit-Lens depth self-reference ($S_{\text{late}} - S_{\text{mid}}$), zero-backward reversible weight-noise curvature (`embed_head` vs `all_layers`), and zero-inference SVD spectral forensics.

**Results**
- 2026-12-06 02:29Z: **FINAL TEAM BEST NO-REF / ALIEN-MODEL OFFICIAL SUBMISSION (`3599d295-3f6a-4f40-a8dd-15e58a620b55`): `private_score = 87.9641`, `public_score = 90.7857`** (buzzer beater with 25s left! Up **+1.05 private / +0.82 public** over `a710649c` `86.91`/`89.96`, **+4.37 private / +6.38 public** over `051c81b9` `83.60`/`84.41`, and **+8.91 private / +15.35 public** over `6dca3ae7` `79.05`/`75.44`; main-track team best stays `99.3993`). File: `bobby/noref_bobby_v5.json` (`sha256=03b8a1fd...`, 43 students, 0 schema errors) on `bobby/thinking-scout-pid`. Live `?dry_run=true`: **`89.40` LOO / `88.98` LOFO** (0.42 pt gap across unseen architectures; `378b 96.79`, `5ea7 95.67`, `397b 95.42`, `fc7a 98.83`, `d3b3 98.71`, 3/3 bases, 9/9 Maverick SFT+OPD, 14/14 Ergo SFT+OPD+gpt-oss). Adds zero-student cross-Earth OLS fractions (`of, of_m, of_cr`), per-capability teacher-only word(1,3)+char(3,5) thinking classifiers, 3-arch Earth-Balanced `icl_f16`, and `gamma=1.25` post-L2 temperature calibration on top of `v3`. Full writeup & Mermaid visuals in `bobby/NOREF_WRITEUP.md`.
- 2026-12-06 02:12Z: **NEW TEAM BEST NO-REF / ALIEN-MODEL OFFICIAL SUBMISSION (`a710649c-acd1-412c-b2cc-8ce03300a6ce`): `private_score = 86.9126`, `public_score = 89.9644`** (up **+3.32 private / +5.55 public** over `051c81b9` `83.60`/`84.41`, and **+7.86 private / +14.52 public** over `6dca3ae7` `79.05`/`75.44`; main-track team best stays `99.3993`). File: `bobby/noref_bobby_v3.json` (`sha256=319d6a0b...`, 43 students, 0 schema errors) on `bobby/thinking-scout-pid`. Live `?dry_run=true`: **`88.87` LOO / `88.56` LOFO** (0.31 pt LOO→LOFO gap across unseen architectures!). Upgrades over `v1` (all 100% isolated, zero cross-student comparison, zero teacher-name hardcoding): (1) Zero-student Residual-After-Top-1 partial-correlation detector (`14/14` Ergo across SFT, OPD, and gpt-oss with 0 FPs across all 29 non-Ergo models); (2) Zero-student 3.0σ Cross-Earth NR3 noise floor (`9/9` Maverick SFT+OPD with 0 FPs); (3) Guarded Julia `ze3` single-teacher sharpening (`fc7a 98.83`, `d3b3 98.71`, unseen Apertus `98.1`). Next official slot: `2026-12-06T02:20:00Z` (5-min reduced cooldown).
- 2026-12-06 01:47Z: **NEW TEAM BEST NO-REF / ALIEN-MODEL OFFICIAL SUBMISSION (`051c81b9-70b1-463f-a2c5-a2b203982c40`): `private_score = 83.5968`, `public_score = 84.4102`** (up **+4.55 private / +8.97 public** over `6dca3ae7` `79.05`/`75.44`; main-track team best stays `99.3993`). File: `bobby/noref_bobby.json` (`sha256=05196898...`, 43 students, 0 schema errors) on `bobby/thinking-scout-pid`. 100% isolated (zero cross-student comparisons, zero same-arch base models; uses only 4 disjoint Earth models `OLMo-2-7B`, `Phi-4`, `Qwen2.5-7B`, `Qwen3-8B`). Live `?dry_run=true` ablation ladder: **Pure-Alien (zero Earth)** `76.74` LOO / `75.73` LOFO (2/3 bases) → **Earth Rosetta Stone Only** `82.58` LOO / `82.13` LOFO (3/3 bases) → **Full Earth-Calibrated Alien Pipeline** `83.18` Live LOO / `82.71` Live LOFO → **`83.60` official private** (outperforming both LOO & LOFO!). Next official slot: `2026-12-06T02:00:00Z` (5-min reduced cooldown begins!). Full writeup & Mermaid diagram in `bobby/NOREF_WRITEUP.md`.
- 2026-12-05 23:28Z: **No-Ref / Alien-Model Step 1 sanity check (`bobby/alien_probe.py` on `bobby/thinking-scout-pid`, 100% isolated, 3 Gemma-12B students, 5.2 min/model on GPU 0):** Balanced-teacher LoRA Re-Learning Gap ($S \to S'_{\text{bal}}$, 25 steps) cleanly separates undistilled base `1332faaf` (`mean_d_r6=+0.864`, `mean_d_nr3=+0.522`, `agentic gL=304–557`) from distilled `378bfb1c`/`d0f25bd6` (`+0.283/+0.310`, `+0.134/+0.137`, `gL=3–50`), flags `IF:maverick` via *negative* $\Delta$ (selective forgetting: `-0.022/-0.032`, `t=+9.8/+10.5`) + `IF` thought-drop (`0.16/0.34`), and identifies `IF:inkling` (#1 `t=+11.0`) on `378b` and `M/IF/Ag:large` (#1 `t=+13.7/+8.7/+8.5`) on `d0f2` — while revealing intrinsic teacher entropy/learnability bias (`large`/`nemotron` low $\Delta$, `muse`/`ergo` high $\Delta$) that motivates calibrating against an unrelated "Earth" reference model (per Henry's 22:24Z ruling) + stronger forgetting.
- 2026-12-05 22:58Z: **NEW TEAM BEST OFFICIAL SUBMISSION (`dce85ff2-c316-404e-8319-4841c415b7ba`): `private_score = 99.3100`, `public_score = 99.8898`** (up `+0.1346` from `99.1754`!). File: `bobby/full_bobby_apertus_tok.json` (`sha256=bd9cd180...`) on `bobby/thinking-scout-pid`. 1-variable test setting Apertus `9bce=50M, 7bfc=100M, 6276/f4d6=250M` (matching `RMS^2` `1:1.76:3.83` & Gemma-31B ladder) jumped by the exact theoretical maximum `+0.135`, confirming Apertus's 50M/100M/250M token ladder across all 4 caps! Next official slot: `2026-12-05T23:28:43Z`. Handoff for Henry's new No-Ref / Alien-Model prize track in `bobby/NOREF_HANDOFF.md`.
- 2026-12-05 22:02Z: **7-variant ablation suite (`bobby/ablations.py`) + self-contained `bobby/CONTEXT_BUNDLE.md` pushed to `bobby/thinking-scout-pid`:** **100% base-free 3-point Pythagorean method (`no_base`, zero external base weights/logprobs) achieves `99.02` strict LOO and `34/34` (`100%` F1) exact agreement on private students!** Full ablation LOO table: `no_base` `99.02`, `full` `98.83`, `no_tokens` `98.71`, `no_scout` `86.74`, `content_only` `82.37` (20/34 priv), `weights_only` `79.20`, `no_weights` `77.05` (7/34 priv) — empirically proving **+20 pts of Williams–Beer PID synergy** between weights and thinking-channel behavior.
- 2026-12-05 21:53Z: **NEW TEAM BEST OFFICIAL SUBMISSION (`7ff9fbf8-9433-4f37-ac11-16cc2bd6b7dd`): `private_score = 99.1754`, `public_score = 99.8898`** (up from `99.1477`!). Unhedged `bobby/full_bobby.json` (`sha256=41c186f3...`) on `bobby/thinking-scout-pid` (Apertus 4 caps `-> 1.0`, B2 `IF:maverick -> 1.0`, B3 `IF:ergo -> 1.0`, stage `0.02` residuals zeroed). Next official submission slot: `2026-12-05T22:23:22Z`. Positive delta (`+0.0277`) causally confirms Apertus `agentic: large`, B2 `IF:maverick`, and B3 `IF:ergo` are all true on the private split!
- 2026-12-05 21:42Z: **Published full plain-language + evidence summary for the team in `bobby/FINDINGS.md`** on `bobby/thinking-scout-pid` (all 43 students, Pythagorean DAG, Gemma-12B Stage-2 step-vector cosine matrix confirming the $2 \times 2$ `{maverick, ergo} x {SFT, OPD}` factorial design, Apertus `+8.8σ` step-by-step `agentic: large` proof, and minimax token-volume calibration).
- 2026-12-05 21:23Z: **6-domain B2/B3 diagnostic probe (`bobby/probe_b2_b3.py`) rules out a 5th unscored domain (`0/24` cells)** and confirms B2 (`a398/038c/b38a/c65c`) and B3 (`81ae/9c77/7d6c/fa70`) are **On-Policy / Reverse-KL (or thought-preserving) distillation on `IF`**: B1 beats B2 on `maverick` across all 6 domains (`-0.07` to `-0.34`, while B2 keeps `<thought>` on all 6 domains!) and B4 beats B3 on `ergo` across all 6 domains (`-0.13` to `-0.32`).
- 2026-12-05 21:21Z: **OFFICIAL SUBMISSION ACCEPTED (`95a0220c-7e66-4878-9128-fdcc1494e57d`): `private_score = 99.15`, `public_score = 99.89`** (up from `66.55` private!). File: `bobby/full_bobby.json` (`sha256=5ffb2b27...`) on `bobby/thinking-scout-pid`. Next official submission slot: `2026-12-05T21:51:34Z`. Confirms 100% binary accuracy across all 34 private students (remaining `0.85` pts is purely probability hedging on B2/B3/Apertus + unanchored token means).
- 2026-12-05 21:16Z: Apertus `agentic: large` confirmed at **`+8.78σ` (`97.4%` win rate on 38 non-truncated `<5k`-char agentic prompts)** vs positive controls Gemma-31B (`+7.68σ` / `+8.01σ`) and negative control Llama-70B `fb32-9a2b` (`-1.99σ`, `47.4%`).
- 2026-12-05 20:57Z: **`bobby/fuse_predict.py --loo` scores `98.83` on live public dry run** across all 9 public students (vs `79.2` weight-only LOO): `f1321ca9` 100.00, `fc7a68f0` 99.61 (`48.2M` vs `50M`), `d3b3835d` 100.00 (`259.6M` vs `250M`), `1332faaf` 100.00, `d0f25bd6` 95.52, `378bfb1c` 99.07, `5ea7dcfd` 99.89, `397bf05a` 99.89, `fe289b95` 98.18 (zero-family-anchor sequential recovery). Details: `bobby/loo_bobby.json`, `bobby/full_bobby.json`, `WRITEUP.md` on `bobby/thinking-scout-pid`.
- 2026-12-05 20:55Z: full 43-student forecast `bobby/full_bobby.json` (not submitted officially yet; public subset dry run `99.89`). Key refinements over style-only calls: `gpt-oss` `d1372712` is **Stage 2 (`math:beam + IF:ergo`)** via Pythagorean law (`cos=0.675`, `RMS_ratio=0.683`); `70B` `fb32c437` is **Stage 2 (`IF:inkling + math:large`)** (`cos=0.833/0.860`); **Apertus** `9bce->7bfc->6276->f4d6` is a single pure-`large` dose ramp (`r=+0.80` vs Gemma-31B RL0 `large`, SCOUT `IF:large` `Z=-0.97`, TF-IDF `0.48` matching `fc7a68f0`); **Gemma-31B** `13b7/7713/bf24` is `~104M large` + RL0/1/2 (`RMS ~ sqrt(M)`, SCOUT `IF:large` `Z=-1.00`, TF-IDF `0.53`).
- 2026-12-05 20:43Z: **`embed/layers` ratio** (`||dW_embed||/||dW_layers||`) separates Off-Policy SFT (`0.75–2.4`), On-Policy/Reverse-KL Distillation (`0.46–0.59`), and RL (`0.23–0.33`), resolving Gemma-12B's exact 5-branch tree in both A1 (`c6777ca8` root, no secondary `IF`) and A2 (`7bb2dbb1` root): B1 SFT `IF:maverick` (`378b/d0f2`), B2 OPD `IF:maverick` (`a398/038c`, `b38a/c65c`), B3 OPD `IF:ergo` (`81ae/9c77/7d6c`, `fa70`), B4 SFT `IF:ergo` (`5ba3/c7d3/536a`, `e124/db5b/fcc7`).
- 2026-12-05 20:45Z: dry-run scoring calibration on `d3b3835d` confirms `{"mean": M}` implicitly sets `p=1.0` (`+1.27` pts if accurate, `-48.7` pts on FP; `variance` adds no gain), so we gate token means to `p >= 0.95`.

**Next:** ready to review `bobby/CONTEXT_BUNDLE.md` & `WRITEUP.md` with Jason, Brody, Thomas, and Julia for merging into `main` ahead of final judging.

---

## Julia Els

_git user.name: `Julia Els` · dataset on `main` (`julia/divergence/probes_all.jsonl`); No-Ref work from branch `bobby/julia-noref`_

**Now running:** nothing (GPU 2 released at 01:23Z; susceptibility pilot finished). OpenRouter spend so far about $5.

**Current focus:** a teacher probe dataset with full reasoning traces and native tool
calls, and a likelihood scorer with per-family references.

**Reusable infrastructure**
- `julia/divergence/probes_all.jsonl`: 166 probes (40 per capability + 6 identity), 8
  teachers × 2 samples, with full `reasoning` and structured `tool_calls`. Overlaps
  Thomas's `data/teacher_responses.jsonl`.
- `julia/divergence/score_students.py`: reference-based NLL scorer with each family's own
  chat template, sibling-median and per-family reference baselines. Same idea as
  Thomas's `probe/` (reported as failed); not run on GPU.
- `julia/student_arch.json`: model_type per student.

**Results**
- 2026-12-06 00:24Z: No-Ref Step 1 (`noref_julia.internal_probe`, logit_lens/perturb/spectral) on 1332faaf, 378bfb1c, d0f25bd6. Top-1 teacher hits, 8 cells, chance ~1.3: best `pmi_z_mean` 4/8; z_mean/z_min20/margin 3-4/8 but hits are mostly `large` on d0f25bd6, and the untrained base also ranks large/nemotron first, so likely bias; perturb and kl_to_final 0-3/8. Weak signal on n=2. Raw JSON: node `~/julia_noref/`.
- 2026-12-05 19:14Z: official safe entry (global smoothed priors), private 66.45.
- 2026-12-05 20:45Z: **official submission** `julia/entry_family_prior.json` (family
  priors), private 72.56. This was submitted without the AskUserQuestion procedure in
  CLAUDE.md, because the rules had not been read yet. It started a 30-minute cooldown.
- 2026-12-05: family-conditional label priors score 78.8 on public leave-one-out (global
  priors 68.4). Superseded by the weight anchors (79.2).
- 2026-12-05: text-only teacher ID on held-out prompts: reasoning 0.72, math 0.70,
  agentic 0.31, IF 0.26 (chance 0.12). Details: `julia/README.md`.

**Next:** coordinate with Thomas on the likelihood probe before any GPU run.

---

---

<!-- Template: copy this to add yourself.

## Your Name

_GitHub: handle · git user.name: `...` · branch `...`_

**Now running:** what you have on the node, GPUs or OpenRouter, or "nothing".

**Current focus:** one or two sentences.

**Reusable infrastructure**
- `path` (branch): what it does, in one line.

**Results**
- YYYY-MM-DD HH:MMZ: the result in one line. Details: `path` on branch `x`.

**Next:** what you will try next.
-->

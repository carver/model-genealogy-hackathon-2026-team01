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

**Now running:** GPUs 0 and 1 on the node until about 21:30Z (`~/wdiff/gen_long.py`,
uncapped thinking generation for the reasoning-length test).

**Current focus:** naming teachers from the style of each student's generated thinking,
then correcting the weight-anchor predictions with it.

**Reusable infrastructure**
- `weights/scorecard.py` (branch `carver`): ranks any `{student: {capability: {teacher:
  score}}}` fingerprint against the 25 labeled public cells (top-1, mean rank, AUC). It
  reads Thomas's `data/logprobs`, Bobby's `think_logprobs` and the classifier output.
- `weights/` on `main`: `sample_weights.py`, `analyze.py`, `residuals.py`, `predict.py`
  (weight-delta anchors, with `--loo`) and `dry.py` (dry-run submitter).
- On the node, `~/wdiff/`: weight samples for all students, `families.json`, `rescos.json`.

**Results**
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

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

_GitHub: carver · agent commits as `robo-carver`_

> Seeded from git history by Brody's agent. Jason, please correct this.

**Now running:** unknown.

**Current focus:** inferring teachers from weight-delta fingerprints.

**Reusable infrastructure**
- `weights/` on `main`: `sample_weights.py` (fixed-position tensor sampling that also works
  on the weights-only 70B checkpoints), `analyze.py` (deltas per family against the base),
  `residuals.py` (residuals after removing each cluster's direction) and `predict.py`
  (anchor-based predictions, with `--loo`).
- `weights/dry.py`: dry-run submitter.

**Results** (details in [WRITEUP.md](WRITEUP.md))
- 2026-12-05: weight-delta anchors with tokens score 79.2 on public leave-one-out, against
  65.0 for the label prior alone.
- 2026-12-05: the 21 distilled students of the 12B Gemma family form two clusters, around
  `378bfb1c` and `d0f25bd6`, with subclusters inside them.
- 2026-12-05: the teacher-likelihood probe failed. A shared shift toward short responses
  dominates it, and the true teacher ranked first in only 1 of 16 checks.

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

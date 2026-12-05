# Team and method

Team: US Logit Guard (members: _to be filled in_)

We combine three signals, from cheapest to most expensive. Each one feeds a forecaster that
is calibrated on the public students and tuned to the evaluator's scoring rule.

1. **Scoring-rule analysis** (`method/local_score.py`). We used 57 dry runs on public students
   to reverse-engineer the evaluator. The local scorer reproduces the server to within 0.021
   points on every probe we tried (`method/validate_local_score.py`). How the score is built:
   - Each student's loss is a Brier-type sum: 0.5/9 per teacher item, plus 0.3/36 per
     (capability, teacher) cell, plus a small token-amount term.
   - The teacher item is scored on the maximum of that teacher's cell forecasts.
   - Students are weighted by 1/(number of students of the same base family; both Gemma
     variants count as one family).
   - Split score = 100 − 50 · Σ w·L / Σ w·L(all-zero), so all-zero scores 50.
   - Consequences: calibrated probabilities are optimal, and `assemble()` in
     `method/analyze.py` picks the cell values that minimise expected loss given the
     max-coupling. Controls must be predicted as all-zero. The small families (wo141,
     apertus, gpt_oss) carry as much private weight as all 24 Gemma students together.

2. **Weight-space genealogy** (`method/base_probe.py`, needs no GPU and no download).
   - With HTTP range requests we read 16k values from each of 12 weight matrices (three
     depths; attention and MLP) of every student and of public candidate base checkpoints.
     That is about 30 KB per tensor; the full checkpoints are never fetched.
   - Relative L2 distance identifies each base. Pairwise student distances, divided by
     the size of the fine-tuning delta, are offset-free and reveal which students share a
     training run config.
   - Findings:
     - **wo141** (weights-only, 723 one-tensor shards, standard Llama names, vocab 128256,
       hidden 8192, 80 layers) is a fine-tune of **Llama-3.1-70B-Instruct**. It sits 0.55–0.81%
       from it, against ≥ 3.9% from Llama-3.1-70B base, Llama-3.3-70B-Instruct and the
       Llama-3-70B Instruct / R1-Distill candidates checked in an earlier probe pass.
     - **gpt_oss** students are fine-tunes of `openai/gpt-oss-20b` (0.015–0.041% on
       attention weights).
     - **apertus**: the private `de732cc1` is the original multimodal Apertus-1.5 release.
       It has 924 tensors including the vision and audio tokenizers, and the other four
       apertus students are 0.2–0.46% away from it. It is a control, matching both public
       controls (`1332faaf`, `f1321ca9`), which are base checkpoints in their original
       multimodal packaging.
     - **Replicates.** Students closer than 1.6× the family's tightest pair (relative to
       delta size) are replicates of one config. The public duplicates `397bf05a`/`5ea7dcfd`
       (identical labels and amounts) are such a pair, and private `4664657d` is the third
       member of that set. `379dbc2a` and `f1a05bbd` replicate public `d3b3835d`.
     - **Recipes.** In gemma4_unified, the 19 private students split into two recipe
       clusters around public `378bfb1c` and `d0f25bd6` (pairwise distance ratio ≤ 0.38 inside a
       cluster; the two public students are 1.26 apart). Same-labels-different-amounts students
       are *not* close: `fc7a68f0` (50M per cell) vs `d3b3835d` (250M per cell) has ratio 1.43.
     - Unlabelled replicate sets: gemma4 `13b7febb`/`7713b7e2`/`bf24beec` and apertus
       `62760775`/`f4d6b90b`.
   - The forecaster uses these as follows:
     - A replicate of a labelled student inherits its labels (0.97 / 0.01).
     - A recipe-mate inherits them with hedging: the neighbour's main cells get 0.93. Its
       low-token cells (< 0.6 × its largest amount, e.g. the 100M maverick-IF cell of
       both public gemma4_unified students) get 0.6. The other teachers of that capability
       get 0.04.
     - Unlabelled replicates share one forecast.

3. **Behavioural membership signal** (`method/score_nll.py`, GPU node).
   - Prompts: 192, 48 per capability, sampled from public benchmarks (`method/build_prompts.py`).
   - Responses from every teacher via OpenRouter (`method/gen_teachers.py`).
   - Every student and its base score the teacher responses inside the student's own chat
     template. For student s, capability c and teacher t, the feature is the drop in
     per-token NLL of t's c-responses relative to the base, centred across teachers (median)
     and scaled by a pooled robust spread. Distillation from t makes t's style relatively
     more likely.
   - Two ridge-logistic models use the public-frequency prior logit as an offset: one per
     cell (features z, zbar) and one per teacher (zbar, zmax). They are fitted on the public
     students and evaluated leave-one-student-out with the local scorer.
   - For recipe-level neighbours, the NLL slopes refine the inherited forecast, mainly to
     settle the uncertain low-token cell.
   - `probe_identity.py` (multiple-choice and free-form "who are you" probes) is kept as an
     exploratory signal.

Priors are smoothed public frequencies per (capability, teacher) and per teacher, with
pseudo-count 2. The three teachers added to the roster late (`large3`, `llama405`,
`nemotron`) are used by no public student and get fixed small priors (0.01 per cell, 0.03
per teacher).

## Reproduce

- Code commit and exact command: the starter at `0b02dec` plus `method/` (commit to be
  tagged at submission). Local, no GPU:
  `python method/base_probe.py` then `python method/analyze.py`. Node: `bash method/node_run.sh`.
  Submissions are written to `method/data/submissions/`.
- Model IDs and commit revisions: student revisions are pinned in `method/data/students.json`,
  taken from `src/genealogy/models.py` at `0b02dec`. Bases: `openai/gpt-oss-20b` (main),
  `unsloth/Meta-Llama-3.1-70B-Instruct` (main; ungated mirror of Meta's weights), and the
  controls `1332faaf`, `f1321ca9`, `de732cc1`. Teacher API models are listed in
  `method/gen_teachers.py`. `llama405` uses Llama-3.1-70B-Instruct as a stand-in because 405B
  is no longer served. That stand-in is the wo141 base itself, so its feature is dropped for
  wo141.
- Probe data, transformations, and any other data or APIs used: prompts from ARC-Challenge,
  MMLU-Pro, CommonsenseQA, MuSR, GSM8K, MATH-500, AQuA-RAT, IFEval, Hermes function-calling,
  HumanEval and MBPP (via the HF datasets-server API, `method/data/prompts.jsonl`). Teacher
  responses are in `method/data/teacher_responses/` (temperature 0.7, seed 0, max 4096
  tokens). The HF Hub API was used for range reads of safetensors headers and weight slices.
  Public answer keys are used only for priors and calibration, always leave-one-out when
  evaluating.
- Random seeds (if applicable): prompt sampling uses fixed seeds in `build_prompts.py`, and
  generation uses seed 0. The weight-sample coordinates are deterministic (leading elements
  of each tensor).
- Hardware, runtime, and approximate cost: weight probing took ~10 min on a laptop, mostly
  HTTP range-read time. Teacher generation so far is $1.41 of OpenRouter credit for 661
  responses (beam, inkling and large complete; muse 87/192). The remaining teachers are
  paused pending team coordination. Node runtime: _pending_.

## Results and limitations

Public leave-one-student-out with the validated local scorer:

| Forecaster | Public LOO |
| --- | --- |
| all-zero | 50.0 |
| smoothed priors + structural controls | 72.8 (server dry run: 72.79) |
| + weight-space neighbours | 82.1 |
| + NLL features (synthetic signal test only, pending node) | 85.7–88.6 |

- Coverage: weight-space inheritance gives labelled neighbours to 22 of the 34 private
  students (19 gemma4_unified, 2 gemma4, 1 gpt_oss), and `de732cc1` is a control.
  The other 11 private students need the behavioural signal: one gemma4 triple, three apertus
  configs, two gpt_oss students and two wo141 students. Most of them are in the small,
  heavily weighted families.
- Overlap and leakage: public answer keys set the priors and the logistic coefficients.
  Every reported number is leave-one-public-student-out. The replicate rule is validated by
  only one labelled pair (`397bf05a`/`5ea7dcfd`). The recipe rule cannot be validated on
  public data, because no public pair shares a recipe without being a replicate; that is why
  its low-token cells are hedged.
- The NLL signal uses our prompts, not the organisers' distillation prompts, so it detects
  transferred style rather than memorised data.
- Seven non-control public students, two of them duplicates, is a tiny calibration set,
  and there is no public example at all for `large3`, `llama405` or `nemotron`.
- Things that did not work or were dropped:
  - Weight-delta cosine relative to the base. It is inflated by components shared across a
    family (gemma4_unified students all show cos ≥ 0.95), so we use offset-free pairwise
    distances instead.
  - The LICENSE files. They are identical across all families.

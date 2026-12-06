# Thinking-style fingerprint

Exploratory scripts, written during the hackathon and not reviewed.

A student distilled on a teacher's reasoning traces thinks in that teacher's voice.
`think_shares.py` trains a character n-gram classifier on the teachers' reasoning
traces (Thomas's `teacher_responses.jsonl`), with each family's base model as an extra
class, and applies it to each student's generated thinking (Bobby's `think_gens`, 128
prompts, 160 tokens). `shares.json` holds the mean class probability per student, over
all prompts and per capability.

`build_v3.py` writes `../full_v3.json`: public students get their answer keys, weight
twins of a public student keep its labels (`../full_v2.json`), `de732cc1` is the Apertus
base, and every other student is predicted from its style shares.

- Style rule alone on the 9 public students: 74.0 on a server dry run
  (`public_style_dryrun.json`), against 65.0 for the label prior.
- A share of 0.3 or more named a true teacher of the student in all 6 labeled cases. It
  does not say which capability, and teachers whose data carried no reasoning traces
  stay invisible (public `d0f25bd6` shows only the base's style).

`../full_v4.json` is the same build with capability coverage read from the per-capability
shares (0.75 where the teacher's share on that capability's prompts is 0.3 or more, 0.4
below). Its style rule scores 74.3 on the public dry run.

## What failed

- Reasoning length. `gen_long.py` generates thinking until the channel closes and
  `lengths.py` compares it with each teacher's traces on the same prompts. Ergo student
  `536a635e` has a median math trace of 304 characters against Ergo's 670, nearest to
  Beam. Five of six teachers sit between 460 and 760 characters on math, so length
  separates only Muse. Reasoning prompts mostly hit the 900-token cap.
- Prefilling a teacher's opener. `gen_prefill.py` opens the student's thinking with the
  first 8 words of each teacher's trace and `prefill_score.py` classifies what the student
  writes next, minus the base. It does not expose teachers that free thinking misses:
  public `d0f25bd6` (Muse, Large) moves +0.01 toward Muse and +0.11 toward Large, and
  `397bf05a` (Ergo on IF) moves +0.10 toward Ergo on IF prompts. Every student moves
  +0.2 to +0.4 toward Beam, true or not. Scoring the rest of a teacher's trace after
  its first 64 tokens (Bobby's logprobs) gives 7 of 25 on the scorecard, against 10 of
  25 for the first 64 tokens.
- Reading the capability from style. `joint.py` classifies thinking into (teacher,
  capability) classes. The capability it reports follows the prompt's type, not the
  student's training data.

Run from a folder holding `think_gens/`, `teacher_responses.jsonl` and `families.json`:
`python think_shares.py DATA` then `python build_v3.py DATA REPO OUT.json`.
`build_v3.py --public-style` needs Brody's `method/local_score.py` in `brody_method/`.

## Stored outputs and earlier variants

`data/` holds what the failed tests above produced, so they can be re-read without a GPU:
`think_long/` (uncapped thinking for 6 students, from `gen_long.py`), `think_prefill/`
(continuations for 8 models, from `gen_prefill.py`), `len.json`, `joint.json` (the output
of `joint.py`) and `combo_loo.json` (the output of `scratch/combine.py`).
`lengths.py`, `joint.py` and `prefill_score.py` also need Thomas's
`teacher_responses.jsonl`, Bobby's `think_gens/` and `families.json` beside them.

`scratch/` holds scripts that were run during the hackathon and never committed, as they
were: `think_style.py` and `think_style2.py` (earlier versions of `think_shares.py`),
`capassign.py` (reads a capability from the shares) and `combine.py` (a calibrator over
log-probability shifts, fitted leaving one student out).
No result from `capassign.py` or `combine.py` was recorded.

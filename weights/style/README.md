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

`gen_long.py` generates thinking until the channel closes, for the reasoning-length test.

Run from a folder holding `think_gens/`, `teacher_responses.jsonl` and `families.json`:
`python think_shares.py DATA` then `python build_v3.py DATA REPO OUT.json`.
`build_v3.py --public-style` needs Brody's `method/local_score.py` in `brody_method/`.

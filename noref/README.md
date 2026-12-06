# Predicting teachers from one student alone

Exploratory scripts, written during the hackathon and not reviewed.

Question: how far does attribution get when each student is treated in isolation, with no
comparison to another student or to a base model (the No-Ref rules in
`bobby/NOREF_HANDOFF.md` on `bobby/thinking-scout-pid`)?

## Results

Public score from server dry runs on the nine public students. Private columns compare
against Bobby's official 99.31 file, thresholded, as reference labels.

| Method | Compares students? | Public | Private top-1 teacher | Private cell AUC |
|---|---|---|---|---|
| All-zero file | no | 50.0 | | |
| Bobby's SCOUT TF-IDF posterior alone | no | 66.2 | | |
| Zero-shot logprob features, fitted leave-one-out | labels only | 66.7 | | |
| **Z**: saturation probe, fixed rule | no | **71.2** | 82/121 | 0.884 |
| **L**: same features, calibrator fitted leave-one-out | labels only | **74.9** | 94/121 | 0.906 |
| Bobby's `no_weights` ablation | yes (copies labels from the nearest labeled students) | 77.0 | | |
| Perfect teacher per student, capability unknown | oracle | 82.2 | | |
| Perfect teacher and capability, no token amounts | oracle | 99.7 | | |
| Bobby's full method | yes | 98.8 | | |

- Bobby's `no_weights` ablation is not isolated: `solve_no_weights` in `bobby/ablations.py`
  takes its base threshold and its labels from the other public students. Its isolated
  part, the SCOUT posterior, scores 66.2.
- Always answering `large` gets 75 of 136 single-teacher capabilities right on the 40
  distilled students. Bobby's zero-shot thinking logprob gets 92, mostly from the same
  prior: muse 0 of 10, inkling 2 of 19.
- Z and L score about 90 on the single-teacher Gemma-31B students and 50 to 57 on the two
  multi-teacher Gemma-12B public students, where an all-zero file scores 46.6.
- Student answers carry no teacher signal: n-gram overlap with each teacher's answer on
  the same prompt has cell AUC 0.53 to 0.58, and Thomas's teacher-only classifier 0.62.

## Official submission

`official_L4_43.json` (SHA-256 8429d0b9...) is variant L with `llama405` removed, since
the manifest offers it for no student, and Julia's rule from `julia/noref/` on `main`: a
teacher that ranks first in all four capabilities gets 1.0 in each. Submitted officially
on 2026-12-06 at 00:39:53Z as `6dca3ae7-63e9-4772-b12d-5ca84420ff7c`: **private 79.05,
public 75.44**. The local estimate for private was 81.4.

## The saturation probe

`icl_probe.py` scores teacher T's response to a prompt twice: zero-shot, and after two
in-context examples of T answering other prompts of the same capability. The gain is the
student's own reference: a student already trained on T-style thinking learns nothing
from the examples.

- Base detection without a base model: the mean gain over reasoning teachers is 0.26 and
  0.37 nats per token for the two Gemma bases, 0.11 for the Apertus base `de732cc1`, and
  at most 0.09 for all 40 distilled students. The fixed cut of 0.15 misses `de732cc1`.
- Low gain ranks the true (capability, teacher) cells: on the first four distilled
  students, AUC 0.81 against 0.68 for the zero-shot logprob.
- The gain is near zero for `large`, `beam` and `inkling` alike in most distilled students,
  so it separates those three poorly.
- A third condition, examples from a different teacher (`ctrl`), added nothing and was
  dropped for 22 students.

Isolation check: rerunning Z for `378bfb1c`, `9c7723b2`, `de732cc1` and `fe289b95` in a
folder holding only that student's three files gives the same prediction as the full run.

## Files

- `icl_probe.py`: runs on the node, one student per load; writes `~/noref/icl/ID.jsonl`.
- `isolated.py`: features, variants Z and L, the summary above, and `--dry`.
- `pred_Z.json`, `pred_L.json`: predictions for all 43 students. Not submission files:
  no token amounts.
- `dry_Z_public.json`, `dry_L_public_loo.json`: the public-only files behind the dry runs.
- `WRITEUP.md`: the method explained from the beginning.
- `make_official.py`, with Julia's `make_entry_Z4.py` (copied from `julia/noref/` on
  `main`): build `official_L4_43.json` from `pred_L.json`. `official_L4_response.json`
  is the server's reply.
- `score_thinking.py`: Bobby's scorer, copied from `bobby/thinking-scout-pid`.
  `icl_probe.py` imports its model loading from `~/bobby/` on the node.
- `data/`: everything `isolated.py` reads. `icl.tgz` (the probe's scores, 43 students),
  `think_logprobs.tgz` and `scout_all.json` (Bobby's, from `~/bobby/`), `answer_keys/`,
  `manifest.json` (live manifest at submission time) and `bobby_best.json`.

Data folder (`NOREF_DATA`): `think_logprobs/` and `scout_all.json` from `~/bobby/`,
`icl/` from `~/noref/`, `answer_keys/`, and `bobby_best.json`
(`bobby/full_bobby_apertus_tok.json`).

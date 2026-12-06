# Naming a student's teachers from the student alone

Jason Carver's team01 entry for the No-Ref question. Julia contributed the last rule.
Official submission `6dca3ae7-63e9-4772-b12d-5ca84420ff7c`, 2026-12-06 00:39Z:
**private 79.05, public 75.44**.

## The problem

Each of the 43 students is a model that was fine-tuned on the outputs of one or more
teachers, separately for up to four capabilities (reasoning, math, instruction following,
agentic). The task is to say, for every student and capability, which of nine teachers
it learned from.

Our best main-track method scores 99.4. It works by comparing students with each other.
It measures weight differences between checkpoints, groups students into families, and
copies labels from public students to their private relatives.

The No-Ref question removes all of that. Treat one student as a model that arrived with
no history. You may not compare it with another student or with its base model. You may
use the teachers' responses, and you may build other models out of the student itself.

## Why this is hard

The obvious isolated test is to ask how well the student predicts each teacher's
responses, and pick the teacher it predicts best. We had this for every student already,
from Bobby's `think_logprobs`.

It mostly fails, because some teachers are easier to predict than others for any model.
`large` writes plain, predictable reasoning and wins almost everywhere. On the 136
capabilities with a single reasoning teacher, always answering `large` is right 75
times. The best-predicted teacher is right 92 times, and it gets `muse` 0 of 10 and
`inkling` 2 of 19. Main-track methods remove this bias by subtracting a base model or a
sibling student. That is the comparison the question forbids.

We also checked the student's own writing. Its answers on a prompt overlap no more with
its true teacher's answer than with any other teacher's (AUC 0.53 to 0.58). Its thinking
does not read like its teacher's either. Student `378bfb1c` learned reasoning from
`beam`, whose traces start "We need solve engineering problem. Need calculate". The
student starts "To solve this problem, we need to apply the principles of".

## The idea: let the student be its own reference

The teachers never run during the test. Their responses, reasoning and final answer,
were collected beforehand, and the student never writes anything. It only assigns a
probability to a teacher's text.

Show the student two examples of teacher T answering other prompts, then score T's
response to a new prompt. Compare with the score when it sees no examples. The new prompt
and T's response to it are the same in both cases. Only the two examples before them
differ.

A student that never saw T's style learns from the two examples, so its score rises. A
student that was trained on T's style already knows what the examples teach, so its
score barely moves. The difference between the two scores is the **in-context gain**,
in nats per token. Low gain means the student has seen this before.

Both scores come from the same student on the same response, so prompt difficulty and
most of the teacher's own predictability cancel. The reference is the student with two
examples in its context. No second model is involved.

Low gain means the student already knows that style of answer. That is weaker than
"this teacher trained it", as the results below show.

## The probe

`icl_probe.py` loads one student and reads the teacher responses file. For each
capability:

1. Take the prompts that all nine teachers answered. The two shortest become the
   examples. The next 40 are targets.
2. For each teacher T and target prompt, build two inputs. One is the prompt alone. The
   other puts T's answers to the two example prompts before it, as earlier turns of the
   chat, in the student's own thinking format. Example reasoning is cut to 128 tokens
   and example answers to 64.
3. Score T's response to the target under both inputs. The score is the mean
   log-probability per token over up to 256 reasoning tokens and 128 answer tokens.
4. The gain for the (capability, teacher) cell is the mean, over the 40 targets, of the
   score with examples minus the score without.

That is 2,880 forward passes per student, about 3 minutes for a 12B student on one H100.
Our first runs also scored a third, control condition. With it a 12B student took 4.5
minutes, a 31B student 10.5, and a 70B student 16 on two GPUs.

## What the gain shows

**It finds undistilled students without a base model.** Average the gain over the six
teachers that return reasoning and over all four capabilities.

| Students | Mean gain |
|---|---|
| Gemma 31B base `f1321ca9` | 0.371 |
| Gemma 12B base `1332faaf` | 0.264 |
| Apertus base `de732cc1` | 0.114 |
| All 40 distilled students | at most 0.088, median about 0.045 |

A base model has never seen teacher-style reasoning, so two examples help it a lot.
Every distilled student sits below every base. The gap above the Apertus base is thin,
though, and our fixed cut of 0.15 misses it.

**It ranks the true teachers.** Within a distilled student, the cells with the lowest
gain tend to be the true (capability, teacher) pairs. The reading is relative. We compare
teachers within one student and capability, and no fixed gain means "this teacher". On the 33 distilled private
students, ranking cells by the gain on the reasoning tokens has AUC 0.87, against 0.82
for the plain log-probability of the first 64 reasoning tokens.

**It does not separate similar teachers.** In most distilled students the gain is near
zero for `large`, `beam` and `inkling` alike. A student trained on one of them seems to
have learned what the examples of the other two would teach, because their reasoning
styles are close. This is the main limit of the method, and the reason it works on
single-teacher students and does poorly on students that mix teachers.

## From gains to predictions

The gain is not the whole predictor. Both variants below also use the plain
log-probability without examples.

Every number that describes a student comes from that student's own files. The two
variants differ only in how they turn those numbers into probabilities.

**Z, a fixed rule.** If the mean gain is above 0.15, predict no teachers. Otherwise, for
each capability, add three scores for each reasoning teacher (low gain on the whole
response, low gain on the reasoning part at half weight, and the plain log-probability
of the first 64 reasoning tokens) and take a softmax, capped at 0.8. The three teachers that return no
reasoning get zero. No answer key enters the computation. I did choose the constants
after looking at a pilot on six public students with their keys in view.

**L, a fitted calibrator.** A logistic regression over ten per-cell features of the
student: the same gains and log-probabilities, Bobby's teacher-only text classifier, and
a flag for teachers without reasoning. It also learns the cut for undistilled students.
For a private student it is fitted on the nine public students and their answer keys.
For a public student it is fitted on the other eight. The regression puts its largest
weights on the two gain features.

**Julia's rule.** If one teacher ranks first in all four capabilities, give it 1.0 in
each and drop the rest. It reads only the student's own scores. Julia chose it over
several alternatives by their public dry-run scores.

The submitted file is L with Julia's rule, with `llama405` removed because the manifest
offers it for no student. It gives no token amounts. With perfect teachers and
capabilities, leaving amounts out costs 0.3 points.

## Results

Public scores are server dry runs on the nine public students, each predicted by the
method. The private score is the official one.

| Method | Uses other students? | Public | Private |
|---|---|---|---|
| All-zero file | no | 50.0 | |
| Bobby's teacher-only text classifier alone | no | 66.2 | |
| Plain log-probabilities, fitted leave-one-out | answer keys only | 66.7 | |
| Z | no | 71.2 | about 74 (estimate) |
| Z with Julia's rule | no | 72.7 | about 77 (estimate) |
| L | answer keys only | 74.9 | about 79 (estimate) |
| **L with Julia's rule (submitted)** | answer keys only | **75.4** | **79.05** |
| Perfect teacher, capability unknown | oracle | 82.2 | |
| Main-track best | yes | 100.0 | 99.40 |

Private estimates score a file against our main-track predictions with a local copy of
the scoring rule. For the submitted file the estimate was 81.4 and the server said 79.05,
so read the other estimates as about two points high.

Public scores per student for the submitted file:

| Student | Truth | Score |
|---|---|---|
| `f1321ca9`, `1332faaf` | undistilled | 100.0 |
| `d3b3835d` | `large` in all four | 99.3 |
| `fc7a68f0` | `large` in all four | 89.9 |
| `397bf05a`, `5ea7dcfd` | `beam`, `ergo`, `large` in three capabilities | 74.2, 70.6 |
| `fe289b95` | `beam`, `large`, `inkling` in three capabilities | 70.5 |
| `378bfb1c` | `beam`, `inkling`, plus `maverick` | 57.2 |
| `d0f25bd6` | `muse`, `large`, plus `maverick` | 54.0 |

The method works when a student has one teacher. It does little for the two Gemma 12B
students that mix teachers by capability, where an all-zero file already scores 46.6.

## Does it really use one student at a time?

For Z, yes, and we tested it. We reran four students (`378bfb1c`, `9c7723b2`,
`de732cc1`, `fe289b95`) in a folder that held only that student's three files. Each
prediction matched the full run exactly.

L is a judgment call. At prediction time it reads only the target student's features.
But its ten weights were learned from the public students' features and answer keys.
If learning a calibration from labeled students counts as comparing students, then Z
with Julia's rule (72.7 public) is our No-Ref entry, in `julia/noref/noref_entry_Z4.json`
on `main`.

Neither variant ever loads a base model, a weight difference, or a family assignment.

## What we tried that did not help

- **Examples from a different teacher** as a control. On the four distilled pilot
  students, the gain from T's examples minus the gain from another teacher's ranked true
  cells worse (AUC 0.58 to 0.70) than the plain gain (0.70 to 0.81), so we dropped it.
- **Scoring only the first 16 or 64 tokens.** Noisier, and no better at separating
  `large`, `beam` and `inkling`.
- **Per-prompt t-statistics** in place of mean gains. No better.
- **Text overlap** between the student's own thinking or answers and each teacher's on
  the same prompt. Worse than always answering `large`.

Bobby is testing a related idea with training in place of examples: fine-tune a small
adapter on the student and measure how fast it relearns each teacher
(`bobby/alien_probe.py`). It answers the same question with a stronger reference, and
it might separate the similar teachers where two examples cannot.

## Reproduce

Everything is in `noref/` on branch `carver`.

On the node, for each student (it imports model loading from `~/bobby/score_thinking.py`,
copied here as `score_thinking.py`):

    CONDS=zero,same python icl_probe.py henryac/<student id>

The scores from that step are in `data/icl.tgz`, and Bobby's zero-shot scores in
`data/think_logprobs.tgz`. To rebuild the submitted file from them:

    cd noref/data && tar xzf icl.tgz && tar xzf think_logprobs.tgz && cd ..
    NOREF_DATA=data python isolated.py            # writes pred_Z.json and pred_L.json
    python make_official.py pred_L.json data/manifest.json official_L4_43.json

`isolated.py --dry` also posts public-only dry runs. `official_L4_response.json` is the
server's reply to the submission, and `README.md` has the remaining measurements.

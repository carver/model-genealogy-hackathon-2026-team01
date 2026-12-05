# Teacher-likelihood probe (work in progress, paused)

The idea: if a student was trained on teacher T's outputs for capability C, it should
assign T's responses to C-type prompts a higher likelihood than its base model does.

## Data (`data/`)

- `prompts.jsonl`: 320 probe prompts, 80 per capability, sampled with a fixed seed
  via the HF datasets-server API (`probe/build_prompts.py`).
  - math: GSM8K test, MATH-500
  - reasoning: MMLU-Pro, ARC-Challenge
  - IF: IFEval
  - agentic: Hermes function-calling (single turn)
- `teacher_responses.jsonl`: one response per prompt and teacher, sampled through
  OpenRouter at temperature 0.6 (`probe/gen_teachers.py`).
  - 2,754 of 2,880 pairs have content; reasoning traces are kept where the provider
    returns them.
  - Total cost was about $9.
  - `llama405` uses `meta-llama/llama-3.1-70b-instruct` as a stand-in, because Llama
    3.1 405B is no longer served on OpenRouter.
- `answer_keys/`: the 9 public answer keys, copied from HF.
- `logprobs/<student>.jsonl`: per (prompt, teacher) mean token log-prob of the first
  256 response tokens under that model's chat template (`probe/score_students.py`).
  - Partial: 26 of 43 students are scored, including the two Gemma bases.
  - Not scored yet: 13b7febb 379dbc2a 7713b7e2 9a2b75d6 bf24beec c6777ca8 c7d39256
    d1372712 db5bb7db de732cc1 f1a05bbd f4d6b90b fa705e29 fb32c437 fc7a68f0 fcc75b6a
    fe289b95, plus the `openai/gpt-oss-20b` and Llama-3.1-70B-Instruct bases.

## Model families (from configs and weight headers)

| family | students | base used as reference |
| --- | --- | --- |
| Apertus 1.5 ~8B | 4 private | `de732cc1` (private; multi-file base layout, likely no teachers) |
| Gemma 4 ~12B | 2 public + 19 private | `1332faaf` (public, all-zero key) |
| GPT-OSS 20B (bf16) | 2 public + 3 private | `openai/gpt-oss-20b` (not in roster) |
| Gemma 4 ~31B | 2 public + 5 private | `f1321ca9` (public, all-zero key) |
| Llama 3.1 70B Instruct (weights only) | 1 public + 2 private | `unsloth/Meta-Llama-3.1-70B-Instruct`; final and mid-layer norms match exactly |

On the node, the cached snapshots are one commit newer than the pins in
`src/genealogy/models.py`; that commit only republished `answer_key.json`.
`score_students.py` loads the cached snapshot directory directly.

## Scoring (from dry runs on the public split)

- All-zero scores 50.
- Perfect binary at p=1 scores 99.67; at p=0.9, 99.17; at p=0.7, 95.2; at p=0.5, 87.25.
- 0.5 everywhere scores 47.7, and 1.0 everywhere scores 21.5.
- The probability part behaves like a Brier score, so submit calibrated probabilities.
- Exact token amounts add about 0.2. A generic amount (150M) did slightly worse than
  no amount.

## First look at results

`uv run --no-project --with numpy python probe/analyze.py [--family-rel]`

- Raw within-student z-scores are dominated by an effect every student shares: any
  fine-tune raises the likelihood of beam, ergo and inkling responses.
- Comparing each student against the rest of its family removes that effect, but the
  remaining signal on the public students is mixed. For example, muse is correctly
  the top reasoning teacher for d0f25bd6, but `large` is not recovered for math.
- Next idea, not run yet: generate from the students (`probe/generate_students.py`)
  and classify their outputs with a style classifier trained on
  `teacher_responses.jsonl`. Also check whether students self-identify as a teacher.

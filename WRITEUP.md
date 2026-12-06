# US Logit Guard

Team members: Jason Carver, Thomas Redfern, Brody McNutt, Robert Faber, Julia Els

**We included writeups for two methods, the best score and the reference free**

For additional slop writeups with nice visuals see:
1. [This PDF](https://github.com/carver/model-genealogy-hackathon-2026-team01/blob/main/WRITEUP_OUTLINE.pdf)
2. [This artifact](https://claude.ai/artifact/1WprLa3Mzsrkgwf7TfCy4Z)

# No-reference approach

One way to tell whether a candidate teacher was used to distill a child model is to score that teacher's responses with the child, taking the child's mean log-probability per token of the teacher's text. We pick the teacher the child predicts best. This gets some signal but isn't perfect.

We improved on this approach by doing the following:
We took the score described above as a starting score, and then we ran another prompt, the same prompt but where the context also contains two example input and output prompts from the same candidate teacher model. We take the difference between these two values to get a measure of gain. The intuition is the higher gain you see, the more the model was helped by seeing input and output examples from that candidate teacher model, which is a signal that it was not finetuned on that model. If there was a parent model that we were distilled on, we would not gain as much from seeing example input/outputs from that. This was the core signal, and we built a model on top of that with various thresholds to decide whether or not a model was even distilled, and then determine which one it was distilled from.

This approach was official submission `6dca3ae7` (Dec 5, 4:39:53 PM Pacific): **79.05 private, 75.44 public**. The submitted file is `noref/official_L4_43.json` and the in-context probe is `noref/icl_probe.py`, both on the `carver` branch.

### Worked example (AI-generated)

> **Note:** This example was written by an AI assistant to illustrate the method. The prompts, responses and numbers are made up. They are not real model outputs or measurements.

The teacher is beam, which writes in a clipped style.

Two examples from beam go into the student's context first:

```
User:      What is 12 × 4?
Assistant: Need multiply. 12 × 4 = 48. Answer 48.

User:      Convert 3 km to meters.
Assistant: Need convert. 1 km = 1000 m. 3 × 1000 = 3000. Answer 3000 m.
```

Then comes the target prompt and beam's response, which is the part we score:

```
User:      A car travels 60 km in 1.5 hours. What is its speed?
Assistant: Need divide. 60 / 1.5 = 40. Answer 40 km/h.     ← scored
```

The score is the mean log-probability per token of beam's response. Closer to 0 means the student expected the text more.

| | Without examples | With the 2 examples | Gain |
| --- | ---: | ---: | ---: |
| Student never trained on beam | −1.20 | −0.60 | +0.60 |
| Student distilled from beam | −0.55 | −0.53 | +0.02 |

- Untrained student: "Need divide… Answer 40" looks odd until it sees two examples of the style. Then it predicts it much better, so the gain is large and beam is probably not its teacher.
- Distilled student: it already writes this way, so the examples add almost nothing. The gain is near zero and beam is likely its teacher.

The real method does the same thing for every teacher and capability, averaging over 40 target prompts instead of one.

# Highest Score Method

## TLDR:

1. Build the shape of the family tree
2. Find the length of branches along the family tree
3. Label the teachers and data mixes with the tree as scaffolding

## Build the shape of the family tree

The basic approach relies on the fact that we know we have many related checkpoints branching from the same base models. The key insight is that when the base model is trained via SFT through two separate steps on different tasks, the direction of the weight diff from the final model to the intermediate model will be orthogonal to the weight diff between the base model and the intermediate model. RL fine-tuning leads to very small weight diffs compared to SFT, and fine-tuning on the same task for longer extends the diff further along the same direction. If we believe some checkpoint X was fine-tuned from base model A, and have a new checkpoint Y, we can determine whether Y was trained from A independently or from intermediate checkpoint X based on whether its diff from A when projected along the A->X axis is at least as far as X is. In other words, if the shadow of (Y-A) along (X-A) is less than (X-A), we know these must have been separate training runs because in high-dimensional space nearly all vectors are orthogonal, so moving from X to Y implies undoing the training toward X. The direction of diffs relative to each other allows you to assemble a tree of model lineages, and the magnitude of the diff is indicative of how much training occurred between those two models.

## Find the length of branches along the family tree

If we can successfully assemble the graph of how models are related to each other, the next step is mapping the magnitude of the diff to the number of tokens that were used to train that diff. We looked at two of the Gemma 31B public trains fc7a68f0 (50M tokens) and d3b3835d (250M tokens) that have the same teacher and differ only in token count. The diff from the base model to d3b3835d is nearly orthogonal to the diff from the base model to fc7a68f0 (cosine 0.17), as expected for two separate training runs, and the ratio of the norm of these diffs is approximately 2.3. The key insight is that this is very close to the square root of the ratio of their token counts √5 ≈ 2.24 and this is the relationship we would predict by treating distillation as a random walk. Our model phylogeny approach predicts 4 checkpoints from the private set as fine-tuned from Apertus 1.5, all consecutive checkpoints along the same training regime (with a small RL tune separating f4d6b90b from 62760775). The ratio of the norm of the diff against the base model for the first three SFT-tuned checkpoints in the series is 1 : 1.39 : 2.18, which is very close to what the relationship we theorized would predict √(50 : 100 : 250) is 1 : 1.41 : 2.24. When we modified our prediction to match 50/100/250M, the score increased, adding further support to this theory.

## Label the teachers and data mixes with the tree as scaffolding

With the shape of the tree and the lengths of the branches, we still do not know the teacher model or the capability mix. We generate 80 prompts for each capability domain, for a total of 320, and generate teacher answers and reasoning traces for each. We then feed the teacher reasoning into each student model with that model's own thinking tags, and compute the student's log-likelihood of the teacher response. We made an early attempt to use the log-likelihood to predict the teacher for each student, but found that the difference between a model with any distillation and the un-distilled base model was far greater than the difference between models with different types of distillations. In other words, the log-likelihood for every teacher increases significantly after any distillation, making it difficult to use log-likelihood alone to distinguish between teachers. This is where the tree comes into play: since we know the relationship between each checkpoint, we can subtract the difference in log-likelihood for intermediate checkpoints, so the change in log-likelihood between adjacent checkpoints is explained mostly by the teacher and training task.

This method was official submission `da074467` (Dec 5, 5:12:30 PM Pacific): **99.373 private, 100.000 public**. The submitted file is `weights/tokens/full_probeD.json` on the `carver` branch.

## Addendum (Claude)

### Most labels travel along the tree

RL fine-tuning doesn't change the label: an RL checkpoint has the same teachers, capabilities and token counts as the SFT checkpoint it was tuned from, so it copies its parent's label. We spot RL checkpoints because they sit almost on top of their parent (cosine 0.98 or more) and barely change the embedding layer compared with SFT. About 18 of the 43 students are RL steps on top of another checkpoint. A public student's answer key also gives us most of its ancestors' labels: each ancestor has the public label minus whatever the later stages added. So the log-likelihood probe only has to name what was added along each edge of the tree. Only Apertus, which has no public student, and the Ergo branches of the Gemma 12B family had to be labeled from the probes alone.

### Finding the root of each tree

The Gemma 31B and Gemma 12B families each include their un-distilled base as a public student with an empty answer key. The Apertus family includes the original Apertus 1.5 release (de732cc1) as an un-distilled control, and it is the only Apertus checkpoint that still has its vision tower (806 tensors against 518). For gpt-oss we used openai/gpt-oss-20b, and the weights-only 70B students turned out to be fine-tunes of Llama-3.1-70B-Instruct.

### Separate runs versus one continued run

The same test tells separate runs of one recipe apart from later checkpoints of one run. The three Gemma 31B token levels (50M, about 100M and 250M) point in nearly orthogonal directions from the base (cosine 0.17 to 0.24), so they are separate runs. The Apertus checkpoints point the same way (cosine 0.84 to 0.87 with each other), and each one's shadow reaches past its parent, so they are one continued run.

### Reading the teacher and the capability from the probe

For each prompt we take the child's gain in log-likelihood on one teacher minus its average gain on the other teachers of the same kind (reasoning or non-reasoning), and subtract the same quantity for the parent. Subtracting the parent removes everything the child inherited, and subtracting the other teachers removes shifts that every teacher shares. The capability is the prompt set where the gain shows up, and we only accept a call when the gain holds up across prompts (thresholds on the t-statistic and the win rate). Scoring the teacher's reasoning inside the student's own thinking tags matters: scoring only the final answer drops our leave-one-out score on the nine public students (each predicted without its own answer key) from 98.83 to 82.37. We also had to drop long agentic prompts that got truncated. Apertus is a good example of why we difference along the tree: on 9bce30de minus the base, Beam ranks first, because every distilled model shifts toward chain-of-thought, but on 62760775 minus 9bce30de, Large ranks first on all four capabilities.

### A second signal: the style of the student's own thinking

Besides the log-likelihood of teacher text, we had each student generate its own thinking on 128 prompts (32 per capability) and compared its style to each teacher's (part-of-speech n-grams and TF-IDF word statistics). Teachers leave recognizable phrasing: Ergo students, for example, open their thinking in Ergo's voice ("I'll respond to the user... I should parse it carefully"). This is how we found about ten Gemma 12B students that our weights-only predictions had labeled wrong. Removing this signal drops leave-one-out from 98.83 to 86.74. Neither kind of evidence is enough alone: weights alone score 79.2 on leave-one-out, and behavior alone 77.05.

### The last step: token amounts are scored in buckets

The scorer grades a token estimate by the bucket it falls in: (25, 50], (50, 100], (100, 200] or (200, 400] million tokens. The nominal amounts 50M and 100M sit on bucket edges, so with the default variance an estimate of exactly 50 or 100 loses points. Moving every estimate to the middle of its bucket with variance 1 raised the private score from 99.3100 to 99.3704, and a final file that tested three bucket guesses raised it to 99.3993, our best score. This also means the Apertus test above confirms buckets rather than exact amounts; the final file confirmed 9bce30de in (25, 50] and 7bfc4833 in (50, 100] one at a time. It also confirmed that three private Gemma 31B checkpoints, which the √ law put at about 104M, are in the (50, 100] bucket, a third point for the √ law in that family.

### Caveats

The 1 : 1.39 : 2.18 Apertus ratios come from a sketch of the weights; the team's fuller weight sample gives 1 : 1.33 : 1.96, a looser fit to √(50 : 100 : 250). The √ law gives only ratios: the absolute scale (50M for the first Apertus checkpoint) comes from the 50/100/250M values we saw in the public students. Also, the best file says every Gemma 12B Ergo student has Ergo on IF only; a later probe showed some of them also have Ergo on another capability, so part of the remaining gap to 100 is a known labeling error.

## Addition Details (largely Claudeslop)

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

## Reproduce

- Node: 8x H100 80GB, the hackathon's shared Hugging Face cache
  (`HF_HUB_CACHE=/var/cache/genealogy-hackathon/hub`), the starter's locked
  environment.
- `python weights/sample_weights.py $HF_HUB_CACHE samples henryac/<id>` for
  each manifest student, plus `openai/gpt-oss-20b` and
  `unsloth/Meta-Llama-3.1-70B-Instruct` from a writable cache. About 3 seconds
  per 12B model from page cache, about 2 minutes for a 70B model from disk, on CPU.
- `python weights/analyze.py` and `python weights/residuals.py` in the folder
  holding `samples/` and `challenge.json` (the live manifest).
- `python weights/predict.py full.json --tokens --rescos rescos.json`.
  `weights/full_v2.json` is the current prediction for all 43 students.
- `TEAM_API_KEY=... python weights/dry.py loo.json` for a dry run.
- Seeds: tensor sample positions come from SHA-256 of the tensor name. No other
  randomness.
- Cost: no OpenRouter calls for the weight method. Under an hour of CPU.

## Ablation of the multi-signal pipeline (`bobby/fuse_predict.py`)

We switched off each component of Bobby's pipeline at commit `40691ad`, the code behind
official submission `95a0220c` (99.15 private). Details, per-student tables and the full list of
limitations are in [`ablation/README.md`](ablation/README.md).

Scoring:
- Brody's offline scorer, `local_score.py`, which reads 0.13 to 0.24 below the server on these
  files.
- Public leave-one-out, on 9 students.
- Private, against the submitted file rounded to 0/1. That measures agreement with the
  submission, not the truth.

| Ablation | Public LOO | Private (pseudo-labels) |
| --- | ---: | ---: |
| Full pipeline | 98.70 | 99.48 |
| − RL-twin grouping | 98.70 | 99.46 |
| − stage DAG | 84.57 | 66.80 |
| − embed/layers regime ratio | 98.70 | 99.23 |
| − thinking channel (answer tokens only) | 82.25 | 87.92 |
| − parent/child contrast (compare to base) | 82.37 | 72.53 |
| − logprobs (teacher labels shuffled, 5 seeds) | 65.72 | 63.29 |
| − SCOUT/TF-IDF | 86.63 | 99.48 |
| − hedging (round to 0/1) | 99.36 | n/a |

Observations:
- The stage DAG and the logprobs are both essential, and neither works alone. With shuffled
  logprobs the pipeline scores below the label prior (65.0), because it still makes confident
  calls on noise.
- Comparing with the base instead of the parent reproduces our probe's failure: beam on
  reasoning, math and agentic for Apertus.
- The thinking channel mostly decides which capability a teacher was used for.
- RL-twin grouping is redundant. SCOUT changes no private cell. Hedging cost 0.66 points on
  public leave-one-out.

Hypothesis: the four Gemma-12B "B2" students get maverick on IF from a rule that copies the
sibling's capability, while their logprobs point to reasoning (t = +28 to +35, against +4.5 to
+5.4 on IF). The official score can't tell the two apart: 99.46 against 99.21 locally. Local
reads 0.31 above the official private score, where on public it reads below, so a few private
cells or token means may be wrong.

Reproduce, from `team01/`, after copying the node inputs to `../ablation_data` (command in
`ablation/README.md`):
`uv run --locked --project ../team01-bobby python ablation/run_ablations.py --data ../ablation_data --bobby ../team01-bobby --out ablation/results`
(about 2 minutes of CPU, no GPU or OpenRouter use).

### Reliance on the base models (`ablation/base_reliance.py`)

Same pipeline, same scoring, with the base withheld instead of a component switched off.
"No base at all" replaces the weight reference with the family mean (the fallback
`weights/analyze.py` already has), treats an in-pool base as an ordinary student and returns
zeros for the base's logprobs.

| Base withheld | Public LOO | Private (pseudo-labels) | Private students changed |
| --- | ---: | ---: | ---: |
| Nothing (reference) | 98.70 | 99.48 | 0 of 34 |
| Base logprobs and SCOUT only (weights kept) | 76.54 | 99.48 | 0 of 34 |
| No base at all: gpt-oss | 98.70 | 94.74 | 2 of 3 |
| No base at all: Llama 70B | 76.54 | 93.71 | 2 of 2 |
| No base at all: Apertus | 98.70 | 91.36 | 5 of 5 |
| No base at all: Gemma 31B | 97.18 | 99.48 | 0 of 5 |
| No base at all: Gemma 12B | 94.59 | 96.64 | 3 of 19 |
| No base at all: every family | 70.97 | 78.01 | 12 of 34 |
| Earliest checkpoint as base: gpt-oss and Llama 70B | 81.43 | 91.77 | 3 of 5 |

Observations:
- The base's weights are the origin of every weight-space quantity (delta cosines, RMS, the
  ancestor test, RL twins, the embed/layers ratio, the token estimate). Without them the
  pipeline falls to 78.01, close to the weights-only baseline on the same scorer (77.17).
- The loss is concentrated. 21 of the 24 private Gemma students keep their prediction; those
  families are large and have labeled public students close by. The sequential chains (gpt-oss,
  Llama 70B), Apertus and one Gemma-12B branch (`e1242b3c`, `db5bb7db`, `fcc75b6a`) do not.
- The base's behaviour is barely used. Withholding its logprobs and SCOUT profile leaves the
  43-student prediction byte-identical. The full run reads base logprobs only for stage 1 of the
  gpt-oss and Llama chains, and base SCOUT only for Apertus.
- Public leave-one-out does depend on base logprobs: holding out `fe289b95` leaves Llama with
  no label, and that path compares the first checkpoint with the base (98.09 to 42.25).
- The two Gemma bases are picked by their all-zero public answer key in `weights/analyze.py`,
  so leave-one-out is not strict for those two controls. The gpt-oss and Llama bases are named
  in the code (`fuse_predict.py`, line 198). The Apertus base is found by its extra tensors.

Limitations: the family mean is this pipeline's own fallback, not the best base-free method, so
the table measures the pipeline and not what is achievable without a base. The zero fallback
for base logprobs also flips the pipeline's "base already reasons" test. Token means are not
scored locally, and the mean reference changes them (it groups `13b7febb`, `7713b7e2` and
`bf24beec` with the 50M student `fc7a68f0`).

Reproduce, from `team01/` (about 1 minute of CPU):
`uv run --locked --project ../team01-bobby python ablation/base_reliance.py --data ../ablation_data --bobby ../team01-bobby --out ablation/results_base --tmp <scratch dir>`

## Representation changes during distillation via Plato's Key (`platos_key/`)

Inspired by Hazy Research's *Plato's Key* (Cheng et al., Nov 2026), we tracked layer-by-layer internal representations and ran causal hidden-state key-swap interventions across 24 checkpoints spanning three families:

- **Apertus 1.5 ~8B** (32 layers, `d=4096`): 5-checkpoint `large` dose ramp (`de732cc1 → 9bce30de → 7bfc4833 → 62760775 → f4d6b90b`).
- **Gemma 4 ~31B** (60 layers, `d=5376`): public known-token `large` dose ramp (`f1321ca9` 0M → `fc7a68f0` 50M → `13b7febb` ~104M → `bf24beec` RL2 → `d3b3835d` 250M → `379dbc2a` +RL).
- **Gemma 4 ~12B** (48 layers, `d=3840`): 13-checkpoint multi-stage tree (`1332faaf` Base → Stage-1 roots `c6777ca8`/`7bb2dbb1` → Stage-2 off-policy SFT vs on-policy OPD on `+IF:maverick`/`+IF:ergo` → RL).

Probe sets: 295 factual-key prompts across 7 relations (`platos_key/facts.py`, deterministic subject-level `203` train / `92` test split, explicit `<bos>` prepended for all tokenizers) plus all 320 cached hackathon task prompts (`data/prompts.jsonl`, 80 each of `math`, `reasoning`, `IF`, `agentic`). All plots and tables live in [`platos_key/representation_changes.ipynb`](platos_key/representation_changes.ipynb).

### Observations

- **Monotonic dose drift concentrated in upper layers:** In Apertus 8B (`L10`, 32% depth), factual-key CKA stays `1.0000` across all 4 steps while mean angular drift rises monotonically `3.55° → 3.96° → 4.66° → 4.69°` (vs `8.72° → 10.27°` and `CKA = 0.9375` at final layer `L31`). In Gemma 31B, angular drift tracks known token count at `L18` (30% depth: `4.95°` at 50M → `6.04°` at ~104M → `8.87°` at 250M, `CKA > 0.992`) and reaches `30.2°` (`CKA = 0.767`) at `L57` (95% depth). Adding RL moves factual keys by `<0.4°`.
- **Within-family causal key interchangeability & shift+scale recovery:** Single-token causal swaps at the last subject token transfer at `92–94%` without rotation across Apertus 8B and Gemma 31B dose ramps (`93–94%` self-swap ceiling, `0–2%` shuffled control). On Gemma 12B `Distilled → Base (1332faaf)`, where raw unrotated transfer drops (`54.2%–70.8%`), mean-centering plus global scaling (`shift_scale`) recovers `+15` to `+29` points (`79.2%–85.4%` vs `83.3%` self-swap ceiling).
- **Dark-memory unlocking across distillation:** Injecting Base (`1332faaf`) or OPD sibling (`a39835e0`) keys into `378bfb1c` on test facts `378bfb1c` missed rescues `58.3%` (`7/12`) and `82.4%` (`14/17`) of misses respectively (vs `0.0%` and `5.9%` shuffled control). On Gemma 31B, `379dbc2a → f1321ca9` rescues `33.3%` (`5/15`, control `0.0%`).
- **Cross-family Plato's Key transfer:** Orthogonal Procrustes achieves `75.2%` transfer for `Gemma-31B 250M(large) → Apertus-8B Base` (`L18 → L9`, 30% depth, `0.0%` control; `47.6%` with PCA-64) and `73.8%` into `Apertus-8B Distilled`. For `Gemma-31B → Gemma-12B A2 (7bb2dbb1, has large)`, Procrustes transfer jumps from `43.9%` (Gemma-31B Base) to `57.0%` (Gemma-31B 250M `large`, PCA-64 `58.6%`, `0.0%` control). On 320 task prompts at 30% depth, `Apertus(large) ↔ Gemma-31B(large)` reaches `CKA = 0.597` vs `0.450` Base-to-Base, and `Gemma-12B A2(has large) ↔ Gemma-31B(large)` reaches `0.930` vs `0.835` for `A1(no large)`.
- **Teacher-specific activation deltas (Gemma 12B, `L24–L43`):** On `reasoning` prompts, parent→child activation deltas $\Delta Z = Z_{\text{child}} - Z_{\text{parent}}$ align at `cos = +0.680` (`maverick`) and `+0.346` (`ergo`) across completely different Stage-1 parents (`A1` vs `A2`), and at `+0.681` (`maverick`) and `+0.673` (`ergo`) across off-policy SFT vs on-policy OPD on the same parent — while different teachers on the *same* parent (`SFT maverick` vs `SFT ergo`) are nearly orthogonal (`+0.069`, and `-0.150`/`-0.094` across parents). On `IF` prompts, same-teacher cross-parent alignment is `+0.651` (`maverick`) and `+0.261` (`ergo`) vs `+0.093`/`-0.023` for different teachers.

### Hypotheses and limitations

- **Hypothesis:** Transporting parent→child activation translation shifts across model families via base-to-base Procrustes rotation ($s_0 R_0 \Delta Z_A \leftrightarrow \Delta Z_B$) and/or measuring hidden-state shift on cached `teacher_responses.jsonl` could provide a regime-invariant (SFT vs OPD), cross-family teacher attribution signal without requiring open teacher weights.
- **Limitations:** Our factual benchmark has `203` training facts (vs `~5,000` in Hazy Research's study) for `d = 3840–5376`, causing thin-SVD Procrustes to lose variance on unseen test directions compared to full-dim `O(d)` Procrustes on within-family pairs. Gemma 4 tokenizers omit `<bos>` on raw text unless explicitly prepended; `1332faaf` (Gemma 12B Base) still has low zero-shot factual completion recall (`16.3%`).

### Reproduce (`platos_key/`)

- Hardware & cost: single H100 80GB (`CUDA_VISIBLE_DEVICES=3`), read-only shared HF cache (`/var/cache/genealogy-hackathon/hub`), locked node env (`~/model-genealogy/.venv`), `$0` OpenRouter spend.
- Extract hidden states (~8 min on 1 H100): `CUDA_VISIBLE_DEVICES=3 ~/model-genealogy/.venv/bin/python platos_key/extract.py --family all --prompts data/prompts.jsonl --out ~/platos_key_data`
- Geometric analysis (CPU): `~/model-genealogy/.venv/bin/python platos_key/analyze_geometry.py --data ~/platos_key_data --out ~/platos_key_data/results`
- Causal swap suites (~25 min on 1 H100): `for s in apertus8b gemma12b gemma31b cross_family; do CUDA_VISIBLE_DEVICES=3 ~/model-genealogy/.venv/bin/python platos_key/run_swaps.py --suite $s --data ~/platos_key_data --out ~/platos_key_data/results; done`
- Build & execute notebook locally: `uv run --offline --no-project --with nbformat --with nbclient --with ipykernel --with matplotlib --with numpy --with pandas --with scipy python platos_key/build_notebook.py` (then execute `platos_key/representation_changes.ipynb`).

## Phase 2: Teacher detection via representation shifts (`platos_key/teacher_detection_phase2.ipynb`)

We evaluated three teacher-attribution approaches derived from our Phase-1 representation-tracking work across all four inference-ready model families (Apertus 8B, Gemma 4 12B, Gemma 4 31B, GPT-OSS 20B; 22 teacher-response models + 31 task-prompt models; `$0` OpenRouter spend). Full plots and tables are in [`platos_key/teacher_detection_phase2.ipynb`](platos_key/teacher_detection_phase2.ipynb).

### Exp 2.1: Teacher-conditioned hidden-state shift vs. final-layer log-probs (`data/teacher_responses.jsonl`)

On 720 deduplicated `(prompt, teacher)` responses (20 prompts/capability × 4 capabilities × 9 teachers) rendered with native thinking channels, we compared 8-depth hidden-state shifts (`-rel_shift_z`, `+cos_align_z`, `-norm_ratio_z`, per-prompt cross-teacher z-scored) against exact apples-to-apples final-layer token log-probs from the same forward pass, scored against the official public answer keys:

| Benchmark | Span | Method | Top-1 Acc | Mean Rank | ROC-AUC |
| --- | --- | --- | ---: | ---: | ---: |
| Public students vs. base (`22` cap cells) | `content` | Log-prob baseline | 13.6% | 4.12 | 0.620 |
| Public students vs. base (`22` cap cells) | `content` | Hidden-state `+cos_align_z` (100%) | **27.3%** | **3.00** | **0.773** |
| Public students vs. base (`22` cap cells) | `content` | Hidden-state `-rel_shift_z` (100%) | **31.8%** | 3.21 | 0.738 |
| Public students vs. base (`22` cap cells) | `think` | Log-prob baseline | 22.7% | 3.09 | 0.632 |
| Public students vs. base (`22` cap cells) | `think` | Hidden-state `+cos_align_z` (100%) | **36.4%** | 2.55 | 0.711 |
| Public students vs. base (`22` cap cells) | `think` | Hidden-state `-rel_shift_z` (100%) | 27.3% | **2.41** | **0.716** |
| Single-step parent→child (`11` cap cells) | `think` | Log-prob baseline | 27.3% | 3.00 | 0.648 |
| Single-step parent→child (`11` cap cells) | `think` | Hidden-state `-norm_ratio_z` (85%) | **54.5%** | **2.00** | **0.797** |
| Single-step parent→child (`13` cap cells) | `content` | Log-prob baseline | 15.4% | 3.62 | 0.734 |
| Single-step parent→child (`13` cap cells) | `content` | Hidden-state `+cos_align_z` (100%) | **23.1%** | **2.62** | **0.777** |

Observations:
- Across every span and benchmark, hidden-state translation/alignment shifts outperformed final-layer log-probs on the exact same 720 pairs (`+0.153` AUC on `public_vs_base` content; `2×` top-1 and `+0.149` AUC on `single_step_parent_child` thinking via `-norm_ratio_z` at 85% depth).
- The sign is physically consistent everywhere: reading the *true* teacher's trajectory produces **less relative hidden-state shift (`-rel_shift`), higher cosine alignment (`+cos_align`), and lower residual norm expansion (`-norm_ratio`)**.

### Exp 2.2 & 2.3: Cross-family Procrustes delta transport, cross-parent LOO, and the Gemma 12B B2 mystery

Observations:
- **Within-family cross-parent LOO (`Exp 2.3A`):** Using only upper-layer (`50%–96%` depth) task-prompt activation deltas $\Delta Z = Z_{\text{child}} - Z_{\text{parent}}$ evaluated strictly against branches on the *other* Stage-1 parent (`A1` vs `A2`), Gemma 12B Stage-2 teacher classification (`maverick` vs `ergo`) achieves **`7/7` (`100.0%`)** across both Off-Policy SFT and On-Policy OPD (margins `+0.159` to `+0.396`).
- **Gemma 12B B2 capability forensics (`Exp 2.3B`):** Even on the two *public ground-truth* `IF:maverick` students (`378bfb1c`, `d0f25bd6`), `maverick`'s content log-prob z-score peaks on `reasoning` (`+1.83`, `+2.13`) rather than `IF` (`+1.31`, `+1.53`). By contrast, `maverick`'s hidden-state shift at 85% depth (`shift_z@85%`) drops to its lowest perturbation specifically on `IF` (`-0.07` on `A1→B1`, `-0.44` on `A2→B1`, `-0.62` on `A2→B2` vs `+1.16` to `+2.13` on `reasoning`), independently supporting that B2 (`a39835e0`, `b38a459a`) is `IF:maverick` rather than `reasoning:maverick`.
- **Negative/mixed result on prompt-only cross-family delta transport (`Exp 2.2`):** Even after removing Base→Chat drift by using post-Stage-1 parent→child deltas across Apertus 8B, Gemma 12B, Gemma 31B, and GPT-OSS 20B, parent-to-parent Procrustes transport ($s_0 R_0 \Delta Z_A \leftrightarrow \Delta Z_B$) is still dominated by a hub branch (`G12_A1→B3`, which ranks #1 for every GPT-OSS and Apertus query regardless of teacher). Teacher-conditioned hidden-state shifts (`Exp 2.1`) do not suffer from this limitation because they compare each student against its own parent/base natively.

### Limitations & Reproduce (Phase 2)

- Limitations: `Exp 2.1` used 20 prompts/capability (`720` pairs, vs `320` prompts / `2,880` pairs in `bobby/score_thinking.py`) and has not yet been plugged into the full 43-student DAG/fusion pipeline (`bobby/fuse_predict.py`) for an end-to-end public dry run.
- Hardware & cost: 3× H100 80GB (`CUDA_VISIBLE_DEVICES=0,1,2`, ~9 min wall-clock), `$0` OpenRouter spend, read-only HF cache + `~/hf_cache` for `openai/gpt-oss-20b`.
- Extract (`platos_key/extract_phase2.py`): `--mode tasks_extra` on GPT-OSS 20B & B2 checkpoints, and `--mode teacher_resp --limit-per-cap 20` on all 22 models.
- Analyze (CPU, ~90s): `~/model-genealogy/.venv/bin/python platos_key/analyze_phase2.py --data ~/platos_key_data --ak-dir ~/model-genealogy/data/answer_keys --out ~/platos_key_data/results`
- Execute notebook locally: `cd team01/platos_key && uv run python build_notebook_phase2.py` (then open with `uv run jupyter lab teacher_detection_phase2.ipynb`).
- Standalone hackathon-score benchmark (CPU, no weight DAG, no teacher-ID prior; `platos_key/benchmark_standalone.py` scored via `ablation/local_score.py` on the 8 inference-ready public students / 6 non-base public students):
  - All-zero: `50.00` (`50.00` on 6 non-base); constant base-rate prior: `58.13` (`57.93`).
  - Standalone log-probs only (best L2): `61.09` strict LOFO / `61.18` LOO.
  - Standalone hidden-state shift only (4 compact features, no log-probs): **`62.97`** strict LOFO (`62.67` on 6 non-base) / **`64.31`** LOO (`64.48` on 6 non-base) — ~`2×` the lift over prior compared to log-probs alone.
  - Standalone fused hidden-state + log-prob: `62.67` LOFO / **`64.74`** LOO.
  - Reproduce: `cd team01/platos_key && uv run python benchmark_standalone.py`.

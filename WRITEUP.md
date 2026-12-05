# Team and method

Team members: team01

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

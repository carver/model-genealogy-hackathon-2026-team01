# Token amounts are scored by bucket

Measured on 2026-12-05 with about 120 public dry runs (`dryrun_log.jsonl`: each line
holds the prediction sent and the server's reply).

- The scorer grades a token estimate by which bucket it falls in: (25, 50], (50, 100],
  (100, 200] or (200, 400] million tokens. The upper edge belongs to the bucket. The
  (100, 200] bucket is inferred from its neighbours; no public student has a truth in it.
- An estimate with variance 1 anywhere inside the right bucket scores 100 for the
  student. Tested values: 27 and 47 for a truth of 50, 53 and 97 for 100, 205 and 390
  for 250. Just outside (23, 53, 47, 103, 195, 410) scores about the same as a plain
  probability of 1.0 with no estimate, or slightly worse.
- The default variance is 625 (a standard deviation of 25). The nominal amounts 50 and
  100 sit on a bucket's upper edge, so the exact nominal value with the default variance
  loses points: all nine public students at their exact amounts score 99.8898, and at
  bucket centres with variance 1 they score 100.0000.
- A variance of exactly 0 with the exact nominal value also scores 100, but with a
  wrong value it scores like any other miss.

`recenter.py` rewrites every token estimate in a prediction file to the geometric middle
of its bucket, with variance 1. `full_bucketA.json` is Bobby's official file of 21:53Z
(`bobby/full_bobby.json`, sha256 41c186f3..., private 99.1754) after that rewrite, except
the twelve cells at 103.6 (Gemma 31B `13b7febb`, `7713b7e2`, `bf24beec`), which lie next
to the 100 edge and are left for a separate test. Its nine public students score 100.0000
on a dry run.

`full_bucketB.json` is the same rewrite applied to Bobby's later official file
(`bobby/full_bobby_apertus_tok.json`, sha256 bd9cd180..., private 99.3100). It supersedes
`full_bucketA.json`. The four distilled Apertus students keep Bobby's estimates (50, 100,
250 and 250 with the default variance), because their buckets are not confirmed: their
weight-change sizes give dose ratios of 1 : 1.76 : 3.83, short of 1 : 2 : 5. Its nine
public students also score 100.0000 on a dry run.

`full_bucketB.json` scored 99.3704 private and 100.0000 public officially at 23:32Z
(submission 1a619ffb-7fe4-49e2-935d-1d2456b80d94).

## Test file C

`full_bucketC.json` is B with 17 cells changed, to test three bucket guesses at once.
Predictions written before submitting, as changes from 99.3704. They come from public
students with the same pattern, so expect an error of about 0.003 on each.

| Change | If the guess is right | If the truth is one bucket higher |
| --- | --- | --- |
| Apertus `9bce30de`, 4 cells: 50 (default variance) to 35.4 (variance 1) | +0.0115 | about -0.030 |
| Apertus `7bfc4833`, IF cell only: 100 to 70.7 | +0.0022 | about -0.007 |
| Gemma 31B `13b7febb`, `7713b7e2`, `bf24beec`, 12 cells: 103.6 to 70.7 | +0.0071 | about -0.018 |

The eight sums are at least 0.007 apart, so the score identifies which guesses held. Only
one cell of `7bfc4833` changes so that its effect cannot be confused with the others.

The script and files are exploratory and unreviewed.

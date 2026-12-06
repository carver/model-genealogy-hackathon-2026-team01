# No-Ref award candidate: Jason's variant Z + one rule (not submitted)

- Input: `noref/pred_Z.json` on branch `carver` (each student scored alone, fixed rule).
- Change: if the same teacher ranks first in all four capabilities, that teacher gets 1.0
  in every capability and the others 0. All other students keep Z unchanged. The rule uses
  only that student's own scores (no other student, no base model, no labels).
- Affects 12 of 43 students, all `large`: public `fc7a68f0`, `d3b3835d`, `d0f25bd6`;
  private `62760775`, `f4d6b90b`, `13b7febb`, `7713b7e2`, `bf24beec`, `f1a05bbd`,
  `379dbc2a`, `3ebcc2a7`, `c65c6abf`.
- Public dry run (public students predicted by the method, not labels): **72.73** vs
  71.21 for Z. Per student: `fc7a68f0` 87.2 -> 99.4, `d3b3835d` 91.1 -> 99.3,
  `d0f25bd6` 50.0 -> 57.2, others unchanged.
- Tried and worse: top teacher per capability at 1.0 (61.3), as a 75M amount (61.3),
  at 0.7 (67.6); same top teacher in >= 3 capabilities (70.6). A 75M amount instead of
  1.0 for the rule scored 72.68.
- Files: `noref_entry_Z4.json` (all 43 students, SHA-256
  fe2b3c5234b8b952ec07c2b3dc98e366d7ac996f616fa1e270a7fc52fd6f1d47),
  `make_entry_Z4.py pred_Z.json manifest.json out.json` reproduces it.

suscept_probe.py runs from a checkout of bobby/julia-noref (copy it into noref_julia/); results for the 3 public Gemma-12B students are in results/ (internal_probe Step 1 only; the susceptibility JSON results were lost when the node shut down).

# Bobby's scorer on Julia's probes

Scripts run on the node on 2026-12-05 and never committed, kept as they were.
They need Bobby's `score_thinking.py` and `fuse_predict.py` in `~/bobby`, Julia's probe
set in `~/jc_julia/data` and the weight samples in `~/wdiff`.

- `run.py` and `launch.sh` score Julia's probes with Bobby's scorer into
  `~/jc_julia/logprobs`.
- `suspects.py` prints the child-minus-parent teacher gains for chosen pairs.
- `refuse.py` runs Bobby's family solver, unchanged, on those scores.
- `scoutcheck.py` lists the top style classes per student against the base.

The scores stayed on the node. The result is in EXPERIMENTS.md (Jason, 23:35Z).

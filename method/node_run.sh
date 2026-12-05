#!/usr/bin/env bash
# Full pipeline on the assigned GPU node (no API spend). Run from the repository root:
#   bash method/node_run.sh            # needed students first, then everything else
# Teacher responses (method/data/teacher_responses/*.jsonl) must already be present.
set -euo pipefail
uv sync --locked
uv run --locked python method/node_inspect.py                 # GPUs, cache, weights-only layout
uv run --locked python method/wo_prepare.py                   # loadable dirs for the Llama-70B students
uv run --locked python - <<'PY'                                # base references -> writable ~/genealogy_refs
import sys
sys.path.insert(0, "method")
from huggingface_hub import snapshot_download
from hub import local_path, ref_dir
pat = ["*.json", "model-*.safetensors", "model.safetensors.index.json", "*.jinja", "tokenizer*"]
for repo in ("openai/gpt-oss-20b", "unsloth/Meta-Llama-3.1-70B-Instruct"):
    if local_path(repo):
        print(repo, "already local:", local_path(repo))
        continue
    try:  # never into the read-only shared cache
        print(repo, snapshot_download(repo, local_dir=ref_dir(repo), allow_patterns=pat))
    except Exception as e:
        print(f"{repo}: download failed ({e!r}); analyze.py falls back to family-median references")
PY
uv run --locked python method/run_jobs.py nll --only needed   # calibration set + uncovered students + bases
uv run --locked python method/analyze.py                     # report + method/data/submissions/latest.json
uv run --locked python method/run_jobs.py nll                 # remaining students (refines recipe-level cells)
uv run --locked python method/run_jobs.py identity            # exploratory self-identification probes
uv run --locked python method/analyze.py

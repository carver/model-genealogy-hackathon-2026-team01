# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Score Julia's probes with Bobby's scorer, unchanged, into a separate folder."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "bobby"))
import score_thinking as st
st.DATA = Path.home() / "jc_julia/data"
st.OUT_DIR = Path.home() / "jc_julia/logprobs"
st.OUT_DIR.mkdir(parents=True, exist_ok=True)
pairs = st.load_dedup_pairs(0)
print("pairs", len(pairs), flush=True)
for m in sys.argv[1:]:
    st.score_model(m, pairs)

"""Shared constants for the genealogy probes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CAPABILITIES = ("reasoning", "math", "IF", "agentic")

# Challenge teacher ID -> OpenRouter model used to sample reference responses.
# llama405 (Llama 3.1 405B Instruct) is no longer served on OpenRouter; we use the
# 70B model from the same Llama 3.1 post-training release as a style proxy.
TEACHER_ROUTES = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "llama405": "meta-llama/llama-3.1-70b-instruct",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
TEACHERS = tuple(TEACHER_ROUTES)

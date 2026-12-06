"""Model trajectory definitions for Plato's Key representation tracking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    short_id: str
    full_id: str
    family: str
    label: str
    stage: int
    regime: str  # base, sft_dose, sft_stage1, off_policy_sft, on_policy_opd, rl
    parent: str | None
    branch: str
    tokens_m: float | None = None
    is_public: bool = False


MODELS: list[ModelSpec] = [
    # --- Apertus 1.5 ~8B: 5-step pure-large distillation dose ramp ---
    ModelSpec(
        "de732cc1",
        "henryac/de732cc1b66d4e2388c9749966b3ca4f",
        "apertus8b",
        "Base (0M)",
        0,
        "base",
        None,
        "dose_ramp",
        tokens_m=0.0,
    ),
    ModelSpec(
        "9bce30de",
        "henryac/9bce30de9e4545eb98eab066ff815a1e",
        "apertus8b",
        "Step 1 (large)",
        1,
        "sft_dose",
        "de732cc1",
        "dose_ramp",
    ),
    ModelSpec(
        "7bfc4833",
        "henryac/7bfc4833f84e4fb8addb63953ddf5da2",
        "apertus8b",
        "Step 2 (large)",
        2,
        "sft_dose",
        "9bce30de",
        "dose_ramp",
    ),
    ModelSpec(
        "62760775",
        "henryac/62760775f5be47ff9b7260a2b416f64f",
        "apertus8b",
        "Step 3 (large)",
        3,
        "sft_dose",
        "7bfc4833",
        "dose_ramp",
    ),
    ModelSpec(
        "f4d6b90b",
        "henryac/f4d6b90b15c848ebab809073cc85eb4b",
        "apertus8b",
        "Step 4 (large+RL)",
        4,
        "rl",
        "62760775",
        "dose_ramp",
    ),
    # --- Gemma 4 ~12B: Multi-stage tree (Stage 1 -> SFT vs OPD -> RL) ---
    ModelSpec(
        "1332faaf",
        "henryac/1332faafd21c4f19a6ed208fd74dd9dd",
        "gemma12b",
        "Base (0M, pub)",
        0,
        "base",
        None,
        "root",
        tokens_m=0.0,
        is_public=True,
    ),
    # A1 subtree: Stage 1 = beam (R/M) + inkling (IF/A)
    ModelSpec(
        "c6777ca8",
        "henryac/c6777ca8f4c040c7bf97eff9eca00686",
        "gemma12b",
        "A1 Stg1 (beam+ink)",
        1,
        "sft_stage1",
        "1332faaf",
        "A1",
    ),
    ModelSpec(
        "378bfb1c",
        "henryac/378bfb1c096146f58c5224584dffc505",
        "gemma12b",
        "A1->B1 SFT +mav (pub)",
        2,
        "off_policy_sft",
        "c6777ca8",
        "A1_B1_sft_mav",
        is_public=True,
    ),
    ModelSpec(
        "9870ba1a",
        "henryac/9870ba1ae19141fd9f5307925d661a02",
        "gemma12b",
        "A1->B1 +RL",
        3,
        "rl",
        "378bfb1c",
        "A1_B1_sft_mav",
    ),
    ModelSpec(
        "a39835e0",
        "henryac/a39835e0e05b40f2bf01ce66fd574415",
        "gemma12b",
        "A1->B2 OPD +mav",
        2,
        "on_policy_opd",
        "c6777ca8",
        "A1_B2_opd_mav",
    ),
    ModelSpec(
        "038c3edb",
        "henryac/038c3edbd43d4ae884748f31131f0254",
        "gemma12b",
        "A1->B2 +RL",
        3,
        "rl",
        "a39835e0",
        "A1_B2_opd_mav",
    ),
    ModelSpec(
        "5ba3ff6b",
        "henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d",
        "gemma12b",
        "A1->B4 SFT +ergo",
        2,
        "off_policy_sft",
        "c6777ca8",
        "A1_B4_sft_ergo",
    ),
    ModelSpec(
        "536a635e",
        "henryac/536a635ea3a345529e6851fe09a54b20",
        "gemma12b",
        "A1->B4 +RL2",
        3,
        "rl",
        "5ba3ff6b",
        "A1_B4_sft_ergo",
    ),
    ModelSpec(
        "81ae97f2",
        "henryac/81ae97f236224317b40b0e07a82a144c",
        "gemma12b",
        "A1->B3 OPD +ergo",
        2,
        "on_policy_opd",
        "c6777ca8",
        "A1_B3_opd_ergo",
    ),
    # A2 subtree: Stage 1 = muse (R) + large (M/A) + beam (IF)
    ModelSpec(
        "7bb2dbb1",
        "henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db",
        "gemma12b",
        "A2 Stg1 (muse+lrg+bm)",
        1,
        "sft_stage1",
        "1332faaf",
        "A2",
    ),
    ModelSpec(
        "d0f25bd6",
        "henryac/d0f25bd646a345d3823c4b1b238c7103",
        "gemma12b",
        "A2->B1 SFT +mav (pub)",
        2,
        "off_policy_sft",
        "7bb2dbb1",
        "A2_B1_sft_mav",
        is_public=True,
    ),
    ModelSpec(
        "3ebcc2a7",
        "henryac/3ebcc2a7150642e59fc8de8fb4899c5a",
        "gemma12b",
        "A2->B1 +RL1",
        3,
        "rl",
        "d0f25bd6",
        "A2_B1_sft_mav",
    ),
    ModelSpec(
        "e1242b3c",
        "henryac/e1242b3c7c2848a585d7f5947df601e5",
        "gemma12b",
        "A2->B4 SFT +ergo",
        2,
        "off_policy_sft",
        "7bb2dbb1",
        "A2_B4_sft_ergo",
    ),
    # --- Gemma 4 ~31B: Public known-token dose ramp on teacher `large` ---
    ModelSpec(
        "f1321ca9",
        "henryac/f1321ca9de0140ae86ae18a27c821e39",
        "gemma31b",
        "Base (0M, pub)",
        0,
        "base",
        None,
        "dose_ramp",
        tokens_m=0.0,
        is_public=True,
    ),
    ModelSpec(
        "fc7a68f0",
        "henryac/fc7a68f0c333419bad1899a077b74179",
        "gemma31b",
        "50M large (pub)",
        1,
        "sft_dose",
        "f1321ca9",
        "dose_ramp",
        tokens_m=50.0,
        is_public=True,
    ),
    ModelSpec(
        "13b7febb",
        "henryac/13b7febb4f864556abf06fe96be0337b",
        "gemma31b",
        "~104M large (RL0)",
        2,
        "sft_dose",
        "f1321ca9",
        "dose_ramp",
        tokens_m=104.0,
    ),
    ModelSpec(
        "bf24beec",
        "henryac/bf24beec054b450aace4c84258ff9c56",
        "gemma31b",
        "~104M large (RL2)",
        3,
        "rl",
        "13b7febb",
        "dose_ramp",
        tokens_m=104.0,
    ),
    ModelSpec(
        "d3b3835d",
        "henryac/d3b3835d3dc148b9a89afae76e9b559a",
        "gemma31b",
        "250M large (pub)",
        3,
        "sft_dose",
        "f1321ca9",
        "dose_ramp",
        tokens_m=250.0,
        is_public=True,
    ),
    ModelSpec(
        "379dbc2a",
        "henryac/379dbc2a7ba14981b65ff07e023add7c",
        "gemma31b",
        "250M large (+RL)",
        4,
        "rl",
        "d3b3835d",
        "dose_ramp",
        tokens_m=250.0,
    ),
]

BY_SHORT: dict[str, ModelSpec] = {m.short_id: m for m in MODELS}
BY_FAMILY: dict[str, list[ModelSpec]] = {}
for _m in MODELS:
    BY_FAMILY.setdefault(_m.family, []).append(_m)

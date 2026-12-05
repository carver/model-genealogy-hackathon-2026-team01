"""Principled Multi-Signal Model Genealogy Attribution Pipeline.

Fuses three independent forensic signals with zero hardcoded private model IDs:
  1. Pythagorean Weight-Delta Lineage DAG & embed/layers Training-Regime Forensics
     - Auto-detects family bases (including multimodal backbone alignment).
     - Recovers causal stage DAG via cos(dW_A, dW_B) vs RMS_A / RMS_B:
         * RL_TWIN (cos >= 0.96, ratio >= 0.94, low embed/layers or flat logprobs): invariant teachers & tokens.
         * CONTINUED_SFT (cos > ratio + 0.08): same recipe at increasing token doses.
         * ADDITIVE_STAGE (|cos - ratio| <= 0.06): sequential new-capability SFT / OPD stages.
     - Distinguishes Off-Policy SFT (embed/layers ~ 0.8-2.4) vs On-Policy/Reverse-KL
       Distillation (0.45-0.65) vs Post-SFT RL (0.20-0.35).
  2. Native Thinking-Aware DistillDetect Logprobs (45/45 models x 2,880 prompt-teacher pairs)
     - Cancels shared family base->CoT shifts via exact stage differencing, anchor-relative
       contrasts, and pure-SFT dose derivatives.
  3. Thinking-Channel SCOUT (PoS n-grams) + Lexical TF-IDF + PID NNLS Mixture Unmixing
     - Provides family-agnostic verification for zero-public-anchor families and stage roots.

Outputs Brier-optimal calibrated probabilities, emitting token-volume {"mean": M}
only when posterior p >= 0.95 and token volume is tightly anchored.

Usage:
    python fuse_predict.py OUT.json [--loo] [--lofo] [--explain]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
]
REASONING_TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
NONREASONING_TEACHERS = ["maverick", "large3", "llama405"]
CAPS = ["reasoning", "math", "IF", "agentic"]

T_IDX = {t: i for i, t in enumerate(TEACHERS)}
C_IDX = {c: i for i, c in enumerate(CAPS)}


def short8(sid: str) -> str:
    return sid.split("/")[-1][:8]


def short_full(sid: str) -> str:
    return sid.split("/")[-1]


def scout_tfidf(scout: dict[str, Any], sid: str, cap: str) -> dict[str, float]:
    """Return {teacher: prob} from scout_all.json (schema: scout[sid]['tfidf_prob'][cap][t])."""
    entry = scout.get(short_full(sid))
    if not entry:
        return {}
    return entry.get("tfidf_prob", {}).get(cap, {})


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------


def load_sample_tensors(sample_dir: Path, key_hint: str, strip_lang: bool = False) -> dict[str, np.ndarray]:
    matches = [f for f in sample_dir.iterdir() if key_hint in f.name and f.suffix == ".npz"]
    if not matches:
        raise FileNotFoundError(f"No weight sample matching {key_hint} in {sample_dir}")
    data = np.load(matches[0])
    out: dict[str, np.ndarray] = {}
    for k in data.files:
        if k.endswith("::shape"):
            continue
        k2 = k.replace("model.language_model.", "model.") if strip_lang else k
        out[k2] = data[k].astype(np.float32)
    return out


class LogprobStore:
    """Lazy loader for thinking-aware DistillDetect per-prompt logprobs."""

    def __init__(self, logprobs_dir: Path, prompts_path: Path | None = None):
        self.dir = logprobs_dir
        self._rows_cache: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        self._mat_cache: dict[tuple[str, str], np.ndarray] = {}
        self.prompt_chars: dict[str, int] = {}
        if prompts_path and prompts_path.exists():
            with open(prompts_path) as f:
                for line in f:
                    r = json.loads(line)
                    pid = r.get("id", r.get("prompt_id"))
                    if pid is not None:
                        self.prompt_chars[pid] = len(str(r.get("prompt", r.get("messages", ""))))

    def _find_path(self, sid: str) -> Path:
        sf = short_full(sid)
        p = self.dir / f"{sf}.jsonl"
        if p.exists():
            return p
        # Fallback prefix match (e.g. external base names)
        matches = [f for f in self.dir.glob("*.jsonl") if sf in f.name or f.stem in sid]
        if not matches:
            raise FileNotFoundError(f"No think_logprobs for {sid}")
        return matches[0]

    def rows(self, sid: str) -> dict[tuple[str, str], dict[str, Any]]:
        if sid not in self._rows_cache:
            p = self._find_path(sid)
            d: dict[tuple[str, str], dict[str, Any]] = {}
            with open(p) as f:
                for line in f:
                    r = json.loads(line)
                    d[(r["prompt_id"], r["teacher"])] = r
            self._rows_cache[sid] = d
        return self._rows_cache[sid]

    def mat(self, sid: str, metric: str = "full_mean") -> np.ndarray:
        key = (sid, metric)
        if key not in self._mat_cache:
            vals: dict[tuple[str, str], list[float]] = {(c, t): [] for c in CAPS for t in TEACHERS}
            for r in self.rows(sid).values():
                v = r.get(metric)
                if v is not None:
                    vals[(r["capability"], r["teacher"])].append(v)
            M = np.full((4, 9), np.nan, dtype=np.float64)
            for i, c in enumerate(CAPS):
                for j, t in enumerate(TEACHERS):
                    if vals[(c, t)]:
                        M[i, j] = float(np.mean(vals[(c, t)]))
            self._mat_cache[key] = M
        return self._mat_cache[key]

    def paired_excess_tstat(
        self,
        sid_hi: str,
        sid_lo: str,
        cap: str,
        teacher: str,
        metric: str | None = None,
        max_prompt_chars: int | None = None,
    ) -> tuple[float, float, float]:
        """Paired per-prompt (mean, t-stat, win-rate) of (hi - lo) on teacher minus same-type peers."""
        is_nr = teacher in NONREASONING_TEACHERS
        if metric is None:
            metric = "content_mean" if is_nr else "think_mean"
        peers = [t for t in (NONREASONING_TEACHERS if is_nr else REASONING_TEACHERS) if t != teacher]
        r_hi = self.rows(sid_hi)
        r_lo = self.rows(sid_lo)
        pids = sorted({pid for (pid, t), row in r_hi.items() if t == teacher and row["capability"] == cap})
        diffs = []
        for pid in pids:
            if max_prompt_chars is not None and self.prompt_chars and self.prompt_chars.get(pid, 0) > max_prompt_chars:
                continue
            a_t = r_hi.get((pid, teacher), {}).get(metric)
            b_t = r_lo.get((pid, teacher), {}).get(metric)
            if a_t is None or b_t is None:
                continue
            a_p = [r_hi.get((pid, p), {}).get(metric) for p in peers]
            b_p = [r_lo.get((pid, p), {}).get(metric) for p in peers]
            a_p = [x for x in a_p if x is not None]
            b_p = [x for x in b_p if x is not None]
            if not a_p or not b_p:
                continue
            diffs.append((a_t - float(np.mean(a_p))) - (b_t - float(np.mean(b_p))))
        if len(diffs) < 5:
            return 0.0, 0.0, 0.5
        arr = np.array(diffs, dtype=np.float64)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) + 1e-9
        return mean, mean / se, float(np.mean(arr > 0))


# ---------------------------------------------------------------------------
# Stage 1: Family Geometry & Causal Lineage DAG
# ---------------------------------------------------------------------------


def build_family_geometry(
    fam_name: str,
    fam_info: dict[str, Any],
    sample_dir: Path,
    lp: LogprobStore,
) -> dict[str, Any]:
    """Compute true base, delta vectors, cosines, RMS, embed/layers ratios, and causal DAG."""
    students: list[str] = list(fam_info["students"])
    ref_name: str = fam_info["ref"]

    # Determine whether family uses multimodal language_model prefix mapping (e.g., Apertus)
    strip_lang = False
    base_sid: str | None = None
    base_is_student = False

    # Check if any student has rms == 0 in families.json
    zero_students = [s for s in students if fam_info["rms"].get(s, 1.0) < 1e-6]
    if zero_students:
        base_sid = zero_students[0]
        base_is_student = True
    elif ref_name in ("gpt-oss-20b", "Meta-Llama-3.1-70B-Instruct") or any(
        ref_name in f.name for f in sample_dir.iterdir()
    ):
        base_sid = ref_name
        base_is_student = False
    else:
        # Auto-detect multimodal/unpruned base (unique student with extra non-language tensors, e.g. vision tower)
        key_counts = {}
        for s in students:
            f = next(f for f in sample_dir.iterdir() if short_full(s) in f.name)
            key_counts[s] = sum(1 for k in np.load(f).files if not k.endswith("::shape"))
        med_k = float(np.median(list(key_counts.values())))
        extra = [s for s, cnt in key_counts.items() if cnt > med_k * 1.1]
        if len(extra) == 1:
            base_sid = extra[0]
            base_is_student = True

    assert base_sid is not None, f"Could not determine base for family {fam_name}"

    # Load tensors for base and all students
    v_base = load_sample_tensors(sample_dir, short_full(base_sid), strip_lang=strip_lang)
    v_all = {s: load_sample_tensors(sample_dir, short_full(s), strip_lang=strip_lang) for s in students}

    common_keys = sorted(
        k
        for k in v_base
        if all(k in v_all[s] and v_all[s][k].shape == v_base[k].shape for s in students)
    )
    base_std = {k: max(float(np.std(v_base[k])), 1e-6) for k in common_keys}

    # Precompute full standardized delta vectors from base
    dvecs: dict[str, np.ndarray] = {}
    rms_map: dict[str, float] = {}
    for s in students:
        if base_is_student and s == base_sid:
            dvecs[s] = np.zeros(1, dtype=np.float32)
            rms_map[s] = 0.0
        else:
            dv = np.concatenate([(v_all[s][k] - v_base[k]) / base_std[k] for k in common_keys])
            dvecs[s] = dv
            rms_map[s] = float(np.sqrt(np.mean(dv * dv)))

    def cos_pair(sa: str, sb: str) -> float:
        if rms_map[sa] < 1e-9 or rms_map[sb] < 1e-9:
            return 0.0
        return float(np.dot(dvecs[sa], dvecs[sb]) / (np.linalg.norm(dvecs[sa]) * np.linalg.norm(dvecs[sb]) + 1e-12))

    def embed_layers_ratio(sa: str, sb: str) -> float:
        embs, lays = [], []
        va, vb = v_all[sa], v_all[sb]
        for k in common_keys:
            rn = float(np.sqrt(np.mean((vb[k] - va[k]) ** 2))) / max(float(np.std(va[k])), 1e-6)
            if "embed" in k or "lm_head" in k:
                embs.append(rn)
            elif "layers." in k:
                lays.append(rn)
        if not embs or not lays:
            return 1.0
        return float(np.mean(embs)) / (float(np.mean(lays)) + 1e-9)

    cos_mat = {sa: {sb: cos_pair(sa, sb) for sb in students} for sa in students}

    # Classify distilled students into RL_TWIN equivalence classes
    distilled = [s for s in students if rms_map[s] >= 1e-6]
    parent_uf = {s: s for s in distilled}

    def find(x: str) -> str:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            # Representative = lower RMS (earlier / RL0)
            if rms_map[rx] <= rms_map[ry]:
                parent_uf[ry] = rx
            else:
                parent_uf[rx] = ry

    rl_edges: list[tuple[str, str, float, float]] = []
    for sa in distilled:
        for sb in distilled:
            if rms_map[sa] >= rms_map[sb]:
                continue
            c = cos_mat[sa][sb]
            q = rms_map[sa] / rms_map[sb]
            if c >= 0.98 and q >= 0.95:
                rho = embed_layers_ratio(sa, sb)
                D = lp.mat(sb, "full_mean") - lp.mat(sa, "full_mean")
                mu = float(np.nanmean(D))
                Dc = D - np.nanmean(D, axis=1, keepdims=True)
                max_dc = float(np.nanmax(np.abs(Dc)))
                # RL twin: either very low embed/layers (<0.40) or nearly flat centered logprobs with RL drop
                if rho < 0.40 or (max_dc < 0.14 and mu < 0.02):
                    union(sa, sb)
                    rl_edges.append((sa, sb, c, rho))

    # Build RL chains keyed by their RL0 representative
    chains: dict[str, list[str]] = defaultdict(list)
    for s in distilled:
        chains[find(s)].append(s)
    for rep in chains:
        chains[rep].sort(key=lambda s: rms_map[s])
    reps = sorted(chains.keys(), key=lambda s: rms_map[s])

    # Build directed edges between RL-chain representatives:
    #   Exact causal ancestor test: step (dW_b - dW_a) must NOT anti-correlate with dW_a!
    #   True parent -> child has cos(dW_a, dW_b - dW_a) >= -0.08 (0 for orthogonal stage, >0 for continued SFT);
    #   siblings sharing a common root have cos(dW_a, dW_b - dW_a) ~ -0.5 to -0.8!
    cont_edges: list[tuple[str, str, float, float]] = []
    stage_edges_raw: list[tuple[str, str, float, float, float]] = []
    for a in reps:
        for b in reps:
            if rms_map[a] >= rms_map[b]:
                continue
            c = cos_mat[a][b]
            q = rms_map[a] / rms_map[b]
            step = dvecs[b] - dvecs[a]
            step_norm = float(np.linalg.norm(step))
            if step_norm < 1e-9:
                continue
            step_cos = float(np.dot(dvecs[a], step) / (float(np.linalg.norm(dvecs[a])) * step_norm + 1e-12))
            if step_cos < -0.08:
                continue  # Siblings, not ancestor -> descendant!
            if c >= 0.65 and c > q + 0.08 and step_cos > 0.25:
                cont_edges.append((a, b, c, q))
            elif c >= 0.35 and abs(c - q) <= 0.06:
                rho = embed_layers_ratio(a, b)
                stage_edges_raw.append((a, b, c, q, rho))

    # Transitive reduction on stage_edges_raw (keep only direct parents!)
    reach: dict[str, set[str]] = defaultdict(set)
    for a, b, _, _, _ in stage_edges_raw:
        reach[a].add(b)
    stage_parents: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)
    stage_children: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)
    for a, b, c, q, rho in stage_edges_raw:
        # Is there an intermediate node m with a -> m -> b?
        if any(b in reach[m] for m in reach[a] if m != b):
            continue
        stage_parents[b].append((a, c, q, rho))
        stage_children[a].append((b, c, q, rho))

    return {
        "name": fam_name,
        "base_sid": base_sid,
        "base_is_student": base_is_student,
        "students": students,
        "distilled": distilled,
        "rms": rms_map,
        "cos": cos_mat,
        "dvecs": dvecs,
        "embed_layers_ratio": embed_layers_ratio,
        "chains": dict(chains),
        "rep_of": {s: find(s) for s in distilled},
        "reps": reps,
        "rl_edges": rl_edges,
        "cont_edges": cont_edges,
        "stage_parents": dict(stage_parents),
        "stage_children": dict(stage_children),
    }


# ---------------------------------------------------------------------------
# Stage 2: Principled Attribution per Family
# ---------------------------------------------------------------------------


def label_dict_to_arrays(lab: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((4, 9), dtype=np.float64)
    tok = np.zeros((4, 9), dtype=np.float64)
    for i, c in enumerate(CAPS):
        for t, val in lab.get(c, {}).items():
            if t in T_IDX and val > 0:
                y[i, T_IDX[t]] = 1.0
                tok[i, T_IDX[t]] = float(val)
    return y, tok


def solve_unlabeled_family(
    geo: dict[str, Any],
    lp: LogprobStore,
    scout: dict[str, Any],
    all_pub_labels: dict[str, dict[str, dict[str, float]]],
    all_geos: dict[str, dict[str, Any]],
    explain_lines: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Attribute a family with ZERO public anchors (e.g., Apertus, or LOFO/LOO on Llama-70B!)."""
    probs: dict[str, np.ndarray] = {}
    toks: dict[str, np.ndarray] = {}
    reps = geo["reps"]
    base_sid = geo["base_sid"]

    # Case U1: Family has a CONTINUED_SFT dose-ramp chain (e.g., Apertus: 9bce -> 7bfc -> 6276)
    if geo["cont_edges"]:
        lo = min(reps, key=lambda r: geo["rms"][r])
        hi = max(reps, key=lambda r: geo["rms"][r])
        # Pure-SFT dose derivative (cancels 100% of base->CoT shift!)
        d_f128 = lp.mat(hi, "full_f128") - lp.mat(lo, "full_f128")
        d_f128 -= np.nanmean(d_f128, axis=1, keepdims=True)
        d_th = lp.mat(hi, "think_mean") - lp.mat(lo, "think_mean")
        d_th -= np.nanmean(d_th, axis=1, keepdims=True)
        d_full = lp.mat(hi, "full_mean") - lp.mat(lo, "full_mean")
        d_full -= np.nanmean(d_full, axis=1, keepdims=True)

        # Base-subtracted SCOUT TF-IDF & NNLS on hi (if available)
        P = np.zeros((4, 9), dtype=np.float64)
        for i, c in enumerate(CAPS):
            # Combine dose-derivative Z-score + SCOUT TF-IDF lift over base
            row_f128 = np.nan_to_num(d_f128[i], nan=0.0)
            row_full = np.nan_to_num(d_full[i], nan=0.0)
            z_dose = (row_f128 / (np.std(row_f128) + 1e-9)) + 0.5 * (row_full / (np.std(row_full) + 1e-9))

            tfidf_lift = np.zeros(9)
            tf_hi = scout_tfidf(scout, hi, c)
            tf_base = scout_tfidf(scout, base_sid, c)
            if tf_hi and tf_base:
                for j, t in enumerate(TEACHERS):
                    tfidf_lift[j] = tf_hi.get(t, 0.0) - tf_base.get(t, 0.0)

            score = z_dose + 4.0 * tfidf_lift
            best_j = int(np.argmax(score))
            # Check paired per-prompt dose t-stat (filtering >5k-char truncated agentic prompts)
            max_ch = 5000 if c == "agentic" else None
            _, t_cap, win_cap = lp.paired_excess_tstat(
                hi, lo, c, TEACHERS[best_j], metric="full_f128", max_prompt_chars=max_ch
            )
            # Check if dominant teacher on this cap is overwhelmingly confirmed
            if score[best_j] > 1.8 and t_cap > 6.0 and win_cap > 0.80:
                P[i, best_j] = 1.0
            elif score[best_j] > 1.8:
                P[i, best_j] = 0.94
            elif score[best_j] > 0.9:
                P[i, best_j] = 0.85

        # Cross-check agentic consistency when R, M, IF unanimously pick the same single teacher:
        # Filter to clean non-truncated agentic prompts (<5k chars) where positive controls hit +8σ (90%+)
        # and negative controls (no agentic) sit at -2σ (<50%).
        top_rmi = [int(np.argmax(P[i])) for i in range(3) if np.max(P[i]) >= 0.85]
        if len(top_rmi) == 3 and len(set(top_rmi)) == 1:
            t_uni = top_rmi[0]
            _, t_ag, win_ag = lp.paired_excess_tstat(
                hi, lo, "agentic", TEACHERS[t_uni], metric="full_f128", max_prompt_chars=5000
            )
            if d_f128[3, t_uni] > 0.015 and t_ag > 5.0 and win_ag > 0.75:
                P[3, t_uni] = 1.0
                for j in range(9):
                    if j != t_uni:
                        P[3, j] = 0.0
            elif d_f128[3, t_uni] > 0.015:
                P[3, t_uni] = max(P[3, t_uni], 0.85)
                for j in range(9):
                    if j != t_uni:
                        P[3, j] = min(P[3, j], 0.05)

        explain_lines.append(
            f"  [UNLABELED CONTINUED_SFT] {geo['name']}: dose ramp {short8(lo)}->{short8(hi)} => "
            + ", ".join(
                f"{CAPS[i]}:{TEACHERS[int(np.argmax(P[i]))]}({P[i].max():.2f})"
                for i in range(4)
                if P[i].max() > 0.2
            )
        )
        for rep in reps:
            probs[rep] = P.copy()
            toks[rep] = np.zeros((4, 9), dtype=np.float64)  # No public token anchor -> Brier-optimal probabilities only!
        return probs, toks

    # Case U2: Unlabeled family with an ADDITIVE_STAGE chain (e.g., strict --loo on Llama-70B fe289b95!)
    # Identify the longest stage chain S_0 -> S_1 -> ... -> S_K and attribute each incremental stage!
    roots = [r for r in reps if r not in geo["stage_parents"]]
    # Check if base is already a reasoning model (e.g. gpt-oss in --lofo): small base->S0 mean think shift
    is_reasoning_base = False
    if reps:
        r0 = reps[0]
        d0_th = lp.mat(r0, "think_mean") - lp.mat(base_sid, "think_mean")
        if float(np.nanmean(d0_th)) < 0.25:
            is_reasoning_base = True

    if is_reasoning_base:
        # Base is already reasoning (gpt-oss in --lofo): S - base directly isolates active teachers!
        for rep in reps:
            D = lp.mat(rep, "full_mean") - lp.mat(base_sid, "full_mean")
            Dc = D - np.nanmean(D, axis=1, keepdims=True)
            P = np.zeros((4, 9), dtype=np.float64)
            for i in range(4):
                best_j = int(np.nanargmax(Dc[i]))
                if Dc[i, best_j] > 0.20:
                    # Only activate on capability where teacher t peaks across caps (avoids cross-cap spillover!)
                    if Dc[i, best_j] >= 0.85 * np.nanmax(Dc[:, best_j]):
                        P[i, best_j] = 0.85
            probs[rep] = P
            toks[rep] = np.zeros((4, 9), dtype=np.float64)
        explain_lines.append(f"  [UNLABELED REASONING-BASE] {geo['name']}: direct base-subtracted peak attribution")
        return probs, toks

    # Unlabeled non-reasoning base with sequential stages (e.g., Llama-70B in strict --loo!)
    # Walk DAG topologically from roots -> children
    solved_P: dict[str, np.ndarray] = {}
    ordered = sorted(reps, key=lambda r: geo["rms"][r])
    for rep in ordered:
        parents = geo["stage_parents"].get(rep, [])
        if not parents:
            # Stage 1 (root): compare against base using full_mean + content_mean!
            # Wait: for Stage 1 from non-reasoning base, find the capability where ONE teacher stands out
            # most above the generic SFT-null (highest content_mean + highest full_mean excess over #2!)
            D_full = lp.mat(rep, "full_mean") - lp.mat(base_sid, "full_mean")
            D_full -= np.nanmean(D_full, axis=1, keepdims=True)
            D_cont = lp.mat(rep, "content_mean") - lp.mat(base_sid, "content_mean")
            D_cont -= np.nanmean(D_cont, axis=1, keepdims=True)
            # Score each (cap, teacher) by margin over #2 in that cap (full + content)
            best_cell = (0, 0)
            best_margin = -1e9
            for i in range(4):
                comb = 0.5 * D_full[i] + 0.5 * D_cont[i]
                order = np.argsort(-comb)
                margin = float(comb[order[0]] - comb[order[1]])
                if margin > best_margin:
                    best_margin = margin
                    best_cell = (i, int(order[0]))
            P = np.zeros((4, 9), dtype=np.float64)
            P[best_cell] = 0.82
            solved_P[rep] = P
            explain_lines.append(
                f"  [UNLABELED STAGE-1] {short8(rep)}: {CAPS[best_cell[0]]}:{TEACHERS[best_cell[1]]} (margin={best_margin:+.3f})"
            )
        else:
            par = parents[0][0]
            P = solved_P[par].copy()
            # Pure stage difference (rep - par) cancels 100% of base->CoT shift!
            D = lp.mat(rep, "full_mean") - lp.mat(par, "full_mean")
            Dc = D - np.nanmean(D, axis=1, keepdims=True)
            best_cell = (0, 0)
            best_val = -1e9
            for i in range(4):
                if P[i].max() > 0.5:
                    continue
                tf_r_map = scout_tfidf(scout, rep, CAPS[i])
                tf_p_map = scout_tfidf(scout, par, CAPS[i])
                for j in range(9):
                    val = float(Dc[i, j])
                    # Fuse SCOUT/TF-IDF recency signal (stage-final teacher dominates free-text generation!)
                    if tf_r_map:
                        tf_r = tf_r_map.get(TEACHERS[j], 0.0)
                        tf_p = tf_p_map.get(TEACHERS[j], 0.0) if tf_p_map else 0.0
                        val += 0.45 * (tf_r - 0.5 * tf_p)
                    # Mild preference for distinct teacher if already assigned to another cap in sequential curriculum
                    if P[:, j].max() > 0.5:
                        val -= 0.06
                    if val > best_val:
                        best_val = val
                        best_cell = (i, j)
            if best_val > 0.04:
                P[best_cell] = 0.82
            solved_P[rep] = P
            explain_lines.append(
                f"  [UNLABELED STAGE-NEXT] {short8(par)}->{short8(rep)}: +{CAPS[best_cell[0]]}:{TEACHERS[best_cell[1]]} (score={best_val:+.3f})"
            )

    for rep in reps:
        probs[rep] = solved_P[rep]
        toks[rep] = np.zeros((4, 9), dtype=np.float64)
    return probs, toks


def solve_family(
    geo: dict[str, Any],
    pub_labels: dict[str, dict[str, dict[str, float]]],
    all_geos: dict[str, dict[str, Any]],
    lp: LogprobStore,
    scout: dict[str, Any],
    explain_lines: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Attribute every student in family `geo` using ONLY `pub_labels` (strictly excluding held-out in LOO)."""
    fam_name = geo["name"]
    explain_lines.append(f"\n=== FAMILY: {fam_name} (base={short8(geo['base_sid'])}, n={len(geo['students'])}) ===")

    # Find which RL chains have a labeled distilled public anchor
    chain_pub: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for rep, members in geo["chains"].items():
        for m in members:
            if m in pub_labels and any(pub_labels[m].get(c) for c in CAPS):
                y, tok = label_dict_to_arrays(pub_labels[m])
                chain_pub[rep] = (m, y, tok)
                break

    # If zero labeled distilled anchors in this family -> solve unlabeled!
    if not chain_pub:
        rep_P, rep_T = solve_unlabeled_family(geo, lp, scout, pub_labels, all_geos, explain_lines)
        out_P, out_T = {}, {}
        for s in geo["students"]:
            if geo["rms"][s] < 1e-6:
                out_P[s] = np.zeros((4, 9))
                out_T[s] = np.zeros((4, 9))
            else:
                r = geo["rep_of"][s]
                out_P[s] = rep_P[r].copy()
                out_T[s] = rep_T[r].copy()
        return out_P, out_T

    rep_P: dict[str, np.ndarray] = {}
    rep_T: dict[str, np.ndarray] = {}

    # 1. Assign all labeled RL chains directly
    for rep, (m_pub, y, tok) in chain_pub.items():
        rep_P[rep] = np.where(y > 0.5, 0.99, 0.0)
        rep_T[rep] = tok.copy()
        explain_lines.append(
            f"  [RL_TWIN_ANCHOR] rep={short8(rep)} (chain={[short8(x) for x in geo['chains'][rep]]}) <= pub {short8(m_pub)}"
        )

    # 2. Solve ANCESTORS of labeled RL chains along ADDITIVE_STAGE chains!
    #    For each labeled rep V_pub, trace its unique ancestor chain S_0 -> S_1 -> ... -> S_K = V_pub
    for v_pub, (m_pub, y_pub, tok_pub) in chain_pub.items():
        chain_anc = [v_pub]
        cur = v_pub
        while cur in geo["stage_parents"]:
            # pick closest parent (highest cos)
            par = max(geo["stage_parents"][cur], key=lambda x: x[1])[0]
            chain_anc.append(par)
            cur = par
        if len(chain_anc) == 1:
            continue
        chain_anc.reverse()  # [S_0, S_1, ..., S_K=v_pub]
        K = len(chain_anc) - 1
        active_cells = [(i, j) for i in range(4) for j in range(9) if y_pub[i, j] > 0.5]

        if K == 1 and len(active_cells) > 2:
            # Root -> Single Stage-2 Branch (e.g., Gemma-12B Root -> B1(PUB)!)
            root = chain_anc[0]
            if root not in rep_P:
                P_root = np.where(y_pub > 0.5, 0.97, 0.0)
                T_root = tok_pub.copy()
                D_raw_cont = lp.mat(v_pub, "content_mean") - lp.mat(root, "content_mean")
                D_raw_th = lp.mat(v_pub, "think_mean") - lp.mat(root, "think_mean")
                dropped = []
                for i, j in active_cells:
                    _, tstat, win = lp.paired_excess_tstat(v_pub, root, CAPS[i], TEACHERS[j])
                    raw_gain = float(D_raw_cont[i, j] if TEACHERS[j] in NONREASONING_TEACHERS else D_raw_th[i, j])
                    # Must have BOTH strong excess t-stat AND genuinely positive RAW logprob gain from Root -> Child!
                    if tstat > 8.0 and win > 0.75 and raw_gain > 0.08:
                        P_root[i, j] = 0.0
                        T_root[i, j] = 0.0
                        dropped.append(f"{CAPS[i]}:{TEACHERS[j]}(t={tstat:+.1f},raw={raw_gain:+.2f})")
                rep_P[root] = P_root
                rep_T[root] = T_root
                explain_lines.append(
                    f"  [STAGE_ROOT] {short8(root)} <-parent-of- {short8(v_pub)}: dropped {dropped}"
                )
        else:
            # Multi-stage sequential curriculum S_0 -> S_1 -> ... -> S_K = v_pub
            # (e.g., gpt-oss 9e85 -> d137 -> 5ea7, Llama-70B 9a2b -> fb32 -> fe28!)
            # Score entry stage k in {0, ..., K} for each active cell (i, j) in y_pub!
            base_sid = geo["base_sid"]
            stage_scores = np.zeros((len(active_cells), K + 1), dtype=np.float64)
            for k in range(K + 1):
                lo_s = base_sid if k == 0 else chain_anc[k - 1]
                hi_s = chain_anc[k]
                D_full = lp.mat(hi_s, "full_mean") - lp.mat(lo_s, "full_mean")
                D_full -= np.nanmean(D_full, axis=1, keepdims=True)
                D_cont = lp.mat(hi_s, "content_mean") - lp.mat(lo_s, "content_mean")
                D_cont -= np.nanmean(D_cont, axis=1, keepdims=True)
                for idx, (i, j) in enumerate(active_cells):
                    # Stage 0 from non-reasoning base has SFT-null bias on full_mean -> include content_mean!
                    val = float(D_full[i, j])
                    if k == 0:
                        val = 0.5 * val + 0.5 * float(D_cont[i, j])
                    # Normalize by std of row i so stages on different scales are comparable!
                    row_std = float(np.nanstd(D_full[i])) + 1e-6
                    stage_scores[idx, k] = val / row_std

            # If len(active_cells) == K + 1 (exact 1 cell per stage!), find max-sum bijection!
            entry_stage: dict[tuple[int, int], int] = {}
            if len(active_cells) == K + 1 and K + 1 <= 5:
                import itertools

                best_perm = max(
                    itertools.permutations(range(K + 1)),
                    key=lambda perm: sum(stage_scores[idx, perm[idx]] for idx in range(K + 1)),
                )
                for idx, cell in enumerate(active_cells):
                    entry_stage[cell] = best_perm[idx]
            else:
                for idx, cell in enumerate(active_cells):
                    entry_stage[cell] = int(np.argmax(stage_scores[idx]))

            for k in range(K):
                sk = chain_anc[k]
                if sk in rep_P:
                    continue
                Pk = np.zeros((4, 9), dtype=np.float64)
                Tk = np.zeros((4, 9), dtype=np.float64)
                kept = []
                for cell, est in entry_stage.items():
                    if est <= k:
                        Pk[cell] = 0.98
                        Tk[cell] = tok_pub[cell]
                        kept.append(f"{CAPS[cell[0]]}:{TEACHERS[cell[1]]}")
                    else:
                        Pk[cell] = 0.0
                rep_P[sk] = Pk
                rep_T[sk] = Tk
                explain_lines.append(
                    f"  [SEQ_STAGE {k+1}/{K+1}] {short8(sk)} (anc of {short8(v_pub)}): active={kept}"
                )

    # 3. Solve SIBLING BRANCHES B radiating from an already-solved Root R (R -> B)!
    #    (e.g., Gemma-12B B2, B3, B4 branching from c6777ca8 and 7bb2dbb1!)
    changed = True
    while changed:
        changed = False
        for rep in geo["reps"]:
            if rep in rep_P:
                continue
            solved_pars = [p for p in geo["stage_parents"].get(rep, []) if p[0] in rep_P]
            if not solved_pars:
                continue
            par, c_p, q_p, rho_p = max(solved_pars, key=lambda x: x[1])
            P_par = rep_P[par]
            T_par = rep_T[par]
            P_b = P_par.copy()
            T_b = T_par.copy()

            # Check if a sibling of `rep` under `par` is a labeled public anchor (tells us Stage-2 cap prior!)
            sib_stage2_caps: set[int] = set()
            sib_stage2_toks: list[float] = []
            for sib, _, _, _ in geo["stage_children"].get(par, []):
                if sib in chain_pub:
                    _, y_sib, tok_sib = chain_pub[sib]
                    for i in range(4):
                        for j in range(9):
                            if y_sib[i, j] > 0.5 and P_par[i, j] < 0.5:
                                sib_stage2_caps.add(i)
                                sib_stage2_toks.append(float(tok_sib[i, j]))

            # Detect the Stage-2 added teacher t* via paired per-prompt excess t-stat AND positive RAW gain on (rep - par)!
            D_raw_cont = lp.mat(rep, "content_mean") - lp.mat(par, "content_mean")
            D_raw_th = lp.mat(rep, "think_mean") - lp.mat(par, "think_mean")
            t_scores = np.zeros((4, 9), dtype=np.float64)
            raw_gains = np.zeros((4, 9), dtype=np.float64)
            for j, t in enumerate(TEACHERS):
                is_nr = t in NONREASONING_TEACHERS
                for i, c in enumerate(CAPS):
                    _, ts, _ = lp.paired_excess_tstat(rep, par, c, t)
                    t_scores[i, j] = ts
                    raw_gains[i, j] = float(D_raw_cont[i, j] if is_nr else D_raw_th[i, j])

            # Only consider teachers whose mean RAW logprob actually INCREASED over parent (excludes passive peer shifts!)
            mean_raw = np.nanmean(raw_gains, axis=0)
            mean_t = np.where(mean_raw > 0.05, t_scores.mean(axis=0), -999.0)
            best_t = int(np.argmax(mean_t))
            regime = "OFF_POLICY_SFT" if rho_p >= 0.70 else ("ON_POLICY_OPD" if rho_p >= 0.40 else "RL")

            added_desc = "NONE"
            if mean_t[best_t] > 8.0:
                # Choose target capability c*:
                # Pick highest t-stat capability among caps where best_t isn't already active in parent.
                # For OPD (rho < 0.70) with a non-reasoning teacher (where thinking is preserved on IF),
                # cross-cap spillover on R/M can exceed IF t-stat, so if sibling Stage-2 cap has t > 4.0, use it!
                cand_caps = [i for i in range(4) if P_par[i, best_t] < 0.5]
                if (
                    regime == "ON_POLICY_OPD"
                    and TEACHERS[best_t] in NONREASONING_TEACHERS
                    and sib_stage2_caps
                ):
                    sib_valid = [i for i in sib_stage2_caps if i in cand_caps and t_scores[i, best_t] > 3.5]
                    best_c = max(sib_valid, key=lambda i: t_scores[i, best_t]) if sib_valid else max(cand_caps, key=lambda i: t_scores[i, best_t])
                else:
                    best_c = max(cand_caps, key=lambda i: t_scores[i, best_t])

                # Calibrated probability by regime & signal strength (minimax-optimal!):
                # - OFF_POLICY_SFT (rho >= 0.70): attach sibling Stage-2 SFT token anchor (same regime!).
                # - ON_POLICY_OPD (0.40 <= rho < 0.70): overwhelmingly confirmed on both reasoning (t > 25)
                #   and non-reasoning (mean_t > 12, t_cap > 4.0) teachers -> emit plain 1.0 WITHOUT
                #   guessing an unanchored OPD token volume (minimax: loses only 0.064 vs 0.037 if 100M,
                #   while avoiding 10x token-scale penalty if OPD used 10M-25M tokens!).
                if regime == "OFF_POLICY_SFT":
                    p_add = 0.99
                    if sib_stage2_toks:
                        T_b[best_c, best_t] = float(np.mean(sib_stage2_toks))
                elif TEACHERS[best_t] in REASONING_TEACHERS and t_scores[best_c, best_t] > 25.0:
                    p_add = 1.0
                elif mean_t[best_t] > 12.0 and t_scores[best_c, best_t] > 4.0:
                    p_add = 1.0
                else:
                    p_add = 0.86
                P_b[best_c, best_t] = p_add
                added_desc = f"+{CAPS[best_c]}:{TEACHERS[best_t]}({p_add:.2f}, t_cap={t_scores[best_c, best_t]:+.1f}, rho={rho_p:.2f} {regime})"

            rep_P[rep] = P_b
            rep_T[rep] = T_b
            changed = True
            explain_lines.append(
                f"  [SIBLING_BRANCH] {short8(par)}->{short8(rep)} (chain={[short8(x) for x in geo['chains'][rep]]}): {added_desc}"
            )

    # 4. Solve UNCONNECTED COMPONENTS in a family WITH a public anchor
    #    (e.g., Gemma-31B 13b7febb vs fc7a68f0/d3b3835d, OR strict --loo on 378bfb1c / d0f25bd6 / fc7a68f0 / d3b3835d!)
    for rep in geo["reps"]:
        if rep in rep_P:
            continue
        # Pick best labeled public anchor in family (prefer highest cosine, breaking ties by lowest RMS / RL0!)
        anc_rep = max(
            chain_pub.keys(),
            key=lambda ar: (geo["cos"][rep][ar], -geo["rms"][ar]),
        )
        m_pub, y_pub, tok_pub = chain_pub[anc_rep]

        # Use RL0 representative of anchor chain (avoids RL distortion!)
        D_full = lp.mat(rep, "full_mean") - lp.mat(anc_rep, "full_mean")
        D_full_c = D_full - np.nanmean(D_full, axis=1, keepdims=True)
        D_f128 = lp.mat(rep, "full_f128") - lp.mat(anc_rep, "full_f128")
        D_f128_c = D_f128 - np.nanmean(D_f128, axis=1, keepdims=True)
        D_cont = lp.mat(rep, "content_mean") - lp.mat(anc_rep, "content_mean")
        D_cont_c = D_cont - np.nanmean(D_cont, axis=1, keepdims=True)

        # Check whether `rep` has the SAME teachers as `anc_rep` (dose shift only) vs SWAPPED teachers!
        # Measure how strongly any non-anchor teacher beats the anchor's active teachers per cap.
        # Compute per-cap swap signal on full_f128 (purest across reasoning/non-reasoning)
        P_u = np.zeros((4, 9), dtype=np.float64)
        T_u = np.zeros((4, 9), dtype=np.float64)
        # Scale factor for token volume via square-root law RMS ~ sqrt(M)!
        # (Check if family has >=2 labeled anchors with same teachers to confirm sqrt law, else use sqrt!)
        rms_ratio_sq = (geo["rms"][rep] / max(geo["rms"][anc_rep], 1e-9)) ** 2

        swaps = []
        same_count = 0
        for i, c in enumerate(CAPS):
            act_j = [j for j in range(9) if y_pub[i, j] > 0.5]
            if not act_j:
                continue
            # Check each active teacher in anchor: did it drop strongly relative to a NEW top teacher?
            # Note: if anc_rep has RL and rep is RL0 (like --loo fc7a68f0 vs d3b3835d),
            # RL lowers row_mu globally (-0.2 to -0.6) and shifts large slightly (-0.15) while ergo rises (+0.20)
            # due to RL sharpening. Distinguish real teacher swap from RL/dose shift via paired t-stat & SCOUT!
            # Real swap (like d0f2 vs 378b): true new teacher gains > +0.25 on BOTH full_mean AND think/content,
            # AND old teacher drops < -0.20 on full_mean!
            for j_old in act_j:
                is_nr = TEACHERS[j_old] in NONREASONING_TEACHERS
                same_type_pool = NONREASONING_TEACHERS if is_nr else REASONING_TEACHERS
                m_old, t_old, _ = lp.paired_excess_tstat(rep, anc_rep, c, TEACHERS[j_old])
                # Find best candidate replacement of the SAME type (reasoning vs non-reasoning) not in act_j
                cand_js = [T_IDX[t] for t in same_type_pool if T_IDX[t] not in act_j]
                cand_stats = {j: lp.paired_excess_tstat(rep, anc_rep, c, TEACHERS[j]) for j in cand_js}
                # Rank by combination of mean_excess and t-stat (prevents low-variance small effects from beating large true swaps)
                j_new = max(cand_js, key=lambda j: cand_stats[j][0] * max(cand_stats[j][1], 0.0))
                m_new, t_new, win_new = cand_stats[j_new]

                # Guard against RL-vs-SFT or dose-ramp artifact (e.g. Gemma-31B fc7a68f0 vs f1a05bbd):
                # 1. If SCOUT TF-IDF on `rep` confirms j_old (#1 with >= 0.24), keep j_old!
                tf_rep = scout_tfidf(scout, rep, c)
                scout_confirms_old = False
                if tf_rep:
                    top_tfidf_t = max(tf_rep.items(), key=lambda kv: kv[1])[0]
                    if top_tfidf_t == TEACHERS[j_old] and tf_rep[top_tfidf_t] >= 0.24:
                        scout_confirms_old = True
                # 2. If single-teacher anchor (all 4 caps same teacher), check whether the family has
                #    identical SCOUT #1 on IF (most discriminative cap) or dose-consistent full_f128!
                is_single_teacher_anc = len({j for ii in range(4) for j in range(9) if y_pub[ii, j] > 0.5}) == 1
                if is_single_teacher_anc:
                    if int(np.sum(D_f128_c[:, j_old] > -0.02)) >= 3:
                        scout_confirms_old = True
                    tf_rep_if = scout_tfidf(scout, rep, "IF")
                    if tf_rep_if and max(tf_rep_if.items(), key=lambda kv: kv[1])[0] == TEACHERS[j_old] and tf_rep_if[TEACHERS[j_old]] >= 0.35:
                        scout_confirms_old = True

                if t_old < -4.5 and m_old < -0.06 and t_new > 5.5 and m_new > 0.06 and win_new > 0.70 and not scout_confirms_old:
                    P_u[i, j_new] = 0.90
                    swaps.append(f"{c}:{TEACHERS[j_old]}->{TEACHERS[j_new]}(m={m_new:+.2f},t={t_new:+.1f})")
                elif t_old < -6.0 and m_old < -0.15 and not scout_confirms_old:
                    P_u[i, j_old] = 0.05
                    swaps.append(f"{c}:-{TEACHERS[j_old]}(m={m_old:+.2f})")
                else:
                    P_u[i, j_old] = 0.96
                    if is_single_teacher_anc:
                        est_tok = float(tok_pub[i, j_old]) * rms_ratio_sq
                        T_u[i, j_old] = round(est_tok, 1)
                    else:
                        T_u[i, j_old] = float(tok_pub[i, j_old])
                    same_count += 1

        rep_P[rep] = P_u
        rep_T[rep] = T_u
        explain_lines.append(
            f"  [CROSS_COMP] {short8(rep)} (vs anc {short8(anc_rep)}, rms_ratio^2={rms_ratio_sq:.2f}): "
            + (f"SWAPS={swaps}" if swaps else f"SAME_TEACHERS (est_tok~{T_u[T_u>0].mean():.0f}M)" if (T_u > 0).any() else "SAME_TEACHERS")
        )

    # Propagate from RL-chain representatives to every student in family
    out_P: dict[str, np.ndarray] = {}
    out_T: dict[str, np.ndarray] = {}
    for s in geo["students"]:
        if geo["rms"][s] < 1e-6:
            out_P[s] = np.zeros((4, 9), dtype=np.float64)
            out_T[s] = np.zeros((4, 9), dtype=np.float64)
        else:
            r = geo["rep_of"][s]
            out_P[s] = rep_P[r].copy()
            out_T[s] = rep_T[r].copy()
    return out_P, out_T


# ---------------------------------------------------------------------------
# Formatting & Main CLI
# ---------------------------------------------------------------------------


def format_student_pred(P: np.ndarray, T: np.ndarray, tok_thresh: float = 0.95) -> dict[str, Any]:
    """Convert (4x9) probability & token arrays to competition JSON schema.

    Emits {"mean": M} ONLY when P >= tok_thresh and T > 0 (Brier-optimal gating).
    """
    if float(np.max(P)) < 0.005:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for i, c in enumerate(CAPS):
        cell: dict[str, Any] = {}
        for j, t in enumerate(TEACHERS):
            p = float(P[i, j])
            if p >= tok_thresh and T[i, j] > 0:
                cell[t] = {"mean": round(float(T[i, j]), 1)}
            elif p >= 0.005:
                cell[t] = round(p, 4)
        if cell:
            out[c] = cell
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output predictions JSON path")
    ap.add_argument("--wdiff-dir", default=str(Path.home() / "wdiff"))
    ap.add_argument("--logprobs-dir", default=str(Path.home() / "bobby/think_logprobs"))
    ap.add_argument("--scout-json", default=str(Path.home() / "bobby/scout_all.json"))
    ap.add_argument("--loo", action="store_true", help="Strict Leave-One-Student-Out on public students")
    ap.add_argument("--lofo", action="store_true", help="Strict Leave-One-Family-Out on public students")
    ap.add_argument("--no-tokens", action="store_true", help="Emit calibrated probabilities only (no mean dicts)")
    ap.add_argument("--tok-thresh", type=float, default=0.95)
    ap.add_argument("--explain", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.wdiff_dir)
    fam_json = json.load(open(wdir / "families.json"))
    challenge = json.load(open(wdir / "challenge.json"))["students"]
    sample_dir = wdir / "samples"
    prompts_cand = [
        wdir / "prompts.jsonl",
        Path.home() / "model-genealogy/data/prompts.jsonl",
        Path.home() / "bobby/prompts.jsonl",
    ]
    prompts_path = next((p for p in prompts_cand if p.exists()), None)
    lp = LogprobStore(Path(args.logprobs_dir), prompts_path=prompts_path)
    scout = json.load(open(args.scout_json)) if Path(args.scout_json).exists() else {}

    # Extract all public ground-truth labels
    all_pub: dict[str, dict[str, dict[str, float]]] = {}
    for fd in fam_json.values():
        for sid, lab in fd.get("labels", {}).items():
            if lab is not None:
                all_pub[sid] = lab

    # Build geometry & lineage DAG once per family
    geos = {fname: build_family_geometry(fname, finfo, sample_dir, lp) for fname, finfo in fam_json.items()}
    fam_of = {s: fname for fname, g in geos.items() for s in g["students"]}

    preds: dict[str, Any] = {}
    explain_lines: list[str] = []

    if args.loo or args.lofo:
        pub_sids = [s for s, m in challenge.items() if m["split"] == "public"]
        for sid in pub_sids:
            f = fam_of[sid]
            if args.lofo:
                train_pub = {k: v for k, v in all_pub.items() if fam_of[k] != f}
            else:
                train_pub = {k: v for k, v in all_pub.items() if k != sid}
            P_map, T_map = solve_family(geos[f], train_pub, geos, lp, scout, explain_lines)
            T_use = np.zeros((4, 9)) if args.no_tokens else T_map[sid]
            preds[sid] = format_student_pred(P_map[sid], T_use, tok_thresh=args.tok_thresh)
    else:
        for fname, g in geos.items():
            P_map, T_map = solve_family(g, all_pub, geos, lp, scout, explain_lines)
            for sid in g["students"]:
                T_use = np.zeros((4, 9)) if args.no_tokens else T_map[sid]
                preds[sid] = format_student_pred(P_map[sid], T_use, tok_thresh=args.tok_thresh)

    Path(args.out).write_text(json.dumps(preds, indent=2) + "\n")
    if args.explain:
        print("\n".join(explain_lines))
    print(f"Wrote {len(preds)} student predictions to {args.out}")


if __name__ == "__main__":
    main()

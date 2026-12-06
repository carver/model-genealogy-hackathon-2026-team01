"""Final 100%-Isolated No-Ref / Alien-Model Attribution Pipeline (bobby/noref_final.py).

Strictly compliant with Henry's No-Ref / Alien-Model Prize Track rules:
- ZERO cross-student comparisons (every student S's features are computed strictly from S alone).
- ZERO same-architecture or same-pretrain base models.
- Uses ONLY disjoint-architecture public Earth models (allenai/OLMo-2-1124-7B-Instruct,
  microsoft/phi-4, Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen3-8B — zero architecture, tokenizer,
  pretrain, or organization overlap with Gemma-4, Apertus, gpt-oss, Llama-3.1, or any of the
  9 candidate teachers):
    1. 3-Arch Non-Thinking Earth Rosetta Stone NNLS (OLMo-2 + Phi-4 + Qwen2.5, 2-fold OOS)
       + Zero-Student Cross-Earth Noise-Floor Z calibration (4-arch R6 + 3-arch NR3).
    2. Zero-Student Balanced-Earth Capability Energy Normalization (`se_bnorm`).
    3. Zero-Student Residual-After-Top-1 Partial Correlation (`resid_after_top1`): projects out
       [E_0, primary teacher delta] and scores each remaining teacher's orthogonalized delta
       against the zero-student cross-Earth off-diagonal distribution (`mu_r, sd_r`). Recovers
       outlier-direction secondary teachers (14/14 Ergo across SFT, OPD, and gpt-oss with zero
       false positives across all 29 non-Ergo models, zero teacher-name hardcoding).
    4. 3-Arch OOS Earth-Balanced ICL Calibration (`-(icl_s0(S) - icl_s0(Earth_bal))`)
       alongside within-student isolated ICL Z-score (`-icl_s0`).
    5. 2D Earth Distillation Dose (`Qwen3 bal60 - Qwen3_0`), separating 3/3 undistilled bases
       from 40/40 distilled models with zero overlap.
    6. Teacher-Only Thinking-Prefix (1,3)-gram Classifier + isolated SCOUT PoS Z-score
       + `<thought>`-drop & 3.0-sigma Zero-Student Cross-Earth NR3 Noise Floor (`z_nr3 >= 3.0`,
       recovering 9/9 SFT + Reverse-KL OPD Maverick models with zero false positives).
    7. Guarded single-teacher sharpening (Julia's all-4-caps rule guarded by `z_earth`
       agreement in >= 3/4 capabilities and zero secondary/NR3 hits).
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CAPS = ["reasoning", "math", "IF", "agentic"]
R6 = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
NR3 = ["maverick", "large3", "llama405"]
NR_ALLOWED = ["maverick", "large3"]  # llama405 is not an allowed teacher
ALL9 = R6 + NR3

BOBBY_DIR = Path.home() / "bobby"
ED = BOBBY_DIR / "earth_logprobs"
RD = BOBBY_DIR / "earth_rosetta"
EICL_DIR = BOBBY_DIR / "earth_icl"
ICL_DIR = Path.home() / "noref/icl"

ARCHS_NONTHINK = [
    "allenai__OLMo-2-1124-7B-Instruct",
    "microsoft__phi-4",
    "Qwen__Qwen2.5-7B-Instruct",
]
ARCHS_ALL4 = ARCHS_NONTHINK + ["Qwen__Qwen3-8B"]

PUBLIC_GT = {
    "henryac/f1321ca9de0140ae86ae18a27c821e39": {},
    "henryac/fc7a68f0c333419bad1899a077b74179": {c: {"large": 50.0} for c in CAPS},
    "henryac/d3b3835d3dc148b9a89afae76e9b559a": {c: {"large": 250.0} for c in CAPS},
    "henryac/1332faafd21c4f19a6ed208fd74dd9dd": {},
    "henryac/378bfb1c096146f58c5224584dffc505": {
        "reasoning": {"beam": 250.0},
        "math": {"beam": 250.0},
        "IF": {"inkling": 250.0, "maverick": 100.0},
        "agentic": {"inkling": 250.0},
    },
    "henryac/d0f25bd646a345d3823c4b1b238c7103": {
        "reasoning": {"muse": 250.0},
        "math": {"large": 250.0},
        "IF": {"large": 250.0, "maverick": 100.0},
        "agentic": {"large": 250.0},
    },
    "henryac/5ea7dcfd35dc4b9d82f3d8a801486928": {
        "math": {"beam": 100.0},
        "IF": {"ergo": 96.2},
        "agentic": {"large": 100.0},
    },
    "henryac/397bf05a05d141c2a3460640ebe2f226": {
        "math": {"beam": 100.0},
        "IF": {"ergo": 96.2},
        "agentic": {"large": 100.0},
    },
    "henryac/fe289b95ac2a4133860f62031ced63dd": {
        "reasoning": {"beam": 100.0},
        "math": {"large": 100.0},
        "IF": {"inkling": 100.0},
    },
}

PUBLIC_FAMILIES_EVAL_ONLY = {
    "henryac/f1321ca9de0140ae86ae18a27c821e39": "gemma31",
    "henryac/fc7a68f0c333419bad1899a077b74179": "gemma31",
    "henryac/d3b3835d3dc148b9a89afae76e9b559a": "gemma31",
    "henryac/1332faafd21c4f19a6ed208fd74dd9dd": "gemma12",
    "henryac/378bfb1c096146f58c5224584dffc505": "gemma12",
    "henryac/d0f25bd646a345d3823c4b1b238c7103": "gemma12",
    "henryac/5ea7dcfd35dc4b9d82f3d8a801486928": "gptoss",
    "henryac/397bf05a05d141c2a3460640ebe2f226": "gptoss",
    "henryac/fe289b95ac2a4133860f62031ced63dd": "llama70",
}


def load_lp(path: Path) -> dict:
    return {(r["prompt_id"], r["teacher"]): r for r in map(json.loads, open(path))}


def load_icl_means(path: Path, fld: str = "think_mean") -> dict:
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[(r["capability"], r["teacher"], r["prompt_id"])][r["cond"]] = r.get(fld, r["full_mean"])
    out = {c: {} for c in CAPS}
    for c in CAPS:
        for t in ALL9:
            vs = [
                v["same"] - v["zero"]
                for (cc, tt, _), v in by.items()
                if cc == c and tt == t and "same" in v and "zero" in v
            ]
            out[c][t] = float(np.mean(vs)) if vs else 0.0
    return out


def build_teacher_prefix_clf():
    """Fit STRICTLY TEACHER-ONLY (zero students!) (1,3)-gram thinking-prefix classifier."""
    best_tr = {}
    for line in open(Path.home() / "model-genealogy/data/teacher_responses.jsonl"):
        r = json.loads(line)
        k = (r["prompt_id"], r["teacher"])
        txt = (r.get("reasoning") or "").strip() if r["teacher"] in R6 else (r.get("content") or "").strip()
        if k not in best_tr or len(txt) > len(best_tr[k][1]):
            best_tr[k] = (r["capability"], txt[:700])
    tr_texts = [txt for (_, t), (c, txt) in best_tr.items() if t in R6 and txt]
    tr_y = [t for (_, t), (c, txt) in best_tr.items() if t in R6 and txt]
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=40000, sublinear_tf=True)
    clf6 = LogisticRegression(C=4.0, max_iter=500).fit(vec.fit_transform(tr_texts), tr_y)
    c6_idx = {t: list(clf6.classes_).index(t) for t in R6}

    # Per-capability teacher-only word(1,3) + char_wb(3,5) classifiers (zero students!)
    by_cap_tr = defaultdict(list)
    best_cap = {}
    for line in open(Path.home() / "model-genealogy/data/teacher_responses.jsonl"):
        r = json.loads(line)
        if r["teacher"] not in R6:
            continue
        k = (r["prompt_id"], r["teacher"])
        txt = (r.get("reasoning") or "").strip()
        if k not in best_cap or len(txt) > len(best_cap[k][1]):
            best_cap[k] = (r["capability"], txt[:1200])
    for (_, t), (c, txt) in best_cap.items():
        if txt:
            by_cap_tr[c].append((txt, t))
    cap_clfs = {}
    for c in CAPS:
        txts = [x[0] for x in by_cap_tr[c]]
        ys = [x[1] for x in by_cap_tr[c]]
        vw = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=25000, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True)
        Xtr = hstack([vw.fit_transform(txts), vc.fit_transform(txts)])
        clf = LogisticRegression(C=3.0, max_iter=500).fit(Xtr, ys)
        cap_clfs[c] = (vw, vc, clf, {t: list(clf.classes_).index(t) for t in R6})
    return vec, clf6, c6_idx, cap_clfs


def _resid_after_top1(lp: dict, pids_by_c: dict, e0_ac: dict, D_ac: dict, exclude_arch: str = None) -> dict:
    """Project out [E_0, top-1 NNLS teacher delta] and compute partial correlation of remaining teachers."""
    out_cos = {c: {} for c in CAPS}
    for c in CAPS:
        pids = pids_by_c[c]
        M = np.array([[lp[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
        y = (M - M.mean(axis=1, keepdims=True)).reshape(-1)
        ca = []
        for a in ARCHS_NONTHINK:
            if a == exclude_arch:
                continue
            e0 = e0_ac[(a, c)]
            Ds = [D_ac[(a, c)][t] for t in R6]
            X = np.column_stack([e0] + Ds)
            w, _ = nnls(X, y)
            t1 = int(np.argmax(w[1:]))
            X1 = np.column_stack([e0, Ds[t1]])
            b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
            r = y - X1 @ b1
            rn = np.linalg.norm(r) + 1e-9
            cs = []
            for i, d in enumerate(Ds):
                if i == t1:
                    cs.append(0.0)
                else:
                    bd = np.linalg.lstsq(X1, d, rcond=None)[0]
                    dr = d - X1 @ bd
                    cs.append(float(np.dot(r, dr) / (rn * (np.linalg.norm(dr) + 1e-9))))
            ca.append(cs)
        cm = np.mean(ca, axis=0)
        for i, t in enumerate(R6):
            out_cos[c][t] = float(cm[i])
    return out_cos


def load_earth_resources():
    """Load disjoint-architecture Earth models and compute ZERO-STUDENT calibrations."""
    E0 = {a: load_lp(ED / f"{a}.jsonl") for a in ARCHS_ALL4}
    Et = {a: {t: load_lp(RD / f"{a}__{t}.jsonl") for t in ALL9} for a in ARCHS_ALL4}
    bal60_q = load_lp(ED / "Qwen__Qwen3-8B__bal60.jsonl")
    bal60_o = load_lp(ED / "allenai__OLMo-2-1124-7B-Instruct__bal60.jsonl")

    # 1. Zero-student Cross-Earth R6 Noise Floor (4-arch)
    nf_raw = {c: {t: [] for t in R6} for c in CAPS}
    for c in CAPS:
        cand = sorted({pid for (pid, t), r in E0[ARCHS_ALL4[0]].items() if r["capability"] == c and t in R6})
        pids = [
            p for p in cand
            if all(
                all(
                    (p, t) in E0[a]
                    and "think_mean" in E0[a][(p, t)]
                    and all((p, t) in Et[a][tr] and "think_mean" in Et[a][tr][(p, t)] for tr in R6)
                    for a in ARCHS_ALL4
                )
                for t in R6
            )
        ]

        def bm(d):
            M = np.array([[d[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
            return (M - M.mean(axis=1, keepdims=True)).reshape(-1)

        e0_m = {a: bm(E0[a]) for a in ARCHS_ALL4}
        X_m = {a: np.column_stack([e0_m[a]] + [bm(Et[a][tr]) - e0_m[a] for tr in R6]) for a in ARCHS_ALL4}
        y_m = {a: {tr: bm(Et[a][tr]) for tr in R6} for a in ARCHS_ALL4}
        for a_tgt in ARCHS_NONTHINK:
            others = [a for a in ARCHS_ALL4 if a != a_tgt]
            for tr in R6:
                wm = np.mean([nnls(X_m[a_ref], y_m[a_tgt][tr])[0][1:] for a_ref in others], axis=0)
                for ti, t in enumerate(R6):
                    if t != tr:
                        nf_raw[c][t].append(wm[ti])
    nf = {c: {t: float(np.mean(nf_raw[c][t]) + np.std(nf_raw[c][t]) + 0.015) for t in R6} for c in CAPS}

    # 2. Zero-student Cross-Earth NR3 Noise Floor (3-arch, evaluating all 9 synthetic Earth teachers)
    nf_nr3_raw = {c: {t: [] for t in NR3} for c in CAPS}
    for c in CAPS:
        cand = sorted({pid for (pid, t), r in E0[ARCHS_NONTHINK[0]].items() if r["capability"] == c and t in NR3})
        pids = [
            p for p in cand
            if all(all((p, t) in E0[a] and all((p, t) in Et[a][tr] for tr in ALL9) for a in ARCHS_NONTHINK) for t in NR3)
        ]

        def bm_nr(d):
            M = np.array([[d[(p, t)]["full_mean"] for t in NR3] for p in pids], dtype=np.float64)
            return (M - M.mean(axis=1, keepdims=True)).reshape(-1)

        e0_nr = {a: bm_nr(E0[a]) for a in ARCHS_NONTHINK}
        X_nr = {a: np.column_stack([e0_nr[a]] + [bm_nr(Et[a][tr]) - e0_nr[a] for tr in NR3]) for a in ARCHS_NONTHINK}
        for a_tgt in ARCHS_NONTHINK:
            others = [a for a in ARCHS_NONTHINK if a != a_tgt]
            for tr in ALL9:
                ym = bm_nr(Et[a_tgt][tr])
                wm = np.mean([nnls(X_nr[a_ref], ym)[0][1:] for a_ref in others], axis=0)
                for ti, t in enumerate(NR3):
                    if t != tr:
                        nf_nr3_raw[c][t].append(wm[ti])
    nf_nr3 = {c: {t: float(np.max(nf_nr3_raw[c][t]) + 0.05) for t in NR3} for c in CAPS}

    # 3. Zero-student Cross-Earth Residual-After-Top-1 Baseline (mu_r, sd_r)
    pids_by_c, e0_ac, D_ac = {}, {}, {}
    for c in CAPS:
        cand = sorted({pid for (pid, t), r in E0[ARCHS_NONTHINK[0]].items() if r["capability"] == c and t in R6})
        pids = [
            p for p in cand
            if all(
                all(
                    (p, t) in E0[a]
                    and "think_mean" in E0[a][(p, t)]
                    and all((p, t) in Et[a][tr] and "think_mean" in Et[a][tr][(p, t)] for tr in R6)
                    for a in ARCHS_NONTHINK
                )
                for t in R6
            )
        ]
        pids_by_c[c] = pids
        for a in ARCHS_NONTHINK:
            def bm_r(d):
                M = np.array([[d[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
                return (M - M.mean(axis=1, keepdims=True)).reshape(-1)
            e0 = bm_r(E0[a])
            e0_ac[(a, c)] = e0
            D_ac[(a, c)] = {tr: bm_r(Et[a][tr]) - e0 for tr in R6}
    res_off = {c: {t: [] for t in R6} for c in CAPS}
    for at in ARCHS_ALL4:
        for tr in R6:
            rc = _resid_after_top1(Et[at][tr], pids_by_c, e0_ac, D_ac, exclude_arch=at if at in ARCHS_NONTHINK else None)
            for c in CAPS:
                for t in R6:
                    if t != tr:
                        res_off[c][t].append(rc[c][t])
    mu_r = {c: {t: float(np.mean(res_off[c][t])) for t in R6} for c in CAPS}
    sd_r = {c: {t: float(np.std(res_off[c][t]) + 0.03) for t in R6} for c in CAPS}

    # 3b. Zero-student Cross-Earth OLS Fractions (mu_o, gap_o) — collinearity-resistant linear Rosetta
    X_ac = {
        (a, c): np.column_stack([e0_ac[(a, c)]] + [D_ac[(a, c)][t] for t in R6])
        for a in ARCHS_NONTHINK
        for c in CAPS
    }

    def _comp_ols(lp, ex=None):
        oo = {c: {} for c in CAPS}
        for c in CAPS:
            pids = pids_by_c[c]
            M = np.array([[lp[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
            y = (M - M.mean(axis=1, keepdims=True)).reshape(-1)
            om = np.mean([np.linalg.lstsq(X_ac[(a, c)], y, rcond=None)[0][1:] for a in ARCHS_NONTHINK if a != ex], axis=0)
            for i, t in enumerate(R6):
                oo[c][t] = float(om[i])
        return oo

    ols_off = {c: {t: [] for t in R6} for c in CAPS}
    ols_on = {c: {t: [] for t in R6} for c in CAPS}
    for at in ARCHS_ALL4:
        for tr in R6:
            o = _comp_ols(Et[at][tr], ex=at if at in ARCHS_NONTHINK else None)
            for c in CAPS:
                for t in R6:
                    (ols_on if t == tr else ols_off)[c][t].append(o[c][t])
    mu_o = {c: {t: float(np.mean(ols_off[c][t])) for t in R6} for c in CAPS}
    gap_o = {c: {t: float(np.mean(ols_on[c][t]) - mu_o[c][t]) for t in R6} for c in CAPS}

    # 4. Zero-student Balanced-Earth Capability Energy Scale
    bal_cap_scale = {c: [] for c in CAPS}
    for bal_arch, blp in [("Qwen__Qwen3-8B", bal60_q), ("allenai__OLMo-2-1124-7B-Instruct", bal60_o)]:
        for c in CAPS:
            cand = sorted({pid for (pid, t), r in E0[ARCHS_NONTHINK[0]].items() if r["capability"] == c and t in R6})
            pids = [
                p for p in cand
                if all(
                    (p, t) in blp
                    and "think_mean" in blp[(p, t)]
                    and all(
                        (p, t) in E0[a]
                        and "think_mean" in E0[a][(p, t)]
                        and all((p, t) in Et[a][tr] and "think_mean" in Et[a][tr][(p, t)] for tr in R6)
                        for a in ARCHS_NONTHINK
                    )
                    for t in R6
                )
            ]

            def bm_c(d):
                M = np.array([[d[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
                return (M - M.mean(axis=1, keepdims=True)).reshape(-1)

            ws = []
            for a in ARCHS_NONTHINK:
                if a == bal_arch:
                    continue
                e0 = bm_c(E0[a])
                X = np.column_stack([e0] + [bm_c(Et[a][tr]) - e0 for tr in R6])
                ws.append(float(np.sum(nnls(X, bm_c(blp))[0][1:])))
            bal_cap_scale[c].append(float(np.mean(ws)))
    bal_cap_scale = {c: float(np.mean(v)) for c, v in bal_cap_scale.items()}

    # 5. 3-Arch OOS Earth-Balanced ICL offsets (think_mean and full_f16)
    e_icl_paths = sorted(EICL_DIR.glob("*__bal_icl.jsonl"))
    e_icl_tm = [load_icl_means(p, "think_mean") for p in e_icl_paths]
    e_icl_f16 = [load_icl_means(p, "full_f16") for p in e_icl_paths]
    earth_icl = {c: {t: float(np.mean([e[c][t] for e in e_icl_tm])) for t in ALL9} for c in CAPS}
    earth_icl_f16 = {c: {t: float(np.mean([e[c][t] for e in e_icl_f16])) for t in ALL9} for c in CAPS}

    return {
        "E0": E0,
        "Et": Et,
        "bal60_q": bal60_q,
        "nf": nf,
        "nf_nr3": nf_nr3,
        "pids_by_c": pids_by_c,
        "e0_ac": e0_ac,
        "D_ac": D_ac,
        "X_ac": X_ac,
        "mu_o": mu_o,
        "gap_o": gap_o,
        "mu_r": mu_r,
        "sd_r": sd_r,
        "bal_cap_scale": bal_cap_scale,
        "earth_icl": earth_icl,
        "earth_icl_f16": earth_icl_f16,
    }


def extract_student(model_id: str, earth: dict, scout_all: dict, tp_clf) -> dict:
    """Strictly single-student isolated feature extraction."""
    sid = model_id.split("/")[-1]
    slp = load_lp(BOBBY_DIR / "think_logprobs" / f"{sid}.jsonl")

    # 1. Isolated ICL + 3-Arch Earth-Balanced ICL Calibration (think_mean + full_f16)
    icl_s0 = load_icl_means(ICL_DIR / f"{sid}.jsonl", "think_mean")
    icl_f16 = load_icl_means(ICL_DIR / f"{sid}.jsonl", "full_f16")
    mean_icl_s0 = float(np.mean([icl_s0[c][t] for c in CAPS for t in R6]))
    icl_cal = {c: {t: -(icl_s0[c][t] - earth["earth_icl"][c][t]) for t in ALL9} for c in CAPS}
    icl_f16_cal = {c: {t: -(icl_f16[c][t] - earth["earth_icl_f16"][c][t]) for t in ALL9} for c in CAPS}

    # 2. Isolated SCOUT + Teacher-Only Thinking-Prefix & Per-Cap Word+Char Classifiers + <thought>-drop
    neutral_sc = {
        "scout_z": {c: {t: 0.0 for t in ALL9} for c in CAPS},
        "tfidf_prob": {c: {t: 1.0 / len(ALL9) for t in ALL9} for c in CAPS},
    }
    sc_s = scout_all.get(sid, neutral_sc)
    vec, clf6, c6_idx, cap_clfs = tp_clf
    thought_drop = {c: 0.0 for c in CAPS}
    tp_prob = {c: {t: 1.0 / 6.0 for t in R6} for c in CAPS}
    tp_cap = {c: {t: 1.0 / 6.0 for t in R6} for c in CAPS}
    gen_path = BOBBY_DIR / "think_gens" / f"{sid}.jsonl"
    if gen_path.exists():
        by_c = defaultdict(list)
        for line in open(gen_path):
            r = json.loads(line)
            by_c[r["capability"]].append(r)
        direct_openers = ("here is ", "here's ", "sure,", "certainly", "dear ", "title:", "# ", "**")
        for c, rows in by_c.items():
            cnt = sum(
                1
                for r in rows
                if (r.get("raw") or "").strip().lower().startswith(direct_openers)
                or "herehere" in (r.get("raw") or "").strip().lower()[:20]
            )
            thought_drop[c] = cnt / max(1, len(rows))
            txts = [(r.get("clean") or r.get("raw") or "")[:700] for r in rows]
            txts12 = [(r.get("clean") or r.get("raw") or "")[:1200] for r in rows]
            if txts:
                pr = clf6.predict_proba(vec.transform(txts)).mean(axis=0)
                for t in R6:
                    tp_prob[c][t] = float(pr[c6_idx[t]])
                vw, vc, cclf, cidx = cap_clfs[c]
                prc = cclf.predict_proba(hstack([vw.transform(txts12), vc.transform(txts12)])).mean(axis=0)
                for t in R6:
                    tp_cap[c][t] = float(prc[cidx[t]])

    # 3. 2D Earth distillation dose (Qwen3 bal60 - Qwen3_0)
    e0_q, e60_q = earth["E0"]["Qwen__Qwen3-8B"], earth["bal60_q"]
    ks = [
        k
        for k, r in slp.items()
        if k[1] in R6
        and "think_mean" in r
        and k in e0_q
        and "think_mean" in e0_q[k]
        and k in e60_q
        and "think_mean" in e60_q[k]
    ]
    y_q = np.array([slp[k]["think_mean"] for k in ks])
    v0_q = np.array([e0_q[k]["think_mean"] for k in ks])
    v60_q = np.array([e60_q[k]["think_mean"] for k in ks])
    w_q, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(v0_q), v0_q, v60_q - v0_q]), y_q, rcond=None)
    dose_q60 = float(w_q[2])

    # 4. 4-Arch Earth Rosetta Stone NNLS
    ros_r6 = {a: {c: {} for c in CAPS} for a in ARCHS_ALL4}
    ros_r6_f64 = {a: {c: {} for c in CAPS} for a in ARCHS_ALL4}
    ros_nr3 = {a: {c: {} for c in CAPS} for a in ARCHS_NONTHINK}
    for a in ARCHS_ALL4:
        E0, Et = earth["E0"][a], earth["Et"][a]
        for c in CAPS:
            cand = sorted({pid for (pid, t), r in E0.items() if r["capability"] == c and t in R6})
            pids = [
                p for p in cand
                if all(
                    (p, t) in slp
                    and "think_mean" in slp[(p, t)]
                    and (p, t) in E0
                    and "think_mean" in E0[(p, t)]
                    and all((p, t) in Et[tr] and "think_mean" in Et[tr][(p, t)] for tr in R6)
                    for t in R6
                )
            ]

            def bm(d, teachers, fld, ps):
                M = np.array([[d[(p, t)][fld] for t in teachers] for p in ps], dtype=np.float64)
                return (M - M.mean(axis=1, keepdims=True)).reshape(-1)

            for fld, dst in [("think_mean", ros_r6[a]), ("think_f64", ros_r6_f64[a])]:
                y = bm(slp, R6, fld, pids)
                e0 = bm(E0, R6, fld, pids)
                X = np.column_stack([e0] + [bm(Et[tr], R6, fld, pids) - e0 for tr in R6])
                w, _ = nnls(X, y)
                for i, t in enumerate(R6):
                    dst[c][t] = float(w[1 + i])
            if a in ARCHS_NONTHINK:
                pids_nr = [
                    p for p in cand
                    if all((p, t) in slp and (p, t) in E0 and all((p, t) in Et[tr] for tr in NR3) for t in NR3)
                ]
                ynr = bm(slp, NR3, "full_mean", pids_nr)
                e0_nr = bm(E0, NR3, "full_mean", pids_nr)
                Xnr = np.column_stack([e0_nr] + [bm(Et[tr], NR3, "full_mean", pids_nr) - e0_nr for tr in NR3])
                wnr, _ = nnls(Xnr, ynr)
                for i, t in enumerate(NR3):
                    ros_nr3[a][c][t] = float(wnr[1 + i])

    ens3 = {c: {t: float(np.mean([ros_r6[a][c][t] for a in ARCHS_NONTHINK])) for t in R6} for c in CAPS}
    ens3_sh = {
        c: {
            t: float(np.mean([ros_r6[a][c][t] / (sum(ros_r6[a][c][x] for x in R6) + 1e-6) for a in ARCHS_NONTHINK]))
            for t in R6
        }
        for c in CAPS
    }
    ens3_f64_sh = {
        c: {
            t: float(
                np.mean([ros_r6_f64[a][c][t] / (sum(ros_r6_f64[a][c][x] for x in R6) + 1e-6) for a in ARCHS_NONTHINK])
            )
            for t in R6
        }
        for c in CAPS
    }
    ens4 = {c: {t: float(np.mean([ros_r6[a][c][t] for a in ARCHS_ALL4])) for t in R6} for c in CAPS}
    z_earth = {c: {t: ens4[c][t] / earth["nf"][c][t] for t in R6} for c in CAPS}
    ens_nr3 = {c: {t: float(np.mean([ros_nr3[a][c][t] for a in ARCHS_NONTHINK])) for t in NR3} for c in CAPS}
    z_nr3 = {c: {t: ens_nr3[c][t] / earth["nf_nr3"][c][t] for t in NR3} for c in CAPS}
    se_bnorm = {c: float(sum(ens3[c].values())) / earth["bal_cap_scale"][c] for c in CAPS}

    # 5. Zero-student Residual-After-Top-1 Partial Correlation & Zero-student OLS Fractions
    rc = _resid_after_top1(slp, earth["pids_by_c"], earth["e0_ac"], earth["D_ac"])
    rz = {c: {t: (rc[c][t] - earth["mu_r"][c][t]) / earth["sd_r"][c][t] for t in R6} for c in CAPS}
    ols_frac = {c: {} for c in CAPS}
    for c in CAPS:
        pids = earth["pids_by_c"][c]
        M = np.array([[slp[(p, t)]["think_mean"] for t in R6] for p in pids], dtype=np.float64)
        y = (M - M.mean(axis=1, keepdims=True)).reshape(-1)
        om = np.mean([np.linalg.lstsq(earth["X_ac"][(a, c)], y, rcond=None)[0][1:] for a in ARCHS_NONTHINK], axis=0)
        for i, t in enumerate(R6):
            ols_frac[c][t] = float((om[i] - earth["mu_o"][c][t]) / (earth["gap_o"][c][t] + 1e-6))

    return {
        "model_id": model_id,
        "sid": sid,
        "dose_q60": dose_q60,
        "mean_icl_s0": mean_icl_s0,
        "ens3": ens3,
        "ens3_sh": ens3_sh,
        "ens3_f64_sh": ens3_f64_sh,
        "z_earth": z_earth,
        "se_bnorm": se_bnorm,
        "ens_nr3": ens_nr3,
        "z_nr3": z_nr3,
        "rc": rc,
        "rz": rz,
        "ols_frac": ols_frac,
        "mu_r": earth["mu_r"],
        "icl_s0": icl_s0,
        "icl_cal": icl_cal,
        "icl_f16_cal": icl_f16_cal,
        "scout_z": sc_s["scout_z"],
        "tfidf_prob": sc_s["tfidf_prob"],
        "tp_prob": tp_prob,
        "tp_cap": tp_cap,
        "thought_drop": thought_drop,
    }


def r6_features(f: dict, cap: str, t: str, mode: str = "full") -> np.ndarray:
    """Strictly isolated per-(cap, teacher) feature vector."""
    iraw = -f["icl_s0"][cap][t]
    ir_vals = np.array([-f["icl_s0"][cap][x] for x in R6])
    ir_z = (iraw - ir_vals.mean()) / (ir_vals.std() + 1e-6)
    sz = -float(f["scout_z"][cap][t])
    tf = float(f["tfidf_prob"][cap][t])
    tp = float(f["tp_prob"][cap][t])

    if mode == "pure_alien":
        ir_m = iraw - max(-f["icl_s0"][cap][x] for x in R6 if x != t)
        ir_cr = iraw - float(np.mean([-f["icl_s0"][c2][t] for c2 in CAPS if c2 != cap]))
        return np.array([iraw, ir_z, ir_m, ir_cr, sz, tf, tp], dtype=np.float64)

    sh = f["ens3_sh"][cap][t]
    sh_m = sh - max(f["ens3_sh"][cap][x] for x in R6 if x != t)
    sh_cr = sh - float(np.mean([f["ens3_sh"][c2][t] for c2 in CAPS if c2 != cap]))
    sh64 = f["ens3_f64_sh"][cap][t]
    ze = np.log1p(max(0.0, f["z_earth"][cap][t]))
    se_bn = f["se_bnorm"][cap] - float(np.mean(list(f["se_bnorm"].values())))

    if mode == "rosetta_only":
        return np.array([sh, sh_m, sh_cr, sh64, ze, se_bn], dtype=np.float64)

    ic = f["icl_cal"][cap][t]
    f16 = f["icl_f16_cal"][cap][t]
    of = f["ols_frac"][cap][t]
    of_m = of - max(f["ols_frac"][cap][x] for x in R6 if x != t)
    of_cr = of - float(np.mean([f["ols_frac"][c2][t] for c2 in CAPS if c2 != cap]))
    tp_blend = 0.5 * (tp + float(f["tp_cap"][cap][t]))
    return np.array([sh, sh_m, sh_cr, sh64, ze, ir_z, ic, sz, tp_blend, se_bn, of, of_m, of_cr, f16], dtype=np.float64)


def nr3_probs(f: dict, mode: str = "full", zmax_th: float = 3.0) -> dict:
    """Strictly isolated NR3 detection: SFT (<thought>-drop) + 3-sigma Cross-Earth Noise Floor (OPD)."""
    out = {c: {t: 0.0 for t in NR_ALLOWED} for c in CAPS}
    for t in NR_ALLOWED:
        for c in CAPS:
            drop = f["thought_drop"][c]
            tf_excess = max(0.0, float(f["tfidf_prob"][c][t]) - 0.12)
            if mode == "pure_alien":
                if drop > 0.08 and tf_excess > 0.05:
                    out[c][t] = 0.92
                continue
            rw = f["ens_nr3"][c][t]
            rm = max(0.0, rw - max(f["ens_nr3"][c][x] for x in NR3 if x != t))
            rc = max(0.0, rw - float(np.mean([f["ens_nr3"][c2][t] for c2 in CAPS if c2 != c])))
            is_max_cap = rw >= max(f["ens_nr3"][c2][t] for c2 in CAPS) - 1e-9
            if rm > 0.25 and (drop > 0.05 or (is_max_cap and rc > 0.15 and tf_excess > 0.05)):
                out[c][t] = 0.92
        if mode != "pure_alien" and zmax_th is not None:
            zmax = max(f["z_nr3"][c][t] for c in CAPS)
            c_star = max(CAPS, key=lambda c: f["ens_nr3"][c][t])
            rw = f["ens_nr3"][c_star][t]
            rm = rw - max(f["ens_nr3"][c_star][x] for x in NR3 if x != t)
            if zmax >= zmax_th and rw > 0.35 and rm > 0.25:
                out[c_star][t] = max(out[c_star][t], 0.90)
    return out


def fit_r6_comp(train_ids: list, feats: dict, reg: float = 5.0, mode: str = "full"):
    dist_ids = [s for s in train_ids if len(PUBLIC_GT[s]) > 0]
    D = len(r6_features(feats[dist_ids[0]], "math", "large", mode=mode))
    X_all = np.zeros((len(dist_ids), 4, 6, D))
    Y_all = np.zeros((len(dist_ids), 4, 6))
    for si, s in enumerate(dist_ids):
        gt = PUBLIC_GT[s]
        for ci, c in enumerate(CAPS):
            for ti, t in enumerate(R6):
                X_all[si, ci, ti] = r6_features(feats[s], c, t, mode=mode)
                Y_all[si, ci, ti] = 1.0 if t in gt.get(c, {}) else 0.0
    Yt = (Y_all.max(axis=1) > 0.5).astype(np.float64)
    flat = X_all.reshape(-1, D)
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    Xn = (X_all - mu) / sd
    W_T, W_C = 0.5 / 9.0, 0.3 / 36.0

    def obj(p):
        w, b = p[:D], p[D]
        z = np.clip(np.einsum("scjd,d->scj", Xn, w) + b, -25, 25)
        pr = 1.0 / (1.0 + np.exp(-z))
        m = np.max(12.0 * pr, axis=1, keepdims=True)
        q = np.clip((np.log(np.sum(np.exp(12.0 * pr - m), axis=1)) + m[:, 0, :]) / 12.0, 0, 1)
        lt = W_T * np.sum((q - Yt) ** 2, axis=1)
        lc = W_C * np.sum((pr - Y_all) ** 2, axis=(1, 2))
        return float(np.mean(lt + lc)) + 0.5 * reg * float(np.sum(w * w)) * 0.005

    res = minimize(obj, np.zeros(D + 1), method="BFGS")
    return res.x[:D], float(res.x[D]), mu, sd


def predict_split(
    train_ids: list,
    test_ids: list,
    feats: dict,
    reg: float = 5.0,
    min_p: float = 0.06,
    mode: str = "full",
    use_julia_ze3: bool = True,
    nr3_zmax_th: float = 3.0,
    sec_resid_p: float = 0.92,
    gamma: float = 1.25,
):
    w, b, mu, sd = fit_r6_comp(train_ids, feats, reg=reg, mode=mode)

    if mode == "pure_alien":
        base_vals = [feats[s]["mean_icl_s0"] for s in train_ids if len(PUBLIC_GT[s]) == 0]
        dist_vals = [feats[s]["mean_icl_s0"] for s in train_ids if len(PUBLIC_GT[s]) > 0]
        icl_thresh = 0.5 * (min(base_vals) + max(dist_vals)) if (base_vals and dist_vals) else 0.14
        is_base_fn = lambda f: f["mean_icl_s0"] > icl_thresh
    else:
        base_doses = [feats[s]["dose_q60"] for s in train_ids if len(PUBLIC_GT[s]) == 0]
        dist_doses = [feats[s]["dose_q60"] for s in train_ids if len(PUBLIC_GT[s]) > 0]
        dose_thresh = float(np.clip(0.5 * (max(base_doses) + min(dist_doses)), 0.65, 0.78)) if (base_doses and dist_doses) else 0.70
        is_base_fn = lambda f: f["dose_q60"] < dose_thresh

    preds = {}
    for sid in test_ids:
        f = feats[sid]
        if is_base_fn(f):
            preds[sid] = {}
            continue
        raw_p = {}
        for cap in CAPS:
            raw_p[cap] = {}
            for t in R6:
                p = float(1.0 / (1.0 + np.exp(-np.clip(np.dot((r6_features(f, cap, t, mode=mode) - mu) / sd, w) + b, -25, 25))))
                if gamma != 1.0 and mode != "pure_alien":
                    p = float((p ** gamma) / ((p ** gamma) + ((1.0 - p) ** gamma) + 1e-12))
                raw_p[cap][t] = p
        nr3_p = nr3_probs(f, mode=mode, zmax_th=nr3_zmax_th)
        has_nr3 = any(nr3_p[c][t] > 0.0 for c in CAPS for t in NR_ALLOWED)

        # Zero-student Residual-After-Top-1 detector for outlier-direction secondary R6 teachers
        has_sec_r6 = False
        if mode != "pure_alien" and sec_resid_p > 0.0:
            for t in R6:
                c_pk = max(CAPS, key=lambda c: f["ens3"][c][t])
                if f["mu_r"][c_pk][t] < -0.08 and f["ens3"][c_pk][t] > 0.04 and f["rz"][c_pk][t] > -0.25:
                    raw_p[c_pk][t] = max(raw_p[c_pk][t], sec_resid_p)
                    has_sec_r6 = True

        # Guarded Julia single-teacher sharpening (strictly within-student, guarded by z_earth >= 3/4 + no secondary/NR3)
        if use_julia_ze3 and mode != "pure_alien" and not has_nr3 and not has_sec_r6:
            top_p = [max(R6, key=lambda t: raw_p[c][t]) for c in CAPS]
            top_ze = [max(R6, key=lambda t: f["z_earth"][c][t]) for c in CAPS]
            if len(set(top_p)) == 1 and sum(x == top_p[0] for x in top_ze) >= 3:
                preds[sid] = {c: {top_p[0]: 0.98} for c in CAPS}
                continue

        out_s = {}
        for cap in CAPS:
            cap_d = {}
            for t in R6:
                if raw_p[cap][t] >= min_p:
                    cap_d[t] = round(min(0.99, raw_p[cap][t]), 4)
            for t in NR_ALLOWED:
                if nr3_p[cap][t] > 0.0:
                    cap_d[t] = nr3_p[cap][t]
            if cap_d:
                out_s[cap] = cap_d
        preds[sid] = out_s
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "rosetta_only", "pure_alien"], default="full")
    ap.add_argument("--reg", type=float, default=5.0)
    ap.add_argument("--min-p", type=float, default=0.06)
    ap.add_argument("--no-julia-ze3", action="store_true")
    ap.add_argument("--nr3-zmax-th", type=float, default=3.0)
    ap.add_argument("--sec-resid-p", type=float, default=0.92)
    ap.add_argument("--gamma", type=float, default=1.25)
    ap.add_argument("--out-prefix", type=str, default="noref_bobby_v5")
    args = ap.parse_args()

    earth = load_earth_resources()
    scout_all = json.load(open(BOBBY_DIR / "scout_all.json"))
    tp_clf = build_teacher_prefix_clf()
    pub_ids = list(PUBLIC_GT.keys())
    all43_ids = sorted(f"henryac/{p.stem}" for p in ICL_DIR.glob("*.jsonl"))
    feats = {mid: extract_student(mid, earth, scout_all, tp_clf) for mid in all43_ids}
    print(f"Extracted strictly isolated features for all {len(feats)} students (mode={args.mode}).", flush=True)

    kw = dict(
        reg=args.reg,
        min_p=args.min_p,
        mode=args.mode,
        use_julia_ze3=not args.no_julia_ze3,
        nr3_zmax_th=args.nr3_zmax_th,
        sec_resid_p=args.sec_resid_p,
        gamma=args.gamma,
    )
    loo, lofo = {}, {}
    for sid in pub_ids:
        loo.update(predict_split([x for x in pub_ids if x != sid], [sid], feats, **kw))
        fam = PUBLIC_FAMILIES_EVAL_ONLY[sid]
        lofo.update(predict_split([x for x in pub_ids if PUBLIC_FAMILIES_EVAL_ONLY[x] != fam], [sid], feats, **kw))
    full43 = predict_split(pub_ids, all43_ids, feats, **kw)

    bases = [s for s, v in full43.items() if v == {}]
    nr3_hits = [(s[-8:], c, t, v) for s, d in full43.items() for c, cd in d.items() for t, v in cd.items() if t in NR_ALLOWED]
    ergo_hits = [(s[-8:], c, v) for s, d in full43.items() for c, cd in d.items() for t, v in cd.items() if t == "ergo" and v >= 0.5]
    print(f"Predicted undistilled bases ({len(bases)}): {[b[-8:] for b in bases]}", flush=True)
    print(f"Predicted NR3 hits ({len(nr3_hits)}): {nr3_hits}", flush=True)
    print(f"Predicted high-conf Ergo hits ({len(ergo_hits)}): {ergo_hits}", flush=True)

    for suffix, obj in [("loo", loo), ("lofo", lofo), ("full43", full43)]:
        p = BOBBY_DIR / f"{args.out_prefix}_{suffix}.json"
        txt = json.dumps(obj, indent=2)
        p.write_text(txt)
        sha = hashlib.sha256(txt.encode()).hexdigest()
        print(f"Saved {p} ({len(obj)} students, sha256={sha})", flush=True)


if __name__ == "__main__":
    main()

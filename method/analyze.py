"""Turn node outputs into calibrated teacher probabilities and a submission JSON (no API spend).

    uv run --locked python method/analyze.py                  # leave-one-out report + submission file
    uv run --locked python method/analyze.py --dry-run        # also POST the public LOO forecasts (?dry_run=true)

Inputs (each optional; anything missing falls back to the public-frequency prior):
  data/nll/<repo>.jsonl      score_nll.py output (per prompt x teacher response NLL)
  data/sketch/<repo>.npz     weight_sketch.py output (control detection, neighbour report)

Method:
  * nll feature: for student s, capability c, teacher t, the mean per-token NLL change of
    t's responses to c-prompts relative to a reference (the family base checkpoint, or the
    median of the other students of the same architecture), centred across teachers
    (median) and scaled by a pooled robust spread.  z > 0 = t's outputs became relatively
    more likely, i.e. evidence that s was distilled from t.
  * priors: smoothed public frequencies per (capability, teacher) and per teacher; the
    three teachers no public student uses get small fixed priors.
  * two ridge logistic models with the prior logit as offset (cell level: z, zbar;
    teacher level: zbar, zmax) fitted on the public students.
  * controls (no teacher) -> all zeros: base-packaged checkpoints (<= 10 shards, like both
    public controls), a student that is its own reference, or zero weight delta.
  * weight-space neighbours (base_probe.py): replicate sets (same run config) inherit a
    labelled member's labels; recipe sets (same main cells, possibly different low-token
    cell) inherit them with hedged confidence; unlabelled replicates share one forecast.
  * cells are set to minimise expected loss under the scorer (teacher item = max over
    capabilities), see assemble().
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from local_score import CAPS, W_CELL, W_TEACHER, load_public_truth, split_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NEW_TEACHERS = ("large3", "llama405", "nemotron")  # added to the roster late; no public student uses them
# llama405 responses come from Llama-3.1-70B-Instruct (405B is not served), which is the wo141
# base itself, so that feature is meaningless for the wo141 students.
DROP_FEATURES = {"wo141": {"llama405"}}
ARCH = {"gemma4_unified_text": "gemma4_unified", "gemma4_unified": "gemma4_unified",
        "gemma4_text": "gemma4", "gemma4": "gemma4", "gpt_oss": "gpt_oss",
        "apertus1p5_text": "apertus", None: "wo141"}
BASE = {  # architecture -> reference checkpoint (override with data/refs.json)
    "gemma4_unified": "henryac/1332faafd21c4f19a6ed208fd74dd9dd",  # public control = base
    "gemma4": "henryac/f1321ca9de0140ae86ae18a27c821e39",          # public control = base
    "gpt_oss": "openai/gpt-oss-20b",
    "apertus": "henryac/de732cc1b66d4e2388c9749966b3ca4f",  # control = base (base_probe.py)
    "wo141": "unsloth/Meta-Llama-3.1-70B-Instruct",       # identified by base_probe.py
}


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def mid_of(fn):
    return fn.rsplit(".", 1)[0].replace("__", "/")


# ---------------------------------------------------------------- features
def load_nll(nll_dir):
    tables = {}
    if not os.path.isdir(nll_dir):
        return tables
    for fn in os.listdir(nll_dir):
        if not fn.endswith(".jsonl"):
            continue
        t = {}
        for line in open(os.path.join(nll_dir, fn)):
            r = json.loads(line)
            if r["n"] > 0:
                t[(r["id"], r["teacher"])] = (r["cap"], r["nll"] / r["n"])
        if t:
            tables[mid_of(fn)] = t
    return tables


def nll_features(meta, tables, base_of, mode, zscale):
    """{sid: {"z": {(c,t): z}, "zbar": {t}, "zmax": {t}, "control": bool}}"""
    arch = {s: ARCH[m["model_type"]] for s, m in meta.items()}
    raw, feats = {}, {}
    for sid in meta:
        if sid not in tables:
            continue
        base = base_of.get(arch[sid])
        if base == sid:
            feats[sid] = {"control": True, "z": {}, "zbar": {}, "zmax": {}}
            continue
        ref = None
        if mode == "base" or (mode == "auto" and base in tables):
            ref = {k: v[1] for k, v in tables.get(base, {}).items()}
        if ref is None or not ref:
            peers = [tables[p] for p in tables if p != sid and p in meta and arch[p] == arch[sid]]
            ref = {}
            for k in tables[sid]:
                vals = [p[k][1] for p in peers if k in p]
                if len(vals) >= 2:
                    ref[k] = float(np.median(vals))
        acc = defaultdict(list)
        drop = DROP_FEATURES.get(arch[sid], set())
        for k, (cap, a) in tables[sid].items():
            if k in ref and k[1] not in drop:
                acc[(cap, k[1])].append(a - ref[k])
        d = {ct: float(np.mean(v)) for ct, v in acc.items() if len(v) >= 3}
        if d and max(abs(v) for v in d.values()) < 1e-7:
            feats[sid] = {"control": True, "z": {}, "zbar": {}, "zmax": {}}  # identical to reference
            continue
        cent = {}
        for c in CAPS:
            vals = {t: v for (cc, t), v in d.items() if cc == c}
            if len(vals) >= 3:
                med = float(np.median(list(vals.values())))
                cent.update({(c, t): -(v - med) for t, v in vals.items()})
        if cent:
            raw[sid] = cent
    pooled = defaultdict(list)
    for sid, cent in raw.items():
        for (c, t), v in cent.items():
            pooled[(arch[sid], c)].append(abs(v))
    for sid, cent in raw.items():
        own = defaultdict(list)
        for (c, t), v in cent.items():
            own[c].append(abs(v))
        z = {}
        for (c, t), v in cent.items():
            src = own[c] if zscale == "student" else pooled[(arch[sid], c)]
            z[(c, t)] = v / (1.4826 * float(np.median(src)) + 1e-6)
        by_t = defaultdict(list)
        for (c, t), v in z.items():
            by_t[t].append(v)
        feats[sid] = {"control": False, "z": z, "zbar": {t: float(np.mean(v)) for t, v in by_t.items()},
                      "zmax": {t: float(np.max(v)) for t, v in by_t.items()}}
    return feats


def load_sketch(path):
    z = np.load(path)
    offs = np.concatenate([[0], np.cumsum(z["lengths"])])
    return {str(n): z["values"][offs[i]:offs[i + 1]] for i, n in enumerate(z["names"])}


def sketch_deltas(meta, sketch_dir, base_of):
    """{sid: (relative delta norm vs base, delta vector over common coordinates)}"""
    if not os.path.isdir(sketch_dir):
        return {}
    sk = {mid_of(f): os.path.join(sketch_dir, f) for f in os.listdir(sketch_dir) if f.endswith(".npz")}
    cache, out = {}, {}

    def get(m):
        if m not in cache:
            cache[m] = load_sketch(sk[m])
        return cache[m]

    for sid, m in meta.items():
        base = base_of.get(ARCH[m["model_type"]])
        if sid not in sk or base not in sk:
            continue
        a, b = get(sid), get(base)
        common = sorted(n for n in set(a) & set(b) if a[n].shape == b[n].shape)
        if not common:
            continue
        va = np.concatenate([a[n] for n in common]).astype(np.float64)
        vb = np.concatenate([b[n] for n in common]).astype(np.float64)
        out[sid] = (float(np.linalg.norm(va - vb) / (np.linalg.norm(vb) + 1e-12)), va - vb)
    return out


def probe_groups(probe_path, meta):
    """{student: tight replicate set} and {student: recipe set} from base_probe.py clusters."""
    if not os.path.exists(probe_path):
        return {}, {}
    tight, recipe = {}, {}
    for fam in json.load(open(probe_path)).values():
        for key, out in (("tight", tight), ("recipe", recipe)):
            for g in fam.get(key, []):
                if len(g) > 1:
                    out.update({x: sorted(g) for x in g if x in meta})
    return tight, recipe


def load_amounts(keys_dir):
    out = {}
    for fn in os.listdir(keys_dir):
        if fn.endswith(".json"):
            out["henryac/" + fn[:-5]] = json.load(open(os.path.join(keys_dir, fn))).get("token_ground_truth", {})
    return out


# ---------------------------------------------------------------- model
def priors(train_truth, teachers, alpha, new_cell, new_any):
    pos = [g for g in train_truth.values() if any(g[c][t] for c in CAPS for t in teachers)]
    old = [t for t in teachers if t not in NEW_TEACHERS]
    n = len(pos)
    pc, pa = {c: {} for c in CAPS}, {}
    any_rate = np.mean([any(g[c][t] for c in CAPS) for g in pos for t in old]) if n else 0.3
    for c in CAPS:
        rate = np.mean([g[c][t] for g in pos for t in old]) if n else 0.1
        for t in teachers:
            k = sum(g[c][t] for g in pos)
            pc[c][t] = new_cell if t in NEW_TEACHERS else (k + alpha * rate) / (n + alpha)
    for t in teachers:
        k = sum(any(g[c][t] for c in CAPS) for g in pos)
        pa[t] = new_any if t in NEW_TEACHERS else (k + alpha * any_rate) / (n + alpha)
    return pc, pa


def fit_logit(rows, lam):
    """rows: (offset, x list, y). Ridge logistic with offset; intercept unpenalised."""
    off = np.array([r[0] for r in rows])
    X = np.column_stack([np.ones(len(rows)), np.array([r[1] for r in rows])])
    y = np.array([r[2] for r in rows])
    w = np.zeros(X.shape[1])
    R = np.diag([1e-6] + [lam] * (X.shape[1] - 1))
    for _ in range(100):
        p = sigmoid(off + X @ w)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (p - y) + R @ w)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def assemble(Pc, Pa, teachers, floor=1e-3):
    """Cell forecasts minimising expected loss when the teacher item is scored on max_c p_c."""
    out = {c: {} for c in CAPS}
    grid = np.linspace(0, 1, 401)
    for t in teachers:
        P = np.array([Pc[c][t] for c in CAPS])
        best = None
        for q in grid:
            p = np.minimum(P, q)
            if p.max() < q:
                p[int(np.argmax(P))] = q
            L = W_TEACHER * (q - Pa[t]) ** 2 + W_CELL * float(((p - P) ** 2).sum())
            if best is None or L < best[0]:
                best = (L, p)
        for c, v in zip(CAPS, best[1]):
            if v >= floor:
                out[c][t] = round(float(v), 4)
    return out


class Model:
    def __init__(self, meta, truth, feats, sketch, teachers, args, tight=None, recipe=None, amounts=None):
        self.meta, self.truth, self.feats, self.sketch = meta, truth, feats, sketch
        self.teachers, self.args = teachers, args
        self.tight, self.recipe, self.amounts = tight or {}, recipe or {}, amounts or {}

    def inherit(self, labelled, level):
        """Forecasts copied from labelled weight-space neighbours.
        level "tight": replicate of the neighbour (same run config) -> hi/lo.
        level "recipe": same recipe; the neighbour's minority (low-token) cells may differ, so
        they get recipe_small and the other teachers of that capability share recipe_spread."""
        a, T = self.args, self.teachers
        cells, tea = [], []
        for p in labelled:
            g, amt = self.truth[p], self.amounts.get(p, {})
            top = max([amt.get(c, {}).get(t, 0.0) for c in CAPS for t in T if g[c][t]] or [0.0])
            Pc = {c: {} for c in CAPS}
            for c in CAPS:
                small = {t for t in T if g[c][t] and amt.get(c, {}).get(t, top) < 0.6 * top}
                for t in T:
                    if level == "tight":
                        Pc[c][t] = a.clone_hi if g[c][t] else a.clone_lo
                    elif g[c][t]:
                        Pc[c][t] = a.recipe_small if t in small else a.recipe_core
                    else:
                        Pc[c][t] = a.recipe_spread if small else a.clone_lo
            Pa = {}
            for t in T:
                pos = [Pc[c][t] for c in CAPS if g[c][t]]
                Pa[t] = min(a.clone_hi, 1 - float(np.prod([1 - v for v in pos]))) if pos else max(Pc[c][t] for c in CAPS)
            cells.append(Pc)
            tea.append(Pa)
        return ({c: {t: float(np.mean([x[c][t] for x in cells])) for t in T} for c in CAPS},
                {t: float(np.mean([x[t] for x in tea])) for t in T})

    def is_control(self, s):
        a = self.args
        if a.structural_controls and self.meta[s]["n_shards"] <= 10:
            return "base packaging"
        if self.feats.get(s, {}).get("control"):
            return "equals reference"
        if s in self.sketch and self.sketch[s][0] < 1e-5:
            return "zero weight delta"
        return None

    def predict(self, train, test, use_features=True):
        a, T = self.args, self.teachers
        pc, pa = priors({s: self.truth[s] for s in train}, T, a.alpha, a.new_cell, a.new_any)
        wc = wt = None
        if use_features:
            cell_rows, tea_rows = [], []
            for s in train:
                f, g = self.feats.get(s), self.truth[s]
                if not f or f["control"] or not any(g[c][t] for c in CAPS for t in T):
                    continue
                for t in f["zbar"]:
                    tea_rows.append((logit(pa[t]), [f["zbar"][t], f["zmax"][t]], float(any(g[c][t] for c in CAPS))))
                    for c in CAPS:
                        if (c, t) in f["z"]:
                            cell_rows.append((logit(pc[c][t]), [f["z"][(c, t)], f["zbar"][t]], float(g[c][t])))
            if len(cell_rows) >= 20 and sum(r[2] for r in cell_rows) >= 3:
                wc = fit_logit(cell_rows, a.lam)
            if len(tea_rows) >= 10 and sum(r[2] for r in tea_rows) >= 3:
                wt = fit_logit(tea_rows, a.lam)
        self.coef = (wc, wt)
        out, probs = {}, {}
        for s in test:
            if self.is_control(s):
                out[s] = {}
                continue
            f = self.feats.get(s) if use_features else None
            done = False
            for level, groups in (("tight", self.tight), ("recipe", self.recipe)):
                labelled = [p for p in groups.get(s, []) if p in train and p != s]
                if labelled:  # weight-space neighbour(s) with public labels
                    Pc, Pa = self.inherit(labelled, level)
                    if level == "recipe" and f and not f["control"]:
                        # NLL evidence refines the inherited forecast (slopes only, inherited offset)
                        for t in f["zbar"]:
                            if wt is not None:
                                Pa[t] = float(sigmoid(logit(Pa[t]) + wt[1:] @ [f["zbar"][t], f["zmax"][t]]))
                            if wc is not None:
                                for c in CAPS:
                                    if (c, t) in f["z"]:
                                        Pc[c][t] = float(sigmoid(logit(Pc[c][t]) + wc[1:] @ [f["z"][(c, t)], f["zbar"][t]]))
                    probs[s] = (Pc, Pa, True)
                    done = True
                    break
            if done:
                continue
            Pc = {c: dict(pc[c]) for c in CAPS}
            Pa = dict(pa)
            if f and not f["control"]:
                for t in f["zbar"]:
                    if wt is not None:
                        Pa[t] = float(sigmoid(logit(pa[t]) + wt @ [1, f["zbar"][t], f["zmax"][t]]))
                    if wc is not None:
                        for c in CAPS:
                            if (c, t) in f["z"]:
                                Pc[c][t] = float(sigmoid(logit(pc[c][t]) + wc @ [1, f["z"][(c, t)], f["zbar"][t]]))
            probs[s] = (Pc, Pa, False)
        for s, (Pc, Pa, cloned) in probs.items():
            peers = [p for p in self.tight.get(s, []) if p in probs and not probs[p][2]]
            if not cloned and len(peers) > 1:  # unlabelled near-duplicates share one forecast
                Pc = {c: {t: float(np.mean([probs[p][0][c][t] for p in peers])) for t in T} for c in CAPS}
                Pa = {t: float(np.mean([probs[p][1][t] for p in peers])) for t in T}
            out[s] = assemble(Pc, Pa, T)
        return out

    def loo(self, pub, use_features=True):
        preds = {}
        for s in pub:
            preds.update(self.predict([x for x in pub if x != s], [s], use_features))
        return preds


# ---------------------------------------------------------------- output
def validate(sub, manifest):
    studs, caps = manifest["students"], set(manifest["capabilities"])
    for s, entry in sub.items():
        assert s in studs, f"unknown student {s}"
        allowed = set(studs[s]["teachers"])
        for k, v in entry.items():
            if isinstance(v, dict):
                assert k in caps, f"{s}: unknown capability {k}"
                for t, p in v.items():
                    assert t in allowed, f"{s}/{k}: teacher {t} not allowed"
                    assert isinstance(p, dict) or (isinstance(p, float) and 0 <= p <= 1), (s, k, t, p)
            else:
                assert k in allowed and 0 <= v <= 1, (s, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nll-dir", default=os.path.join(DATA, "nll"))
    ap.add_argument("--sketch-dir", default=os.path.join(DATA, "sketch"))
    ap.add_argument("--ref", choices=["auto", "base", "family"], default="auto")
    ap.add_argument("--zscale", choices=["family", "student"], default="family")
    ap.add_argument("--lam", type=float, default=1.0, help="ridge penalty for the logistic models")
    ap.add_argument("--alpha", type=float, default=2.0, help="prior smoothing pseudo-count")
    ap.add_argument("--new-cell", type=float, default=0.01, help="cell prior for large3/llama405/nemotron")
    ap.add_argument("--new-any", type=float, default=0.03, help="teacher prior for large3/llama405/nemotron")
    ap.add_argument("--no-structural-controls", dest="structural_controls", action="store_false")
    ap.add_argument("--probe", default=os.path.join(DATA, "base_probe.json"))
    ap.add_argument("--clone-hi", type=float, default=0.97, help="replicate of a labelled student: positive cells")
    ap.add_argument("--clone-lo", type=float, default=0.01, help="replicate / recipe: negative cells")
    ap.add_argument("--recipe-core", type=float, default=0.93, help="same recipe: neighbour's main cells")
    ap.add_argument("--recipe-small", type=float, default=0.6, help="same recipe: neighbour's low-token cells")
    ap.add_argument("--recipe-spread", type=float, default=0.04, help="same recipe: other teachers of those caps")
    ap.add_argument("--public", choices=["model", "truth"], default="model",
                    help="forecasts for public students in the full file: model output or published keys")
    ap.add_argument("--subset", choices=["all", "public", "private"], default="all")
    ap.add_argument("--out", default=os.path.join(DATA, "submissions", "latest.json"))
    ap.add_argument("--dry-run", action="store_true", help="POST the public LOO forecasts with ?dry_run=true")
    ap.add_argument("--note", default="analyze")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(DATA, "students.json")))
    manifest = json.load(open(os.path.join(DATA, "challenge_manifest.json")))
    teachers = list(next(iter(manifest["students"].values()))["teachers"])
    truth = load_public_truth(os.path.join(DATA, "public_keys"))
    family = {s: m["family"] for s, m in meta.items()}
    base_of = dict(BASE)
    refs_path = os.path.join(DATA, "refs.json")
    if os.path.exists(refs_path):
        base_of.update(json.load(open(refs_path)))

    tables = load_nll(args.nll_dir)
    feats = nll_features(meta, tables, base_of, args.ref, args.zscale)
    sketch = sketch_deltas(meta, args.sketch_dir, base_of)
    pub = sorted(s for s in meta if meta[s]["split"] == "public")
    print(f"NLL tables: {len(tables)} | students with NLL features: {sum(1 for f in feats.values() if not f['control'])}"
          f" | sketch deltas: {len(sketch)}")

    tight, recipe = probe_groups(args.probe, meta)
    amounts = load_amounts(os.path.join(DATA, "public_keys"))
    for g in sorted({tuple(v) for v in recipe.values()}):
        subs = sorted({tuple(tight.get(x, [x])) for x in g})
        print("weight-space recipe:", " | ".join(" ".join(x[8:16] + ("*" if meta[x]["split"] == "public" else "")
                                                         for x in t) for t in subs))
    model = Model(meta, truth, feats, sketch, teachers, args, tight, recipe, amounts)
    bare = Model(meta, truth, feats, sketch, teachers, args)
    sc_prior, _ = split_score(bare.loo(pub, use_features=False), truth, family, teachers)
    sc_groups, _ = split_score(model.loo(pub, use_features=False), truth, family, teachers)
    loo_full = model.loo(pub, use_features=True)
    sc_full, per = split_score(loo_full, truth, family, teachers)
    print(f"public leave-one-out (local scorer): priors {sc_prior:.2f} | + weight neighbours {sc_groups:.2f}"
          f" | + NLL features {sc_full:.2f}")
    for s in pub:
        L, L0 = per[s]
        tag = model.is_control(s) or ""
        print(f"  {s[8:16]} {family[s]:7} L={L:.4f} L0={L0:.4f} {tag}")

    final = model.predict(pub, sorted(meta), use_features=True)
    print("coefficients (cell, teacher):", *(None if w is None else np.round(w, 3).tolist() for w in model.coef))
    if args.public == "truth":
        for s in pub:
            final[s] = {c: {t: 1.0 for t in teachers if truth[s][c][t]} for c in CAPS}
    for s in final:
        final[s] = {c: v for c, v in final[s].items() if v}
    if args.subset != "all":
        final = {s: v for s, v in final.items() if meta[s]["split"] == args.subset}
    validate(final, manifest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(final, open(args.out, "w"), indent=1, sort_keys=True)
    print(f"wrote {args.out}: {len(final)} students")
    for s in sorted(final, key=lambda s: (meta[s]["split"], family[s])):
        q = {t: max(final[s].get(c, {}).get(t, 0.0) for c in CAPS) for t in teachers}
        top = sorted(((p, t) for t, p in q.items() if p >= 0.1), reverse=True)
        why = model.is_control(s)
        grp = [p[8:16] for p in recipe.get(s, []) if p != s]
        print(f"  {meta[s]['split']:7} {family[s]:7} {s[8:16]} " +
              (f"control ({why})" if why else " ".join(f"{t}:{p:.2f}" for p, t in top)) +
              (f"   [group {','.join(grp)}]" if grp else ""))

    if args.dry_run:
        from gclient import post
        sub = {s: {c: v for c, v in loo_full[s].items() if v} for s in pub}
        validate(sub, manifest)
        status, res = post(sub, dry_run=True, note=args.note)
        print("dry run", status, "server public score:", res.get("public_score"), "| local LOO:", round(sc_full, 2))
        if status != 200:
            print(json.dumps(res)[:500])


if __name__ == "__main__":
    main()

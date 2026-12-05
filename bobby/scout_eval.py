"""Evaluate student generations (thinking or content) using:
1) Exact SCOUT (PoS 3/4/5-grams + lambda=0.15 contrast filter + pool Z-score)
2) TF-IDF (word 1-3 + punctuation) calibrated logistic classifier trained on the 9 teachers
3) PID / NNLS mixture unmixing on filtered PoS profiles
Outputs ~/bobby/scout_scores.json for fusion with DistillDetect & weight deltas!
"""
import argparse, json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import sys
sys.path.insert(0, str(Path.home() / "bobby"))
from scout import TEACHERS, CAPS, pos_ngrams, _pos_worker, build_scout_profiles

DATA = Path.home() / "model-genealogy/data"
HUB = Path("/var/cache/genealogy-hackathon/hub")

def load_teachers(mode="combined"):
    best = {}
    for line in open(DATA / "teacher_responses.jsonl"):
        r = json.loads(line)
        k = (r["prompt_id"], r["teacher"])
        rs = (r.get("reasoning") or "").strip()
        ct = (r.get("content") or "").strip()
        if mode == "reasoning":
            txt = rs if rs else ct
        elif mode == "content":
            txt = ct if ct else rs
        else:
            txt = (rs + "\n" + ct).strip()
        if k not in best or len(txt) > best[k][0]:
            best[k] = (len(txt), r["capability"], txt)
    by_cap = defaultdict(dict)
    for (pid, t), (_, cap, txt) in best.items():
        by_cap[cap][(pid, t)] = txt
    return by_cap

def split_think_content(raw, clean):
    # Extract thinking portion if close tag appears, else use clean
    for sep in ("<channel|>", "<|inner_suffix|>", "<|end|><|start|>assistant<|channel|>final<|message|>", "</think>"):
        if sep in raw:
            return raw.split(sep, 1)[0], raw.split(sep, 1)[1]
    return clean, clean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", default=str(Path.home() / "bobby/think_gens"))
    ap.add_argument("--mode", default="reasoning", choices=["reasoning", "content", "combined"])
    ap.add_argument("--out", default=str(Path.home() / "bobby/scout_scores.json"))
    args = ap.parse_args()

    gen_dir = Path(args.gen_dir)
    gen_files = sorted(gen_dir.glob("*.jsonl"))
    if not gen_files:
        print("No generation files found in", gen_dir)
        return

    print(f"Building SCOUT + TF-IDF teacher models (mode={args.mode})...", flush=True)
    by_cap = load_teachers(args.mode)
    scout_models = build_scout_profiles(by_cap)

    # Fit per-capability TF-IDF teacher classifiers (on both all 9 teachers AND 6 reasoning teachers!)
    tfidf_models = {}
    for cap in CAPS:
        texts, ys = [], []
        for (pid, t), txt in by_cap[cap].items():
            if len(txt) >= 15:
                texts.append(txt[:1200])
                ys.append(t)
        vec = TfidfVectorizer(ngram_range=(1, 3), max_features=20000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        X = vec.fit_transform(texts)
        clf = LogisticRegression(C=3.0, max_iter=500)
        clf.fit(X, ys)
        tfidf_models[cap] = (vec, clf)

    # Load answer keys for printing
    keys = {}
    for p in HUB.glob("models--henryac--*/snapshots/*/answer_key.json"):
        sid = p.parents[2].name.split("--")[-1]
        a = json.load(open(p))
        keys[sid] = {c: [t for t in TEACHERS if a["ground_truth"][c][t]] for c in CAPS}

    results = {}
    for gf in gen_files:
        sid = gf.stem
        rows = [json.loads(l) for l in open(gf)]
        by_c = defaultdict(list)
        for r in rows:
            c = r.get("capability")
            if c not in CAPS: continue
            raw = r.get("raw", r.get("text", ""))
            clean = r.get("clean", r.get("text", ""))
            if args.mode == "reasoning":
                txt, _ = split_think_content(raw, clean)
            elif args.mode == "content":
                _, txt = split_think_content(raw, clean)
            else:
                txt = clean
            by_c[c].append((r["prompt_id"], txt))

        # Compute PoS ngrams in parallel for this student
        jobs = [((c, pid), txt) for c, lst in by_c.items() for pid, txt in lst]
        with ProcessPoolExecutor(max_workers=16) as ex:
            pos_map = dict(ex.map(_pos_worker, jobs, chunksize=16))

        st_out = {"scout_z": {}, "tfidf_prob": {}, "nnls_w": {}}
        for cap in CAPS:
            m = scout_models[cap]
            pid_to_idx = {pid: i for i, pid in enumerate(m["pids"])}
            v2i = m["v2i"]
            mask = m["mask"]
            Phi_f_unit = m["Phi_f_unit"]
            V = len(v2i)

            # SCOUT Z-score (negative Z = closer to teacher!)
            zs = []
            agg_vec = np.zeros(V, dtype=np.float32)
            texts = []
            for pid, txt in by_c[cap]:
                texts.append(txt[:1200])
                cnt = pos_map.get((cap, pid))
                if not cnt or pid not in pid_to_idx:
                    continue
                v = np.zeros(V, dtype=np.float32)
                for g, val in cnt.items():
                    idx = v2i.get(g)
                    if idx is not None:
                        v[idx] = val
                agg_vec += v
                vf = v * mask
                nrm = np.linalg.norm(vf)
                if nrm < 1e-12:
                    continue
                vf_u = vf / nrm
                delta_i = 1.0 - (Phi_f_unit @ vf_u)  # (K,)
                pi = pid_to_idx[pid]
                z_i = (delta_i - m["mu_null"][pi]) / m["sig_null"]
                zs.append(z_i)

            if zs:
                mean_z = np.mean(zs, axis=0)
                st_out["scout_z"][cap] = {t: float(mean_z[ti]) for ti, t in enumerate(TEACHERS)}
            else:
                st_out["scout_z"][cap] = {t: 0.0 for t in TEACHERS}

            # PID / NNLS mixture weights on normalized filtered PoS profile
            agg_norm = (agg_vec / (agg_vec.sum() + 1e-12)) * mask
            # Solve min_w || A w - agg_norm ||_2, w >= 0 where cols of A are teachers' Phi_norm_f
            A = m["Phi_norm_f"].T  # (V, K)
            w, _ = nnls(A, agg_norm)
            w_sum = w.sum() + 1e-12
            st_out["nnls_w"][cap] = {t: float(w[ti] / w_sum) for ti, t in enumerate(TEACHERS)}

            # TF-IDF mean class probabilities across student responses
            if texts:
                vec, clf = tfidf_models[cap]
                probs = clf.predict_proba(vec.transform(texts)).mean(axis=0)
                cls_map = dict(zip(clf.classes_, probs))
                st_out["tfidf_prob"][cap] = {t: float(cls_map.get(t, 0.0)) for t in TEACHERS}
            else:
                st_out["tfidf_prob"][cap] = {t: 0.0 for t in TEACHERS}

        results[sid] = st_out
        tag = f"PUB { {c: keys[sid][c] for c in CAPS if keys[sid][c]} }" if sid in keys else "PRIV"
        print(f"\n=== {sid[:8]} ({tag}) ===")
        for cap in CAPS:
            top_sc = sorted(st_out["scout_z"][cap].items(), key=lambda kv: kv[1])[:3]
            top_tf = sorted(st_out["tfidf_prob"][cap].items(), key=lambda kv: -kv[1])[:3]
            top_nn = sorted(st_out["nnls_w"][cap].items(), key=lambda kv: -kv[1])[:3]
            print(f"  {cap:9s} | SCOUT(low): {', '.join(f'{t}:{v:+.2f}' for t,v in top_sc)} | TFIDF: {', '.join(f'{t}:{v:.2f}' for t,v in top_tf)} | NNLS: {', '.join(f'{t}:{v:.2f}' for t,v in top_nn)}")

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved {len(results)} models to {args.out}")

if __name__ == "__main__":
    main()

"""Exact SCOUT (Jang et al., 2026, arXiv:2609.32749) + PID/NNLS mixture unmixing."""
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import nltk

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]

def pos_ngrams(text: str, max_chars: int = 2500) -> Counter:
    if not text:
        return Counter()
    toks = nltk.word_tokenize(text[:max_chars])
    tags = [tag for _, tag in nltk.pos_tag(toks)]
    c = Counter()
    L = len(tags)
    for n in (3, 4, 5):
        for i in range(L - n + 1):
            c[tuple(tags[i:i+n])] += 1
    return c

def _pos_worker(args):
    key, text = args
    return key, pos_ngrams(text)

def build_scout_profiles(teacher_texts_by_cap: dict, lam: float = 0.15, n_workers: int = 16):
    """
    teacher_texts_by_cap[cap][(pid, teacher)] = text
    Returns per-cap SCOUT model: vocab, mask, filtered teacher centroids, null (mu_i, sigma).
    """
    # Extract all PoS ngrams in parallel
    jobs = []
    for cap, d in teacher_texts_by_cap.items():
        for (pid, t), txt in d.items():
            jobs.append(((cap, pid, t), txt))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = dict(ex.map(_pos_worker, jobs, chunksize=32))

    models = {}
    for cap, d in teacher_texts_by_cap.items():
        pids = sorted({pid for pid, _ in d})
        # Build vocab of n-grams seen >= 3 times across this cap
        df = Counter()
        for pid in pids:
            for t in TEACHERS:
                cnt = res.get((cap, pid, t))
                if cnt:
                    df.update(cnt.keys())
        vocab = [g for g, v in df.items() if v >= 3]
        v2i = {g: i for i, g in enumerate(vocab)}
        V = len(vocab)

        # Build per-(pid, teacher) count vectors (sparse -> dense float32 is tiny: ~80x9xV)
        K = len(TEACHERS)
        N = len(pids)
        X = np.zeros((N, K, V), dtype=np.float32)
        for pi, pid in enumerate(pids):
            for ti, t in enumerate(TEACHERS):
                cnt = res.get((cap, pid, t))
                if cnt:
                    for g, v in cnt.items():
                        idx = v2i.get(g)
                        if idx is not None:
                            X[pi, ti, idx] = v

        # Candidate profiles Phi(T_k) = mean over prompts
        Phi = X.mean(axis=0)  # (K, V)
        Phi_norm = Phi / (Phi.sum(axis=1, keepdims=True) + 1e-12)
        mu_phi = Phi_norm.mean(axis=0)
        std_phi = Phi_norm.std(axis=0)
        contrast = np.where(mu_phi > 0, std_phi / (mu_phi + 1e-12), 0.0)
        obs = mu_phi > 0
        gamma = np.quantile(contrast[obs], lam) if obs.any() else 0.0
        mask = (contrast >= gamma).astype(np.float32)

        Phi_f = Phi * mask[None, :]  # (K, V)
        Phi_f_unit = Phi_f / (np.linalg.norm(Phi_f, axis=1, keepdims=True) + 1e-12)

        # Prompt-level inter-candidate distances delta_i(T_j, T_k)
        Xf = X * mask[None, None, :]
        Xf_unit = Xf / (np.linalg.norm(Xf, axis=2, keepdims=True) + 1e-12)
        # cos_ijk = Xf_unit[i, j] . Phi_f_unit[k]
        cos_mat = np.einsum("ijv,kv->ijk", Xf_unit, Phi_f_unit)  # (N, K, K)
        delta = 1.0 - cos_mat  # (N, K, K)

        # Null location mu_i(T_k) and scale sigma(T_k) over j != k
        eye = np.eye(K, dtype=bool)
        mu_null = np.zeros((N, K), dtype=np.float64)
        sig_null = np.zeros(K, dtype=np.float64)
        for k in range(K):
            others = delta[:, ~eye[k], k]  # (N, K-1)
            mu_null[:, k] = others.mean(axis=1)
            sig_null[k] = others.std() + 1e-12

        models[cap] = {
            "pids": pids,
            "v2i": v2i,
            "mask": mask,
            "Phi_f_unit": Phi_f_unit,
            "Phi_norm_f": (Phi_norm * mask[None, :]),
            "mu_null": mu_null,
            "sig_null": sig_null,
            "delta_teachers": delta,
        }
    return models

if __name__ == "__main__":
    DATA = Path.home() / "model-genealogy/data"
    best = {}
    for line in open(DATA / "teacher_responses.jsonl"):
        r = json.loads(line)
        k = (r["prompt_id"], r["teacher"])
        txt = ((r.get("reasoning") or "") + "\n" + (r.get("content") or "")).strip()
        if k not in best or len(txt) > best[k][0]:
            best[k] = (len(txt), r["capability"], txt)
    by_cap = defaultdict(dict)
    for (pid, t), (_, cap, txt) in best.items():
        by_cap[cap][(pid, t)] = txt

    models = build_scout_profiles(by_cap)
    print("=== SCOUT SELF-VERIFICATION (TEACHER ON TEACHER, Z-SCORE MATRIX DIAGONAL vs BEST RIVAL) ===")
    for cap in CAPS:
        m = models[cap]
        delta = m["delta_teachers"]  # (N, K, K)
        # Compute Z(T_j, T_k) = mean_i(delta[i,j,k] - mu_null[i,k]) / sig_null[k]
        Z = ((delta - m["mu_null"][:, None, :]) / m["sig_null"][None, None, :]).mean(axis=0)  # (K, K)
        correct = sum(1 for j in range(len(TEACHERS)) if np.argmin(Z[j]) == j)
        diag = np.diag(Z)
        off_min = [np.min(np.delete(Z[j], j)) for j in range(len(TEACHERS))]
        gaps = [off_min[j] - diag[j] for j in range(len(TEACHERS))]
        print(f"  {cap:10s}: {correct}/9 self-ID | min_gap={min(gaps):.2f} | med_gap={np.median(gaps):.2f} | vocab={len(m['v2i'])}")
        # Check sibling pairs specifically!
        for a, b in [("large", "large3"), ("maverick", "llama405")]:
            ia, ib = TEACHERS.index(a), TEACHERS.index(b)
            print(f"    sibling {a} vs {b}: Z({a},{a})={Z[ia,ia]:+.2f} vs Z({a},{b})={Z[ia,ib]:+.2f} | Z({b},{b})={Z[ib,ib]:+.2f} vs Z({b},{ia})={Z[ib,ia]:+.2f}")

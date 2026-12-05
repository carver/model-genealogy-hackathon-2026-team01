"""Offline approximation of the evaluator's split score (reverse-engineered from dry runs).

Model (fits every public dry run in the regime where positives are predicted;
see WRITEUP.md for the probes):
  * Each (student, teacher) row has a teacher-level item, labelled 1 if the teacher
    was used for any capability, predicted by q_t = max_c p_{c,t}; weight 0.5/9.
  * Each (student, capability, teacher) cell is an item with weight 0.3/36.
  * A token-amount term carries the remaining 0.2 weight; it barely moves the
    score for probability forecasts and is approximated by a constant here.
  * Loss is squared error; false positives cost as much as true positives gain
    once the submission predicts positives (the evaluator discounts false
    positives only when almost nothing positive is predicted).
  * Students are weighted 1/(number of included students of the same base-model
    family) and pooled: split = 100 - 50 * sum(w L) / sum(w L_allzero).
"""

import json
import os
from collections import Counter

CAPS = ("reasoning", "math", "IF", "agentic")
W_TEACHER = 0.5 / 9
W_CELL = 0.3 / 36
AMOUNT_PER_POS_CELL = 0.00038  # empirical: all-zero amount loss per positive cell


def expand(student_pred, teachers):
    """Prediction JSON for one student -> {cap: {teacher: p}} (amount forecasts count as 1)."""
    base = {t: float(v) for t, v in student_pred.items() if t in teachers and not isinstance(v, dict)}
    out = {}
    for c in CAPS:
        cell = dict(base)
        for t, v in (student_pred.get(c) or {}).items():
            cell[t] = 1.0 if isinstance(v, dict) else float(v)
        out[c] = {t: cell.get(t, 0.0) for t in teachers}
    return out


def student_loss(pred_cells, truth_cells, teachers):
    lt = lc = 0.0
    for t in teachers:
        y = 1.0 if any(truth_cells[c][t] for c in CAPS) else 0.0
        q = max(pred_cells[c][t] for c in CAPS)
        lt += (q - y) ** 2
        for c in CAPS:
            yc = 1.0 if truth_cells[c][t] else 0.0
            lc += (pred_cells[c][t] - yc) ** 2
    n_pos_cells = sum(1 for c in CAPS for t in teachers if truth_cells[c][t])
    return W_TEACHER * lt + W_CELL * lc + AMOUNT_PER_POS_CELL * n_pos_cells


def split_score(pred, truth, family, teachers):
    """pred: submission dict; truth: {student: ground_truth dict}; family: {student: name}."""
    ids = [s for s in pred if s in truth]
    nfam = Counter(family[s] for s in ids)
    num = den = 0.0
    per = {}
    for s in ids:
        w = 1.0 / nfam[family[s]]
        cells = expand(pred[s], teachers)
        zero = expand({}, teachers)
        L = student_loss(cells, truth[s], teachers)
        L0 = student_loss(zero, truth[s], teachers)
        num += w * L
        den += w * L0
        per[s] = (L, L0)
    return 100 - 50 * num / den, per


def load_public_truth(keys_dir):
    truth = {}
    for fn in os.listdir(keys_dir):
        if fn.endswith(".json"):
            truth["henryac/" + fn[:-5]] = json.load(open(os.path.join(keys_dir, fn)))["ground_truth"]
    return truth

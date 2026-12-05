"""Rank fingerprints against the public answer keys.

A fingerprint is any score[student][capability][teacher] where a higher score
means "more likely distilled from this teacher". For each labeled cell (a public
student and capability with at least one true teacher) the scorecard gives the
rank of the best-ranked true teacher, and over all cells of distilled public
students the AUC of true against false (cell, teacher) pairs.

    python3 scorecard.py [--families families.json] [--cells] NAME=KIND:PATH[:METRIC]...

KIND is one of
  scores      a JSON file already shaped {student: {capability: {teacher: score}}}
  logprobs    a folder of <student>.jsonl rows with prompt_id, teacher, capability
              and METRIC; the score is the mean of (student - family base)
  classifier  a folder of <student>.jsonl rows with capability and probs; the
              score is the mean probability minus the family base's

Every fingerprint is shown raw and centred. Centred subtracts, for each capability
and teacher, the mean over the scored students of the same family, which removes
a shift the whole family shares.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CAPS = ["reasoning", "math", "IF", "agentic"]
# File stems of each family's undistilled base in the node's output folders.
# de732cc1 as the Apertus base is the probe scripts' assumption.
BASES = {
    "apertus1p5": "de732cc1b66d4e2388c9749966b3ca4f",
    "gemma4": "f1321ca9de0140ae86ae18a27c821e39",
    "gemma4u": "1332faafd21c4f19a6ed208fd74dd9dd",
    "gpt_oss": "gpt-oss-20b",
    "llama70b": "Meta-Llama-3.1-70B-Instruct",
}


def _centred(scores, family_of):
    pools = defaultdict(list)
    for s, by_cap in scores.items():
        for c, by_teacher in by_cap.items():
            for t, v in by_teacher.items():
                pools[(family_of.get(s), c, t)].append(v)
    return {
        s: {
            c: {
                t: v - np.mean(pools[(family_of.get(s), c, t)])
                for t, v in by_teacher.items()
            }
            for c, by_teacher in by_cap.items()
        }
        for s, by_cap in scores.items()
    }


def _auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def scorecard(scores, labels, family_of, centre=False):
    """Score one fingerprint against labels[student][capability] = {teacher: ...}.

    Students with no teacher in any capability (the bases) and students the
    fingerprint has no scores for are left out.
    """
    if centre:
        scores = _centred(scores, family_of)
    cells, pos, neg, missing = [], [], [], 0
    for s, lab in labels.items():
        if not any(lab[c] for c in lab):
            continue
        for c in lab:
            cell = scores.get(s, {}).get(c) or {}
            for t, v in cell.items():
                (pos if t in lab[c] else neg).append(v)
            true = [t for t in lab[c] if t in cell]
            if not true:
                missing += bool(lab[c])
                continue
            best = max(cell[t] for t in true)
            # A teacher that ties with the true one counts against it, so a
            # constant fingerprint scores no hits.
            ties_or_better = sum(v >= best for t, v in cell.items() if t not in true)
            cells.append(
                {
                    "student": s,
                    "capability": c,
                    "true": true,
                    "rank": 1 + ties_or_better,
                    "top": max(cell, key=lambda t: cell[t]),
                }
            )
    return {
        "cells": cells,
        "top1": sum(c["rank"] == 1 for c in cells),
        "n_cells": len(cells),
        "n_missing": missing,
        "auc": _auc(pos, neg),
    }


def shift_from_base(student_rows, base_rows, metric):
    """Mean of (student - base) METRIC per capability and teacher.

    Only (prompt, teacher) pairs that both models scored are used. Repeated rows
    for a pair are averaged first.
    """

    def by_pair(rows):
        values = defaultdict(list)
        for r in rows:
            if metric in r:
                key = (r["capability"], r["prompt_id"], r["teacher"])
                values[key].append(r[metric])
        return {k: np.mean(v) for k, v in values.items()}

    student, base = by_pair(student_rows), by_pair(base_rows)
    diffs = defaultdict(list)
    for (c, p, t), v in student.items():
        if (c, p, t) in base:
            diffs[(c, t)].append(v - base[(c, p, t)])
    out = defaultdict(dict)
    for (c, t), v in diffs.items():
        out[c][t] = float(np.mean(v))
    return dict(out)


def _rows(path):
    return [json.loads(line) for line in open(path)]


def _classifier_rows(path):
    """One row per (prompt, teacher), so shift_from_base can pair them."""
    return [
        {
            "prompt_id": r["prompt_id"],
            "teacher": t,
            "capability": r["capability"],
            "prob": p,
        }
        for r in _rows(path)
        for t, p in r["probs"].items()
    ]


def load_fingerprint(kind, path, metric, family_of):
    path = Path(path)
    if kind == "scores":
        return {
            s.split("/")[-1]: {c: v[c] for c in CAPS if c in v}
            for s, v in json.load(open(path)).items()
        }
    read, metric = (
        (_classifier_rows, "prob") if kind == "classifier" else (_rows, metric)
    )
    out, bases = {}, {}
    for s, fam in family_of.items():
        f, b = path / f"{s}.jsonl", path / f"{BASES[fam]}.jsonl"
        # The base's own shift is zero by construction: leaving it out keeps it
        # from pulling the centred view's family mean toward zero.
        if s == BASES[fam] or not f.exists() or not b.exists():
            continue
        if fam not in bases:
            bases[fam] = read(b)
        out[s] = shift_from_base(read(f), bases[fam], metric)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("fingerprints", nargs="+", metavar="NAME=KIND:PATH[:METRIC]")
    ap.add_argument("--families", default="families.json")
    ap.add_argument("--cells", action="store_true", help="print every cell's rank")
    a = ap.parse_args()

    fam = json.load(open(a.families))
    family_of = {
        s.split("/")[-1]: f for f, info in fam.items() for s in info["students"]
    }
    labels = {
        s.split("/")[-1]: lab
        for info in fam.values()
        for s, lab in info["labels"].items()
        if lab is not None
    }

    print(
        f"{'fingerprint':34}{'view':9}{'top1':>8}{'mean rank':>11}{'AUC':>7}"
        f"{'missing':>9}"
    )
    for spec in a.fingerprints:
        name, rest = spec.split("=", 1)
        kind, path, *metric = rest.split(":")
        if kind not in ("scores", "logprobs", "classifier"):
            ap.error(f"unknown KIND {kind!r} in {spec!r}")
        scores = load_fingerprint(
            kind, path, metric[0] if metric else "mean", family_of
        )
        for view in ("raw", "centred"):
            card = scorecard(scores, labels, family_of, centre=view == "centred")
            ranks = [c["rank"] for c in card["cells"]]
            print(
                f"{name:34}{view:9}{card['top1']:>4}/{card['n_cells']:<3}"
                f"{np.mean(ranks) if ranks else float('nan'):>11.2f}"
                f"{card['auc']:>7.3f}{card['n_missing']:>9}"
            )
            if a.cells:
                for c in card["cells"]:
                    print(
                        f"    {c['student'][:8]} {c['capability']:10} "
                        f"rank {c['rank']}  true {','.join(c['true'])}"
                        f"  top {c['top']}"
                    )


if __name__ == "__main__":
    main()

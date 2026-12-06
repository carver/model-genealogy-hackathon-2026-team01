"""Build the No-Ref award candidate from Jason's isolated predictions (variant Z).

Usage: python3 make_entry_Z4.py pred_Z.json manifest.json out.json

pred_Z.json is noref/pred_Z.json on branch carver (each student scored alone, fixed
rule). One added rule, using only the student's own scores: if the same teacher ranks
first in all four capabilities, set that teacher to 1.0 in every capability and drop the
others. Every other student keeps Z's probabilities unchanged (zero cells omitted).
"""

import collections
import json
import sys

CAPS = ["reasoning", "math", "IF", "agentic"]


def rule(x):
    tops = [
        max(x[c], key=x[c].get) for c in CAPS if x.get(c) and max(x[c].values()) > 0
    ]
    if tops:
        teacher, n = collections.Counter(tops).most_common(1)[0]
        if n == 4:
            return {c: {teacher: 1.0} for c in CAPS}
    return {c: {t: v for t, v in (x.get(c) or {}).items() if v > 0} for c in CAPS}


def main():
    pred = json.load(open(sys.argv[1]))
    students = json.load(open(sys.argv[2]))["students"]
    entry = {s: rule(pred[s]) for s in students}
    assert len(entry) == len(students) == 43
    json.dump(entry, open(sys.argv[3], "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()

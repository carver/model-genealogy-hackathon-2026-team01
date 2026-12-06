"""Build the officially submitted file from variant L.

Usage: python make_official.py pred_L.json manifest.json official_L4_43.json

Drops teachers the manifest does not offer for a student (`llama405`), then applies
Julia's rule from make_entry_Z4.py: a teacher that ranks first in all four capabilities
gets 1.0 in each.
"""

import json
import sys

from make_entry_Z4 import rule


def main():
    pred = json.load(open(sys.argv[1]))
    students = json.load(open(sys.argv[2]))["students"]
    offered = {s: {c: {t: v for t, v in td.items() if t in students[s]["teachers"]} for c, td in pred[s].items()} for s in students}
    entry = {s: rule(offered[s]) for s in students}
    assert len(entry) == 43
    json.dump(entry, open(sys.argv[3], "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()

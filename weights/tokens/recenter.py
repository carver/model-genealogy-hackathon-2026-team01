"""Move token estimates to the middle of their scoring bucket, with a tight variance.

The scorer grades a token amount by bucket: (25, 50], (50, 100], (100, 200], (200, 400]
million tokens (measured with public dry runs, see README.md). A nominal amount such as
100 sits on its bucket's upper edge, so an estimate of 100 with the default variance of
625 puts half its mass in the wrong bucket.

Usage: python recenter.py IN.json OUT.json [--skip MEAN ...] [--keep ID_PREFIX ...]

--skip leaves estimates with that exact mean alone; --keep leaves a whole student alone.
"""

import json
import sys

EDGES = [25.0, 50.0, 100.0, 200.0, 400.0]
VARIANCE = 1.0


def bucket_centre(tokens: float) -> float:
    """Geometric middle of the bucket that holds `tokens` (upper edge inclusive)."""
    for lo, hi in zip(EDGES, EDGES[1:]):
        if lo < tokens <= hi:
            return round((lo * hi) ** 0.5, 1)
    raise ValueError(f"{tokens} is outside the measured buckets")


def recentre(pred: dict, skip: set[float], keep: tuple[str, ...] = ()) -> dict:
    out = json.loads(json.dumps(pred))
    for sid, student in out.items():
        if sid.split("/")[-1].startswith(keep) and keep:
            continue
        for cell in student.values():
            for teacher, value in cell.items():
                if isinstance(value, dict) and value["mean"] not in skip:
                    cell[teacher] = {"mean": bucket_centre(value["mean"]), "variance": VARIANCE}
    return out


if __name__ == "__main__":
    src, dst, *rest = sys.argv[1:]
    skip: set[float] = set()
    keep: list[str] = []
    target = None
    for arg in rest:
        if arg in ("--skip", "--keep"):
            target = arg
        elif target == "--skip":
            skip.add(float(arg))
        else:
            keep.append(arg)
    with open(dst, "w") as f:
        json.dump(recentre(json.load(open(src)), skip, tuple(keep)), f, indent=2)
        f.write("\n")

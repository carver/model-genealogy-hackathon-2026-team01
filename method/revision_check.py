"""Compare each student's pinned revision with `main` on the Hub (file hashes only, no download).

The node's read-only HF cache holds the `main` snapshots of the student repos, not the
pinned revisions. A cached `main` snapshot is safe to use when every weight, config and
tokenizer file is byte-identical to the pinned revision (answer_key.json may differ).

    python method/revision_check.py        # -> method/data/revision_check.json
"""

import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = {"answer_key.json", "README.md", ".gitattributes", "LICENSE"}


def files(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "ModelGenealogyStarter/0.1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        info = json.load(r)
    out = {}
    for s in info.get("siblings", []):
        lfs = s.get("lfs") or {}
        out[s["rfilename"]] = lfs.get("sha256") or s.get("blobId")
    return info.get("sha"), out


def main():
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    report = {}
    for sid in sorted(meta):
        pinned = meta[sid]["revision"]
        _, a = files(sid, pinned)
        main_sha, b = files(sid, "main")
        keys = (set(a) | set(b)) - IGNORE
        diff = sorted(k for k in keys if a.get(k) != b.get(k))
        report[sid] = {"pinned": pinned, "main": main_sha, "same_commit": main_sha == pinned,
                       "identical": not diff, "differing_files": diff[:20]}
        flag = "same commit" if main_sha == pinned else ("identical files" if not diff else f"DIFFERS: {diff[:4]}")
        print(f"{meta[sid]['split']:7} {sid[8:16]} main={main_sha[:8]} pinned={pinned[:8]}  {flag}", flush=True)
    json.dump(report, open(os.path.join(HERE, "data", "revision_check.json"), "w"), indent=1)
    bad = [s for s, r in report.items() if not r["identical"]]
    print(f"{len(report) - len(bad)}/{len(report)} students: main is file-identical to the pinned revision;",
          "differing:", bad)


if __name__ == "__main__":
    main()

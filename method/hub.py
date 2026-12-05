"""Find checkpoints offline on the node.

The node's shared HF cache (/var/cache/genealogy-hackathon/hub, read-only) holds the `main`
snapshots of the student repos, not the pinned revisions. revision_check.py verified through
the Hub API that `main` is file-identical to the pinned revision for all 43 students, so a
cached `main` snapshot is accepted when its commit is the pinned one or the verified `main`.
Reference checkpoints we add ourselves live in a writable directory (REFS_DIR).
"""

import json
import os

from huggingface_hub import constants, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED_CACHE = "/var/cache/genealogy-hackathon/hub"
REFS_DIR = os.environ.get("GENEALOGY_REFS_DIR", os.path.expanduser("~/genealogy_refs"))
LOAD_KW = {"use_kernels": False}  # transformers 5.25 on the node needs this (as in genealogy.models)


def ref_dir(repo):
    """Writable download location for a reference checkpoint."""
    return os.path.join(REFS_DIR, repo.replace("/", "__"))


def _verified(repo):
    path = os.path.join(HERE, "data", "revision_check.json")
    if not os.path.exists(path):
        return set()
    r = json.load(open(path)).get(repo)
    return {r["pinned"], r["main"]} if r and r["identical"] else set()


def local_path(repo, revision=None):
    """Local directory holding repo@revision (or a verified-identical cached `main`), else None."""
    if os.path.isdir(repo):
        return repo
    for cache in dict.fromkeys([constants.HF_HUB_CACHE, SHARED_CACHE]):
        if not os.path.isdir(cache):
            continue
        for rev in dict.fromkeys([revision, "main"]):
            if rev is None:
                continue
            try:
                path = snapshot_download(repo, revision=rev, cache_dir=cache, local_files_only=True)
            except Exception:
                continue
            if not any(f.endswith(".safetensors") for f in os.listdir(path)):
                continue  # partial snapshot (e.g. only answer_key.json was downloaded)
            commit = os.path.basename(os.path.normpath(path))
            if revision is None or commit == revision or commit in _verified(repo):
                return path
            print(f"warning: {repo}: cached commit {commit[:8]} is not the pinned revision and was not "
                  "verified identical; ignoring it", flush=True)
    d = ref_dir(repo)
    return d if os.path.isdir(d) else None


def resolve(repo, revision=None):
    """(name_or_path, revision) for from_pretrained: a local directory when available offline."""
    path = local_path(repo, revision)
    return (path, None) if path else (repo, revision)

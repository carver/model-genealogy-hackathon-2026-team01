"""Tiny submission client (stdlib only). Reads TEAM_API_KEY from env.

Guards that enforce the team's submission rules (see CLAUDE.md at the workspace root):
  * dry runs (the default) may contain public students only;
  * an official submission goes out only through post_file(), only with approved_sha256
    equal to the SHA-256 of the exact file bytes the user approved (via AskUserQuestion,
    right before that POST), only with all students, and only with an Idempotency-Key.
These checks do not replace asking the user; they stop accidental official POSTs.
"""
import hashlib, json, os, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("GENEALOGY_SERVER_URL", "https://llmgenealogy.com").rstrip("/")
LOG = os.path.join(HERE, "data", "dryrun_log.jsonl")  # logs dry runs and (if ever) official POSTs


def _splits():
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    return {s: m["split"] for s, m in meta.items()}


def check(body, dry_run, approved_sha256=None, idempotency_key=None):
    """Raise unless this POST is allowed by the submission rules."""
    pred = json.loads(body)
    split = _splits()
    unknown = [s for s in pred if s not in split]
    if unknown:
        raise ValueError(f"unknown students: {unknown[:3]}")
    if dry_run:
        private = [s for s in pred if split[s] != "public"]
        if private:
            raise PermissionError(f"dry runs may contain public students only; got {len(private)} private")
        return
    if approved_sha256 != hashlib.sha256(body).hexdigest():
        raise PermissionError("official submission blocked: approved_sha256 must be the SHA-256 of the exact "
                              "file the user approved through AskUserQuestion right before this POST")
    if set(pred) != set(split):
        raise ValueError(f"official submissions must contain all {len(split)} students; got {len(pred)}")
    if not idempotency_key:
        raise ValueError("official submissions need an Idempotency-Key (reuse it when retrying)")


def post(pred, dry_run=True, idempotency_key=None, note=""):
    """Dry runs from a dict. Official submissions must use post_file() so the approved SHA-256
    is the SHA-256 of the bytes on the wire."""
    if not dry_run:
        raise PermissionError("official submissions go through post_file(path, approved_sha256=...)")
    return _post(json.dumps(pred, allow_nan=False).encode(), True, None, note)


def post_file(path, dry_run=True, idempotency_key=None, note="", approved_sha256=None):
    """POST a submission file verbatim."""
    with open(path, "rb") as f:
        body = f.read()
    return _post(body, dry_run, idempotency_key, note, approved_sha256)


def _post(body, dry_run, idempotency_key, note, approved_sha256=None):
    check(body, dry_run, approved_sha256, idempotency_key)  # single enforcement point
    url = f"{BASE}/v1/submissions" + ("?dry_run=true" if dry_run else "")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "User-Agent": "ModelGenealogyStarter/0.1.0"})
    req.add_unredirected_header("Authorization", f"Bearer {os.environ['TEAM_API_KEY']}")
    if idempotency_key and not dry_run:
        req.add_header("Idempotency-Key", idempotency_key)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.load(r); status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
        try: res = json.load(e)
        except Exception: res = {"raw": str(e)}
        res["_retry_after"] = e.headers.get("Retry-After")
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "dry_run": dry_run, "note": note, "status": status,
                            "sha256": hashlib.sha256(body).hexdigest(), "result": res}) + "\n")
    return status, res

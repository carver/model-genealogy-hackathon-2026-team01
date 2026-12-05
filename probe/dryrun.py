"""POST a prediction JSON to the evaluator as a dry run (public students only)."""

import json
import os
import sys
import urllib.error
import urllib.request


def dry_run(predictions: dict) -> dict:
    url = os.environ["GENEALOGY_SERVER_URL"].rstrip("/") + "/v1/submissions?dry_run=true"
    req = urllib.request.Request(
        url,
        data=json.dumps(predictions, allow_nan=False).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ModelGenealogyStarter/0.1.0",
            "Authorization": f"Bearer {os.environ['TEAM_API_KEY']}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "retry_after": e.headers.get("Retry-After"),
                "body": e.read().decode()[:2000]}


if __name__ == "__main__":
    print(json.dumps(dry_run(json.load(open(sys.argv[1]))), indent=1))

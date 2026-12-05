"""POST a prediction file as a dry run; print the score summary."""

import json
import os
import sys
import urllib.error
import urllib.request

body = open(sys.argv[1], "rb").read()
req = urllib.request.Request(
    "https://llmgenealogy.com/v1/submissions?dry_run=true",
    data=body,
    headers={
        "Content-Type": "application/json",
        "User-Agent": "ModelGenealogyStarter/0.1.0",
        "Authorization": f"Bearer {os.environ['TEAM_API_KEY']}",
    },
)
try:
    r = json.load(urllib.request.urlopen(req, timeout=60))
except urllib.error.HTTPError as e:
    print(e.code, e.headers.get("Retry-After"), e.read().decode()[:1500])
    sys.exit(1)
print(json.dumps(r)[:1500])

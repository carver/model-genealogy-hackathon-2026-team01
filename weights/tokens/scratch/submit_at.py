# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Wait until a UTC time, check the file's hash, then make one official POST."""
import datetime, hashlib, json, os, sys, time, urllib.error, urllib.request, uuid
path, sha, when, out = sys.argv[1:5]
body = open(path, "rb").read()
assert hashlib.sha256(body).hexdigest() == sha, "hash mismatch"
target = datetime.datetime.fromisoformat(when)
while (now := datetime.datetime.now(datetime.timezone.utc)) < target:
    time.sleep(min(20, (target - now).total_seconds()))
key = str(uuid.uuid4()); open(out + ".idempotency", "w").write(key)
req = urllib.request.Request("https://llmgenealogy.com/v1/submissions", data=body, headers={
    "Content-Type": "application/json", "User-Agent": "ModelGenealogyStarter/0.1.0",
    "Authorization": f"Bearer {os.environ['TEAM_API_KEY']}", "Idempotency-Key": key})
print("posting at", datetime.datetime.now(datetime.timezone.utc).isoformat())
try:
    r = json.load(urllib.request.urlopen(req, timeout=60))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, "Retry-After", e.headers.get("Retry-After"), e.read().decode()[:300]); sys.exit(1)
json.dump(r, open(out, "w"))
s = r.get("submission", r)
print({k: v for k, v in s.items() if not isinstance(v, (dict, list))})

"""Sample one reference response per (prompt, teacher) through OpenRouter.

Appends to data/teacher_responses.jsonl and skips pairs already present, so it
can be re-run after interruptions. Stops once the summed OpenRouter cost
reaches --budget dollars.
"""

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import DATA, TEACHER_ROUTES

URL = "https://openrouter.ai/api/v1/chat/completions"
lock = threading.Lock()
spent = 0.0


def call(model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "usage": {"include": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 402, 403, 404) or attempt == 4:
                return {"error": f"{code}: {str(e)[:200]}"}
            time.sleep(2 ** attempt * 3)
    return {"error": "unreachable"}


def main() -> None:
    global spent
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=25.0)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--teachers", default=",".join(TEACHER_ROUTES))
    ap.add_argument("--out", default=str(DATA / "teacher_responses.jsonl"))
    args = ap.parse_args()

    prompts = [json.loads(line) for line in open(DATA / "prompts.jsonl")]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            if r.get("content"):
                done.add((r["prompt_id"], r["teacher"]))
            spent += r.get("cost") or 0.0
    jobs = [
        (p, t)
        for p in prompts
        for t in args.teachers.split(",")
        if (p["id"], t) not in done
    ]
    print(f"{len(jobs)} jobs; already spent ${spent:.3f}", flush=True)
    out = open(args.out, "a")

    def work(job):
        global spent
        p, t = job
        with lock:
            if spent >= args.budget:
                return
        r = call(TEACHER_ROUTES[t], p["messages"], args.max_tokens, args.temperature)
        rec = {"prompt_id": p["id"], "capability": p["capability"], "teacher": t,
               "model": TEACHER_ROUTES[t]}
        if "error" in r:
            rec["error"] = r["error"]
        else:
            ch = r["choices"][0]
            u = r.get("usage") or {}
            rec.update(
                content=ch["message"].get("content"),
                reasoning=ch["message"].get("reasoning"),
                finish_reason=ch.get("finish_reason"),
                provider=r.get("provider"),
                completion_tokens=u.get("completion_tokens"),
                cost=u.get("cost"),
            )
        with lock:
            spent += rec.get("cost") or 0.0
            out.write(json.dumps(rec) + "\n")
            out.flush()

    n = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for _ in ex.map(work, jobs):
            n += 1
            if n % 100 == 0:
                print(f"{n}/{len(jobs)} done, spent ${spent:.3f}", flush=True)
    print(f"finished; total spent ${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()

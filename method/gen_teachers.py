"""Generate teacher responses for the probe prompts through OpenRouter.

Reads OPENROUTER_API_KEY from the environment. Resumable: one JSON line per
(teacher, prompt) in data/teacher_responses/<teacher>.jsonl.

Usage: python gen_teachers.py data/prompts.jsonl data/teacher_responses [--budget 60]
       [--teachers large,beam] [--workers 24] [--max-tokens 4096]
"""

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

TEACHER_MODELS = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    # Llama 3.1 405B Instruct is no longer served on OpenRouter; the 70B Instruct
    # model shares its post-training recipe and is used as a stand-in.
    "llama405": "meta-llama/llama-3.1-70b-instruct",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
URL = "https://openrouter.ai/api/v1/chat/completions"
lock = threading.Lock()
spent = 0.0


def call(model, item, max_tokens, temperature, seed):
    messages = []
    if item.get("system"):
        messages.append({"role": "system", "content": item["system"]})
    messages.append({"role": "user", "content": item["prompt"]})
    body = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "seed": seed, "usage": {"include": True},
    }).encode()
    delay = 4.0
    for attempt in range(6):
        req = urllib.request.Request(URL, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "X-Title": "model-genealogy-probe",
        })
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                res = json.load(r)
            if "choices" in res and res["choices"]:
                return res
            err = res.get("error", {})
        except urllib.error.HTTPError as e:
            try:
                err = json.load(e)
            except Exception:
                err = {"code": e.code}
            if e.code in (400, 401, 402, 403, 404):
                return {"error": err}
        except Exception as e:  # network / timeout
            err = {"exception": repr(e)}
        time.sleep(delay)
        delay = min(delay * 2, 60)
    return {"error": err}


def main():
    global spent
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("outdir")
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--teachers", default=",".join(TEACHER_MODELS))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.prompts)]
    os.makedirs(args.outdir, exist_ok=True)
    jobs = []
    for t in args.teachers.split(","):
        path = os.path.join(args.outdir, f"{t}.jsonl")
        done = set()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if r.get("content") or r.get("tool_calls") or (r.get("reasoning") and r.get("finish_reason") != "tool_calls"):
                    done.add(r["id"])
                spent += r.get("cost") or 0.0
        jobs += [(t, it) for it in items if it["id"] not in done]
    print(f"{len(jobs)} jobs; previously spent ${spent:.2f}", flush=True)

    def run(t, it):
        global spent
        with lock:
            if spent > args.budget:
                return t, it["id"], "skipped (budget)"
        res = call(TEACHER_MODELS[t], it, args.max_tokens, args.temperature, args.seed)
        if "error" in res:
            return t, it["id"], f"error {json.dumps(res['error'])[:200]}"
        ch = res["choices"][0]
        msg = ch.get("message") or {}
        usage = res.get("usage") or {}
        rec = {
            "id": it["id"], "cap": it["cap"], "src": it["src"], "teacher": t,
            "model": res.get("model"), "provider": res.get("provider"),
            "content": msg.get("content") or "", "reasoning": msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls"),
            "finish_reason": ch.get("finish_reason"), "usage": usage,
            "cost": usage.get("cost") or 0.0,
        }
        with lock:
            spent += rec["cost"]
            with open(os.path.join(args.outdir, f"{t}.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return t, it["id"], f"ok {usage.get('completion_tokens')} tok ${rec['cost']:.4f}"

    n = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, t, it) for t, it in jobs]
        for fut in as_completed(futs):
            t, i, msg = fut.result()
            n += 1
            if n % 25 == 0 or not msg.startswith("ok"):
                print(f"[{n}/{len(jobs)}] {t} {i} {msg} | spent ${spent:.2f}", flush=True)
    print(f"done; spent ${spent:.2f}", flush=True)


if __name__ == "__main__":
    main()

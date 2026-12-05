"""Build capability-specific probe prompts from public benchmarks (HF datasets-server API)."""
import json, random, sys, time, urllib.request, urllib.parse

API = "https://datasets-server.huggingface.co/rows"
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/prompts.jsonl"
N_PER_CAP = 48


def _get(params):
    q = urllib.parse.urlencode(params)
    delay = 5
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return json.load(r)
        except Exception as e:  # 429 / transient
            time.sleep(delay); delay = min(delay * 2, 60)
    raise RuntimeError(f"failed: {params}")


def rows(dataset, config, split, n, seed, page=100):
    """n rows sampled (seeded) from one page of `page` rows at a seeded random offset."""
    base = {"dataset": dataset, "config": config, "split": split}
    total = _get({**base, "offset": 0, "length": 1})["num_rows_total"]
    rng = random.Random(seed)
    off = rng.randrange(0, max(1, total - page))
    got = [x["row"] for x in _get({**base, "offset": off, "length": min(page, total)})["rows"]]
    time.sleep(1)
    return rng.sample(got, min(n, len(got)))


def mc(question, choices):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    return f"{question}\n\n{opts}\n\nExplain your reasoning, then give the final answer."


items = []
def add(cap, src, prompt, system=None):
    items.append({"id": f"{cap}-{len([x for x in items if x['cap']==cap]):03d}", "cap": cap, "src": src,
                  "system": system, "prompt": prompt.strip()})

# ---- reasoning
for r in rows("allenai/ai2_arc", "ARC-Challenge", "test", 14, 1):
    add("reasoning", "arc_challenge", mc(r["question"], r["choices"]["text"]))
for r in rows("tau/commonsense_qa", "default", "validation", 12, 2):
    add("reasoning", "commonsense_qa", mc(r["question"], r["choices"]["text"]))
mmlu = [r for r in rows("TIGER-Lab/MMLU-Pro", "default", "test", 40, 3) if r["category"] not in ("math",)]
for r in mmlu[:14]:
    add("reasoning", "mmlu_pro", mc(r["question"], r["options"]))
for r in rows("TAUR-Lab/MuSR", "default", "object_placements", 8, 4):
    import ast
    ch = r["choices"]
    if isinstance(ch, str):
        ch = ast.literal_eval(ch)
    add("reasoning", "musr", mc(r["narrative"] + "\n\n" + r["question"], ch))
# ---- math
for r in rows("openai/gsm8k", "main", "test", 20, 5):
    add("math", "gsm8k", r["question"])
for r in rows("HuggingFaceH4/MATH-500", "default", "test", 20, 6):
    add("math", "math500", r["problem"])
for r in rows("deepmind/aqua_rat", "raw", "test", 8, 7):
    add("math", "aqua_rat", mc(r["question"], r["options"]))
# ---- IF
for r in rows("google/IFEval", "default", "train", 48, 8):
    add("IF", "ifeval", r["prompt"])
# ---- agentic (coding + text tool calling)
for r in rows("openai/openai_humaneval", "openai_humaneval", "test", 10, 9):
    add("agentic", "humaneval", "Complete the following Python function. Return the full implementation.\n\n```python\n" + r["prompt"] + "```")
for r in rows("google-research-datasets/mbpp", "sanitized", "test", 10, 10):
    tests = "\n".join(r["test_list"][:1])
    add("agentic", "mbpp", f"{r['prompt']}\nYour code should pass this test:\n{tests}")
for r in rows("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", 28, 11):
    conv = r["conversations"]
    sysm = next((m["value"] for m in conv if m["from"] == "system"), None)
    user = next((m["value"] for m in conv if m["from"] == "human"), None)
    if sysm and user and len(sysm) < 6000:
        add("agentic", "hermes_fc", user, system=sysm)
agentic = [x for x in items if x["cap"] == "agentic"]
# keep exactly N_PER_CAP per capability where possible
final = []
for cap in ["reasoning", "math", "IF", "agentic"]:
    xs = [x for x in items if x["cap"] == cap][:N_PER_CAP]
    final += xs
with open(OUT, "w") as f:
    for x in final:
        f.write(json.dumps(x) + "\n")
from collections import Counter
print(Counter((x["cap"], x["src"]) for x in final))

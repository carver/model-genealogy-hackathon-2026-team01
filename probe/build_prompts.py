"""Build the probe prompt set from public benchmark datasets.

Writes data/prompts.jsonl with one chat prompt per line:
{"id", "capability", "source", "messages"}
Rows come from the Hugging Face datasets-server API, at offsets drawn with a fixed seed.
"""

import json
import random
import urllib.parse
import urllib.request

from common import DATA

SEED = 20261205
API = "https://datasets-server.huggingface.co/rows"


def rows(dataset: str, config: str, split: str, n: int, total: int, rng) -> list[dict]:
    """Fetch n rows from random, non-overlapping 5-row windows."""
    out: list[dict] = []
    starts = rng.sample(range(0, total - 5, 5), k=(n + 4) // 5)
    for start in starts:
        q = urllib.parse.urlencode(
            dict(dataset=dataset, config=config, split=split, offset=start, length=5)
        )
        with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
            out.extend(x["row"] for x in json.load(r)["rows"])
    return out[:n]


def mc_prompt(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\n\n{opts}\n\nWhich option is correct? Explain your reasoning."


def main() -> None:
    rng = random.Random(SEED)
    prompts: list[dict] = []

    def add(cap: str, source: str, messages: list[dict]) -> None:
        prompts.append(
            {
                "id": f"{cap}-{sum(p['capability'] == cap for p in prompts):03d}",
                "capability": cap,
                "source": source,
                "messages": messages,
            }
        )

    # math: grade-school word problems and competition problems
    for r in rows("openai/gsm8k", "main", "test", 40, 1319, rng):
        add("math", "gsm8k", [{"role": "user", "content": r["question"]}])
    for r in rows("HuggingFaceH4/MATH-500", "default", "test", 40, 500, rng):
        add("math", "math500", [{"role": "user", "content": r["problem"]}])

    # reasoning: multi-domain multiple-choice questions that need multi-step thought
    for r in rows("TIGER-Lab/MMLU-Pro", "default", "test", 50, 12032, rng):
        add("reasoning", "mmlu_pro",
            [{"role": "user", "content": mc_prompt(r["question"], r["options"])}])
    for r in rows("allenai/ai2_arc", "ARC-Challenge", "test", 30, 1172, rng):
        add("reasoning", "arc_challenge",
            [{"role": "user", "content": mc_prompt(r["question"], r["choices"]["text"])}])

    # IF: verifiable formatting/length/keyword constraints
    for r in rows("google/IFEval", "default", "train", 80, 541, rng):
        add("IF", "ifeval", [{"role": "user", "content": r["prompt"]}])

    # agentic: tool/function calling with tool schemas in the system prompt
    for r in rows("NousResearch/hermes-function-calling-v1", "func_calling_singleturn",
                  "train", 80, 1893, rng):
        conv = r["conversations"]
        msgs = []
        for turn in conv:
            role = {"system": "system", "human": "user"}.get(turn["from"])
            if role is None:
                break  # stop at the first model turn; teachers write the answer
            msgs.append({"role": role, "content": turn["value"]})
        add("agentic", "hermes_fc", msgs)

    DATA.mkdir(exist_ok=True)
    with open(DATA / "prompts.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    counts = {c: sum(p["capability"] == c for p in prompts) for c in
              ("reasoning", "math", "IF", "agentic")}
    print(f"wrote {len(prompts)} prompts to {DATA / 'prompts.jsonl'}: {counts}")


if __name__ == "__main__":
    main()

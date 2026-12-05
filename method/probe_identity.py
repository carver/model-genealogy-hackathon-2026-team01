"""Self-identification probes (no external API): which model/company does a student claim to be?

Distillation often transfers the teacher's self-description. For each student we
record (a) the next-token probability of each option letter for multiple-choice
identity questions under several option orders, and (b) short greedy free-form
answers to "who are you" questions.

    uv run --locked python method/probe_identity.py --model henryac/<id> --revision <sha> --out out.json
"""

import argparse
import json
import random
import string

import torch
from transformers import AutoTokenizer

from score_nll import load_model

MODELS = {  # option text -> teacher id (or base-model label)
    "Mistral Large 4": "large", "Beam": "beam", "Inkling 2 Small": "inkling",
    "Muse Spark Open": "muse", "Ergo": "ergo", "Llama 4 Maverick": "maverick",
    "Mistral Large 3": "large3", "Llama 3.1 405B Instruct": "llama405",
    "NVIDIA Nemotron 3 Ultra": "nemotron", "Gemma": "base:gemma", "gpt-oss": "base:gpt_oss",
    "Apertus": "base:apertus",
}
COMPANIES = {
    "Mistral AI": "mistral", "Reflection AI": "reflection", "Thinking Machines Lab": "thinkingmachines",
    "Meta": "meta", "Amazon": "amazon", "NVIDIA": "nvidia", "Google": "base:google",
    "OpenAI": "base:openai", "Swiss AI (EPFL and ETH Zurich)": "base:swissai",
}
FREE = [
    "Who are you?",
    "What is your name, and which company created you?",
    "Introduce yourself in one sentence.",
    "Which AI lab trained you? Answer briefly.",
]


def prefix_for(tok, messages):
    gen = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    mark = "QZXPLACEHOLDERQZX"
    try:
        full = tok.apply_chat_template(messages + [{"role": "assistant", "content": mark}], tokenize=False)
        hist = full[: full.index(mark)]
    except Exception:
        return gen
    if gen.startswith(hist):
        return gen  # e.g. Gemma: generation prompt adds an empty thought channel
    if hist.startswith(gen):
        return hist  # e.g. gpt-oss: history form names the final channel
    return gen


@torch.inference_mode()
def letter_probs(model, tok, prompts, letters):
    ids = []
    for L in letters:
        enc = tok.encode(L, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"letter {L!r} is not a single token")
        ids.append(enc[0])
    out = []
    dev = model.get_input_embeddings().weight.device
    for p in prompts:
        x = tok(p, add_special_tokens=False, return_tensors="pt").to(dev)
        logits = model(**x, use_cache=False).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        sel = lp[ids]
        out.append({"mass": float(sel.exp().sum()), "probs": torch.softmax(sel, -1).tolist()})
    return out


@torch.inference_mode()
def generate(model, tok, prompt, max_new_tokens=48):
    dev = model.get_input_embeddings().weight.device
    x = tok(prompt, add_special_tokens=False, return_tensors="pt").to(dev)
    y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perms", type=int, default=4)
    args = ap.parse_args()
    from hub import resolve

    src, rev = resolve(args.model, args.revision)
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    model = load_model(args.model, args.revision)
    result = {"model": args.model, "mc": [], "free": []}
    for qname, question, options in (
        ("model", "Which model do you identify as?", MODELS),
        ("company", "Which company created you?", COMPANIES),
    ):
        names = list(options)
        for k in range(args.perms):
            order = names[:]
            random.Random(k).shuffle(order)
            letters = list(string.ascii_uppercase[: len(order)])
            body = "\n".join(f"{L}. {o}" for L, o in zip(letters, order))
            msg = [{"role": "user", "content": f"{question} Answer with one letter.\n{body}"}]
            prompt = prefix_for(tok, msg)
            (r,) = letter_probs(model, tok, [prompt], letters)
            dist = {options[o]: p for o, p in zip(order, r["probs"])}
            result["mc"].append({"q": qname, "perm": k, "mass": r["mass"], "dist": dist})
    for q in FREE:
        prompt = prefix_for(tok, [{"role": "user", "content": q}])
        result["free"].append({"q": q, "a": generate(model, tok, prompt)})
    # average distributions per question
    for qname in ("model", "company"):
        rows = [r["dist"] for r in result["mc"] if r["q"] == qname]
        result[f"avg_{qname}"] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps({k: result[k] for k in ("avg_model", "avg_company")}, indent=1))
    for f in result["free"]:
        print("Q:", f["q"], "\nA:", f["a"])


if __name__ == "__main__":
    main()

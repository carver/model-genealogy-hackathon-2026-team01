"""Did a student learn its training prompts? A ~30-minute go/no-go check.

If the organizers' SFT kept user turns in the loss, a distilled student learned
the distribution of its training prompts, and we can sample them back out. This
compares a student with a same-family control that was not distilled (all-zero
answer key):

1. Regurgitation: samples from an opened user turn (temperature 1, no top-k or
   top-p), with crude capability cue rates and template-repetition stats.
2. Probe prompts: NLL of each probe prompt inside a user turn and as plain text.
   A student that learned user turns models real prompts better than the
   control inside the user turn, beyond any change on the same text out of
   chat context (difference in differences < 0).
3. Divergence: KL(student || control) per token on user turns, estimated from
   the student's own samples, next to the same estimate on assistant turns,
   which distillation certainly moved.

The verdict keys on (2): in a simulation with SmolLM2-135M, a student trained
with user turns in the loss got much better at real prompts of its training
capability inside user turns; a loss-masked one got worse at all of them. Cue
rates and user-turn KL rose in both, so they only describe. Read the samples
to confirm either way.

    uv run --locked python method/leak_check.py \\
        --student henryac/d0f25bd646a345d3823c4b1b238c7103 \\
        --control henryac/1332faafd21c4f19a6ed208fd74dd9dd

    # instant tokenizer-only sanity check, no weights:
    uv run --locked python method/leak_check.py --student ... --control ... \\
        --check-template

Revisions default to the pinned challenge revisions. Student and control must
share a tokenizer. Each model phase is cached in --out, so a rerun resumes.
Writes report.md, summary.json and samples_*.jsonl to --out.
"""

import argparse
import collections
import gc
import json
import os
import platform
import random
import re
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

SENTINEL = "XQZSENTINELXQZ"
CUES = {  # crude: only the student-vs-control difference means anything
    "math": r"\\(?:frac|sqrt|cdot|times|boxed)\b|\$[^$\n]{1,80}\$"
    r"|\b(?:solve|calculate|compute|evaluate|simplify|how many|how much"
    r"|find (?:the|all|x|y))\b",
    "IF": r"\b(?:your (?:entire )?(?:response|answer|reply|output)"
    r"|in all (?:lowercase|capital)|at least \d+|at most \d+|no more than \d+"
    r"|exactly \d+|placeholders?|wrap (?:your|the) entire"
    r"|end your (?:response|answer)|bullet points?|markdown)\b|\bP\.S\.",
    "code": r"```|\bdef \w+\(|\b(?:write|implement|complete) (?:a |the )?(?:\w+ )?"
    r"(?:function|program|script|class|method)\b",
    "tools": r"<tools>|\btool_call|\bfunction[ _]call"
    r"|\"(?:name|parameters|arguments)\"\s*:"
    r"|\bapi\b|\bjson schema\b|\bavailable (?:tools|functions)\b",
    "choice": r"^\s*\(?[A-E][).:]\s+\S|\bwhich of the following\b|\banswer choices\b",
}
CUE_RE = {k: re.compile(v, re.I | re.M) for k, v in CUES.items()}


def pinned_revision(repo):
    try:
        from genealogy import STUDENT_MODELS
    except Exception:  # outside the starter environment
        return None
    m = STUDENT_MODELS.get(repo)
    return m.revision if m else None


def user_turn_parts(tok):
    """Text that opens a user turn, and the id of the special token that closes it."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": SENTINEL}], tokenize=False
    )
    i = text.index(SENTINEL)
    ids = tok(text[i + len(SENTINEL) :], add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids) | set(tok.added_tokens_decoder)
    return text[:i], (ids[0] if ids and ids[0] in special else None)


def messages(item):
    sys_msg = (
        [{"role": "system", "content": item["system"]}] if item.get("system") else []
    )
    return sys_msg + [{"role": "user", "content": item["prompt"]}]


def span_seq(tok, text, cs, ce):
    """Return (ids, a, b): tokens [a, b) lie inside characters [cs, ce)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = [
        k
        for k, (s, e) in enumerate(enc["offset_mapping"])
        if s >= cs and e <= ce and e > s
    ]
    if not pos:
        return None
    a, b = max(pos[0], 1), pos[-1] + 1
    return (enc["input_ids"][:b], a, b) if a < b else None


def probe_seqs(tok, item, max_len):
    """The probe prompt scored inside its chat turn, and as plain text after BOS."""
    content = item["prompt"].strip()
    chat = tok.apply_chat_template(messages(item), tokenize=False)
    cs = chat.rfind(content)
    user = span_seq(tok, chat, cs, cs + len(content)) if cs >= 0 else None
    bos = tok.bos_token or ""
    plain = span_seq(tok, bos + content, len(bos), len(bos) + len(content))
    if user is None or plain is None or max(len(user[0]), len(plain[0])) > max_len:
        return None
    return user, plain


def load_tokenizer(repo, rev):
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    assert tok is not None, f"no tokenizer in {repo}"
    return tok


def load_model(repo, rev, dtype, device_map):
    # use_kernels=False as in genealogy.models: hub kernels need network access and
    # a writable cache, and scoring does not need them.
    kw = dict(
        revision=rev,
        dtype=getattr(torch, dtype),
        device_map=device_map,
        use_kernels=False,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, **kw)
    except Exception as first:  # multimodal checkpoints (*ForConditionalGeneration)
        from transformers import AutoModelForImageTextToText

        msg = f"{type(first).__name__}: {first}"[:300]
        print(
            f"AutoModelForCausalLM failed ({msg}); trying AutoModelForImageTextToText"
        )
        try:
            model = AutoModelForImageTextToText.from_pretrained(repo, **kw)
        except Exception:
            raise first  # the first error is the informative one
    return model.eval()


def stop_ids(gen_config, tok, end_id):
    eos = gen_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    return ids | {t for t in (tok.eos_token_id, end_id) if t is not None}


@torch.inference_mode()
def generate(model, prompts, max_new, batch, stop, pad_id, seed):
    """Ancestral sampling at temperature 1 with no truncation, so that averaging
    NLL differences over the samples estimates a KL divergence."""
    dev = model.get_input_embeddings().weight.device
    torch.manual_seed(seed)
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for r, i in enumerate(idx):  # left padding
            ids[r, width - len(prompts[i]) :] = torch.tensor(prompts[i])
            att[r, width - len(prompts[i]) :] = 1
        gen = model.generate(
            input_ids=ids.to(dev),
            attention_mask=att.to(dev),
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            max_new_tokens=max_new,
            eos_token_id=sorted(stop),
            pad_token_id=pad_id,
        )
        for r, i in enumerate(idx):
            g = gen[r, width:].tolist()
            cut = next((k for k, t in enumerate(g) if t in stop), None)
            out[i] = {
                "ids": g if cut is None else g[: cut + 1],
                "ended": cut is not None,
            }
        print(f"  sampled {min(s + batch, len(order))}/{len(order)}", flush=True)
    return out


def _score_batch(model, batch, pad_id, dev):
    width = max(len(ids) for ids, _, _ in batch)
    x = torch.full((len(batch), width), pad_id, dtype=torch.long)
    att = torch.zeros_like(x)
    for r, (ids, _, _) in enumerate(batch):
        x[r, : len(ids)] = torch.tensor(ids)
        att[r, : len(ids)] = 1
    logits = model(
        input_ids=x.to(dev), attention_mask=att.to(dev), use_cache=False
    ).logits
    out = []
    for r, (_, a, b) in enumerate(batch):
        lg = logits[r, a - 1 : b - 1].float()
        lp = torch.log_softmax(lg, dim=-1).gather(-1, x[r, a:b].to(lg.device)[:, None])[
            :, 0
        ]
        out.append([float(-lp.sum()), b - a])
    del logits
    return out


@torch.inference_mode()
def score(model, seqs, pad_id, batch_tokens):
    """[summed NLL, token count] of tokens [a, b) for each (ids, a, b)."""
    dev = model.get_input_embeddings().weight.device
    res = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(seqs[order[j]][0]) <= batch_tokens:
            j += 1
        idx = order[i:j]
        try:
            vals = _score_batch(model, [seqs[k] for k in idx], pad_id, dev)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            vals = [_score_batch(model, [seqs[k]], pad_id, dev)[0] for k in idx]
        for k, v in zip(idx, vals):
            res[k] = v
        i = j
    return res


def boot(vals, weights=None, n=2000, seed=0):
    """(weighted mean, 2.5th pct, 97.5th pct) with a percentile bootstrap."""
    w = weights or [1.0] * len(vals)

    def mean(ix):
        return sum(vals[i] * w[i] for i in ix) / sum(w[i] for i in ix)

    rng = random.Random(seed)
    reps = sorted(mean([rng.randrange(len(vals)) for _ in vals]) for _ in range(n))
    return [mean(range(len(vals))), reps[int(0.025 * n)], reps[int(0.975 * n) - 1]]


def describe(tok, samples):
    texts = [
        tok.decode(s["ids"][:-1] if s["ended"] else s["ids"]).strip() for s in samples
    ]
    n = len(texts)
    cues = {k: sum(bool(r.search(t)) for t in texts) / n for k, r in CUE_RE.items()}
    cues["any"] = sum(any(r.search(t) for r in CUE_RE.values()) for t in texts) / n
    words = [t.split() for t in texts]
    bigrams = [tuple(w[j : j + 2]) for w in words for j in range(len(w) - 1)]
    firsts = collections.Counter(" ".join(w[:5]).lower() for w in words if w)
    return {
        "texts": texts,
        "n": n,
        "mean_tokens": sum(len(s["ids"]) for s in samples) / n,
        "ended": sum(s["ended"] for s in samples) / n,
        "empty": sum(not t for t in texts) / n,
        "duplicates": 1 - len(set(texts)) / n,
        "distinct2": len(set(bigrams)) / max(1, len(bigrams)),
        "cues": cues,
        "top_prefixes": [[p, c] for p, c in firsts.most_common(8) if c > 1],
    }


def analyze(tok, samples, S, C, pid, meta):
    rows = collections.defaultdict(lambda: {"du": [], "dp": [], "did": []})
    for k, i in enumerate(pid):
        (su, n), (cu, _) = S["probe_user"][k], C["probe_user"][k]
        (sp, m), (cp, _) = S["probe_plain"][k], C["probe_plain"][k]
        du, dp = (su - cu) / n, (sp - cp) / m
        for g in ("all", f"cap:{meta[i]['cap']}", f"src:{meta[i]['src']}"):
            rows[g]["du"].append(du)
            rows[g]["dp"].append(dp)
            rows[g]["did"].append(du - dp)
    probe = {
        g: {k: boot(v) for k, v in r.items()} | {"n": len(r["du"])}
        for g, r in rows.items()
    }

    def kl(own, other):  # E_own[log own - log other], per token
        return boot(
            [(o[0] - s[0]) / s[1] for s, o in zip(own, other)], [s[1] for s in own]
        )

    div = {
        "user": {
            "S||C": kl(S["S_user"], C["S_user"]),
            "C||S": kl(C["C_user"], S["C_user"]),
        },
        "asst": {
            "S||C": kl(S["S_asst"], C["S_asst"]),
            "C||S": kl(C["C_asst"], S["C_asst"]),
        },
    }
    desc = {k: describe(tok, samples[k]) for k in ("S_user", "C_user")}
    return probe, div, desc


def ci(v, fmt="+.2f"):
    return f"{v[0]:{fmt}} [{v[1]:{fmt}}, {v[2]:{fmt}}]"


def verdict(probe, div, desc):
    """Keyed on whether the student got better than the control at real prompts
    inside user turns. Masked training only lets user turns drift, which makes real
    prompts less likely. In a simulation it also raised task-cue rates and
    user-turn KL, so those two only describe.

    That gain means nothing when the student also beats the control on the same text
    out of chat context: an instruct control can be a poor plain-text model that any
    SFT student beats (d0f25bd6 vs 1332faaf: 2 to 3.3 nats/token in every
    capability, with no prompts in the samples). Then the call is CONFOUNDED."""
    caps = sorted(g for g in probe if g.startswith("cap:"))
    better = [g[4:] for g in caps if probe[g]["du"][2] < -0.05]
    plain = all(probe[g]["dp"][2] < -1.0 for g in caps)
    ku, ka = div["user"]["S||C"][0], div["asst"]["S||C"][0]
    cue_s, cue_c = (desc[k]["cues"]["any"] for k in ("S_user", "C_user"))
    # Both models sample with the same seed, so the first tokens of a pair match
    # when the two distributions at the start of the user turn are alike.
    pairs = list(zip(desc["S_user"]["texts"], desc["C_user"]["texts"]))
    shared = sum(len(os.path.commonprefix(p)) >= 3 for p in pairs) / max(1, len(pairs))
    why = [
        "probe NLL in the user turn, student minus control (nats/token): "
        + ", ".join(f"{g[4:]} {ci(probe[g]['du'])}" for g in caps),
        "the same text out of chat context: "
        + ", ".join(f"{g[4:]} {probe[g]['dp'][0]:+.2f}" for g in caps),
        "user turn minus out of chat context: "
        + ", ".join(f"{g[4:]} {probe[g]['did'][0]:+.2f}" for g in caps),
        f"user-turn samples with a task cue: student {cue_s:.0%}, control {cue_c:.0%}",
        f"user-turn samples that open like the control's (same seed): {shared:.0%}",
        f"KL(student||control) per token: user turns {ku:.3f}, "
        f"assistant turns {ka:.3f}",
    ]
    if better and plain:
        return "CONFOUNDED", better, why
    if better:
        return "LEAK LIKELY", better, why
    if all(probe[g]["du"][1] > -0.02 for g in caps):
        return "NO LEAK SIGNAL", better, why
    return "AMBIGUOUS", better, why


NEXT = {
    "LEAK LIKELY": "The student models real {caps} prompts better than the control "
    "inside user turns, so user turns were probably in the training loss. Confirm it "
    "in the samples: training-style prompts the control doesn't write. (If they read "
    "like answers or generic requests, the gain may come from the response content "
    "instead.) Then search candidate public datasets for verbatim strings from "
    "samples_S_user.jsonl, and rerun with a larger --n-user to build matched probes.",
    "NO LEAK SIGNAL": "The student is no better than the control at real prompts in "
    "user turns: the pattern masked training gives. One exception: if the student's "
    "samples read like a coherent task pool unlike the control's, it learned prompts "
    "unlike our probes, so treat that as a leak. Otherwise deprioritize finding the "
    "prompt generator.",
    "AMBIGUOUS": "Mixed probe signal. Read the samples side by side; a second pair "
    "(e.g. the Gemma 4 31B students d3b3835d vs f1321ca9) can break the tie.",
    "CONFOUNDED": "The student beats the control at {caps} prompts by over 1 "
    "nat/token out of chat context too, in every capability. The control is a poor "
    "plain-text model that any student fine-tuned on millions of tokens beats, "
    "prompts masked or not, so the user-turn gain doesn't single out user turns. "
    "Decide from the samples: a leak shows up as training-style prompts the control "
    "doesn't write, and as user-turn openings that stop matching the control's (in "
    "the SmolLM2 simulation, 8% matched with prompts in the loss and 25% with them "
    "masked).",
}


def write_report(path, run, probe, div, desc, call, better, why):
    L = [f"# Prompt-leak check: {call}", ""]
    L += [f"- {w}" for w in why] + [
        "",
        NEXT[call].format(caps="/".join(better)),
        "",
        "## Run",
        "",
    ]
    L += [f"- {k}: `{v}`" for k, v in run.items()] + [""]
    L += ["## Probe prompts (nats/token, student minus control, 95% bootstrap CI)", ""]
    L += [
        "Negative = the student models these prompts better than the control. "
        "*In user turn* scores the prompt inside its chat turn, *plain* the same "
        "text after BOS, *DiD* their difference.",
        "",
    ]
    L += ["| group | n | in user turn | plain | DiD |", "|---|---|---|---|---|"]
    for g in sorted(probe, key=lambda g: (g != "all", not g.startswith("cap:"), g)):
        p = probe[g]
        cells = " | ".join(ci(p[k], "+.3f") for k in ("du", "dp", "did"))
        L.append(f"| {g} | {p['n']} | {cells} |")
    L += [
        "",
        "## Divergence (nats/token, 95% bootstrap CI)",
        "",
        "Assistant turns are the yardstick: distillation moved them for sure.",
        "",
        "| turn | KL(student‖control) | KL(control‖student) |",
        "|---|---|---|",
    ]
    for t in ("user", "asst"):
        cells = " | ".join(ci(div[t][k], ".3f") for k in ("S||C", "C||S"))
        L.append(f"| {t} | {cells} |")
    L += ["", "## User-turn samples", "", "| | student | control |", "|---|---|---|"]
    s, c = desc["S_user"], desc["C_user"]
    for k, f in (
        ("n", "{:.0f}"),
        ("mean_tokens", "{:.0f}"),
        ("ended", "{:.0%}"),
        ("empty", "{:.0%}"),
        ("duplicates", "{:.0%}"),
        ("distinct2", "{:.2f}"),
    ):
        L.append(f"| {k} | {f.format(s[k])} | {f.format(c[k])} |")
    for k in list(CUES) + ["any"]:
        L.append(f"| cue: {k} | {s['cues'][k]:.0%} | {c['cues'][k]:.0%} |")
    for name, d in (("Student", s), ("Control", c)):
        L += [
            "",
            f"Most repeated openings ({name.lower()}): "
            + (", ".join(f"`{p}` ×{n}" for p, n in d["top_prefixes"]) or "none"),
        ]
    for name, d in (("Student", s), ("Control", c)):
        L += ["", f"### {name} samples (first 20, cut at 500 characters)", ""]
        for k, t in enumerate(d["texts"][:20]):
            L += [
                f"{k + 1}.",
                "~~~~",
                (t[:500] + (" …" if len(t) > 500 else "")) or "(empty)",
                "~~~~",
            ]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--student", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--student-revision")
    ap.add_argument("--control-revision")
    ap.add_argument("--prompts", default="method/data/prompts.jsonl")
    ap.add_argument("--out", help="default: method/data/leak_check/<student id[:8]>")
    ap.add_argument(
        "--n-user", type=int, default=100, help="user-turn samples per model"
    )
    ap.add_argument(
        "--n-asst",
        type=int,
        default=32,
        help="probes answered per model, over all capabilities",
    )
    ap.add_argument("--max-new-user", type=int, default=384)
    ap.add_argument("--max-new-asst", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=25)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument(
        "--max-probes", type=int, default=0, help="probes per capability (0 = all)"
    )
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--check-template",
        action="store_true",
        help="tokenizer-only sanity check, then exit",
    )
    args = ap.parse_args()
    t0 = time.time()
    out = args.out or os.path.join(
        "method/data/leak_check", args.student.rstrip("/").split("/")[-1][:8]
    )
    s_rev = args.student_revision or pinned_revision(args.student)
    c_rev = args.control_revision or pinned_revision(args.control)

    tok = load_tokenizer(args.student, s_rev)
    tok_c = load_tokenizer(args.control, c_rev)
    if tok.get_vocab() != tok_c.get_vocab():
        raise SystemExit(
            "Student and control tokenizers differ: "
            "pick a control from the same family."
        )
    prefix, end_id = user_turn_parts(tok)
    if user_turn_parts(tok_c)[0] != prefix:
        print(
            "warning: the control's template opens user turns differently; "
            "using the student's"
        )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    user_prompt = tok(prefix, add_special_tokens=False)["input_ids"]

    items = [json.loads(line) for line in open(args.prompts)]
    by_cap = collections.defaultdict(list)
    for it in items:
        by_cap[it["cap"]].append(it)
    if args.max_probes:
        items = [it for cap in by_cap for it in by_cap[cap][: args.max_probes]]
    meta = {it["id"]: {"cap": it["cap"], "src": it["src"]} for it in items}
    probes = {it["id"]: s for it in items if (s := probe_seqs(tok, it, args.max_len))}
    pid = sorted(probes)
    rng = random.Random(args.seed)
    per_cap = max(1, args.n_asst // len(by_cap))
    asst_prompts = []
    for cap in sorted(by_cap):
        for it in rng.sample(by_cap[cap], min(per_cap, len(by_cap[cap]))):
            text = tok.apply_chat_template(
                messages(it), tokenize=False, add_generation_prompt=True
            )
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) + args.max_new_asst <= args.max_len:
                asst_prompts.append(ids)
    print(
        f"{len(pid)}/{len(items)} probes usable, "
        f"{len(asst_prompts)} assistant prompts; "
        f"user turn opens with {prefix[-40:]!r}",
        flush=True,
    )

    if args.check_template:
        stop = stop_ids(
            GenerationConfig.from_pretrained(args.student, revision=s_rev), tok, end_id
        )
        print("user-turn prefix:", repr(prefix))
        print(
            "end-of-user-turn token:",
            end_id,
            repr(tok.convert_ids_to_tokens(end_id)) if end_id is not None else "",
        )
        print("stop tokens:", {t: tok.convert_ids_to_tokens(t) for t in sorted(stop)})
        for i in [pid[0]] + [p for p in pid if meta[p]["src"] == "hermes_fc"][:1]:
            (ids, a, b), (pids, pa, pb) = probes[i]
            span, plain = tok.decode(ids[a:b]), tok.decode(pids[pa:pb])
            print(f"\n[{i}] user span: {span[:160]!r} ... {span[-60:]!r}")
            print(
                f"[{i}] context just before it: {tok.decode(ids[max(0, a - 6) : a])!r}"
            )
            print(
                f"[{i}] plain span: {plain[:80]!r}; context {tok.decode(pids[:pa])!r}"
            )
        print("\nassistant prompt ends with:", repr(tok.decode(asst_prompts[0][-10:])))
        return

    os.makedirs(out, exist_ok=True)
    config = {
        k: getattr(args, k)
        for k in (
            "student",
            "control",
            "prompts",
            "n_user",
            "n_asst",
            "max_new_user",
            "max_new_asst",
            "max_probes",
            "max_len",
            "seed",
        )
    }
    config |= {"student_revision": s_rev, "control_revision": c_rev}
    samples = {}

    def sample_seqs(key):
        pre = (
            [user_prompt] * len(samples[key]) if key.endswith("user") else asst_prompts
        )
        return [
            (p + s["ids"], len(p), len(p) + len(s["ids"]))
            for p, s in zip(pre, samples[key])
        ]

    def phase(name, repo, rev, tag, keys):
        path = os.path.join(out, f"{name}.json")
        if os.path.exists(path):
            res = json.load(open(path))
            if res["config"] != config:
                raise SystemExit(f"{path} comes from other settings: use a new --out.")
            print(f"[{name}] cached", flush=True)
            samples.update(res["samples"])
            return res["scores"]
        print(f"[{name}] loading {repo} @ {rev}", flush=True)
        model = load_model(repo, rev, args.dtype, args.device_map)
        print(f"[{name}] loaded at {time.time() - t0:.0f}s", flush=True)
        new = {}
        if tag:
            stop = stop_ids(model.generation_config, tok, end_id)
            new[f"{tag}_user"] = generate(
                model,
                [user_prompt] * args.n_user,
                args.max_new_user,
                args.gen_batch,
                stop,
                pad_id,
                args.seed,
            )
            new[f"{tag}_asst"] = generate(
                model,
                asst_prompts,
                args.max_new_asst,
                args.gen_batch,
                stop,
                pad_id,
                args.seed + 1,
            )
            samples.update(new)
        scores = {}
        for key in keys:
            seqs = (
                [probes[i][0] for i in pid]
                if key == "probe_user"
                else [probes[i][1] for i in pid]
                if key == "probe_plain"
                else sample_seqs(key)
            )
            scores[key] = score(model, seqs, pad_id, args.batch_tokens)
            print(
                f"[{name}] scored {key} ({len(seqs)}) at {time.time() - t0:.0f}s",
                flush=True,
            )
        with open(path, "w") as f:
            json.dump({"config": config, "samples": new, "scores": scores}, f)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return scores

    S = phase(
        "phase1_student",
        args.student,
        s_rev,
        "S",
        ["probe_user", "probe_plain", "S_user", "S_asst"],
    )
    C = phase(
        "phase2_control",
        args.control,
        c_rev,
        "C",
        ["probe_user", "probe_plain", "S_user", "S_asst", "C_user", "C_asst"],
    )
    S |= phase("phase3_student", args.student, s_rev, None, ["C_user", "C_asst"])

    probe, div, desc = analyze(tok, samples, S, C, pid, meta)
    call, better, why = verdict(probe, div, desc)
    advice = NEXT[call].format(caps="/".join(better))
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    run = config | {
        "hardware": ", ".join(gpus) or platform.processor() or "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    for key in ("S_user", "C_user", "S_asst", "C_asst"):
        with open(os.path.join(out, f"samples_{key}.jsonl"), "w") as f:
            for s in samples[key]:
                f.write(
                    json.dumps(
                        {
                            "text": tok.decode(s["ids"]),
                            "ended": s["ended"],
                            "tokens": len(s["ids"]),
                        }
                    )
                    + "\n"
                )
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(
            {
                "verdict": call,
                "better_caps": better,
                "why": why,
                "advice": advice,
                "run": run,
                "probe": probe,
                "divergence": div,
                "samples": {
                    k: {x: v for x, v in d.items() if x != "texts"}
                    for k, d in desc.items()
                },
            },
            f,
            indent=1,
        )
    write_report(
        os.path.join(out, "report.md"), run, probe, div, desc, call, better, why
    )
    print(
        f"\n{call}\n"
        + "\n".join(f"  - {w}" for w in why)
        + f"\n{advice}\nreport: {out}/report.md"
    )


if __name__ == "__main__":
    main()

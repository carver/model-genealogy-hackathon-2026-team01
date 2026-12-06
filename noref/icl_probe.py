"""In-context saturation probe: one student in isolation.

For each (capability, teacher t) score teacher t responses on target prompts under
three contexts: zero-shot, two shots of teacher t (same), two shots of a control
teacher (ctrl). Reads only this student and teacher_responses.jsonl.
"""
import argparse, gc, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path.home() / "bobby"))
import score_thinking as st
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path.home() / "noref" / __import__("os").environ.get("OUTDIR", "icl"); OUT.mkdir(parents=True, exist_ok=True)
REASONING = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
PLAIN = ["maverick", "large3", "llama405"]
import os
K = int(os.environ.get("K", 2))

def ctrl_of(t):
    g = REASONING if t in REASONING else PLAIN
    return g[(g.index(t) + 1) % len(g)]

def user_only(msgs):
    sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    usr = "\n\n".join(m["content"] for m in msgs if m["role"] == "user")
    return (sys_txt + "\n\n" + usr).strip()

def shot_text(tok, fam, r, c, max_r=128, max_c=64):
    trunc = lambda s, n: tok.decode(tok(s, add_special_tokens=False)["input_ids"][:n])
    r = trunc((r or "").strip(), max_r); c = trunc((c or "").strip(), max_c)
    if fam == "gemma4":
        return (f"<|channel>thought\n{r}\n<channel|>" if r else "<|channel>thought\n<channel|>") + c
    if fam == "apertus":
        return (f"<|inner_prefix|>{r}<|inner_suffix|>" if r else "<|inner_prefix|><|inner_suffix|>") + c
    if fam == "gptoss":
        return (f"<|channel|>analysis<|message|>{r}<|end|><|start|>assistant" if r else "") + f"<|channel|>final<|message|>{c}"
    return (f"<think>\n{r}\n</think>\n" if r else "") + c

def render_multi(tok, fam, shots, target_msgs):
    """shots: list of (user_text, assistant_text)."""
    msgs = []
    for i, (u, _) in enumerate(shots):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": f"@@SHOT{i}@@"}]
    msgs.append({"role": "user", "content": user_only(target_msgs)})
    kw = {"enable_thinking": True} if fam in ("gemma4", "apertus") else {}
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    for i, (_, a) in enumerate(shots):
        key = f"@@SHOT{i}@@"
        if fam == "gptoss":
            key = "<|channel|>final<|message|>" + key
        assert key in txt, (fam, txt[-600:])
        txt = txt.replace(key, a)
    return txt

@torch.no_grad()
def run(model_id, n_targets, batch_tokens):
    short = model_id.split("/")[-1]
    out_path = OUT / f"{short}.jsonl"
    if out_path.exists():
        print("exists", short); return
    pairs = st.load_dedup_pairs(0)
    by = {}
    prompts = {}
    for pr, r in pairs:
        by[(pr["capability"], r["teacher"], pr["id"])] = r; prompts[pr["id"]] = pr
    repo, cache_dir = st.resolve_repo(model_id); fam = st.detect_family(model_id, repo)
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    if "gpt-oss" in repo or fam == "gptoss":
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False, **kw).eval()
    print(f"[{short}] fam={fam} loaded {time.time()-t0:.0f}s", flush=True)
    caps = sorted({p["capability"] for p in prompts.values()})
    teachers = REASONING + PLAIN
    items = []
    for cap in caps:
        # prompts answered by every teacher, shortest first; first K are shots, the rest targets
        pids = [p for p in prompts if prompts[p]["capability"] == cap and all((cap, t, p) in by for t in teachers)]
        pids.sort(key=lambda p: (len(user_only(prompts[p]["messages"])), p))
        shot_ids, tgt_ids = pids[:K], pids[K:K + n_targets]
        shots = {t: [(user_only(prompts[p]["messages"]), shot_text(tok, fam, by[(cap, t, p)].get("reasoning"), by[(cap, t, p)].get("content"))) for p in shot_ids] for t in teachers}
        for t in teachers:
            for p in tgt_ids:
                r = by[(cap, t, p)]
                for cond, sh in [x for x in (("zero", []), ("same", shots[t]), ("ctrl", shots[ctrl_of(t)])) if x[0] in __import__("os").environ.get("CONDS", "zero,same,ctrl")]:
                    ptxt = render_multi(tok, fam, sh, prompts[p]["messages"])
                    p_ids, t_ids, s_ids, c_ids = st.build_spans(tok, fam, ptxt, r.get("reasoning"), r.get("content"), max_prompt=3072)
                    if len(t_ids) + len(c_ids) < 2:
                        continue
                    items.append((dict(prompt_id=p, capability=cap, teacher=t, cond=cond), len(p_ids), len(t_ids), len(s_ids), len(c_ids), p_ids + t_ids + s_ids + c_ids))
    items.sort(key=lambda x: len(x[5]))
    print(f"[{short}] {len(items)} sequences, max len {len(items[-1][5])}", flush=True)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    rows, i, t1 = [], 0, time.time()
    while i < len(items):
        bs = 1
        while i + bs < len(items) and (bs + 1) * len(items[i + bs][5]) <= batch_tokens:
            bs += 1
        batch = items[i:i + bs]
        L = max(len(x[5]) for x in batch)
        ids = torch.full((bs, L), pad, dtype=torch.long); att = torch.zeros((bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            ids[j, :len(x[5])] = torch.tensor(x[5]); att[j, :len(x[5])] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for j, (meta, lp, lt, ls, lc, seq) in enumerate(batch):
            tgt = torch.tensor(seq[lp:], device=logits.device)
            tl = torch.log_softmax(logits[j, lp - 1:len(seq) - 1].float(), -1).gather(-1, tgt[:, None])[:, 0].cpu()
            full = torch.cat([tl[:lt], tl[lt + ls:]])
            row = dict(meta, think_n=lt, content_n=lc, full_mean=float(full.mean()), full_f16=float(full[:16].mean()), full_f64=float(full[:64].mean()), full_f128=float(full[:128].mean()))
            if lt: row["think_mean"] = float(tl[:lt].mean())
            if lc: row["content_mean"] = float(tl[lt + ls:].mean())
            rows.append(row)
        i += bs; del logits
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows)); tmp.rename(out_path)
    print(f"[{short}] scored {len(rows)} in {time.time()-t1:.0f}s", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+"); ap.add_argument("--n-targets", type=int, default=40); ap.add_argument("--batch-tokens", type=int, default=16384)
    a = ap.parse_args()
    for m in a.models:
        run(m, a.n_targets, a.batch_tokens)

# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
"""Per-token log-probs of teacher responses under chosen students (reuses Bobby's span builder)."""
import gc, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path.home() / "bobby"))
import score_thinking as st

cap, out_dir, prefixes = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
out_dir.mkdir(parents=True, exist_ok=True)
pairs = [(p, r) for p, r in st.load_dedup_pairs() if p["capability"] == cap]
ids = {m.split("/")[-1][:8]: m for m in st.CHALLENGE_STUDENT_MODELS}
for pre in prefixes:
    mid = ids[pre]
    repo, cache = st.resolve_repo(mid)
    fam = st.detect_family(mid, repo)
    tok = st.AutoTokenizer.from_pretrained(repo, cache_dir=cache)
    model = st.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.eval()
    with open(out_dir / f"{pre}.{cap}.jsonl", "w") as f, torch.no_grad():
        for pr, resp in pairs:
            ptxt = st.render_prompt(tok, pr["messages"], fam)
            p, t, s, c = st.build_spans(tok, fam, ptxt, resp.get("reasoning"), resp.get("content"))
            if len(t) + len(c) < 2:
                continue
            seq = p + t + s + c
            logits = model(input_ids=torch.tensor([seq], device=model.device), use_cache=False).logits[0]
            lsm = torch.log_softmax(logits[len(p) - 1 : len(seq) - 1].float(), -1)
            tgt = torch.tensor(seq[len(p):], device=lsm.device)
            lp = lsm.gather(-1, tgt[:, None])[:, 0].cpu().tolist()
            f.write(json.dumps({
                "prompt_id": resp["prompt_id"], "teacher": resp["teacher"],
                "nt": len(t), "ns": len(s), "nc": len(c),
                "toks": [tok.decode([i]) for i in seq[len(p):]],
                "lp": [round(x, 4) for x in lp],
            }) + "\n")
    print(pre, "done", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

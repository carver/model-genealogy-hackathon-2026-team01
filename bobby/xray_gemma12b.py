"""X-ray probe for Gemma-12B branches:
1. Exact P(empty_thought = '<channel|>' | prompt + '<|channel>thought\n') per capability (80 prompts/cap)
2. Natural unforced generation (add_generation_prompt=True, enable_thinking=True, NO forced thought tag!)
   on 8 prompts/cap to see think-rate, length, and actual output style of B0, B1, B2, B3, B4!
"""
import gc, json, sys, time
from pathlib import Path
import numpy as np
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
DATA = Path.home() / "model-genealogy/data"
sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

MODELS = [
    ("BASE",    "henryac/1332faafd21c4f19a6ed208fd74dd9dd"),
    ("A1_Root", "henryac/c6777ca8f4c040c7bf97eff9eca00686"),
    ("A1_B1",   "henryac/378bfb1c096146f58c5224584dffc505"),
    ("A1_B2",   "henryac/a39835e0e05b40f2bf01ce66fd574415"),
    ("A1_B3",   "henryac/81ae97f236224317b40b0e07a82a144c"),
    ("A1_B4",   "henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d"),
    ("A2_Root", "henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db"),
    ("A2_B1",   "henryac/d0f25bd646a345d3823c4b1b238c7103"),
    ("A2_B2",   "henryac/b38a459a64f5404f8181c2aaf07b7ae3"),
    ("A2_B3",   "henryac/fa705e297d184c4aa4e08a8762085348"),
    ("A2_B4",   "henryac/e1242b3c7c2848a585d7f5947df601e5"),
]
CAPS = ["reasoning", "math", "IF", "agentic"]

prompts_by_cap = {c: [] for c in CAPS}
for l in open(DATA / "prompts.jsonl"):
    p = json.loads(l)
    prompts_by_cap[p["capability"]].append(p)

def render(tok, msgs):
    try:
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except Exception:
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        m2 = [m for m in msgs if m["role"] != "system"]
        m2[0] = {"role": "user", "content": (sys_txt + "\n\n" + m2[0]["content"]).strip()}
        ptxt = tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return ptxt

results = {}
for tag, mid in MODELS:
    meta = CHALLENGE_STUDENT_MODELS[mid]
    repo = str(next((HUB / f"models--{meta.repo_id.replace('/', '--')}" / "snapshots").iterdir()))
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    close_id = tok("<channel|>", add_special_tokens=False)["input_ids"][0]
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.eval()
    dev = next(model.parameters()).device

    cap_stats = {}
    samples = {}
    with torch.no_grad():
        for c in CAPS:
            ps = prompts_by_cap[c][:40]
            txts = [render(tok, p["messages"]) + "<|channel>thought\n" for p in ps]
            probs = []
            lps = []
            for i in range(0, len(txts), 16):
                enc = tok(txts[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(dev)
                logits = model(**enc).logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)[:, close_id]
                lps.extend(lp.cpu().tolist())
                probs.extend(torch.exp(lp).cpu().tolist())
            cap_stats[c] = {"mean_p_empty": float(np.mean(probs)), "mean_lp_empty": float(np.mean(lps))}

            # Also unforced natural generation on 2 prompts of IF & reasoning
            if c in ("reasoning", "IF"):
                t2 = [render(tok, p["messages"]) + "<|channel>thought\n" for p in ps[:2]]
                enc = tok(t2, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(dev)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
                samples[c] = [tok.decode(out[j, in_len:], skip_special_tokens=False)[:220] for j in range(2)]

    results[tag] = {"mid": mid, "stats": cap_stats, "samples": samples}
    row_s = "  ".join(f"{c[:2]}:p={cap_stats[c]['mean_p_empty']:.3f}(lp={cap_stats[c]['mean_lp_empty']:+.2f})" for c in CAPS)
    print(f"[{tag:8s}] {row_s}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

Path.home().joinpath("bobby/xray_gemma12b.json").write_text(json.dumps(results, indent=2))
print("DONE xray_gemma12b!")

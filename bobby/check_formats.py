import os, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL = Path.home() / "local_models"
sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

def snap_path(sid):
    meta = CHALLENGE_STUDENT_MODELS[sid]
    if meta.weights_only:
        return str(LOCAL / sid.split("/")[-1])
    snaps = list((HUB / f"models--{sid.replace('/', '--')}" / "snapshots").iterdir())
    return str(snaps[0])

# Also show Apertus template around 'thoughts'
ap_tpl = (Path(snap_path("henryac/62760775f5be47ff9b7260a2b416f64f")) / "chat_template.jinja").read_text()
print("=== APERTUS THOUGHTS BLOCK ===")
for i, ln in enumerate(ap_tpl.splitlines()):
    if "thoughts" in ln or "thought" in ln:
        print("\n".join(ap_tpl.splitlines()[max(0,i-2):i+5]))
        print("---")
        break

tests = [
    ("gemma4u", "henryac/378bfb1c096146f58c5224584dffc505", True),
    ("apertus", "henryac/62760775f5be47ff9b7260a2b416f64f", True),
    ("gptoss",  "henryac/5ea7dcfd35dc4b9d82f3d8a801486928", False),
    ("llama70b","henryac/fe289b95ac2a4133860f62031ced63dd", False),
]
prompts = [{"role": "user", "content": "Solve: If 3x + 7 = 22, what is x? Show your steps."}]

for fam, sid, try_think in tests:
    repo = snap_path(sid)
    print(f"\n================ {fam} ({sid.split('/')[-1][:8]}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.eval()
    for eth in ([False, True] if try_think else [False]):
        kw = {"enable_thinking": True} if eth else {}
        ptxt = tok.apply_chat_template(prompts, tokenize=False, add_generation_prompt=True, **kw)
        inp = tok(ptxt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=90, do_sample=False)
        gen = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)
        print(f"  [enable_thinking={eth}] GEN={gen[:360]!r}", flush=True)
    del model
    torch.cuda.empty_cache()

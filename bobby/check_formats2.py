import json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path("/var/cache/genealogy-hackathon/hub")
LOCAL = Path.home() / "local_models"
DATA = Path.home() / "model-genealogy/data"
sys.path.insert(0, str(Path.home() / "model-genealogy/src"))
from genealogy.models import CHALLENGE_STUDENT_MODELS

def snap_path(sid):
    meta = CHALLENGE_STUDENT_MODELS[sid]
    if meta.weights_only:
        return str(LOCAL / sid.split("/")[-1])
    return str(next((HUB / f"models--{sid.replace('/', '--')}" / "snapshots").iterdir()))

prompts = {p["id"]: p["messages"] for p in map(json.loads, open(DATA / "prompts.jsonl"))}
test_pids = ["reasoning-000", "math-000", "IF-000"]

tests = [
    ("gemma4u_378b", "henryac/378bfb1c096146f58c5224584dffc505", True),
    ("gemma4u_d0f2", "henryac/d0f25bd646a345d3823c4b1b238c7103", True),
    ("gemma4_d3b3",  "henryac/d3b3835d3dc148b9a89afae76e9b559a", True),
    ("llama70b_fe28","henryac/fe289b95ac2a4133860f62031ced63dd", False),
]

for name, sid, eth in tests:
    repo = snap_path(sid)
    print(f"\n================ {name} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model.eval()
    for pid in test_pids:
        kw = {"enable_thinking": True} if eth else {}
        ptxt = tok.apply_chat_template(prompts[pid], tokenize=False, add_generation_prompt=True, **kw)
        inp = tok(ptxt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=80, do_sample=False)
        gen = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)
        print(f"  [{pid}] {gen[:280]!r}", flush=True)
    del model
    torch.cuda.empty_cache()

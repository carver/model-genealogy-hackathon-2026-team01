"""Make the weights-only (wo141) students loadable with standard transformers code.

base_probe.py shows the wo141 checkpoints are fine-tunes of Llama-3.1-70B-Instruct (standard
Llama tensor names, one tensor per shard, no config or tokenizer). For each such student we
create method/data/wo_models/<id>/ with the base's config/tokenizer files (from the ungated
mirror unsloth/Meta-Llama-3.1-70B-Instruct), symlinks to the student's cached shards, and a
safetensors index. Nothing is copied: the weights stay in the HF cache.

    uv run --locked python method/wo_prepare.py
"""

import json
import os
import shutil
import struct

from huggingface_hub import hf_hub_download

from hub import local_path

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "unsloth/Meta-Llama-3.1-70B-Instruct"
FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "chat_template.jinja"]


def main():
    meta = json.load(open(os.path.join(HERE, "data", "students.json")))
    cfg_files = {}
    shipped = os.path.join(HERE, "data", "wo_base")  # copied from a machine with Hub access if offline
    for f in FILES:
        if os.path.exists(os.path.join(shipped, f)):
            cfg_files[f] = os.path.join(shipped, f)
            continue
        try:
            cfg_files[f] = hf_hub_download(BASE, f)
        except Exception:
            pass  # not every repo ships every file
    cfg = json.load(open(cfg_files["config.json"]))
    for sid, m in sorted(meta.items()):
        if not m["weights_only"]:
            continue
        snap = local_path(sid, m["revision"])
        if snap is None:
            print(f"skip {sid}: not in any local cache", flush=True)
            continue
        out = os.path.join(HERE, "data", "wo_models", sid.split("/")[1])
        os.makedirs(out, exist_ok=True)
        for f, path in cfg_files.items():
            shutil.copy(path, os.path.join(out, f))
        wm, total, shapes = {}, 0, {}
        for fn in sorted(os.listdir(snap)):
            if not fn.endswith(".safetensors"):
                continue
            src = os.path.realpath(os.path.join(snap, fn))
            link = os.path.join(out, fn)
            if not os.path.lexists(link):
                os.symlink(src, link)
            with open(src, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for k, v in header.items():
                if k != "__metadata__":
                    wm[k] = fn
                    shapes[k] = v["shape"]
                    total += v["data_offsets"][1] - v["data_offsets"][0]
        json.dump({"metadata": {"total_size": total}, "weight_map": wm},
                  open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
        # sanity checks against the base config
        assert shapes["model.embed_tokens.weight"] == [cfg["vocab_size"], cfg["hidden_size"]], shapes["model.embed_tokens.weight"]
        n_layers = len({k.split(".")[2] for k in wm if k.startswith("model.layers.")})
        assert n_layers == cfg["num_hidden_layers"], n_layers
        assert shapes["model.layers.0.mlp.gate_proj.weight"][0] == cfg["intermediate_size"]
        print(f"{sid}: {len(wm)} tensors, {total / 1e9:.1f} GB -> {out}")


if __name__ == "__main__":
    main()

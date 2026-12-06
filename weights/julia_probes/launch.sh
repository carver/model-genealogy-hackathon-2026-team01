#!/bin/bash
cd ~/jc_julia
PY=~/model-genealogy/.venv/bin/python
fam() { $PY -c "import json,os;d=json.load(open(os.path.expanduser('~/wdiff/families.json')));print(' '.join(d['$1']['students']))"; }
G31=$(fam gemma4); G12=($(fam gemma4u)); AP=$(fam apertus1p5); GO=$(fam gpt_oss); LL=$(fam llama70b)
CUDA_VISIBLE_DEVICES=2 nice $PY run.py $G31 > log_g31.txt 2>&1 &
CUDA_VISIBLE_DEVICES=3 nice $PY run.py ${G12[@]:0:11} > log_g12a.txt 2>&1 &
CUDA_VISIBLE_DEVICES=4 nice $PY run.py ${G12[@]:11} > log_g12b.txt 2>&1 &
CUDA_VISIBLE_DEVICES=5 nice $PY run.py $AP $GO openai/gpt-oss-20b > log_small.txt 2>&1 &
CUDA_VISIBLE_DEVICES=6,7 nice $PY run.py $LL unsloth/Meta-Llama-3.1-70B-Instruct > log_llama.txt 2>&1 &
wait
ls logprobs | wc -l
grep -h -E "scored|Error|error|Traceback" log_*.txt | tail -60

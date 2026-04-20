#!/usr/bin/env bash
# 32B run: uses 2 GPUs with device_map="auto" for sharding.
set -euo pipefail
cd "$(dirname "$0")"
GPU="${1:-4,5}"
PY=./miniconda3/envs/chameleon_pilot/bin/python
mkdir -p logs
echo "[32B] step 1/3 — screening (gpus=$GPU)"
"$PY" screen_baselines.py --model 32B --gpu "$GPU" --n_samples 100 --threshold 0.40 \
    > logs/32b_screen.log 2>&1
echo "[32B] step 2/3 — axis computation"
"$PY" compute_diffmean_axes.py --model 32B --gpu "$GPU" --n_samples 48 \
    > logs/32b_axes.log 2>&1
SEL=$("$PY" -c "import json; r=json.load(open('results/32B/screening.json')); print(','.join(r['selected_for_intervention']))")
echo "[32B] selected tasks: $SEL"
echo "[32B] step 3/3 — intervention sweep"
"$PY" run_intervention.py --model 32B --gpu "$GPU" --n_samples 150 \
    --tasks "$SEL" --blocks early,mid,late,final,all --alphas 1.0 \
    > logs/32b_sweep.log 2>&1
echo "[32B] done"

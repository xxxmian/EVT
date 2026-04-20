#!/usr/bin/env bash
# Drive the full pipeline for one Qwen3-VL dense model.
# Usage: ./run_all.sh <MODEL> <GPU_LIST> <LOG_SUFFIX>
# Example: ./run_all.sh 2B 0 2b
set -euo pipefail
MODEL="$1"; GPU="$2"; TAG="${3:-$MODEL}"
cd "$(dirname "$0")"
PY=./miniconda3/envs/chameleon_pilot/bin/python
LOGDIR=logs; mkdir -p "$LOGDIR"

echo "[${TAG}] step 1/3 — screening baselines"
"$PY" screen_baselines.py --model "$MODEL" --gpu "$GPU" --n_samples 100 --threshold 0.40 \
    > "$LOGDIR/${TAG}_screen.log" 2>&1

echo "[${TAG}] step 2/3 — axis computation"
"$PY" compute_diffmean_axes.py --model "$MODEL" --gpu "$GPU" --n_samples 48 \
    > "$LOGDIR/${TAG}_axes.log" 2>&1

# Read selected tasks from screening.json
SEL=$("$PY" -c "import json; r=json.load(open('results/${MODEL}/screening.json')); print(','.join(r['selected_for_intervention']))")
echo "[${TAG}] selected tasks: $SEL"

echo "[${TAG}] step 3/3 — intervention sweep"
"$PY" run_intervention.py --model "$MODEL" --gpu "$GPU" --n_samples 150 \
    --tasks "$SEL" --blocks early,mid,late,final,all --alphas 1.0 \
    > "$LOGDIR/${TAG}_sweep.log" 2>&1

echo "[${TAG}] done"

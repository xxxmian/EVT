#!/bin/bash
# v3: alpha sweep on final block, 8 alphas × 8 GPUs
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v3/logs"
mkdir -p "$LOG_DIR"

ALPHAS=(0.05 0.10 0.20 0.30 0.40 0.50 0.70 1.00)
echo "Launching v3: alpha sweep (8 values) on 8 GPUs"
echo "Start: $(date)"
for i in "${!ALPHAS[@]}"; do
  a="${ALPHAS[$i]}"
  $PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha "$a" --gpu "$i" \
    > "$LOG_DIR/log_alpha_${a}.txt" 2>&1 &
done
wait
echo "v3 done: $(date)"

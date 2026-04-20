#!/bin/bash
# Launch L21-27 per-layer scan on 7 GPUs (one layer per GPU)
# Model: Liquid_V1_7B
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching L21-27 per-layer scan (Liquid_V1_7B)..."
echo "Start time: $(date)"

for i in 21 22 23 24 25 26 27; do
  GPU=$((i - 21))
  $PYTHON "$SCRIPT_DIR/run_single_layer.py" --layer $i --gpu $GPU \
    > "$LOG_DIR/log_layer_$i.txt" 2>&1 &
done

echo "7 jobs launched (L21-L27 on GPUs 0-6). Waiting..."
wait
echo "All done! End time: $(date)"

#!/bin/bash
# Layer scan L21-27 with per-layer DiffMean axes, 7 layers on 7 GPUs
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results/logs"
mkdir -p "$LOG_DIR"

echo "Layer scan v2 (per-layer DiffMean): L21-27"
echo "Start: $(date)"
for i in 21 22 23 24 25 26 27; do
  GPU=$((i - 21))
  $PYTHON "$SCRIPT_DIR/run_single_layer.py" --layer $i --gpu $GPU \
    > "$LOG_DIR/log_layer_$i.txt" 2>&1 &
done
wait
echo "Done: $(date)"

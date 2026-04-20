#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching L0-7 per-layer scan..."
echo "Start time: $(date)"

for i in 0 1 2 3 4 5 6 7; do
  $PYTHON "$SCRIPT_DIR/run_single_layer.py" --layer $i --gpu $i \
    > "$LOG_DIR/log_layer_$i.txt" 2>&1 &
done

echo "8 jobs launched (L0-L7 on GPUs 0-7). Waiting..."
wait
echo "All done! End time: $(date)"

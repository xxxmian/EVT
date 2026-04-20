#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching Janus-Pro-7B experiments..."
echo "Start time: $(date)"

$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition baseline   --gpu 0 > "$LOG_DIR/log_baseline.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition early      --gpu 1 > "$LOG_DIR/log_early.txt"      2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition layer_5    --gpu 2 > "$LOG_DIR/log_layer_5.txt"    2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition layer_4    --gpu 3 > "$LOG_DIR/log_layer_4.txt"    2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition early_5_7  --gpu 4 > "$LOG_DIR/log_early_5_7.txt"  2>&1 &

echo "5 jobs launched on GPUs 0-4. Waiting..."
wait
echo "All done! End time: $(date)"

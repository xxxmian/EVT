#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching task screening experiments..."
echo "Start time: $(date)"

$PYTHON "$SCRIPT_DIR/run_screening.py" --task stepgame_k1                      --gpu 0 > "$LOG_DIR/log_stepgame_k1.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_screening.py" --task stepgame_k2                      --gpu 1 > "$LOG_DIR/log_stepgame_k2.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_screening.py" --task reasoning_about_colored_objects   --gpu 2 > "$LOG_DIR/log_colored.txt"       2>&1 &
$PYTHON "$SCRIPT_DIR/run_screening.py" --task web_of_lies                      --gpu 3 > "$LOG_DIR/log_web.txt"            2>&1 &
$PYTHON "$SCRIPT_DIR/run_screening.py" --task logical_deduction_three_objects   --gpu 4 > "$LOG_DIR/log_logical.txt"        2>&1 &

echo "5 tasks launched on GPUs 0-4. Waiting..."
wait
echo "All done! End time: $(date)"

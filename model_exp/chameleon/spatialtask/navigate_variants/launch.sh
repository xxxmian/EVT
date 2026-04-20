#!/bin/bash
# Phase 1: Run all 4 tasks baseline on GPUs 0-3
# Phase 2: Run early condition on tasks with baseline >= 15%
# We run both phases together — early results for low-baseline tasks can be discarded later
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching navigate variants experiment..."
echo "Start time: $(date)"

# Baseline: 4 tasks on GPUs 0-3
$PYTHON "$SCRIPT_DIR/run_experiment.py" --tasks variant_A,variant_B         --condition baseline --gpu 0 > "$LOG_DIR/log_baseline_AB.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --tasks variant_C,web_of_lies       --condition baseline --gpu 1 > "$LOG_DIR/log_baseline_Cweb.txt" 2>&1 &

# Early: 4 tasks on GPUs 2-5
$PYTHON "$SCRIPT_DIR/run_experiment.py" --tasks variant_A,variant_B         --condition early    --gpu 2 > "$LOG_DIR/log_early_AB.txt"     2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --tasks variant_C,web_of_lies       --condition early    --gpu 3 > "$LOG_DIR/log_early_Cweb.txt"    2>&1 &

echo "4 jobs launched on GPUs 0-3. Waiting..."
wait
echo "All done! End time: $(date)"

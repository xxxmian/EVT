#!/bin/bash
# Retry v3: remaining 7 jobs (late_alpha_0.30 already done)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v3"

echo "v3 retry (7 remaining). Start: $(date)"

$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.10 --gpu 0 > "$LOG_DIR/log_final_a0.10.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.30 --gpu 1 > "$LOG_DIR/log_final_a0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.50 --gpu 2 > "$LOG_DIR/log_final_a0.50.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.70 --gpu 3 > "$LOG_DIR/log_final_a0.70.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 1.00 --gpu 4 > "$LOG_DIR/log_final_a1.00.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition early --alpha 0.30 --gpu 5 > "$LOG_DIR/log_early_a0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition mid   --alpha 0.30 --gpu 6 > "$LOG_DIR/log_mid_a0.30.txt"   2>&1 &
wait
echo "Done: $(date)"

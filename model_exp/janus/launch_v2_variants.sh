#!/bin/bash
# Resume v2: only variant_A and variant_C for all 8 configs
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v2"
ONLY="variant_A,variant_C"

echo "Resume v2 (variants only). Start: $(date)"

$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.10 --gpu 0 --only $ONLY > "$LOG_DIR/log_early_alpha_0.10_var.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.30 --gpu 1 --only $ONLY > "$LOG_DIR/log_early_alpha_0.30_var.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.50 --gpu 2 --only $ONLY > "$LOG_DIR/log_early_alpha_0.50_var.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.70 --gpu 3 --only $ONLY > "$LOG_DIR/log_early_alpha_0.70_var.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 1.00 --gpu 4 --only $ONLY > "$LOG_DIR/log_early_alpha_1.00_var.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition mid   --alpha 0.50 --gpu 5 --only $ONLY > "$LOG_DIR/log_mid_alpha_0.50_var.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition late  --alpha 0.50 --gpu 6 --only $ONLY > "$LOG_DIR/log_late_alpha_0.50_var.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition all   --alpha 0.50 --gpu 7 --only $ONLY > "$LOG_DIR/log_all_alpha_0.50_var.txt"   2>&1 &
wait
echo "Done: $(date)"

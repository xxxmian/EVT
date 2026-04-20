#!/bin/bash
# Emu3-Chat v4 extension: fine-grained alpha sweep on final block (L24-31)
# Fills in the gaps between existing {0.10, 0.30, 0.50, 1.00}
# New alphas: 0.05, 0.20, 0.40, 0.60, 0.70, 0.80, 0.90 (7 values on 7 GPUs)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v4"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Emu3-Chat v4 extension: Final block fine-grained alpha sweep"
echo "  New alphas: 0.05, 0.20, 0.40, 0.60, 0.70, 0.80, 0.90"
echo "============================================================"
echo "Start time: $(date)"
echo ""

$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.05 --gpu 0 > "$LOG_DIR/log_final_alpha_0.05.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.20 --gpu 1 > "$LOG_DIR/log_final_alpha_0.20.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.40 --gpu 2 > "$LOG_DIR/log_final_alpha_0.40.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.60 --gpu 3 > "$LOG_DIR/log_final_alpha_0.60.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.70 --gpu 4 > "$LOG_DIR/log_final_alpha_0.70.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.80 --gpu 5 > "$LOG_DIR/log_final_alpha_0.80.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.90 --gpu 6 > "$LOG_DIR/log_final_alpha_0.90.txt" 2>&1 &

jobs -p
echo "Waiting..."
wait

echo ""
echo "All 7 jobs complete! End time: $(date)"
echo ""

# Run a small analysis that compares early and final dose-response curves
echo "Running comparative analysis..."
$PYTHON "$SCRIPT_DIR/analyze_v4_final_sweep.py" 2>&1 | tee "$LOG_DIR/log_final_sweep_analyze.txt"

echo ""
echo "Results: $SCRIPT_DIR/results_v4/RESULTS_v4_final_sweep.md"

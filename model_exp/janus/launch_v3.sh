#!/bin/bash
# Janus v3: GEN-path DiffMean axis + alpha sweep
# Focus on final (L22-28) which has the lowest proj/h ratio (analog of BAGEL's final),
# plus cover early/mid/late/all at α=0.3 for completeness.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v3"
mkdir -p "$LOG_DIR"

if [ ! -f "$SCRIPT_DIR/results_v3/layer_axes_gen.pt" ]; then
    echo "ERROR: layer_axes_gen.pt not found. Run compute_axes_gen.py first."
    exit 1
fi

echo "============================================================"
echo "Janus v3: gen-path alpha sweep"
echo "Start: $(date)"
echo "============================================================"

# Round 1: 8 jobs — 5 alphas on final + 3 blocks at α=0.3 for dose-response
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.10 --gpu 0 > "$LOG_DIR/log_final_a0.10.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.30 --gpu 1 > "$LOG_DIR/log_final_a0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.50 --gpu 2 > "$LOG_DIR/log_final_a0.50.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 0.70 --gpu 3 > "$LOG_DIR/log_final_a0.70.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition final --alpha 1.00 --gpu 4 > "$LOG_DIR/log_final_a1.00.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition early --alpha 0.30 --gpu 5 > "$LOG_DIR/log_early_a0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition mid   --alpha 0.30 --gpu 6 > "$LOG_DIR/log_mid_a0.30.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --condition late  --alpha 0.30 --gpu 7 > "$LOG_DIR/log_late_a0.30.txt"  2>&1 &
jobs -p
echo "Waiting for round 1..."
wait
echo "Round 1 complete."

echo ""
echo "All done. End: $(date)"

#!/bin/bash
# Janus-Pro-7B v2: per-layer DiffMean axis + alpha sweep
# Step 1: compute per-layer DiffMean axes (single GPU)
# Step 2: alpha sweep on early block (+ a few other blocks at alpha=0.5)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v2"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Janus-Pro-7B v2: DiffMean axis + alpha sweep"
echo "Start time: $(date)"
echo "============================================================"

# ── Step 1: compute per-layer DiffMean axes ──
if [ ! -f "$SCRIPT_DIR/results/layer_axes.pt" ]; then
    echo ""
    echo "Step 1: computing per-layer DiffMean axes..."
    $PYTHON "$SCRIPT_DIR/compute_axes.py" --gpu 0 2>&1 | tee "$LOG_DIR/log_compute_axes.txt"
    if [ ! -f "$SCRIPT_DIR/results/layer_axes.pt" ]; then
        echo "ERROR: layer_axes.pt not produced. Abort."
        exit 1
    fi
else
    echo "Found existing results/layer_axes.pt, skipping compute_axes."
fi

# ── Step 2 Round 1: early-block alpha sweep (5 alphas on 5 GPUs) ──
echo ""
echo "Round 1: early x {0.10, 0.30, 0.50, 0.70, 1.00}"
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.10 --gpu 0 > "$LOG_DIR/log_early_alpha_0.10.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.30 --gpu 1 > "$LOG_DIR/log_early_alpha_0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.50 --gpu 2 > "$LOG_DIR/log_early_alpha_0.50.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 0.70 --gpu 3 > "$LOG_DIR/log_early_alpha_0.70.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early --alpha 1.00 --gpu 4 > "$LOG_DIR/log_early_alpha_1.00.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition mid   --alpha 0.50 --gpu 5 > "$LOG_DIR/log_mid_alpha_0.50.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition late  --alpha 0.50 --gpu 6 > "$LOG_DIR/log_late_alpha_0.50.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition all   --alpha 0.50 --gpu 7 > "$LOG_DIR/log_all_alpha_0.50.txt"   2>&1 &
jobs -p
echo "Waiting for round 1..."
wait
echo "Round 1 complete."

echo ""
echo "All done! End time: $(date)"
echo "Results: $LOG_DIR/"

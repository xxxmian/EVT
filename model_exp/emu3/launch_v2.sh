#!/bin/bash
# Emu3-Chat v2 experiment: per-layer DiffMean axes
# Step 1: Compute axes (single GPU, ~5 min)
# Step 2: Run 8 conditions in parallel on 8 GPUs
# Step 3: Analyze results

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"

echo "============================================================"
echo "Emu3-Chat v2: Per-layer DiffMean Axes Experiment"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# ── Step 1: Compute per-layer axes ──
echo "Step 1: Computing per-layer DiffMean axes..."
$PYTHON "$SCRIPT_DIR/compute_axes.py" --gpu 0 2>&1 | tee "$SCRIPT_DIR/results/log_compute_axes.txt"

if [ ! -f "$SCRIPT_DIR/results/layer_axes.pt" ]; then
    echo "ERROR: layer_axes.pt not found. Axis computation failed."
    exit 1
fi
echo ""
echo "Axes computed successfully."
echo ""

# ── Step 2: Run all 8 conditions in parallel ──
mkdir -p "$SCRIPT_DIR/results_v2"

echo "Step 2: Launching 8 conditions on 8 GPUs..."
echo ""

$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition baseline   --gpu 0 > "$SCRIPT_DIR/results_v2/log_baseline.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition early      --gpu 1 > "$SCRIPT_DIR/results_v2/log_early.txt"      2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition mid        --gpu 2 > "$SCRIPT_DIR/results_v2/log_mid.txt"        2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition late       --gpu 3 > "$SCRIPT_DIR/results_v2/log_late.txt"       2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition final      --gpu 4 > "$SCRIPT_DIR/results_v2/log_final.txt"      2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition all        --gpu 5 > "$SCRIPT_DIR/results_v2/log_all.txt"        2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition single_28  --gpu 6 > "$SCRIPT_DIR/results_v2/log_single_28.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition single_31  --gpu 7 > "$SCRIPT_DIR/results_v2/log_single_31.txt"  2>&1 &

echo "All 8 jobs launched. PIDs:"
jobs -p
echo ""
echo "Waiting for all jobs to finish..."
wait

echo ""
echo "Step 2 complete!"
echo ""

# ── Step 3: Analyze ──
echo "Step 3: Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze_v2.py" 2>&1 | tee "$SCRIPT_DIR/results_v2/log_analyze.txt"

echo ""
echo "All done! End time: $(date)"
echo ""
echo "Results: $SCRIPT_DIR/results_v2/RESULTS_v2.md"

#!/bin/bash
# Emu3-Chat v3: Dose-Response Alpha Sweep
# Run 8 alpha values on 8 GPUs in parallel (early condition, L0-7)
# Baseline reused from v2 results

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"

echo "============================================================"
echo "Emu3-Chat v3: Dose-Response (Alpha Sweep)"
echo "  Condition: early (L0-7), per-layer DiffMean axes"
echo "  Tasks: navigate + boolean_expressions"
echo "  Alpha: 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# Check axes exist
if [ ! -f "$SCRIPT_DIR/results/layer_axes.pt" ]; then
    echo "ERROR: results/layer_axes.pt not found. Run compute_axes.py first."
    exit 1
fi

# Create output dir
mkdir -p "$SCRIPT_DIR/results_v3"

# Launch 8 alpha values on 8 GPUs
echo "Launching 8 alpha conditions..."
echo ""

$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.05 --gpu 0 > "$SCRIPT_DIR/results_v3/log_alpha_0.05.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.10 --gpu 1 > "$SCRIPT_DIR/results_v3/log_alpha_0.10.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.20 --gpu 2 > "$SCRIPT_DIR/results_v3/log_alpha_0.20.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.30 --gpu 3 > "$SCRIPT_DIR/results_v3/log_alpha_0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.40 --gpu 4 > "$SCRIPT_DIR/results_v3/log_alpha_0.40.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.50 --gpu 5 > "$SCRIPT_DIR/results_v3/log_alpha_0.50.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 0.70 --gpu 6 > "$SCRIPT_DIR/results_v3/log_alpha_0.70.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v3.py" --alpha 1.00 --gpu 7 > "$SCRIPT_DIR/results_v3/log_alpha_1.00.txt" 2>&1 &

echo "All 8 jobs launched. PIDs:"
jobs -p
echo ""
echo "Waiting for all jobs to finish..."
wait

echo ""
echo "All jobs complete!"
echo ""

# Analyze
echo "Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze_v3.py" 2>&1 | tee "$SCRIPT_DIR/results_v3/log_analyze.txt"

echo ""
echo "All done! End time: $(date)"
echo "Results: $SCRIPT_DIR/results_v3/RESULTS_v3.md"

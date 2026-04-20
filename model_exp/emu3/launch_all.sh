#!/bin/bash
# Launch all 8 conditions in parallel on 8 GPUs for Emu3-Chat experiment
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"

echo "============================================================"
echo "Emu3-Chat Hidden State Intervention Experiments"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# Create results directory
mkdir -p "$SCRIPT_DIR/results"

echo "Launching 8 conditions on 8 GPUs..."
echo ""

$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition baseline   --gpu 0 > "$SCRIPT_DIR/results/log_baseline.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition early      --gpu 1 > "$SCRIPT_DIR/results/log_early.txt"      2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition mid        --gpu 2 > "$SCRIPT_DIR/results/log_mid.txt"        2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition late       --gpu 3 > "$SCRIPT_DIR/results/log_late.txt"       2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition final      --gpu 4 > "$SCRIPT_DIR/results/log_final.txt"      2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition all        --gpu 5 > "$SCRIPT_DIR/results/log_all.txt"        2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition single_28  --gpu 6 > "$SCRIPT_DIR/results/log_single_28.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment.py" --condition single_31  --gpu 7 > "$SCRIPT_DIR/results/log_single_31.txt"  2>&1 &

echo "All 8 jobs launched. PIDs:"
jobs -p
echo ""
echo "Waiting for all jobs to finish..."
wait

echo ""
echo "All done! End time: $(date)"
echo ""
echo "Run analysis with:"
echo "  $PYTHON $SCRIPT_DIR/analyze.py"

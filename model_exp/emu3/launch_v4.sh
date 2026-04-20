#!/bin/bash
# Emu3-Chat v4: alpha sweep on mid/late/final/all blocks
# Round 1: 8 jobs (mid/late/final/all × alpha {0.10, 0.30})
# Round 2: 4 jobs (mid/late/final/all × alpha 0.50)
# Note: early already done in v3, alpha=1.0 reused from v2

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v4"
mkdir -p "$LOG_DIR"

if [ ! -f "$SCRIPT_DIR/results/layer_axes.pt" ]; then
    echo "ERROR: layer_axes.pt not found."
    exit 1
fi

echo "============================================================"
echo "Emu3-Chat v4: Alpha × Layer-Block Sweep"
echo "  Conditions: mid, late, final, all"
echo "  Alphas: 0.10, 0.30, 0.50"
echo "  (early reuses v3; alpha=1.00 reuses v2)"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# ── Round 1: 8 jobs on 8 GPUs (α=0.10 and α=0.30 for all 4 conditions) ──
echo "Round 1: alpha=0.10 and alpha=0.30 for mid/late/final/all"
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition mid   --alpha 0.10 --gpu 0 > "$LOG_DIR/log_mid_alpha_0.10.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition late  --alpha 0.10 --gpu 1 > "$LOG_DIR/log_late_alpha_0.10.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.10 --gpu 2 > "$LOG_DIR/log_final_alpha_0.10.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition all   --alpha 0.10 --gpu 3 > "$LOG_DIR/log_all_alpha_0.10.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition mid   --alpha 0.30 --gpu 4 > "$LOG_DIR/log_mid_alpha_0.30.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition late  --alpha 0.30 --gpu 5 > "$LOG_DIR/log_late_alpha_0.30.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.30 --gpu 6 > "$LOG_DIR/log_final_alpha_0.30.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition all   --alpha 0.30 --gpu 7 > "$LOG_DIR/log_all_alpha_0.30.txt"   2>&1 &

jobs -p
echo "Waiting for round 1..."
wait
echo "Round 1 complete."
echo ""

# ── Round 2: 4 jobs on GPUs 0-3 (α=0.50 for all 4 conditions) ──
echo "Round 2: alpha=0.50 for mid/late/final/all"
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition mid   --alpha 0.50 --gpu 0 > "$LOG_DIR/log_mid_alpha_0.50.txt"   2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition late  --alpha 0.50 --gpu 1 > "$LOG_DIR/log_late_alpha_0.50.txt"  2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition final --alpha 0.50 --gpu 2 > "$LOG_DIR/log_final_alpha_0.50.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition all   --alpha 0.50 --gpu 3 > "$LOG_DIR/log_all_alpha_0.50.txt"   2>&1 &

jobs -p
echo "Waiting for round 2..."
wait
echo "Round 2 complete."
echo ""

# ── Analyze ──
echo "Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze_v4.py" 2>&1 | tee "$LOG_DIR/log_analyze.txt"

echo ""
echo "All done! End time: $(date)"
echo "Results: $SCRIPT_DIR/results_v4/RESULTS_v4.md"

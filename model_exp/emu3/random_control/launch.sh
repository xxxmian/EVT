#!/bin/bash
# Emu3 Random Direction Control: 22 directions (20 random + 2 matched) across 8 GPUs
# All use alpha=0.50, L0-7 (matches v3 target)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Emu3 Random Direction Control Experiment"
echo "  Target: per-layer DiffMean, alpha=0.50, L0-7"
echo "  Controls: 20 per-layer random + 2 matched"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# GPU 0: random 0,1,2
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 0,1,2    --gpu 0 > "$LOG_DIR/log_gpu0.txt" 2>&1 &
# GPU 1: random 3,4,5
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 3,4,5    --gpu 1 > "$LOG_DIR/log_gpu1.txt" 2>&1 &
# GPU 2: random 6,7,8
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 6,7,8    --gpu 2 > "$LOG_DIR/log_gpu2.txt" 2>&1 &
# GPU 3: random 9,10,11
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 9,10,11  --gpu 3 > "$LOG_DIR/log_gpu3.txt" 2>&1 &
# GPU 4: random 12,13,14
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 12,13,14 --gpu 4 > "$LOG_DIR/log_gpu4.txt" 2>&1 &
# GPU 5: random 15,16,17
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 15,16,17 --gpu 5 > "$LOG_DIR/log_gpu5.txt" 2>&1 &
# GPU 6: random 18,19
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 18,19    --gpu 6 > "$LOG_DIR/log_gpu6.txt" 2>&1 &
# GPU 7: matched 20,21
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 20,21    --gpu 7 > "$LOG_DIR/log_gpu7.txt" 2>&1 &

echo "All 8 jobs launched."
jobs -p
echo ""
echo "Waiting..."
wait

echo ""
echo "All directions complete! End time: $(date)"
echo ""

# Analyze
echo "Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze.py" 2>&1 | tee "$LOG_DIR/log_analyze.txt"

echo ""
echo "Results: $SCRIPT_DIR/results/RESULTS.md"

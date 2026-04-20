#!/bin/bash
# Emu3 Random Direction Control — FINAL block (L24-31)
# 22 directions on 7 GPUs (skipping GPU 6 due to OOM risk).
# Target: v4 final_alpha_0.50, DD=+0.172

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Emu3 Random Direction Control — FINAL Block"
echo "  Target: per-layer DiffMean, alpha=0.50, L24-31"
echo "  Controls: 20 per-layer random + 2 matched"
echo "  GPUs: 0,1,2,3,4,5,7 (skipping GPU 6)"
echo "============================================================"
echo "Start time: $(date)"
echo ""

# 22 dirs / 7 GPUs: GPU 0 gets 4, others get 3
# GPU 0: 0,1,2,3       (4 random)
# GPU 1: 4,5,6         (3 random)
# GPU 2: 7,8,9         (3 random)
# GPU 3: 10,11,12      (3 random)
# GPU 4: 13,14,15      (3 random)
# GPU 5: 16,17,18      (3 random)
# GPU 7: 19,20,21      (1 random + 2 matched)

$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 0,1,2,3  --gpu 0 > "$LOG_DIR/log_gpu0.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 4,5,6    --gpu 1 > "$LOG_DIR/log_gpu1.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 7,8,9    --gpu 2 > "$LOG_DIR/log_gpu2.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 10,11,12 --gpu 3 > "$LOG_DIR/log_gpu3.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 13,14,15 --gpu 4 > "$LOG_DIR/log_gpu4.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 16,17,18 --gpu 5 > "$LOG_DIR/log_gpu5.txt" 2>&1 &
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 19,20,21 --gpu 7 > "$LOG_DIR/log_gpu7.txt" 2>&1 &

echo "7 jobs launched."
jobs -p
echo ""
echo "Waiting..."
wait

echo ""
echo "All directions complete! End time: $(date)"
echo ""

echo "Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze.py" 2>&1 | tee "$LOG_DIR/log_analyze.txt"

echo ""
echo "Results: $SCRIPT_DIR/results/RESULTS.md"

#!/bin/bash
# Launch 22 directions across 8 GPUs (2-3 directions per GPU)
# Directions 0-19: random, 20-21: matched control
# Model: Liquid_V1_7B, Target layers: L21-27 (final)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "Launching random direction control experiments (Liquid_V1_7B)..."
echo "Start time: $(date)"
echo "22 directions across 8 GPUs, target layers: L21-27"

# GPU 0: directions 0,1,2   (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 0,1,2     --gpu 0 > "$LOG_DIR/log_gpu0.txt" 2>&1 &
# GPU 1: directions 3,4,5   (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 3,4,5     --gpu 1 > "$LOG_DIR/log_gpu1.txt" 2>&1 &
# GPU 2: directions 6,7,8   (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 6,7,8     --gpu 2 > "$LOG_DIR/log_gpu2.txt" 2>&1 &
# GPU 3: directions 9,10,11 (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 9,10,11   --gpu 3 > "$LOG_DIR/log_gpu3.txt" 2>&1 &
# GPU 4: directions 12,13,14 (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 12,13,14  --gpu 4 > "$LOG_DIR/log_gpu4.txt" 2>&1 &
# GPU 5: directions 15,16,17 (3)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 15,16,17  --gpu 5 > "$LOG_DIR/log_gpu5.txt" 2>&1 &
# GPU 6: directions 18,19   (2)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 18,19     --gpu 6 > "$LOG_DIR/log_gpu6.txt" 2>&1 &
# GPU 7: directions 20,21   (2 matched controls)
$PYTHON "$SCRIPT_DIR/run_direction.py" --directions 20,21     --gpu 7 > "$LOG_DIR/log_gpu7.txt" 2>&1 &

echo "All 8 jobs launched. Waiting..."
wait
echo "All done! End time: $(date)"

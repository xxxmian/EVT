#!/bin/bash
# Launch Experiment 2: Hub-Layer Positive Injection (Qwen3-VL-8B)
# Usage: bash launch_injection.sh [GPU_ID]
GPU=${1:-0}
LOG=./pilot/qwen/results/8B/injection/run.log
mkdir -p ./pilot/qwen/results/8B/injection
echo "Starting injection experiment on GPU=$GPU, logging to $LOG"
python ./pilot/qwen/injection_experiment.py \
    --gpu "$GPU" \
    --n_samples 250 \
    --n_calibrate 50 \
    2>&1 | tee "$LOG"

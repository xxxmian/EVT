#!/bin/bash
# Launch Experiment 1: Remove-then-Rescue (Chameleon-7B)
# Usage: bash launch_rescue.sh [GPU_ID]
GPU=${1:-0}
LOG=./pilot/chameleon/rescue/run.log
mkdir -p ./pilot/chameleon/rescue
echo "Starting rescue experiment on GPU=$GPU, logging to $LOG"
python ./pilot/chameleon/rescue_experiment.py \
    --gpu "$GPU" \
    --n_samples 250 \
    --n_calibrate 50 \
    2>&1 | tee "$LOG"

#!/bin/bash
# v4: 4 non-final blocks × 4 alphas = 16 runs (final column reused from v3)
# 16 runs / 8 GPUs = 2 waves
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v4/logs"
mkdir -p "$LOG_DIR"

# Non-final blocks only; alpha grid
BLOCKS=(early mid late all)
ALPHAS=(0.10 0.30 0.50 1.00)

# Build full run list
RUNS=()
for b in "${BLOCKS[@]}"; do
  for a in "${ALPHAS[@]}"; do
    RUNS+=("$b $a")
  done
done

echo "Launching v4: ${#RUNS[@]} runs on 8 GPUs"
echo "Start: $(date)"

# Wave 1: runs 0..7
for i in 0 1 2 3 4 5 6 7; do
  if [ $i -lt ${#RUNS[@]} ]; then
    read -r b a <<< "${RUNS[$i]}"
    $PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition "$b" --alpha "$a" --gpu "$i" \
      > "$LOG_DIR/log_${b}_a${a}.txt" 2>&1 &
  fi
done
wait
echo "Wave 1 done: $(date)"

# Wave 2: runs 8..15
for i in 0 1 2 3 4 5 6 7; do
  idx=$((i + 8))
  if [ $idx -lt ${#RUNS[@]} ]; then
    read -r b a <<< "${RUNS[$idx]}"
    $PYTHON "$SCRIPT_DIR/run_experiment_v4.py" --condition "$b" --alpha "$a" --gpu "$i" \
      > "$LOG_DIR/log_${b}_a${a}.txt" 2>&1 &
  fi
done
wait
echo "v4 all done: $(date)"

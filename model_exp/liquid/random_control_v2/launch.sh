#!/bin/bash
# 22 random/matched directions at L27 (α=1.0), 8 GPUs, 3 waves
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results/logs"
mkdir -p "$LOG_DIR"

DIRS=()
for i in $(seq -f "%02g" 0 19); do DIRS+=("random_$i"); done
DIRS+=("matched_00" "matched_01")

echo "Launching 22 control directions on 8 GPUs..."
echo "Start: $(date)"

IDX=0
for d in "${DIRS[@]}"; do
  GPU=$((IDX % 8))
  $PYTHON "$SCRIPT_DIR/run_direction.py" --direction "$d" --gpu "$GPU" \
    > "$LOG_DIR/log_$d.txt" 2>&1 &
  IDX=$((IDX + 1))
  if [ $((IDX % 8)) -eq 0 ]; then
    wait
    echo "Wave $((IDX / 8)) done: $(date)"
  fi
done
wait
echo "All 22 directions done: $(date)"

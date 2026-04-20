#!/bin/bash
# Launch 8 v2 conditions on 8 GPUs
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/chameleon_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results_v2/logs"
mkdir -p "$LOG_DIR"

CONDS=(baseline early mid late final all single_25 single_27)
echo "Launching 8 v2 conditions on 8 GPUs..."
echo "Start: $(date)"

for i in "${!CONDS[@]}"; do
  cond="${CONDS[$i]}"
  $PYTHON "$SCRIPT_DIR/run_experiment_v2.py" --condition "$cond" --gpu "$i" \
    > "$LOG_DIR/log_${cond}.txt" 2>&1 &
done

wait
echo "All v2 done: $(date)"

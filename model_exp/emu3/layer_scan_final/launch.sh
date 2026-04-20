#!/bin/bash
# Emu3-Chat L24-31 per-layer scan: 8 single-layer conditions on 8 GPUs
# Final block scan (secondary spatial carrier per v4)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="./miniconda3/envs/emu3_pilot/bin/python3"
LOG_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Emu3-Chat L24-31 Per-Layer Scan (Final Block, alpha=0.50)"
echo "============================================================"
echo "Start time: $(date)"
echo ""

if [ ! -f "./pilot/emu3/results/layer_axes.pt" ]; then
    echo "ERROR: layer_axes.pt not found."
    exit 1
fi

# GPU i runs layer 24+i
for i in 0 1 2 3 4 5 6 7; do
  layer=$((24 + i))
  $PYTHON "$SCRIPT_DIR/run_single_layer.py" --layer $layer --gpu $i \
    > "$LOG_DIR/log_layer_$layer.txt" 2>&1 &
done

echo "8 jobs launched (L24-L31 on GPUs 0-7)."
jobs -p
echo ""
echo "Waiting..."
wait

echo ""
echo "All layers complete! End time: $(date)"
echo ""

echo "Running analysis..."
$PYTHON "$SCRIPT_DIR/analyze.py" 2>&1 | tee "$LOG_DIR/log_analyze.txt"

echo ""
echo "Results: $SCRIPT_DIR/results/RESULTS.md"

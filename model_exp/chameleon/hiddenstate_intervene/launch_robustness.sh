#!/usr/bin/env bash
# Launch the three robustness checks for Chameleon-7B.
# Adjust --gpu assignments to match available GPUs.
#
# Robustness 1: dual-axis comparison (centroid vs per-layer DiffMean)
#   centroid  = same hub-layer run as main experiment, reproduced here for parity
#   difmean   = per-layer DiffMean axes
#
# Robustness 2: alpha dose curve at hub layers (L24-31), alpha 0.0..1.0
#   Run all 11 alpha values sequentially on one GPU (slow) or split across GPUs
#
# Robustness 3: random direction count raised to 100
#   Indices 0-99 are the 100 random directions; 100-101 are matched controls

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ── Robustness 1: axis comparison ─────────────────────────────────────────────
echo "=== Robustness 1: axis comparison ==="
python "$SCRIPT_DIR/axis_comparison/run_axis_comparison.py" --axis centroid --gpu 0 &
python "$SCRIPT_DIR/axis_comparison/run_axis_comparison.py" --axis difmean  --gpu 1 &
wait
python "$SCRIPT_DIR/axis_comparison/analyze.py"

# ── Robustness 2: alpha dose curve ────────────────────────────────────────────
echo ""
echo "=== Robustness 2: alpha dose curve ==="
# Split 11 alpha values across 2 GPUs (or run all on one with --alpha all)
for alpha in 0.0 0.1 0.2 0.3 0.4 0.5; do
    python "$SCRIPT_DIR/alpha_dose/run_alpha_dose.py" --alpha $alpha --gpu 0 &
done
for alpha in 0.6 0.7 0.8 0.9 1.0; do
    python "$SCRIPT_DIR/alpha_dose/run_alpha_dose.py" --alpha $alpha --gpu 1 &
done
wait
python "$SCRIPT_DIR/alpha_dose/analyze.py"

# ── Robustness 3: random directions 0-101 (100 random + 2 matched) ────────────
echo ""
echo "=== Robustness 3: random control n=100 ==="
# Split 102 directions across 8 GPUs (~13 each)
for gpu in $(seq 0 7); do
    start=$((gpu * 13))
    end=$((start + 12))
    # Build comma-separated list within valid range (0..101)
    indices=""
    for i in $(seq $start $end); do
        if [ $i -le 101 ]; then
            indices="${indices}${i},"
        fi
    done
    indices="${indices%,}"  # remove trailing comma
    if [ -n "$indices" ]; then
        python "$SCRIPT_DIR/random_control/run_direction.py" \
            --directions "$indices" --gpu $gpu &
    fi
done
wait
python "$SCRIPT_DIR/random_control/analyze.py"

echo ""
echo "All robustness checks complete."

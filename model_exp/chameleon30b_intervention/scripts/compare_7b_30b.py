#!/usr/bin/env python3
"""
Step 4: Compare Chameleon-7B and 30B intervention results.

Loads 7B results from the original experiment directory and 30B results
from this directory, generates a unified comparison table.

Usage:
    python compare_7b_30b.py
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_7B = "./pilot/chameleon/hiddenstate_intervene/results"
DIR_30B = os.path.join(BASE_DIR, "results")

# Tasks present in both experiments
COMMON_TASKS = ["navigate", "boolean_expressions"]

# 30B-only tasks
EXTRA_30B_TASKS = ["variant_C", "relative_position", "temporal_simple", "web_of_lies"]

SPATIAL_STARS = {
    "navigate": "★★★★★",
    "variant_C": "★★★★",
    "relative_position": "★★★★",
    "temporal_simple": "★★☆",
    "web_of_lies": "★☆",
    "boolean_expressions": "☆☆☆☆☆",
    "geometric_shapes": "★★★",
    "tracking_shuffled_objects_three_objects": "★★★",
    "multistep_arithmetic_two": "☆☆☆",
}


def load_summary(results_dir, condition):
    path = os.path.join(results_dir, condition, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main():
    # Load 7B results
    baseline_7b = load_summary(DIR_7B, "baseline")
    early_7b = load_summary(DIR_7B, "early")

    # Load 30B results
    baseline_30b = load_summary(DIR_30B, "baseline")
    early_30b = load_summary(DIR_30B, "early")

    missing = []
    if not baseline_7b:
        missing.append(f"7B baseline ({DIR_7B}/baseline/summary.json)")
    if not early_7b:
        missing.append(f"7B early ({DIR_7B}/early/summary.json)")
    if not baseline_30b:
        missing.append(f"30B baseline ({DIR_30B}/baseline/summary.json)")
    if not early_30b:
        missing.append(f"30B early ({DIR_30B}/early/summary.json)")
    if missing:
        print("Missing result files:")
        for m in missing:
            print(f"  {m}")
        return

    # ─── Comparison table (common tasks) ─────────────────────
    print(f"\n{'='*90}")
    print("7B vs 30B INTERVENTION COMPARISON")
    print(f"{'='*90}")
    print(f"{'Task':<22} {'Spatial':>8} │ {'7B Base':>8} {'7B Early':>9} {'7B Drop':>8} │ "
          f"{'30B Base':>9} {'30B Early':>10} {'30B Drop':>9} │ {'Match':>6}")
    print(f"{'-'*22} {'-'*8} ┼ {'-'*8} {'-'*9} {'-'*8} ┼ "
          f"{'-'*9} {'-'*10} {'-'*9} ┼ {'-'*6}")

    all_consistent = True
    for task_name in COMMON_TASKS:
        stars = SPATIAL_STARS.get(task_name, "")
        b7 = baseline_7b["tasks"][task_name]["accuracy"]
        e7 = early_7b["tasks"][task_name]["accuracy"]
        drop_7b = (b7 - e7) * 100

        b30 = baseline_30b["tasks"][task_name]["accuracy"]
        e30 = early_30b["tasks"][task_name]["accuracy"]
        drop_30b = (b30 - e30) * 100

        # Consistent: navigate should drop (positive), boolean should not drop significantly
        if task_name == "navigate":
            consistent = drop_30b > 0
        elif task_name == "boolean_expressions":
            consistent = drop_30b < 10  # small or no drop
        else:
            consistent = True

        if not consistent:
            all_consistent = False

        mark = "✓" if consistent else "✗"
        print(f"{task_name:<22} {stars:>8} │ {b7:>7.1%} {e7:>8.1%} {drop_7b:>+7.1f}pp │ "
              f"{b30:>8.1%} {e30:>9.1%} {drop_30b:>+8.1f}pp │ {mark:>6}")

    # ─── 7B additional tasks ─────────────────────────────────
    print(f"\n{'='*70}")
    print("7B-only tasks (for reference)")
    print(f"{'='*70}")
    print(f"{'Task':<45} {'Baseline':>10} {'Early':>8} {'Drop':>8}")
    print(f"{'-'*45} {'-'*10} {'-'*8} {'-'*8}")
    for task_name in baseline_7b["tasks"]:
        if task_name in COMMON_TASKS:
            continue
        b = baseline_7b["tasks"][task_name]["accuracy"]
        e = early_7b["tasks"][task_name]["accuracy"]
        drop = (b - e) * 100
        print(f"{task_name:<45} {b:>9.1%} {e:>7.1%} {drop:>+7.1f}pp")

    # ─── 30B additional tasks ────────────────────────────────
    print(f"\n{'='*70}")
    print("30B-only tasks")
    print(f"{'='*70}")
    print(f"{'Task':<22} {'Spatial':>8} {'Baseline':>10} {'Early':>8} {'Drop':>8}")
    print(f"{'-'*22} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")
    for task_name in EXTRA_30B_TASKS:
        if task_name not in baseline_30b["tasks"]:
            continue
        stars = SPATIAL_STARS.get(task_name, "")
        b = baseline_30b["tasks"][task_name]["accuracy"]
        e = early_30b["tasks"][task_name]["accuracy"]
        drop = (b - e) * 100
        print(f"{task_name:<22} {stars:>8} {b:>9.1%} {e:>7.1%} {drop:>+7.1f}pp")

    # ─── Overall verdict ─────────────────────────────────────
    print(f"\n{'='*70}")
    print("VERDICT")
    print(f"{'='*70}")

    # Check double dissociation pattern
    nav_drop_7b = (baseline_7b["tasks"]["navigate"]["accuracy"] -
                   early_7b["tasks"]["navigate"]["accuracy"]) * 100
    bool_drop_7b = (baseline_7b["tasks"]["boolean_expressions"]["accuracy"] -
                    early_7b["tasks"]["boolean_expressions"]["accuracy"]) * 100
    nav_drop_30b = (baseline_30b["tasks"]["navigate"]["accuracy"] -
                    early_30b["tasks"]["navigate"]["accuracy"]) * 100
    bool_drop_30b = (baseline_30b["tasks"]["boolean_expressions"]["accuracy"] -
                     early_30b["tasks"]["boolean_expressions"]["accuracy"]) * 100

    dd_7b = nav_drop_7b - bool_drop_7b
    dd_30b = nav_drop_30b - bool_drop_30b

    print(f"  7B  DD score (navigate_drop - boolean_drop): {dd_7b:>+.1f}pp")
    print(f"  30B DD score (navigate_drop - boolean_drop): {dd_30b:>+.1f}pp")

    if dd_7b > 0 and dd_30b > 0:
        print("\n  ✓ CONSISTENT: Both models show spatial-selective intervention effect")
        print("    (navigate drops more than boolean_expressions)")
    elif dd_30b > 0:
        print("\n  ~ PARTIAL: 30B shows expected pattern but differs from 7B")
    else:
        print("\n  ✗ INCONSISTENT: 30B does not show spatial-selective pattern")

    if all_consistent:
        print("\n  ✓ All common tasks show consistent direction of effect")
    else:
        print("\n  ⚠ Some tasks show inconsistent effects")


if __name__ == "__main__":
    main()

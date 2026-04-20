#!/usr/bin/env python3
"""
Analyze Liquid intervention results.
Compute accuracy deltas, double dissociation scores, and z-tests.

Usage:
  python analyze.py
"""

import os
import json
import math

RESULTS_DIR = "./pilot/liquid/results"
CONDITIONS = ["baseline", "early", "mid", "late", "final", "all"]
TASKS = ["navigate", "boolean_expressions"]


def load_summaries():
    summaries = {}
    for cond in CONDITIONS:
        path = os.path.join(RESULTS_DIR, cond, "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                summaries[cond] = json.load(f)
    return summaries


def z_test_two_proportions(p1, n1, p2, n2):
    """Two-proportion z-test. Returns z-statistic and two-sided p-value."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    if p_pool == 0 or p_pool == 1:
        return 0.0, 1.0
    se = math.sqrt(p_pool * (1 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    # Approximate two-sided p-value using normal CDF
    p_val = 2 * (1 - _normal_cdf(abs(z)))
    return z, p_val


def _normal_cdf(x):
    """Approximate standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def main():
    summaries = load_summaries()

    if "baseline" not in summaries:
        print("ERROR: No baseline results found.")
        return

    baseline = summaries["baseline"]
    print("=" * 70)
    print("LIQUID_V1_7B — HIDDEN STATE INTERVENTION RESULTS")
    print("=" * 70)

    # Baseline accuracies
    print("\n--- Baseline Accuracies ---")
    for task in TASKS:
        if task in baseline["tasks"]:
            info = baseline["tasks"][task]
            print(f"  {task:30s}: {info['accuracy']:.4f} ({info['n_correct']}/{info['n_examples']})")

    # Check if baseline is usable
    nav_baseline = baseline["tasks"].get("navigate", {}).get("accuracy", 0)
    if nav_baseline < 0.25:
        print(f"\n⚠ WARNING: navigate baseline = {nav_baseline:.1%}, barely above chance (50%).")
        print("  Intervention effects may not be meaningful.")

    # Per-condition analysis
    print("\n--- Accuracy by Condition ---")
    print(f"{'Condition':12s}  {'navigate':>12s}  {'bool_expr':>12s}  {'Δ_nav':>8s}  {'Δ_bool':>8s}  {'DD':>8s}")
    print("-" * 70)

    stats = {}
    for cond in CONDITIONS:
        if cond not in summaries:
            continue
        s = summaries[cond]
        nav_acc = s["tasks"].get("navigate", {}).get("accuracy", float("nan"))
        bool_acc = s["tasks"].get("boolean_expressions", {}).get("accuracy", float("nan"))

        nav_base = baseline["tasks"].get("navigate", {}).get("accuracy", 0)
        bool_base = baseline["tasks"].get("boolean_expressions", {}).get("accuracy", 0)

        d_nav = nav_acc - nav_base
        d_bool = bool_acc - bool_base
        dd = d_nav - d_bool  # Negative DD = spatial drops more than control

        stats[cond] = {
            "navigate": nav_acc,
            "boolean_expressions": bool_acc,
            "delta_navigate": d_nav,
            "delta_boolean": d_bool,
            "dd_score": dd,
        }

        print(f"{cond:12s}  {nav_acc:12.4f}  {bool_acc:12.4f}  "
              f"{d_nav:+8.4f}  {d_bool:+8.4f}  {dd:+8.4f}")

    # Z-tests for key conditions
    print("\n--- Statistical Tests (vs baseline) ---")
    for cond in ["early", "mid", "late", "final", "all"]:
        if cond not in summaries:
            continue
        print(f"\n  [{cond}]")
        for task in TASKS:
            b_info = baseline["tasks"].get(task, {})
            c_info = summaries[cond]["tasks"].get(task, {})
            if not b_info or not c_info:
                continue
            z, p = z_test_two_proportions(
                c_info["accuracy"], c_info["n_examples"],
                b_info["accuracy"], b_info["n_examples"],
            )
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"    {task:30s}: z={z:+.3f}, p={p:.4f} {sig}")

    # Save stats
    stats_path = os.path.join(RESULTS_DIR, "analysis_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats saved to {stats_path}")

    # Summary
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)
    if "early" in stats:
        dd = stats["early"]["dd_score"]
        d_nav = stats["early"]["delta_navigate"]
        d_bool = stats["early"]["delta_boolean"]
        print(f"  Early layers (L0-6):")
        print(f"    navigate Δ:          {d_nav:+.4f} ({d_nav*100:+.1f}pp)")
        print(f"    boolean_expressions Δ: {d_bool:+.4f} ({d_bool*100:+.1f}pp)")
        print(f"    DD score:            {dd:+.4f}")
        if dd < -0.05:
            print("    → Double dissociation: spatial drops, control preserved/improved")
        elif abs(dd) < 0.05:
            print("    → No clear dissociation")
        else:
            print("    → Unexpected pattern (control drops more than spatial)")


if __name__ == "__main__":
    main()

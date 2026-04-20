#!/usr/bin/env python3
"""
Analyze Chameleon-30B intervention results.
Compares baseline vs early (L0-7) intervention across 6 tasks.
Computes double dissociation, Spearman correlation, and outputs formatted table.

Usage:
    python analyze.py [--results_dir results]
"""

import argparse
import json
import os
from math import sqrt
from scipy.stats import spearmanr, norm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TASK_ORDER = ["navigate", "variant_C", "relative_position",
              "temporal_simple", "web_of_lies", "boolean_expressions"]

SPATIAL_SCORES = {
    "navigate": 5,
    "variant_C": 4,
    "relative_position": 4,
    "temporal_simple": 2,
    "web_of_lies": 1,
    "boolean_expressions": 0,
}

SPATIAL_STARS = {
    "navigate": "★★★★★",
    "variant_C": "★★★★",
    "relative_position": "★★★★",
    "temporal_simple": "★★☆",
    "web_of_lies": "★☆",
    "boolean_expressions": "☆☆☆☆☆",
}

# 7B results for comparison
REF_7B = {
    "navigate": {"baseline": 0.420, "early": 0.148},
    "boolean_expressions": {"baseline": 0.432, "early": 0.480},
}


def z_test_two_proportions(p1, n1, p2, n2):
    """One-sided z-test: H1: p1 > p2 (drop in accuracy)."""
    diff = p1 - p2
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    if p_pool == 0 or p_pool == 1:
        return 0.0, 1.0
    se = sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    z = diff / se
    p_value = 1 - norm.cdf(z)
    return z, p_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str,
                        default=os.path.join(BASE_DIR, "results"))
    args = parser.parse_args()

    # Load summaries
    baseline_path = os.path.join(args.results_dir, "baseline", "summary.json")
    early_path = os.path.join(args.results_dir, "early", "summary.json")

    if not os.path.exists(baseline_path):
        print(f"ERROR: baseline summary not found at {baseline_path}")
        return
    if not os.path.exists(early_path):
        print(f"ERROR: early summary not found at {early_path}")
        return

    with open(baseline_path) as f:
        baseline = json.load(f)
    with open(early_path) as f:
        early = json.load(f)

    n_samples = baseline.get("n_samples", 250)

    # ─── Main results table ──────────────────────────────────
    print(f"\n{'='*90}")
    print(f"CHAMELEON-30B INTERVENTION RESULTS (n={n_samples})")
    print(f"{'='*90}")
    print(f"{'Task':<22} {'Spatial':>8} {'Baseline':>10} {'Early(L0-7)':>12} "
          f"{'Drop':>8} {'p-value':>10}")
    print(f"{'-'*22} {'-'*8} {'-'*10} {'-'*12} {'-'*8} {'-'*10}")

    drops = {}
    for task_name in TASK_ORDER:
        b = baseline["tasks"][task_name]
        e = early["tasks"][task_name]
        base_acc = b["accuracy"]
        early_acc = e["accuracy"]
        drop_pp = (base_acc - early_acc) * 100  # positive = accuracy decreased

        # z-test: is baseline accuracy significantly higher than early?
        z, p = z_test_two_proportions(base_acc, b["n"], early_acc, e["n"])

        drops[task_name] = {
            "baseline": base_acc,
            "early": early_acc,
            "drop_pp": drop_pp,
            "z": z,
            "p": p,
        }

        print(f"{task_name:<22} {SPATIAL_STARS[task_name]:>8} {base_acc:>9.1%} "
              f"{early_acc:>11.1%} {drop_pp:>+7.1f}pp {p:>10.4f}")

    # ─── Double dissociation: navigate vs boolean_expressions ─
    nav = drops["navigate"]
    bool_exp = drops["boolean_expressions"]
    nav_drop = nav["drop_pp"]
    bool_drop = bool_exp["drop_pp"]

    # z-test for difference in drops
    nav_b = baseline["tasks"]["navigate"]
    nav_e = early["tasks"]["navigate"]
    bool_b = baseline["tasks"]["boolean_expressions"]
    bool_e = early["tasks"]["boolean_expressions"]

    # Compute DD z-score
    nav_drop_frac = nav["baseline"] - nav["early"]
    bool_drop_frac = bool_exp["baseline"] - bool_exp["early"]
    dd_diff = nav_drop_frac - bool_drop_frac

    p_nav = (nav_b["accuracy"] * nav_b["n"] + nav_e["accuracy"] * nav_e["n"]) / (nav_b["n"] + nav_e["n"])
    p_bool = (bool_b["accuracy"] * bool_b["n"] + bool_e["accuracy"] * bool_e["n"]) / (bool_b["n"] + bool_e["n"])
    se_nav = sqrt(p_nav * (1 - p_nav) * (1/nav_b["n"] + 1/nav_e["n"])) if 0 < p_nav < 1 else 0.01
    se_bool = sqrt(p_bool * (1 - p_bool) * (1/bool_b["n"] + 1/bool_e["n"])) if 0 < p_bool < 1 else 0.01
    se_dd = sqrt(se_nav**2 + se_bool**2)
    z_dd = dd_diff / se_dd if se_dd > 0 else 0
    p_dd = 1 - norm.cdf(z_dd)

    print(f"\n{'='*70}")
    print("DOUBLE DISSOCIATION: navigate vs boolean_expressions")
    print(f"{'='*70}")
    print(f"  navigate drop:           {nav_drop:>+.1f}pp")
    print(f"  boolean_expressions drop: {bool_drop:>+.1f}pp")
    print(f"  Difference:              {dd_diff*100:>+.1f}pp")
    print(f"  z = {z_dd:.2f}, p = {p_dd:.4f}")
    if p_dd < 0.05:
        print("  → SIGNIFICANT: spatial task hurt more than control task")
    else:
        print("  → Not significant")

    # ─── Spearman correlation: spatial score vs drop ──────────
    scores = [SPATIAL_SCORES[t] for t in TASK_ORDER]
    drop_values = [drops[t]["drop_pp"] for t in TASK_ORDER]

    rho, p_spearman = spearmanr(scores, drop_values)

    print(f"\n{'='*70}")
    print("SPEARMAN CORRELATION: spatial level vs accuracy drop")
    print(f"{'='*70}")
    print(f"  Spatial scores: {scores}")
    print(f"  Drops (pp):     {[f'{d:.1f}' for d in drop_values]}")
    print(f"  ρ = {rho:.4f}, p = {p_spearman:.4f}")
    if p_spearman < 0.05 and rho > 0:
        print("  → SIGNIFICANT positive correlation: drop increases with spatial level")
    elif rho > 0:
        print("  → Positive trend but not significant")
    else:
        print("  → No monotonic relationship")

    # ─── Comparison with 7B ──────────────────────────────────
    print(f"\n{'='*70}")
    print("COMPARISON: 7B vs 30B intervention effect")
    print(f"{'='*70}")
    print(f"{'Task':<22} {'7B Drop':>10} {'30B Drop':>10} {'Consistent':>12}")
    print(f"{'-'*22} {'-'*10} {'-'*10} {'-'*12}")

    for task_name in ["navigate", "boolean_expressions"]:
        ref = REF_7B.get(task_name, {})
        if ref:
            drop_7b = (ref["baseline"] - ref["early"]) * 100
            drop_30b = drops[task_name]["drop_pp"]
            # Consistent if same sign AND spatial task drops more
            consistent = (task_name == "navigate" and drop_30b > 0) or \
                         (task_name == "boolean_expressions" and drop_30b <= 5)
            mark = "✓ Yes" if consistent else "✗ No"
            print(f"{task_name:<22} {drop_7b:>+9.1f}pp {drop_30b:>+9.1f}pp {mark:>12}")

    # ─── Save analysis ───────────────────────────────────────
    analysis = {
        "n_samples": n_samples,
        "tasks": drops,
        "double_dissociation": {
            "navigate_drop_pp": nav_drop,
            "boolean_drop_pp": bool_drop,
            "difference_pp": dd_diff * 100,
            "z": z_dd,
            "p": p_dd,
        },
        "spearman": {
            "rho": rho,
            "p": p_spearman,
            "spatial_scores": scores,
            "drops_pp": drop_values,
        },
    }
    out_path = os.path.join(args.results_dir, "analysis.json")
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\nAnalysis saved to: {out_path}")


if __name__ == "__main__":
    main()

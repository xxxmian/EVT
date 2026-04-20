#!/usr/bin/env python3
"""
Analyze random direction control experiment results.

Compares the text↔visual axis effect against 20 random + 2 matched-control
directions to determine if the spatial-selective effect is direction-specific.

Key metric: double dissociation score = Δ_navigate - Δ_boolean
  where Δ = baseline_acc - condition_acc (positive = performance drop)

For text↔visual axis (early condition):
  Δ_navigate   = 0.420 - 0.148 = +0.272
  Δ_boolean    = 0.432 - 0.480 = -0.048
  DD score     = 0.272 - (-0.048) = +0.320
"""

import os
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS_DIR = "./pilot/hiddenstate_intervene/random_control/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Baseline and text↔visual axis results from the main experiment
BASELINE = {
    "navigate": 0.420,
    "geometric_shapes": 0.000,
    "tracking_shuffled_objects_three_objects": 0.160,
    "boolean_expressions": 0.432,
    "multistep_arithmetic_two": 0.028,
}
TV_AXIS = {
    "navigate": 0.148,
    "geometric_shapes": 0.000,
    "tracking_shuffled_objects_three_objects": 0.132,
    "boolean_expressions": 0.480,
    "multistep_arithmetic_two": 0.048,
}

ALL_TASKS = ["navigate", "geometric_shapes", "tracking_shuffled_objects_three_objects",
             "boolean_expressions", "multistep_arithmetic_two"]
TASK_SHORT = {
    "navigate": "navigate",
    "geometric_shapes": "geo_shapes",
    "tracking_shuffled_objects_three_objects": "tracking",
    "boolean_expressions": "bool_expr",
    "multistep_arithmetic_two": "arith",
}


def load_all_summaries():
    """Load summaries for all directions."""
    summaries = {}
    if not os.path.isdir(RESULTS_DIR):
        return summaries
    for d in sorted(os.listdir(RESULTS_DIR)):
        summary_path = os.path.join(RESULTS_DIR, d, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summaries[d] = json.load(f)
    return summaries


def compute_dd_score(task_accs):
    """Compute double dissociation score: Δ_navigate - Δ_boolean."""
    delta_nav = BASELINE["navigate"] - task_accs.get("navigate", BASELINE["navigate"])
    delta_bool = BASELINE["boolean_expressions"] - task_accs.get("boolean_expressions", BASELINE["boolean_expressions"])
    return delta_nav - delta_bool


def compute_navigate_drop(task_accs):
    """Compute navigate accuracy drop."""
    return BASELINE["navigate"] - task_accs.get("navigate", BASELINE["navigate"])


def main():
    print("Loading summaries...")
    summaries = load_all_summaries()
    print(f"  Found {len(summaries)} directions: {sorted(summaries.keys())}")

    if not summaries:
        print("No results found. Run experiments first.")
        return

    # ─── 1. Per-direction per-task accuracy CSV ──────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "all_directions_accuracy.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["direction", "type"] + [TASK_SHORT[t] for t in ALL_TASKS] + \
                 ["navigate_drop", "boolean_drop", "dd_score"]
        writer.writerow(header)

        # Text↔visual axis (from main experiment)
        tv_accs = {t: TV_AXIS[t] for t in ALL_TASKS}
        tv_dd = compute_dd_score(tv_accs)
        tv_nav_drop = compute_navigate_drop(tv_accs)
        tv_bool_drop = BASELINE["boolean_expressions"] - TV_AXIS["boolean_expressions"]
        writer.writerow(["text_visual_axis", "target"] +
                        [f"{TV_AXIS[t]:.4f}" for t in ALL_TASKS] +
                        [f"{tv_nav_drop:.4f}", f"{tv_bool_drop:.4f}", f"{tv_dd:.4f}"])

        # Baseline
        writer.writerow(["baseline", "baseline"] +
                        [f"{BASELINE[t]:.4f}" for t in ALL_TASKS] +
                        ["0.0000", "0.0000", "0.0000"])

        # All control directions
        all_dd_scores = []
        all_nav_drops = []
        dir_data = []

        for dir_name in sorted(summaries.keys()):
            s = summaries[dir_name]
            accs = {t: s["tasks"].get(t, {}).get("accuracy", 0) for t in ALL_TASKS}
            dd = compute_dd_score(accs)
            nav_drop = compute_navigate_drop(accs)
            bool_drop = BASELINE["boolean_expressions"] - accs.get("boolean_expressions", BASELINE["boolean_expressions"])

            dtype = "random" if dir_name.startswith("random") else "matched"
            writer.writerow([dir_name, dtype] +
                            [f"{accs[t]:.4f}" for t in ALL_TASKS] +
                            [f"{nav_drop:.4f}", f"{bool_drop:.4f}", f"{dd:.4f}"])

            all_dd_scores.append(dd)
            all_nav_drops.append(nav_drop)
            dir_data.append({
                "name": dir_name, "type": dtype, "accs": accs,
                "dd": dd, "nav_drop": nav_drop, "bool_drop": bool_drop,
            })

    print(f"  CSV saved: {csv_path}")

    # ─── 2. Statistical analysis ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Statistical Analysis")
    print("=" * 60)

    # DD score comparison
    n_control = len(all_dd_scores)
    n_exceed_dd = sum(1 for dd in all_dd_scores if dd >= tv_dd)
    p_dd = (n_exceed_dd + 1) / (n_control + 1)  # +1 for text↔visual itself

    print(f"\nDouble Dissociation Score (Δ_navigate - Δ_boolean):")
    print(f"  text↔visual axis:  {tv_dd:.4f}")
    print(f"  Control directions: mean={np.mean(all_dd_scores):.4f}, "
          f"std={np.std(all_dd_scores):.4f}, "
          f"range=[{np.min(all_dd_scores):.4f}, {np.max(all_dd_scores):.4f}]")
    print(f"  Rank: {n_exceed_dd} of {n_control} controls >= text↔visual axis")
    print(f"  Empirical p-value: {p_dd:.4f}")

    # Navigate drop comparison
    n_exceed_nav = sum(1 for d in all_nav_drops if d >= tv_nav_drop)
    p_nav = (n_exceed_nav + 1) / (n_control + 1)

    print(f"\nNavigate Accuracy Drop:")
    print(f"  text↔visual axis:  {tv_nav_drop:.4f}")
    print(f"  Control directions: mean={np.mean(all_nav_drops):.4f}, "
          f"std={np.std(all_nav_drops):.4f}, "
          f"range=[{np.min(all_nav_drops):.4f}, {np.max(all_nav_drops):.4f}]")
    print(f"  Rank: {n_exceed_nav} of {n_control} controls >= text↔visual axis")
    print(f"  Empirical p-value: {p_nav:.4f}")

    # ─── 3. Plots ───────────────────────────────────────────────────────────

    # Plot A: Navigate drop distribution + text↔visual axis marker
    fig, ax = plt.subplots(figsize=(10, 5))
    random_drops = [d["nav_drop"] for d in dir_data if d["type"] == "random"]
    matched_drops = [d["nav_drop"] for d in dir_data if d["type"] == "matched"]

    bins = np.linspace(min(all_nav_drops + [tv_nav_drop]) - 0.02,
                       max(all_nav_drops + [tv_nav_drop]) + 0.02, 15)
    ax.hist(random_drops, bins=bins, alpha=0.6, color="#3498db", label=f"Random directions (n={len(random_drops)})", edgecolor="white")
    if matched_drops:
        ax.hist(matched_drops, bins=bins, alpha=0.6, color="#2ecc71", label="Matched controls (n=2)", edgecolor="white")
    ax.axvline(tv_nav_drop, color="#e74c3c", linewidth=2.5, linestyle="--",
               label=f"text↔visual axis ({tv_nav_drop:.3f})")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Navigate Accuracy Drop (baseline - condition)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Navigate Drop: text↔visual axis vs {n_control} Control Directions\n"
                 f"(empirical p = {p_nav:.4f})", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "navigate_drop_distribution.png"), dpi=150)
    plt.close()
    print(f"\n  Saved: navigate_drop_distribution.png")

    # Plot B: DD score distribution + text↔visual axis marker
    fig, ax = plt.subplots(figsize=(10, 5))
    random_dd = [d["dd"] for d in dir_data if d["type"] == "random"]
    matched_dd = [d["dd"] for d in dir_data if d["type"] == "matched"]

    bins = np.linspace(min(all_dd_scores + [tv_dd]) - 0.02,
                       max(all_dd_scores + [tv_dd]) + 0.02, 15)
    ax.hist(random_dd, bins=bins, alpha=0.6, color="#3498db", label=f"Random directions (n={len(random_dd)})", edgecolor="white")
    if matched_dd:
        ax.hist(matched_dd, bins=bins, alpha=0.6, color="#2ecc71", label="Matched controls (n=2)", edgecolor="white")
    ax.axvline(tv_dd, color="#e74c3c", linewidth=2.5, linestyle="--",
               label=f"text↔visual axis ({tv_dd:.3f})")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("DD Score (Δ_navigate − Δ_boolean)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Double Dissociation Score: text↔visual axis vs {n_control} Controls\n"
                 f"(empirical p = {p_dd:.4f})", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_score_distribution.png"), dpi=150)
    plt.close()
    print(f"  Saved: dd_score_distribution.png")

    # Plot C: Scatter — navigate drop vs boolean drop for all directions
    fig, ax = plt.subplots(figsize=(8, 8))
    for d in dir_data:
        color = "#3498db" if d["type"] == "random" else "#2ecc71"
        marker = "o" if d["type"] == "random" else "s"
        ax.scatter(d["nav_drop"], d["bool_drop"], c=color, marker=marker,
                   s=60, alpha=0.7, edgecolors="white", linewidth=0.5)
    # text↔visual axis
    ax.scatter(tv_nav_drop, tv_bool_drop, c="#e74c3c", marker="*",
               s=300, zorder=10, edgecolors="black", linewidth=1)
    # Baseline origin
    ax.scatter(0, 0, c="gray", marker="+", s=100, zorder=5)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Navigate Accuracy Drop", fontsize=12)
    ax.set_ylabel("Boolean Expressions Accuracy Drop", fontsize=12)
    ax.set_title("Navigate vs Boolean Drop by Direction", fontsize=13)

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db",
               markersize=8, label=f"Random (n={sum(1 for d in dir_data if d['type'] == 'random')})"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ecc71",
               markersize=8, label="Matched (n=2)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#e74c3c",
               markersize=14, label="text↔visual axis"),
    ]
    ax.legend(handles=legend_elements, fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_scatter.png"), dpi=150)
    plt.close()
    print(f"  Saved: nav_vs_bool_scatter.png")

    # Plot D: Per-direction bar chart sorted by DD score
    fig, ax = plt.subplots(figsize=(14, 6))
    # Add text↔visual axis to the list
    all_entries = dir_data + [{"name": "text↔visual", "type": "target",
                               "dd": tv_dd, "nav_drop": tv_nav_drop}]
    all_entries.sort(key=lambda x: x["dd"])

    names = [e["name"] for e in all_entries]
    dd_values = [e["dd"] for e in all_entries]
    colors = []
    for e in all_entries:
        if e["type"] == "target":
            colors.append("#e74c3c")
        elif e["type"] == "matched":
            colors.append("#2ecc71")
        else:
            colors.append("#3498db")

    bars = ax.bar(range(len(names)), dd_values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Direction (sorted by DD score)", fontsize=11)
    ax.set_ylabel("DD Score (Δ_navigate − Δ_boolean)", fontsize=11)
    ax.set_title("Double Dissociation Scores Across All Directions", fontsize=13)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=75, fontsize=7, ha="right")

    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#3498db", label=f"Random (n={sum(1 for d in dir_data if d['type'] == 'random')})"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#2ecc71", label="Matched"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#e74c3c", label="text↔visual axis"),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_scores_ranked.png"), dpi=150)
    plt.close()
    print(f"  Saved: dd_scores_ranked.png")

    # ─── 4. Save analysis stats ─────────────────────────────────────────────
    stats = {
        "text_visual_axis": {
            "navigate_acc": TV_AXIS["navigate"],
            "boolean_acc": TV_AXIS["boolean_expressions"],
            "navigate_drop": tv_nav_drop,
            "boolean_drop": tv_bool_drop,
            "dd_score": tv_dd,
        },
        "baseline": {k: v for k, v in BASELINE.items()},
        "control_directions": {
            "n_random": sum(1 for d in dir_data if d["type"] == "random"),
            "n_matched": sum(1 for d in dir_data if d["type"] == "matched"),
            "n_total": n_control,
        },
        "navigate_drop_stats": {
            "control_mean": float(np.mean(all_nav_drops)),
            "control_std": float(np.std(all_nav_drops)),
            "control_min": float(np.min(all_nav_drops)),
            "control_max": float(np.max(all_nav_drops)),
            "n_exceed": n_exceed_nav,
            "empirical_p": p_nav,
        },
        "dd_score_stats": {
            "control_mean": float(np.mean(all_dd_scores)),
            "control_std": float(np.std(all_dd_scores)),
            "control_min": float(np.min(all_dd_scores)),
            "control_max": float(np.max(all_dd_scores)),
            "n_exceed": n_exceed_dd,
            "empirical_p": p_dd,
        },
        "per_direction": {d["name"]: {"nav_drop": d["nav_drop"], "bool_drop": d["bool_drop"],
                                       "dd": d["dd"], "type": d["type"]} for d in dir_data},
    }

    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Saved: analysis_stats.json")

    # ─── 5. Print summary table ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'Direction':<16} {'navigate':>10} {'bool_expr':>10} {'nav_drop':>10} {'bool_drop':>10} {'DD':>10}")
    print("-" * 68)
    print(f"{'baseline':<16} {BASELINE['navigate']:>10.3f} {BASELINE['boolean_expressions']:>10.3f} {'0.000':>10} {'0.000':>10} {'0.000':>10}")
    print(f"{'TEXT↔VISUAL':<16} {TV_AXIS['navigate']:>10.3f} {TV_AXIS['boolean_expressions']:>10.3f} {tv_nav_drop:>10.3f} {tv_bool_drop:>10.3f} {tv_dd:>10.3f}")
    for d in sorted(dir_data, key=lambda x: x["dd"], reverse=True):
        nav = d["accs"]["navigate"]
        bool_a = d["accs"]["boolean_expressions"]
        print(f"{d['name']:<16} {nav:>10.3f} {bool_a:>10.3f} {d['nav_drop']:>10.3f} {d['bool_drop']:>10.3f} {d['dd']:>10.3f}")

    print(f"\n  Navigate drop — empirical p = {p_nav:.4f}")
    print(f"  DD score      — empirical p = {p_dd:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()

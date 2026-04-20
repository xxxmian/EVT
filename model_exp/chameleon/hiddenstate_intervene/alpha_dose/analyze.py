#!/usr/bin/env python3
"""
Analyze alpha dose-response curve results.

Plots navigate accuracy, boolean accuracy, and DD score as functions
of α (the axis-removal scaling factor) at hub layers L24-31.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "./pilot/hiddenstate_intervene/alpha_dose/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BASELINE = {
    "navigate": 0.420,
    "geometric_shapes": 0.000,
    "tracking_shuffled_objects_three_objects": 0.160,
    "boolean_expressions": 0.432,
    "multistep_arithmetic_two": 0.028,
}

ALL_TASKS = ["navigate", "geometric_shapes", "tracking_shuffled_objects_three_objects",
             "boolean_expressions", "multistep_arithmetic_two"]
ALPHA_GRID = [round(a * 0.1, 1) for a in range(11)]

TASK_COLORS = {
    "navigate":                                     "#e74c3c",
    "geometric_shapes":                             "#e67e22",
    "tracking_shuffled_objects_three_objects":      "#f1c40f",
    "boolean_expressions":                          "#3498db",
    "multistep_arithmetic_two":                     "#9b59b6",
}
TASK_LABELS = {
    "navigate":                                     "navigate",
    "geometric_shapes":                             "geo_shapes",
    "tracking_shuffled_objects_three_objects":      "tracking",
    "boolean_expressions":                          "bool_expr",
    "multistep_arithmetic_two":                     "arith",
}


def alpha_to_dirname(a):
    return f"alpha_{a:.1f}".replace(".", "p")


def load_all_results():
    data = {}   # alpha -> {task -> accuracy}
    for a in ALPHA_GRID:
        path = os.path.join(RESULTS_DIR, alpha_to_dirname(a), "summary.json")
        if os.path.isfile(path):
            with open(path) as f:
                s = json.load(f)
            data[a] = {t: s["tasks"].get(t, {}).get("accuracy", float("nan"))
                       for t in ALL_TASKS}
    return data


def dd_score(accs):
    return (BASELINE["navigate"] - accs.get("navigate", BASELINE["navigate"])) - \
           (BASELINE["boolean_expressions"] - accs.get("boolean_expressions", BASELINE["boolean_expressions"]))


def main():
    print("Loading alpha dose results…")
    data = load_all_results()
    if not data:
        print("No results found. Run run_alpha_dose.py first.")
        return

    alphas_found = sorted(data.keys())
    print(f"  Found α values: {alphas_found}")

    # ── Print table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    header = f"{'α':>6}  " + "  ".join(f"{TASK_LABELS[t]:>10}" for t in ALL_TASKS) + f"  {'DD':>8}"
    print(header)
    print("-" * 80)
    print(f"{'base':>6}  " +
          "  ".join(f"{BASELINE[t]:>10.3f}" for t in ALL_TASKS) + f"  {'0.000':>8}")
    for a in alphas_found:
        accs = data[a]
        dd   = dd_score(accs)
        print(f"{a:>6.1f}  " +
              "  ".join(f"{accs.get(t, float('nan')):>10.3f}" for t in ALL_TASKS) +
              f"  {dd:>8.3f}")
    print("=" * 80)

    # ── Plot 1: Accuracy curves for all tasks ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in ALL_TASKS:
        ys = [data[a].get(t, float("nan")) for a in alphas_found]
        ax.plot(alphas_found, ys, marker="o", color=TASK_COLORS[t],
                label=TASK_LABELS[t], linewidth=2, markersize=6)
        ax.axhline(BASELINE[t], color=TASK_COLORS[t], linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_xlabel("α (axis-removal scale)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Dose-response curve: early-layer axis removal (L0–7)\nAll tasks vs α", fontsize=12)
    ax.set_xticks(ALPHA_GRID)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_all_tasks.png"), dpi=150)
    plt.close()
    print("\n  Saved: dose_all_tasks.png")

    # ── Plot 2: Navigate + Boolean focus ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in ["navigate", "boolean_expressions"]:
        ys = [data[a].get(t, float("nan")) for a in alphas_found]
        ax.plot(alphas_found, ys, marker="o", color=TASK_COLORS[t],
                label=TASK_LABELS[t], linewidth=2.5, markersize=7)
        ax.axhline(BASELINE[t], color=TASK_COLORS[t], linewidth=1.0, linestyle="--",
                   alpha=0.5, label=f"{TASK_LABELS[t]} baseline")

    ax.set_xlabel("α (axis-removal scale)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Navigate vs Boolean: dose-response at early layers L0–7", fontsize=12)
    ax.set_xticks(ALPHA_GRID)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_nav_vs_bool.png"), dpi=150)
    plt.close()
    print("  Saved: dose_nav_vs_bool.png")

    # ── Plot 3: DD score curve ─────────────────────────────────────────────────
    dd_values = [dd_score(data[a]) for a in alphas_found]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(alphas_found, dd_values, marker="o", color="#8e44ad",
            linewidth=2.5, markersize=7)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.fill_between(alphas_found, 0, dd_values, alpha=0.15, color="#8e44ad")
    ax.set_xlabel("α (axis-removal scale)", fontsize=12)
    ax.set_ylabel("DD score (Δ_navigate − Δ_boolean)", fontsize=12)
    ax.set_title("Double-dissociation score vs α\n(early layers L0–7)", fontsize=12)
    ax.set_xticks(ALPHA_GRID)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_dd_score.png"), dpi=150)
    plt.close()
    print("  Saved: dose_dd_score.png")

    # ── Plot 4: Navigate accuracy drop heatmap-style bar chart ────────────────
    nav_drops = [BASELINE["navigate"] - data[a].get("navigate", BASELINE["navigate"])
                 for a in alphas_found]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.Reds(np.linspace(0.2, 0.9, len(alphas_found)))
    ax.bar(alphas_found, nav_drops, width=0.08, color=colors, edgecolor="white")
    ax.set_xlabel("α (axis-removal scale)", fontsize=12)
    ax.set_ylabel("Navigate accuracy drop", fontsize=12)
    ax.set_title("Navigate drop vs α (early layers L0–7)", fontsize=12)
    ax.set_xticks(ALPHA_GRID)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_nav_drop_bars.png"), dpi=150)
    plt.close()
    print("  Saved: dose_nav_drop_bars.png")

    # ── Save stats JSON ────────────────────────────────────────────────────────
    stats = {
        "baseline": BASELINE,
        "alpha_results": {
            str(a): {
                "task_accuracies": data[a],
                "navigate_drop":   BASELINE["navigate"] - data[a].get("navigate", BASELINE["navigate"]),
                "boolean_drop":    BASELINE["boolean_expressions"] - data[a].get("boolean_expressions", BASELINE["boolean_expressions"]),
                "dd_score":        dd_score(data[a]),
            }
            for a in alphas_found
        }
    }
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("  Saved: analysis_stats.json")


if __name__ == "__main__":
    main()

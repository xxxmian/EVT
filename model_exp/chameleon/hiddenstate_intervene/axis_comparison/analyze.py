#!/usr/bin/env python3
"""
Analyze axis comparison results.

Compares the hub-layer (L24-31) intervention effect when using:
  centroid  — single embedding-centroid axis
  difmean   — per-layer DiffMean axis

Reports accuracy, navigate drop, DD score, and cosine similarity
between the two axis constructions.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "./pilot/hiddenstate_intervene/axis_comparison/results"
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
TASK_SHORT = {
    "navigate": "navigate",
    "geometric_shapes": "geo_shapes",
    "tracking_shuffled_objects_three_objects": "tracking",
    "boolean_expressions": "bool_expr",
    "multistep_arithmetic_two": "arith",
}
TASK_COLORS = {
    "navigate": "#e74c3c",
    "geometric_shapes": "#e67e22",
    "tracking_shuffled_objects_three_objects": "#f1c40f",
    "boolean_expressions": "#3498db",
    "multistep_arithmetic_two": "#9b59b6",
}
AXES = ["centroid", "difmean"]
AXIS_LABELS = {"centroid": "Embedding-centroid", "difmean": "Per-layer DiffMean"}
AXIS_COLORS = {"centroid": "#2ecc71", "difmean": "#e74c3c", "baseline": "#95a5a6"}


def load_summaries():
    summaries = {}
    for axis in AXES:
        path = os.path.join(RESULTS_DIR, axis, "summary.json")
        if os.path.isfile(path):
            with open(path) as f:
                summaries[axis] = json.load(f)
    return summaries


def dd_score(accs):
    return (BASELINE["navigate"] - accs["navigate"]) - \
           (BASELINE["boolean_expressions"] - accs["boolean_expressions"])


def main():
    print("Loading summaries…")
    summaries = load_summaries()
    if not summaries:
        print("No results found. Run run_axis_comparison.py first.")
        return
    print(f"  Found: {sorted(summaries.keys())}")

    # ── 1. Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"{'Task':<45} {'baseline':>10} {'centroid':>10} {'difmean':>10}")
    print("-" * 70)
    for t in ALL_TASKS:
        row = [f"{BASELINE[t]:.3f}"]
        for axis in AXES:
            if axis in summaries:
                acc = summaries[axis]["tasks"].get(t, {}).get("accuracy", float("nan"))
                row.append(f"{acc:.3f}")
            else:
                row.append("  n/a")
        print(f"  {t:<43} {row[0]:>10} {row[1]:>10} {row[2]:>10}")

    print("\nNavigate drop (baseline − condition):")
    for axis in AXES:
        if axis not in summaries:
            continue
        nav_acc  = summaries[axis]["tasks"].get("navigate", {}).get("accuracy", float("nan"))
        bool_acc = summaries[axis]["tasks"].get("boolean_expressions", {}).get("accuracy", float("nan"))
        nav_drop = BASELINE["navigate"] - nav_acc
        dd       = dd_score({t: summaries[axis]["tasks"].get(t, {}).get("accuracy", BASELINE[t])
                              for t in ALL_TASKS})
        print(f"  {AXIS_LABELS[axis]:28s}: navigate_drop={nav_drop:.3f}  DD={dd:.3f}")

    # ── 2. Cosine similarities (from difmean summary if available) ────────────
    if "difmean" in summaries and "cosine_vs_centroid" in summaries["difmean"]:
        cos_dict = summaries["difmean"]["cosine_vs_centroid"]
        layers   = sorted(int(k) for k in cos_dict)
        cosines  = [cos_dict[str(l)] for l in layers]
        print(f"\nCosine similarity (DiffMean vs centroid axis) at each hub layer:")
        for l, c in zip(layers, cosines):
            print(f"  L{l}: {c:.4f}")
        print(f"  Mean = {np.mean(cosines):.4f}  Min = {np.min(cosines):.4f}")

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(layers, cosines, color="#9b59b6", edgecolor="white")
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Cosine similarity", fontsize=11)
        ax.set_title("DiffMean axis vs embedding-centroid axis\n(per hub layer)", fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(layers)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "cosine_similarity.png"), dpi=150)
        plt.close()
        print("\n  Saved: cosine_similarity.png")

    # ── 3. Side-by-side accuracy bars ─────────────────────────────────────────
    x = np.arange(len(ALL_TASKS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(13, 5))

    bar_data = {"baseline": [BASELINE[t] for t in ALL_TASKS]}
    for axis in AXES:
        if axis in summaries:
            bar_data[axis] = [summaries[axis]["tasks"].get(t, {}).get("accuracy", 0)
                              for t in ALL_TASKS]

    offsets = np.linspace(-width, width, len(bar_data))
    for i, (key, vals) in enumerate(bar_data.items()):
        label = "Baseline" if key == "baseline" else AXIS_LABELS[key]
        ax.bar(x + offsets[i], vals, width * 0.9, label=label,
               color=AXIS_COLORS.get(key, "#bdc3c7"), edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_SHORT[t] for t in ALL_TASKS], fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Early-layer (L0–7) intervention: centroid vs DiffMean axis", fontsize=12)
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.axvline(1.5, color="black", linewidth=0.5, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()
    print("  Saved: accuracy_comparison.png")

    # ── 4. Navigate drop vs boolean drop scatter ───────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(0, 0, c=AXIS_COLORS["baseline"], s=100, marker="+", zorder=5, label="Baseline")
    for axis in AXES:
        if axis not in summaries:
            continue
        t_accs = summaries[axis]["tasks"]
        nav_drop  = BASELINE["navigate"]              - t_accs.get("navigate", {}).get("accuracy", BASELINE["navigate"])
        bool_drop = BASELINE["boolean_expressions"]   - t_accs.get("boolean_expressions", {}).get("accuracy", BASELINE["boolean_expressions"])
        ax.scatter(nav_drop, bool_drop, c=AXIS_COLORS[axis], s=200, marker="*",
                   zorder=10, edgecolors="black", linewidth=0.8,
                   label=AXIS_LABELS[axis])

    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Navigate accuracy drop", fontsize=11)
    ax.set_ylabel("Boolean expressions accuracy drop", fontsize=11)
    ax.set_title("Navigate vs boolean drop by axis type\n(early layers L0–7)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_scatter.png"), dpi=150)
    plt.close()
    print("  Saved: nav_vs_bool_scatter.png")

    # ── 5. Save stats JSON ────────────────────────────────────────────────────
    stats = {"baseline": BASELINE}
    for axis in AXES:
        if axis not in summaries:
            continue
        t_accs = {t: summaries[axis]["tasks"].get(t, {}).get("accuracy", BASELINE[t])
                  for t in ALL_TASKS}
        nav_drop  = BASELINE["navigate"]            - t_accs["navigate"]
        bool_drop = BASELINE["boolean_expressions"] - t_accs["boolean_expressions"]
        dd        = dd_score(t_accs)
        stats[axis] = {
            "task_accuracies":     t_accs,
            "navigate_drop":       nav_drop,
            "boolean_expressions_drop": bool_drop,
            "dd_score":            dd,
        }
    if "difmean" in summaries and "cosine_vs_centroid" in summaries["difmean"]:
        stats["cosine_difmean_vs_centroid"] = summaries["difmean"]["cosine_vs_centroid"]

    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("  Saved: analysis_stats.json")


if __name__ == "__main__":
    main()

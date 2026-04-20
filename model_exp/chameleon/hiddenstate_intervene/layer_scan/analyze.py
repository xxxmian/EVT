#!/usr/bin/env python3
"""
Analyze L0-7 per-layer scan results.
Generates layer-accuracy curve and identifies critical layers.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR = "./pilot/hiddenstate_intervene/layer_scan/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BASELINE = {
    "navigate": {"accuracy": 0.420, "n_correct": 105, "n_examples": 250},
    "geometric_shapes": {"accuracy": 0.000, "n_correct": 0, "n_examples": 250},
    "tracking_shuffled_objects_three_objects": {"accuracy": 0.160, "n_correct": 40, "n_examples": 250},
    "boolean_expressions": {"accuracy": 0.432, "n_correct": 108, "n_examples": 250},
    "multistep_arithmetic_two": {"accuracy": 0.028, "n_correct": 7, "n_examples": 250},
}
EARLY_BLOCK = {
    "navigate": {"accuracy": 0.148, "n_correct": 37, "n_examples": 250},
    "boolean_expressions": {"accuracy": 0.480, "n_correct": 120, "n_examples": 250},
}

TASK_SHORT = {
    "navigate": "navigate", "geometric_shapes": "geo_shapes",
    "tracking_shuffled_objects_three_objects": "tracking",
    "boolean_expressions": "bool_expr", "multistep_arithmetic_two": "arith",
}
TASK_GROUP = {
    "navigate": "spatial", "geometric_shapes": "spatial",
    "tracking_shuffled_objects_three_objects": "grayzone",
    "boolean_expressions": "control", "multistep_arithmetic_two": "control",
}
KEY_TASKS = ["navigate", "boolean_expressions"]


def load_layer_summaries():
    data = {}
    for i in range(8):
        path = os.path.join(RESULTS_DIR, f"layer_{i}", "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                data[i] = json.load(f)
    return data


def main():
    summaries = load_layer_summaries()
    print(f"Loaded {len(summaries)} layer conditions")

    if not summaries:
        print("No results found.")
        return

    layers = sorted(summaries.keys())

    # ─── 1. Accuracy table ───────────────────────────────────────────────
    print("\n" + "=" * 80)
    header = f"{'Layer':<8}"
    for t in KEY_TASKS + ["tracking_shuffled_objects_three_objects"]:
        header += f" {TASK_SHORT[t]:>12}"
    header += f" {'nav_drop':>10} {'bool_drop':>10} {'DD':>8}"
    print(header)
    print("-" * 80)

    # Baseline row
    row = f"{'base':<8}"
    for t in KEY_TASKS + ["tracking_shuffled_objects_three_objects"]:
        row += f" {BASELINE[t]['accuracy']:>12.3f}"
    row += f" {'--':>10} {'--':>10} {'--':>8}"
    print(row)

    layer_nav_drops = []
    layer_bool_drops = []
    layer_dd = []
    layer_nav_acc = []
    layer_bool_acc = []

    for i in layers:
        s = summaries[i]
        nav = s["tasks"]["navigate"]["accuracy"]
        boo = s["tasks"]["boolean_expressions"]["accuracy"]
        trk = s["tasks"]["tracking_shuffled_objects_three_objects"]["accuracy"]
        nav_drop = BASELINE["navigate"]["accuracy"] - nav
        bool_drop = BASELINE["boolean_expressions"]["accuracy"] - boo
        dd = nav_drop - bool_drop

        layer_nav_drops.append(nav_drop)
        layer_bool_drops.append(bool_drop)
        layer_dd.append(dd)
        layer_nav_acc.append(nav)
        layer_bool_acc.append(boo)

        row = f"L{i:<7}"
        row += f" {nav:>12.3f}"
        row += f" {boo:>12.3f}"
        row += f" {trk:>12.3f}"
        row += f" {nav_drop:>+10.3f}"
        row += f" {bool_drop:>+10.3f}"
        row += f" {dd:>+8.3f}"
        print(row)

    # Early block reference
    row = f"{'L0-7':<8}"
    row += f" {EARLY_BLOCK['navigate']['accuracy']:>12.3f}"
    row += f" {EARLY_BLOCK['boolean_expressions']['accuracy']:>12.3f}"
    row += f" {'--':>12}"
    e_nav_drop = BASELINE["navigate"]["accuracy"] - EARLY_BLOCK["navigate"]["accuracy"]
    e_bool_drop = BASELINE["boolean_expressions"]["accuracy"] - EARLY_BLOCK["boolean_expressions"]["accuracy"]
    row += f" {e_nav_drop:>+10.3f}"
    row += f" {e_bool_drop:>+10.3f}"
    row += f" {e_nav_drop - e_bool_drop:>+8.3f}"
    print(row)
    print("=" * 80)

    # ─── 2. Plots ────────────────────────────────────────────────────────

    # Plot A: Layer-accuracy curve for navigate and boolean_expressions
    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.array(layers)
    ax1.plot(x, layer_nav_acc, "o-", color="#e74c3c", linewidth=2.5, markersize=8,
             label="navigate (spatial)", zorder=5)
    ax1.plot(x, layer_bool_acc, "s-", color="#3498db", linewidth=2.5, markersize=8,
             label="boolean_expr (control)", zorder=5)

    # Baseline reference lines
    ax1.axhline(BASELINE["navigate"]["accuracy"], color="#e74c3c", linestyle=":",
                alpha=0.5, label=f"navigate baseline ({BASELINE['navigate']['accuracy']:.3f})")
    ax1.axhline(BASELINE["boolean_expressions"]["accuracy"], color="#3498db", linestyle=":",
                alpha=0.5, label=f"bool_expr baseline ({BASELINE['boolean_expressions']['accuracy']:.3f})")

    # Early block reference
    ax1.axhline(EARLY_BLOCK["navigate"]["accuracy"], color="#e74c3c", linestyle="--",
                alpha=0.3, label=f"navigate L0-7 block ({EARLY_BLOCK['navigate']['accuracy']:.3f})")

    ax1.set_xlabel("Layer (single-layer intervention)", fontsize=13)
    ax1.set_ylabel("Accuracy", fontsize=13)
    ax1.set_title("Per-Layer Scan: Accuracy Under Single-Layer Axis Removal (L0–L7)", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L{i}" for i in x], fontsize=11)
    ax1.legend(fontsize=9, loc="center right")
    ax1.grid(alpha=0.3)
    ax1.set_ylim(-0.02, 0.55)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "layer_accuracy_curve.png"), dpi=150)
    plt.close()
    print("\nSaved: layer_accuracy_curve.png")

    # Plot B: DD score per layer
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c" if dd > 0 else "#3498db" for dd in layer_dd]
    ax.bar(x, layer_dd, color=colors, edgecolor="white", linewidth=0.5, width=0.6)
    ax.axhline(0, color="gray", linewidth=0.8)
    # Early block DD reference
    early_dd = e_nav_drop - e_bool_drop
    ax.axhline(early_dd, color="#e74c3c", linestyle="--", alpha=0.4,
               label=f"L0-7 block DD ({early_dd:.3f})")
    ax.set_xlabel("Layer", fontsize=13)
    ax.set_ylabel("DD Score (Δ_navigate − Δ_boolean)", fontsize=13)
    ax.set_title("Double Dissociation Score per Layer", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in x], fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: dd_per_layer.png")

    # Plot C: Navigate drop vs boolean drop scatter per layer
    fig, ax = plt.subplots(figsize=(7, 7))
    for i, layer_idx in enumerate(layers):
        ax.scatter(layer_nav_drops[i], layer_bool_drops[i], s=120, zorder=5,
                   edgecolors="black", linewidth=0.8)
        ax.annotate(f"L{layer_idx}", (layer_nav_drops[i], layer_bool_drops[i]),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)
    # L0-7 block
    ax.scatter(e_nav_drop, e_bool_drop, marker="*", s=250, c="#e74c3c", zorder=10,
               edgecolors="black", label="L0-7 block")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Navigate Drop", fontsize=12)
    ax.set_ylabel("Boolean Expressions Drop", fontsize=12)
    ax.set_title("Per-Layer: Navigate vs Boolean Drop", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: nav_vs_bool_per_layer.png")

    # Plot D: Stacked bar — all tasks per layer
    fig, ax = plt.subplots(figsize=(12, 6))
    all_tasks = ["navigate", "boolean_expressions", "tracking_shuffled_objects_three_objects",
                 "multistep_arithmetic_two"]
    task_colors = {"navigate": "#e74c3c", "boolean_expressions": "#3498db",
                   "tracking_shuffled_objects_three_objects": "#2ecc71",
                   "multistep_arithmetic_two": "#f39c12"}
    width = 0.18
    for j, t in enumerate(all_tasks):
        accs = [summaries[i]["tasks"][t]["accuracy"] for i in layers]
        offset = (j - len(all_tasks)/2 + 0.5) * width
        ax.bar(x + offset, accs, width, label=TASK_SHORT[t],
               color=task_colors[t], edgecolor="white", linewidth=0.5)
        # Baseline marker
        ax.axhline(BASELINE[t]["accuracy"], color=task_colors[t], linestyle=":", alpha=0.3)
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("All Tasks: Accuracy Under Single-Layer Intervention", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in x])
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 0.55)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "all_tasks_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: all_tasks_per_layer.png")

    # ─── 3. Stats ────────────────────────────────────────────────────────
    # Per-layer z-test
    print("\n" + "=" * 60)
    print("Per-Layer Statistical Tests (spatial vs control)")
    print("=" * 60)
    print(f"{'Layer':<8} {'S_drop':>8} {'C_drop':>8} {'Diff':>8} {'z':>8} {'p':>8}")
    print("-" * 48)

    stats_out = {"per_layer": {}}
    for i in layers:
        s = summaries[i]
        s_n = 500  # 2 spatial tasks × 250
        s_base = BASELINE["navigate"]["n_correct"] + BASELINE["geometric_shapes"]["n_correct"]
        s_cond = s["tasks"]["navigate"]["n_correct"] + s["tasks"]["geometric_shapes"]["n_correct"]
        s_drop = (s_base - s_cond) / s_n

        c_n = 500
        c_base = BASELINE["boolean_expressions"]["n_correct"] + BASELINE["multistep_arithmetic_two"]["n_correct"]
        c_cond = s["tasks"]["boolean_expressions"]["n_correct"] + s["tasks"]["multistep_arithmetic_two"]["n_correct"]
        c_drop = (c_base - c_cond) / c_n

        diff = s_drop - c_drop
        p_pool = ((s_base - s_cond) + (c_base - c_cond)) / (s_n + c_n)
        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/s_n + 1/c_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0
        p_val = 1 - stats.norm.cdf(z)

        sig = " **" if p_val < 0.05 else ""
        print(f"L{i:<7} {s_drop:>+8.4f} {c_drop:>+8.4f} {diff:>+8.4f} {z:>8.3f} {p_val:>8.4f}{sig}")

        stats_out["per_layer"][f"layer_{i}"] = {
            "spatial_drop": round(s_drop, 4), "control_drop": round(c_drop, 4),
            "diff": round(diff, 4), "z": round(z, 3), "p": round(p_val, 4),
            "navigate_acc": s["tasks"]["navigate"]["accuracy"],
            "boolean_acc": s["tasks"]["boolean_expressions"]["accuracy"],
        }

    # Identify top layers
    dd_pairs = [(i, layer_dd[j]) for j, i in enumerate(layers)]
    dd_pairs.sort(key=lambda x: x[1], reverse=True)
    print(f"\nTop layers by DD score: {[(f'L{l}', f'{dd:+.3f}') for l, dd in dd_pairs[:3]]}")

    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\nSaved: analysis_stats.json")


if __name__ == "__main__":
    main()

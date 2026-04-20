#!/usr/bin/env python3
"""
Analyze L21-27 per-layer scan results — Liquid_V1_7B.
Generates layer-accuracy curve and identifies critical layers.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR = "./pilot/liquid/layer_scan/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BASELINE = {
    "navigate": {"accuracy": 0.548, "n_correct": 137, "n_examples": 250},
    "boolean_expressions": {"accuracy": 0.548, "n_correct": 137, "n_examples": 250},
}
FINAL_BLOCK = {
    "navigate": {"accuracy": 0.448, "n_correct": 112, "n_examples": 250},
    "boolean_expressions": {"accuracy": 0.572, "n_correct": 143, "n_examples": 250},
}

TASK_SHORT = {
    "navigate": "navigate",
    "boolean_expressions": "bool_expr",
}

SCAN_LAYERS = list(range(21, 28))


def load_layer_summaries():
    data = {}
    for i in SCAN_LAYERS:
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
    header = f"{'Layer':<8} {'navigate':>12} {'bool_expr':>12} {'nav_drop':>10} {'bool_drop':>10} {'DD':>8}"
    print(header)
    print("-" * 62)

    # Baseline row
    print(f"{'base':<8} {BASELINE['navigate']['accuracy']:>12.3f} "
          f"{BASELINE['boolean_expressions']['accuracy']:>12.3f} "
          f"{'--':>10} {'--':>10} {'--':>8}")

    layer_nav_drops = []
    layer_bool_drops = []
    layer_dd = []
    layer_nav_acc = []
    layer_bool_acc = []

    for i in layers:
        s = summaries[i]
        nav = s["tasks"]["navigate"]["accuracy"]
        boo = s["tasks"]["boolean_expressions"]["accuracy"]
        nav_drop = BASELINE["navigate"]["accuracy"] - nav
        bool_drop = BASELINE["boolean_expressions"]["accuracy"] - boo
        dd = nav_drop - bool_drop

        layer_nav_drops.append(nav_drop)
        layer_bool_drops.append(bool_drop)
        layer_dd.append(dd)
        layer_nav_acc.append(nav)
        layer_bool_acc.append(boo)

        print(f"L{i:<7} {nav:>12.3f} {boo:>12.3f} {nav_drop:>+10.3f} {bool_drop:>+10.3f} {dd:>+8.3f}")

    # Final block reference
    f_nav_drop = BASELINE["navigate"]["accuracy"] - FINAL_BLOCK["navigate"]["accuracy"]
    f_bool_drop = BASELINE["boolean_expressions"]["accuracy"] - FINAL_BLOCK["boolean_expressions"]["accuracy"]
    f_dd = f_nav_drop - f_bool_drop
    print(f"{'L21-27':<8} {FINAL_BLOCK['navigate']['accuracy']:>12.3f} "
          f"{FINAL_BLOCK['boolean_expressions']['accuracy']:>12.3f} "
          f"{f_nav_drop:>+10.3f} {f_bool_drop:>+10.3f} {f_dd:>+8.3f}")
    print("=" * 62)

    # ─── 2. Plots ────────────────────────────────────────────────────────

    # Plot A: Layer-accuracy curve
    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = np.array(layers)

    ax1.plot(x, layer_nav_acc, "o-", color="#e74c3c", linewidth=2.5, markersize=8,
             label="navigate (spatial)", zorder=5)
    ax1.plot(x, layer_bool_acc, "s-", color="#3498db", linewidth=2.5, markersize=8,
             label="boolean_expr (control)", zorder=5)

    ax1.axhline(BASELINE["navigate"]["accuracy"], color="#e74c3c", linestyle=":",
                alpha=0.5, label=f"navigate baseline ({BASELINE['navigate']['accuracy']:.3f})")
    ax1.axhline(BASELINE["boolean_expressions"]["accuracy"], color="#3498db", linestyle=":",
                alpha=0.5, label=f"bool_expr baseline ({BASELINE['boolean_expressions']['accuracy']:.3f})")
    ax1.axhline(FINAL_BLOCK["navigate"]["accuracy"], color="#e74c3c", linestyle="--",
                alpha=0.3, label=f"navigate L21-27 block ({FINAL_BLOCK['navigate']['accuracy']:.3f})")

    ax1.set_xlabel("Layer (single-layer intervention)", fontsize=13)
    ax1.set_ylabel("Accuracy", fontsize=13)
    ax1.set_title("Liquid_V1_7B: Per-Layer Scan — Accuracy Under Single-Layer Axis Removal (L21–L27)",
                  fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L{i}" for i in x], fontsize=11)
    ax1.legend(fontsize=9, loc="best")
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "layer_accuracy_curve.png"), dpi=150)
    plt.close()
    print("\nSaved: layer_accuracy_curve.png")

    # Plot B: DD score per layer
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c" if dd > 0 else "#3498db" for dd in layer_dd]
    ax.bar(x, layer_dd, color=colors, edgecolor="white", linewidth=0.5, width=0.6)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axhline(f_dd, color="#e74c3c", linestyle="--", alpha=0.4,
               label=f"L21-27 block DD ({f_dd:.3f})")
    ax.set_xlabel("Layer", fontsize=13)
    ax.set_ylabel("DD Score (Δ_navigate − Δ_boolean)", fontsize=13)
    ax.set_title("Liquid_V1_7B: Double Dissociation Score per Layer", fontsize=14)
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
    ax.scatter(f_nav_drop, f_bool_drop, marker="*", s=250, c="#e74c3c", zorder=10,
               edgecolors="black", label="L21-27 block")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Navigate Drop", fontsize=12)
    ax.set_ylabel("Boolean Expressions Drop", fontsize=12)
    ax.set_title("Liquid_V1_7B: Navigate vs Boolean Drop per Layer", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: nav_vs_bool_per_layer.png")

    # ─── 3. Stats — per-layer z-test ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("Per-Layer Statistical Tests (navigate vs baseline)")
    print("=" * 60)
    print(f"{'Layer':<8} {'nav_acc':>8} {'nav_drop':>10} {'z':>8} {'p':>8}")
    print("-" * 44)

    stats_out = {"per_layer": {}}
    n = 250
    base_p = BASELINE["navigate"]["accuracy"]

    for idx, i in enumerate(layers):
        s = summaries[i]
        nav_acc = s["tasks"]["navigate"]["accuracy"]
        nav_n_correct = s["tasks"]["navigate"]["n_correct"]
        bool_acc = s["tasks"]["boolean_expressions"]["accuracy"]

        # Two-proportion z-test for navigate: baseline vs this layer
        p1 = BASELINE["navigate"]["n_correct"] / n
        p2 = nav_n_correct / n
        p_pool = (BASELINE["navigate"]["n_correct"] + nav_n_correct) / (2 * n)
        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (2 / n))
            z = (p1 - p2) / se
        else:
            z = 0
        p_val = 1 - stats.norm.cdf(z)

        sig = " *" if p_val < 0.05 else ("**" if p_val < 0.01 else "")
        print(f"L{i:<7} {nav_acc:>8.3f} {layer_nav_drops[idx]:>+10.3f} {z:>8.3f} {p_val:>8.4f}{sig}")

        stats_out["per_layer"][f"layer_{i}"] = {
            "navigate_acc": nav_acc,
            "boolean_acc": bool_acc,
            "navigate_drop": round(layer_nav_drops[idx], 4),
            "boolean_drop": round(layer_bool_drops[idx], 4),
            "dd": round(layer_dd[idx], 4),
            "z": round(z, 3),
            "p": round(p_val, 4),
        }

    # Identify top layers
    dd_pairs = [(i, layer_dd[j]) for j, i in enumerate(layers)]
    dd_pairs.sort(key=lambda x: x[1], reverse=True)
    print(f"\nTop layers by DD score: {[(f'L{l}', f'{dd:+.3f}') for l, dd in dd_pairs[:3]]}")

    stats_out["final_block"] = {
        "navigate_acc": FINAL_BLOCK["navigate"]["accuracy"],
        "boolean_acc": FINAL_BLOCK["boolean_expressions"]["accuracy"],
        "navigate_drop": round(f_nav_drop, 4),
        "boolean_drop": round(f_bool_drop, 4),
        "dd": round(f_dd, 4),
    }

    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\nSaved: analysis_stats.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Analyze Janus-Pro-7B experiment results and compare with Chameleon."""

import os
import json
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

RESULTS_DIR = "./pilot/exp_janus/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CONDITIONS = ["baseline", "early", "layer_5", "layer_4", "early_5_7"]
TASKS = ["navigate", "boolean_expressions", "web_of_lies", "variant_A", "variant_C"]
TASK_GROUP = {
    "navigate": "spatial", "variant_A": "spatial", "variant_C": "spatial",
    "boolean_expressions": "control", "web_of_lies": "control",
}
SPATIAL_TASKS = ["navigate", "variant_A", "variant_C"]
CONTROL_TASKS = ["boolean_expressions", "web_of_lies"]

# Chameleon reference results
CHAMELEON = {
    "baseline": {"navigate": 0.420, "boolean_expressions": 0.432, "web_of_lies": 0.244,
                 "variant_A": 0.276, "variant_C": 0.176},
    "early": {"navigate": 0.148, "boolean_expressions": 0.480, "web_of_lies": 0.400,
              "variant_A": 0.028, "variant_C": 0.060},
    "layer_5": {"navigate": 0.144, "boolean_expressions": 0.488},
}


def load_summaries():
    data = {}
    for cond in CONDITIONS:
        path = os.path.join(RESULTS_DIR, cond, "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                data[cond] = json.load(f)
    return data


def main():
    summaries = load_summaries()
    print(f"Loaded conditions: {list(summaries.keys())}")
    if "baseline" not in summaries:
        print("No baseline found!")
        return

    baseline = summaries["baseline"]

    # ─── 1. Results table ────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("Janus-Pro-7B Results")
    print("=" * 90)
    header = f"{'Task':<25} {'Group':<10}"
    for c in CONDITIONS:
        if c in summaries:
            header += f" {c:>12}"
    print(header)
    print("-" * 90)

    for t in TASKS:
        row = f"{t:<25} {TASK_GROUP[t]:<10}"
        for c in CONDITIONS:
            if c in summaries:
                acc = summaries[c]["tasks"].get(t, {}).get("accuracy", 0)
                row += f" {acc:>12.3f}"
        print(row)

    # ─── 2. Drop table ──────────────────────────────────────────────────
    print("\n--- Accuracy Drop (vs Baseline) ---")
    header = f"{'Task':<25} {'Group':<10}"
    for c in CONDITIONS:
        if c in summaries and c != "baseline":
            header += f" {c:>12}"
    print(header)
    print("-" * 80)

    for t in TASKS:
        base_acc = baseline["tasks"].get(t, {}).get("accuracy", 0)
        row = f"{t:<25} {TASK_GROUP[t]:<10}"
        for c in CONDITIONS:
            if c in summaries and c != "baseline":
                cond_acc = summaries[c]["tasks"].get(t, {}).get("accuracy", 0)
                drop = base_acc - cond_acc
                row += f" {drop:>+12.3f}"
        print(row)

    # ─── 3. Statistical tests ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Statistical Tests: Spatial vs Control Drop")
    print("=" * 70)
    print(f"{'Condition':<15} {'S_drop':>8} {'C_drop':>8} {'Diff':>8} {'z':>8} {'p':>8}")
    print("-" * 55)

    stat_results = {}
    for cond in CONDITIONS:
        if cond == "baseline" or cond not in summaries:
            continue
        s_n = 0; s_base = 0; s_cond = 0
        c_n = 0; c_base = 0; c_cond = 0
        for t in SPATIAL_TASKS:
            if t not in baseline["tasks"] or t not in summaries[cond]["tasks"]:
                continue
            s_n += baseline["tasks"][t]["n_examples"]
            s_base += baseline["tasks"][t]["n_correct"]
            s_cond += summaries[cond]["tasks"][t]["n_correct"]
        for t in CONTROL_TASKS:
            if t not in baseline["tasks"] or t not in summaries[cond]["tasks"]:
                continue
            c_n += baseline["tasks"][t]["n_examples"]
            c_base += baseline["tasks"][t]["n_correct"]
            c_cond += summaries[cond]["tasks"][t]["n_correct"]

        s_drop = (s_base - s_cond) / s_n if s_n > 0 else 0
        c_drop = (c_base - c_cond) / c_n if c_n > 0 else 0
        diff = s_drop - c_drop

        p_pool = ((s_base - s_cond) + (c_base - c_cond)) / (s_n + c_n) if (s_n + c_n) > 0 else 0
        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/s_n + 1/c_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0
        p_val = 1 - stats.norm.cdf(z)

        sig = " **" if p_val < 0.05 else ""
        print(f"{cond:<15} {s_drop:>+8.4f} {c_drop:>+8.4f} {diff:>+8.4f} {z:>8.3f} {p_val:>8.4f}{sig}")
        stat_results[cond] = {"s_drop": s_drop, "c_drop": c_drop, "diff": diff, "z": z, "p": p_val}

    # ─── 4. Cross-model comparison ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("Cross-Model Comparison: Chameleon-7B vs Janus-Pro-7B")
    print("=" * 70)

    for cond in ["baseline", "early"]:
        if cond not in summaries:
            continue
        print(f"\n--- {cond} ---")
        print(f"{'Task':<25} {'Chameleon':>12} {'Janus':>12} {'Diff':>12}")
        for t in TASKS:
            ch = CHAMELEON.get(cond, {}).get(t)
            ja = summaries[cond]["tasks"].get(t, {}).get("accuracy")
            if ch is not None and ja is not None:
                print(f"{t:<25} {ch:>12.3f} {ja:>12.3f} {ja-ch:>+12.3f}")

    # ─── 5. Plots ───────────────────────────────────────────────────────

    # Plot A: Side-by-side comparison Chameleon vs Janus (baseline + early)
    if "early" in summaries:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax_idx, (model_name, data_source) in enumerate([
            ("Chameleon-7B", CHAMELEON),
            ("Janus-Pro-7B", {c: {t: summaries[c]["tasks"][t]["accuracy"]
                                  for t in TASKS if t in summaries[c]["tasks"]}
                              for c in ["baseline", "early"] if c in summaries})
        ]):
            ax = axes[ax_idx]
            tasks_plot = [t for t in TASKS if t in data_source.get("baseline", {})]
            x = np.arange(len(tasks_plot))
            w = 0.35
            base_vals = [data_source["baseline"][t] for t in tasks_plot]
            early_vals = [data_source.get("early", {}).get(t, 0) for t in tasks_plot]

            ax.bar(x - w/2, base_vals, w, label="Baseline", color="#3498db", alpha=0.8)
            ax.bar(x + w/2, early_vals, w, label="Early (L0-7)", color="#e74c3c", alpha=0.8)
            ax.set_xlabel("Task")
            ax.set_ylabel("Accuracy")
            ax.set_title(model_name, fontsize=14)
            short = {"navigate": "nav", "boolean_expressions": "bool",
                      "web_of_lies": "web", "variant_A": "var_A", "variant_C": "var_C"}
            ax.set_xticks(x)
            ax.set_xticklabels([short.get(t, t) for t in tasks_plot], fontsize=9)
            ax.legend()
            ax.set_ylim(0, 0.6)
            ax.grid(axis="y", alpha=0.3)

        plt.suptitle("Baseline vs Early Intervention: Chameleon vs Janus", fontsize=15)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "cross_model_comparison.png"), dpi=150)
        plt.close()
        print("\nSaved: cross_model_comparison.png")

    # Plot B: Drop comparison
    if "early" in summaries:
        fig, ax = plt.subplots(figsize=(10, 6))
        tasks_plot = [t for t in TASKS if t in CHAMELEON.get("early", {}) and
                      t in summaries["early"]["tasks"]]
        x = np.arange(len(tasks_plot))
        w = 0.35
        ch_drops = [CHAMELEON["baseline"][t] - CHAMELEON["early"][t] for t in tasks_plot]
        ja_drops = [summaries["baseline"]["tasks"][t]["accuracy"] -
                    summaries["early"]["tasks"][t]["accuracy"] for t in tasks_plot]

        ax.bar(x - w/2, ch_drops, w, label="Chameleon-7B", color="#e74c3c", alpha=0.8)
        ax.bar(x + w/2, ja_drops, w, label="Janus-Pro-7B", color="#9b59b6", alpha=0.8)
        ax.axhline(0, color="gray", linewidth=0.8)
        short = {"navigate": "nav", "boolean_expressions": "bool",
                  "web_of_lies": "web", "variant_A": "var_A", "variant_C": "var_C"}
        ax.set_xticks(x)
        ax.set_xticklabels([short.get(t, t) for t in tasks_plot])
        ax.set_ylabel("Accuracy Drop (baseline - early)")
        ax.set_title("Early Intervention Effect: Chameleon vs Janus", fontsize=14)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "drop_comparison.png"), dpi=150)
        plt.close()
        print("Saved: drop_comparison.png")

    # ─── 6. Save stats ──────────────────────────────────────────────────
    out = {
        "janus_results": {c: {t: summaries[c]["tasks"][t]["accuracy"]
                               for t in TASKS if t in summaries[c]["tasks"]}
                          for c in CONDITIONS if c in summaries},
        "chameleon_reference": CHAMELEON,
        "stat_tests": stat_results,
    }
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: analysis_stats.json")


if __name__ == "__main__":
    main()

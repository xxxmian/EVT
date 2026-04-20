#!/usr/bin/env python3
"""
Analyze Emu3 random direction control — FINAL block.

Compares the per-layer text↔visual DiffMean axis (v4 target, alpha=0.50, final L24-31)
against 20 random + 2 matched-control directions under identical alpha and layers.

Key metric: double dissociation score = Δ_navigate - Δ_boolean_expressions
  where Δ = baseline_acc - condition_acc (positive = performance drop).

Target (from v4, final @ alpha=0.50):
  navigate:  0.416 → 0.208 = +0.208
  bool_expr: 0.396 → 0.360 = +0.036
  DD score:  0.208 - 0.036 = +0.172
"""

import os
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS_DIR = "./pilot/emu3/random_control_final/results"
V4_DIR = "./pilot/emu3/results_v4"
V2_DIR = "./pilot/emu3/results_v2"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TASKS = ["navigate", "boolean_expressions"]


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_baseline():
    """Load baseline from v2."""
    s = load_json(os.path.join(V2_DIR, "baseline", "summary.json"))
    if s is None:
        return None
    return {t: s["tasks"][t]["accuracy"] for t in TASKS}


def load_target():
    """Load v4 final target (alpha=0.50)."""
    s = load_json(os.path.join(V4_DIR, "final_alpha_0.50", "summary.json"))
    if s is None:
        return None
    return {t: s["tasks"][t]["accuracy"] for t in TASKS}


def load_all_summaries():
    """Load summaries for all control directions."""
    summaries = {}
    if not os.path.isdir(RESULTS_DIR):
        return summaries
    for d in sorted(os.listdir(RESULTS_DIR)):
        summary_path = os.path.join(RESULTS_DIR, d, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summaries[d] = json.load(f)
    return summaries


def main():
    baseline = load_baseline()
    target = load_target()
    if not baseline or not target:
        print("Missing baseline or target. Run v2/v4 first.")
        return

    print(f"Baseline: {baseline}")
    print(f"Target (v4 final alpha=0.50): {target}")

    tv_nav_drop = baseline["navigate"] - target["navigate"]
    tv_bool_drop = baseline["boolean_expressions"] - target["boolean_expressions"]
    tv_dd = tv_nav_drop - tv_bool_drop
    print(f"Target nav_drop={tv_nav_drop:.4f}, bool_drop={tv_bool_drop:.4f}, DD={tv_dd:.4f}")

    print("\nLoading control summaries...")
    summaries = load_all_summaries()
    print(f"  Found {len(summaries)} directions")

    if not summaries:
        print("No control results. Run experiments first.")
        return

    # ─── Per-direction stats ──────────────────────────────────────────────────
    dir_data = []
    all_dd = []
    all_nav_drop = []
    all_bool_drop = []

    for dir_name in sorted(summaries.keys()):
        s = summaries[dir_name]
        nav_acc = s["tasks"]["navigate"]["accuracy"]
        bool_acc = s["tasks"]["boolean_expressions"]["accuracy"]
        nav_drop = baseline["navigate"] - nav_acc
        bool_drop = baseline["boolean_expressions"] - bool_acc
        dd = nav_drop - bool_drop
        dtype = "random" if dir_name.startswith("random") else "matched"
        dir_data.append({
            "name": dir_name, "type": dtype,
            "nav_acc": nav_acc, "bool_acc": bool_acc,
            "nav_drop": nav_drop, "bool_drop": bool_drop, "dd": dd,
        })
        all_dd.append(dd)
        all_nav_drop.append(nav_drop)
        all_bool_drop.append(bool_drop)

    # ─── CSV ──────────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "all_directions.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["direction", "type", "navigate", "bool_expr", "nav_drop", "bool_drop", "dd_score"])
        w.writerow(["baseline", "baseline", f"{baseline['navigate']:.4f}",
                    f"{baseline['boolean_expressions']:.4f}", "0.0000", "0.0000", "0.0000"])
        w.writerow(["TEXT_VISUAL_AXIS", "target", f"{target['navigate']:.4f}",
                    f"{target['boolean_expressions']:.4f}",
                    f"{tv_nav_drop:.4f}", f"{tv_bool_drop:.4f}", f"{tv_dd:.4f}"])
        for d in dir_data:
            w.writerow([d["name"], d["type"], f"{d['nav_acc']:.4f}",
                        f"{d['bool_acc']:.4f}", f"{d['nav_drop']:.4f}",
                        f"{d['bool_drop']:.4f}", f"{d['dd']:.4f}"])
    print(f"  CSV: {csv_path}")

    # ─── Empirical p-values ───────────────────────────────────────────────────
    n_ctrl = len(dir_data)
    n_ex_dd = sum(1 for x in all_dd if x >= tv_dd)
    n_ex_nav = sum(1 for x in all_nav_drop if x >= tv_nav_drop)
    p_dd = (n_ex_dd + 1) / (n_ctrl + 1)
    p_nav = (n_ex_nav + 1) / (n_ctrl + 1)

    print("\n" + "=" * 60)
    print("Statistical Analysis")
    print("=" * 60)
    print(f"\nDD Score (Δ_navigate - Δ_bool_expr):")
    print(f"  Target:   {tv_dd:.4f}")
    print(f"  Controls: mean={np.mean(all_dd):.4f}, std={np.std(all_dd):.4f}, "
          f"range=[{np.min(all_dd):.4f}, {np.max(all_dd):.4f}]")
    print(f"  Rank: {n_ex_dd}/{n_ctrl} controls >= target")
    print(f"  Empirical p = {p_dd:.4f}")

    print(f"\nNavigate Drop:")
    print(f"  Target:   {tv_nav_drop:.4f}")
    print(f"  Controls: mean={np.mean(all_nav_drop):.4f}, std={np.std(all_nav_drop):.4f}, "
          f"range=[{np.min(all_nav_drop):.4f}, {np.max(all_nav_drop):.4f}]")
    print(f"  Rank: {n_ex_nav}/{n_ctrl} controls >= target")
    print(f"  Empirical p = {p_nav:.4f}")

    # ─── Plot A: Navigate drop distribution ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    rand_nav = [d["nav_drop"] for d in dir_data if d["type"] == "random"]
    match_nav = [d["nav_drop"] for d in dir_data if d["type"] == "matched"]
    lo = min(all_nav_drop + [tv_nav_drop]) - 0.02
    hi = max(all_nav_drop + [tv_nav_drop]) + 0.02
    bins = np.linspace(lo, hi, 15)
    ax.hist(rand_nav, bins=bins, alpha=0.6, color="#3498db",
            label=f"Random (n={len(rand_nav)})", edgecolor="white")
    if match_nav:
        ax.hist(match_nav, bins=bins, alpha=0.6, color="#2ecc71",
                label=f"Matched (n={len(match_nav)})", edgecolor="white")
    ax.axvline(tv_nav_drop, color="#e74c3c", linewidth=2.5, linestyle="--",
               label=f"DiffMean axis ({tv_nav_drop:.3f})")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Navigate Accuracy Drop", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Emu3: Navigate Drop, DiffMean vs {n_ctrl} Controls "
                 f"(alpha=0.5, final L24-31)\nempirical p = {p_nav:.4f}", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "navigate_drop_distribution.png"), dpi=150)
    plt.close()

    # ─── Plot B: DD score distribution ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    rand_dd = [d["dd"] for d in dir_data if d["type"] == "random"]
    match_dd = [d["dd"] for d in dir_data if d["type"] == "matched"]
    lo = min(all_dd + [tv_dd]) - 0.02
    hi = max(all_dd + [tv_dd]) + 0.02
    bins = np.linspace(lo, hi, 15)
    ax.hist(rand_dd, bins=bins, alpha=0.6, color="#3498db",
            label=f"Random (n={len(rand_dd)})", edgecolor="white")
    if match_dd:
        ax.hist(match_dd, bins=bins, alpha=0.6, color="#2ecc71",
                label=f"Matched (n={len(match_dd)})", edgecolor="white")
    ax.axvline(tv_dd, color="#e74c3c", linewidth=2.5, linestyle="--",
               label=f"DiffMean axis ({tv_dd:.3f})")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("DD Score (Δ_navigate − Δ_bool_expr)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Emu3: DD Score, DiffMean vs {n_ctrl} Controls\n"
                 f"empirical p = {p_dd:.4f}", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_score_distribution.png"), dpi=150)
    plt.close()

    # ─── Plot C: nav_drop vs bool_drop scatter ───────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))
    for d in dir_data:
        color = "#3498db" if d["type"] == "random" else "#2ecc71"
        marker = "o" if d["type"] == "random" else "s"
        ax.scatter(d["nav_drop"], d["bool_drop"], c=color, marker=marker,
                   s=60, alpha=0.7, edgecolors="white", linewidth=0.5)
    ax.scatter(tv_nav_drop, tv_bool_drop, c="#e74c3c", marker="*",
               s=300, zorder=10, edgecolors="black", linewidth=1)
    ax.scatter(0, 0, c="gray", marker="+", s=100, zorder=5)
    # Diagonal (equal drops)
    lo_ax = min(all_nav_drop + all_bool_drop + [tv_nav_drop, tv_bool_drop, 0]) - 0.05
    hi_ax = max(all_nav_drop + all_bool_drop + [tv_nav_drop, tv_bool_drop, 0]) + 0.05
    ax.plot([lo_ax, hi_ax], [lo_ax, hi_ax], "k:", alpha=0.4, linewidth=1)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Navigate Drop", fontsize=12)
    ax.set_ylabel("Boolean Expressions Drop", fontsize=12)
    ax.set_title("Emu3: Nav vs Bool Drop by Direction", fontsize=13)
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db",
               markersize=8, label="Random"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ecc71",
               markersize=8, label="Matched"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#e74c3c",
               markersize=14, label="DiffMean"),
    ]
    ax.legend(handles=legend_elements, fontsize=10)
    ax.set_xlim(lo_ax, hi_ax)
    ax.set_ylim(lo_ax, hi_ax)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_scatter.png"), dpi=150)
    plt.close()

    # ─── Plot D: DD ranked bar chart ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    entries = list(dir_data) + [{"name": "DiffMean", "type": "target", "dd": tv_dd}]
    entries.sort(key=lambda x: x["dd"])
    names = [e["name"] for e in entries]
    values = [e["dd"] for e in entries]
    colors = ["#e74c3c" if e["type"] == "target" else
              ("#2ecc71" if e["type"] == "matched" else "#3498db") for e in entries]
    ax.bar(range(len(entries)), values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(names, rotation=75, fontsize=7, ha="right")
    ax.set_ylabel("DD Score (Δ_nav − Δ_bool)", fontsize=11)
    ax.set_title("Emu3: DD Scores Across All Directions (sorted)", fontsize=13)
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#3498db", label="Random"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#2ecc71", label="Matched"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#e74c3c", label="DiffMean"),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_scores_ranked.png"), dpi=150)
    plt.close()

    print("\n  Plots saved in figures/")

    # ─── Save stats + markdown report ─────────────────────────────────────────
    stats = {
        "target_diffmean_axis": {
            "navigate_acc": target["navigate"],
            "boolean_acc": target["boolean_expressions"],
            "navigate_drop": tv_nav_drop,
            "boolean_drop": tv_bool_drop,
            "dd_score": tv_dd,
        },
        "baseline": baseline,
        "alpha": 0.50,
        "target_layers": list(range(0, 8)),
        "n_controls": n_ctrl,
        "navigate_drop_stats": {
            "control_mean": float(np.mean(all_nav_drop)),
            "control_std": float(np.std(all_nav_drop)),
            "control_min": float(np.min(all_nav_drop)),
            "control_max": float(np.max(all_nav_drop)),
            "n_exceed": n_ex_nav,
            "empirical_p": p_nav,
        },
        "dd_score_stats": {
            "control_mean": float(np.mean(all_dd)),
            "control_std": float(np.std(all_dd)),
            "control_min": float(np.min(all_dd)),
            "control_max": float(np.max(all_dd)),
            "n_exceed": n_ex_dd,
            "empirical_p": p_dd,
        },
        "per_direction": {d["name"]: {
            "type": d["type"], "nav_drop": d["nav_drop"],
            "bool_drop": d["bool_drop"], "dd": d["dd"]} for d in dir_data},
    }
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats: analysis_stats.json")

    # Markdown report
    lines = []
    lines.append("# Emu3-Chat Random Direction Control 实验报告\n\n")
    lines.append("## 设计\n\n")
    lines.append(f"- Target: per-layer text↔visual DiffMean axis (v4 final, alpha=0.50, L24-31)\n")
    lines.append(f"- Controls: 20 per-layer random unit-vector sets + 2 matched (text embedding split)\n")
    lines.append(f"- 所有方向均以 alpha=0.50 在 L24-31 上做部分移除\n")
    lines.append(f"- 任务: navigate + boolean_expressions，250 examples each\n\n")

    lines.append("## Baseline 与 Target\n\n")
    lines.append(f"| | navigate | bool_expr |\n|---|---|---|\n")
    lines.append(f"| baseline | {baseline['navigate']:.3f} | {baseline['boolean_expressions']:.3f} |\n")
    lines.append(f"| DiffMean (target) | {target['navigate']:.3f} | {target['boolean_expressions']:.3f} |\n")
    lines.append(f"| Δ (drop) | {tv_nav_drop:.3f} | {tv_bool_drop:.3f} |\n\n")
    lines.append(f"**Target DD score**: {tv_dd:.4f}\n\n")

    lines.append("## 统计结果\n\n")
    lines.append(f"| | Target | Control mean | Control std | Control range | Rank | Empirical p |\n")
    lines.append(f"|---|---|---|---|---|---|---|\n")
    lines.append(f"| Navigate drop | {tv_nav_drop:.4f} | {np.mean(all_nav_drop):.4f} | "
                 f"{np.std(all_nav_drop):.4f} | [{np.min(all_nav_drop):.4f}, "
                 f"{np.max(all_nav_drop):.4f}] | {n_ex_nav}/{n_ctrl} | {p_nav:.4f} |\n")
    lines.append(f"| DD score | {tv_dd:.4f} | {np.mean(all_dd):.4f} | "
                 f"{np.std(all_dd):.4f} | [{np.min(all_dd):.4f}, "
                 f"{np.max(all_dd):.4f}] | {n_ex_dd}/{n_ctrl} | {p_dd:.4f} |\n\n")

    lines.append("## 逐方向数据\n\n")
    lines.append("| Direction | type | navigate | bool_expr | nav drop | bool drop | DD |\n")
    lines.append("|---|---|---|---|---|---|---|\n")
    lines.append(f"| **DiffMean** | **target** | **{target['navigate']:.3f}** | "
                 f"**{target['boolean_expressions']:.3f}** | **{tv_nav_drop:.3f}** | "
                 f"**{tv_bool_drop:.3f}** | **{tv_dd:.3f}** |\n")
    for d in sorted(dir_data, key=lambda x: x["dd"], reverse=True):
        lines.append(f"| {d['name']} | {d['type']} | {d['nav_acc']:.3f} | "
                     f"{d['bool_acc']:.3f} | {d['nav_drop']:.3f} | "
                     f"{d['bool_drop']:.3f} | {d['dd']:.3f} |\n")
    lines.append("\n")

    lines.append("![Navigate Drop Distribution](figures/navigate_drop_distribution.png)\n\n")
    lines.append("![DD Score Distribution](figures/dd_score_distribution.png)\n\n")
    lines.append("![Nav vs Bool Scatter](figures/nav_vs_bool_scatter.png)\n\n")
    lines.append("![DD Scores Ranked](figures/dd_scores_ranked.png)\n")

    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("".join(lines))
    print(f"  Report: RESULTS.md")

    # ─── Terminal summary ────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("Summary")
    print("=" * 68)
    print(f"{'Direction':<16} {'navigate':>10} {'bool_expr':>10} {'nav_drop':>10} {'bool_drop':>10} {'DD':>10}")
    print("-" * 68)
    print(f"{'baseline':<16} {baseline['navigate']:>10.3f} {baseline['boolean_expressions']:>10.3f} "
          f"{'0.000':>10} {'0.000':>10} {'0.000':>10}")
    print(f"{'DiffMean (target)':<16} {target['navigate']:>10.3f} {target['boolean_expressions']:>10.3f} "
          f"{tv_nav_drop:>10.3f} {tv_bool_drop:>10.3f} {tv_dd:>10.3f}")
    for d in sorted(dir_data, key=lambda x: x["dd"], reverse=True):
        print(f"{d['name']:<16} {d['nav_acc']:>10.3f} {d['bool_acc']:>10.3f} "
              f"{d['nav_drop']:>10.3f} {d['bool_drop']:>10.3f} {d['dd']:>10.3f}")
    print("=" * 68)
    print(f"\nNav drop   empirical p = {p_nav:.4f}")
    print(f"DD score   empirical p = {p_dd:.4f}")


if __name__ == "__main__":
    main()

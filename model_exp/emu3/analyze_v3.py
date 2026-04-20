#!/usr/bin/env python3
"""
Analyze v3 dose-response experiment results.
Generates alpha sweep curves, identifies the dissociation window,
and produces RESULTS_v3.md.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR_V3 = "./pilot/emu3/results_v3"
RESULTS_DIR_V2 = "./pilot/emu3/results_v2"
FIG_DIR = os.path.join(RESULTS_DIR_V3, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TASKS = ["navigate", "boolean_expressions"]
TASK_GROUP = {"navigate": "spatial", "boolean_expressions": "control"}


def load_v3_results():
    """Load all alpha conditions from v3."""
    results = {}
    if not os.path.isdir(RESULTS_DIR_V3):
        return results
    for dirname in sorted(os.listdir(RESULTS_DIR_V3)):
        if dirname.startswith("alpha_"):
            summary_path = os.path.join(RESULTS_DIR_V3, dirname, "summary.json")
            if os.path.exists(summary_path):
                with open(summary_path) as f:
                    data = json.load(f)
                alpha = data["alpha"]
                results[alpha] = data
    return results


def load_v2_baseline():
    """Load baseline from v2 results."""
    path = os.path.join(RESULTS_DIR_V2, "baseline", "summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def plot_dose_response(results, baseline):
    """Main dose-response curve: accuracy vs alpha for both tasks."""
    alphas = sorted(results.keys())

    nav_accs = [results[a]["tasks"]["navigate"]["accuracy"] for a in alphas]
    bool_accs = [results[a]["tasks"]["boolean_expressions"]["accuracy"] for a in alphas]

    # Include baseline at alpha=0
    if baseline:
        alphas_plot = [0.0] + alphas
        nav_plot = [baseline["tasks"]["navigate"]["accuracy"]] + nav_accs
        bool_plot = [baseline["tasks"]["boolean_expressions"]["accuracy"]] + bool_accs
    else:
        alphas_plot = alphas
        nav_plot = nav_accs
        bool_plot = bool_accs

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(alphas_plot, nav_plot, "o-", color="#e74c3c", linewidth=2.5,
            markersize=8, label="navigate (spatial)", zorder=5)
    ax.plot(alphas_plot, bool_plot, "s-", color="#3498db", linewidth=2.5,
            markersize=8, label="boolean_expressions (control)", zorder=5)

    # Shade the dissociation region (where gap is largest)
    ax.fill_between(alphas_plot,
                     [min(n, b) for n, b in zip(nav_plot, bool_plot)],
                     [max(n, b) for n, b in zip(nav_plot, bool_plot)],
                     alpha=0.15, color="gray", label="gap")

    ax.set_xlabel("Alpha (fraction of axis projection removed)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Emu3-Chat v3: Dose-Response Curve (Early L0-7)", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, max(max(nav_plot), max(bool_plot)) + 0.05)
    ax.set_xticks(alphas_plot)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_response.png"), dpi=150)
    plt.close()
    print("  dose_response.png")


def plot_accuracy_drop(results, baseline):
    """Accuracy drop (baseline - condition) vs alpha."""
    if not baseline:
        return
    alphas = sorted(results.keys())

    nav_base = baseline["tasks"]["navigate"]["accuracy"]
    bool_base = baseline["tasks"]["boolean_expressions"]["accuracy"]

    nav_drops = [nav_base - results[a]["tasks"]["navigate"]["accuracy"] for a in alphas]
    bool_drops = [bool_base - results[a]["tasks"]["boolean_expressions"]["accuracy"] for a in alphas]
    diff = [n - b for n, b in zip(nav_drops, bool_drops)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})

    # Top: individual drops
    ax1.plot(alphas, nav_drops, "o-", color="#e74c3c", linewidth=2.5,
             markersize=8, label="navigate drop (spatial)")
    ax1.plot(alphas, bool_drops, "s-", color="#3498db", linewidth=2.5,
             markersize=8, label="boolean_expr drop (control)")
    ax1.axhline(y=0, color="black", linewidth=0.8)
    ax1.set_ylabel("Accuracy Drop (baseline - condition)", fontsize=11)
    ax1.set_title("Emu3-Chat v3: Accuracy Drop vs Alpha (Early L0-7)", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # Bottom: selectivity (spatial_drop - control_drop)
    colors = ["#2ecc71" if d > 0 else "#e67e22" for d in diff]
    ax2.bar(alphas, diff, width=0.08, color=colors, edgecolor="white", linewidth=0.5)
    ax2.axhline(y=0, color="black", linewidth=0.8)
    ax2.set_xlabel("Alpha", fontsize=11)
    ax2.set_ylabel("Selectivity\n(spatial_drop − control_drop)", fontsize=10)
    ax2.set_xticks(alphas)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_drop_v3.png"), dpi=150)
    plt.close()
    print("  accuracy_drop_v3.png")


def run_stat_tests(results, baseline):
    """Per-alpha statistical tests for spatial vs control selectivity."""
    if not baseline:
        return {}
    stat_results = {}
    nav_base_n = baseline["tasks"]["navigate"]["n_examples"]
    nav_base_c = baseline["tasks"]["navigate"]["n_correct"]
    bool_base_n = baseline["tasks"]["boolean_expressions"]["n_examples"]
    bool_base_c = baseline["tasks"]["boolean_expressions"]["n_correct"]

    for alpha in sorted(results.keys()):
        r = results[alpha]
        nav_cond_c = r["tasks"]["navigate"]["n_correct"]
        bool_cond_c = r["tasks"]["boolean_expressions"]["n_correct"]

        nav_drop = (nav_base_c - nav_cond_c) / nav_base_n
        bool_drop = (bool_base_c - bool_cond_c) / bool_base_n
        diff = nav_drop - bool_drop

        # Z-test for difference in proportions
        total_drop = (nav_base_c - nav_cond_c) + (bool_base_c - bool_cond_c)
        total_n = nav_base_n + bool_base_n
        p_pool = total_drop / total_n if total_n > 0 else 0

        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/nav_base_n + 1/bool_base_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0.0

        p_val = 1 - stats.norm.cdf(z)

        # Also compute Fisher exact test on 2x2 table:
        # navigate: correct_cond vs incorrect_cond
        # bool_expr: correct_cond vs incorrect_cond
        table = [
            [nav_cond_c, nav_base_n - nav_cond_c],
            [bool_cond_c, bool_base_n - bool_cond_c],
        ]
        _, fisher_p = stats.fisher_exact(table, alternative="less")

        stat_results[alpha] = {
            "navigate_acc": r["tasks"]["navigate"]["accuracy"],
            "bool_expr_acc": r["tasks"]["boolean_expressions"]["accuracy"],
            "navigate_drop": round(nav_drop, 4),
            "bool_expr_drop": round(bool_drop, 4),
            "diff": round(diff, 4),
            "z_stat": round(z, 3),
            "p_z_one_sided": round(p_val, 4),
            "p_fisher": round(fisher_p, 4),
            "navigate_correct": nav_cond_c,
            "bool_expr_correct": bool_cond_c,
        }

    return stat_results


def generate_report(results, stat_results, baseline):
    """Generate RESULTS_v3.md."""
    alphas = sorted(results.keys())

    lines = []
    lines.append("# Emu3-Chat v3: Dose-Response (Alpha Sweep) 实验报告\n\n")

    lines.append("## 实验设计\n\n")
    lines.append("- **条件**: early (L0-7)，per-layer DiffMean axes\n")
    lines.append("- **干预方式**: `h_modified = h - alpha * projection * axis`\n")
    lines.append("- **Alpha 范围**: " + ", ".join(f"{a:.2f}" for a in alphas) + "\n")
    lines.append("- **任务**: navigate (spatial), boolean_expressions (control)\n")
    lines.append("- **每条件样本数**: 250\n\n")

    # Baseline
    if baseline:
        nav_base = baseline["tasks"]["navigate"]["accuracy"]
        bool_base = baseline["tasks"]["boolean_expressions"]["accuracy"]
        lines.append(f"**Baseline**: navigate = {nav_base:.3f}, boolean_expressions = {bool_base:.3f}\n\n")

    # Accuracy table
    lines.append("## Accuracy 总表\n\n")
    lines.append("| Alpha | navigate | bool_expr | nav Δ | bool Δ | selectivity |\n")
    lines.append("|-------|----------|-----------|-------|--------|-------------|\n")

    if baseline:
        lines.append(f"| 0.00 (baseline) | {nav_base:.3f} | {bool_base:.3f} | — | — | — |\n")

    for alpha in alphas:
        r = results[alpha]
        nav_acc = r["tasks"]["navigate"]["accuracy"]
        bool_acc = r["tasks"]["boolean_expressions"]["accuracy"]
        if baseline:
            nav_d = nav_acc - nav_base
            bool_d = bool_acc - bool_base
            sel = (nav_base - nav_acc) - (bool_base - bool_acc)
            lines.append(f"| {alpha:.2f} | {nav_acc:.3f} | {bool_acc:.3f} | "
                         f"{nav_d:+.3f} | {bool_d:+.3f} | {sel:+.3f} |\n")
        else:
            lines.append(f"| {alpha:.2f} | {nav_acc:.3f} | {bool_acc:.3f} | — | — | — |\n")

    lines.append("\n")

    # Statistical tests
    lines.append("## 统计检验\n\n")
    lines.append("H₁: spatial drop > control drop (navigate 比 boolean_expressions 受损更严重)\n\n")
    lines.append("| Alpha | nav drop | bool drop | diff (S−C) | z | p (Z) | p (Fisher) | sig |\n")
    lines.append("|-------|----------|-----------|------------|---|-------|------------|-----|\n")
    for alpha in alphas:
        sr = stat_results[alpha]
        sig = ""
        if sr["p_z_one_sided"] < 0.01:
            sig = "***"
        elif sr["p_z_one_sided"] < 0.05:
            sig = "**"
        elif sr["p_z_one_sided"] < 0.10:
            sig = "*"
        lines.append(f"| {alpha:.2f} | {sr['navigate_drop']:.4f} | {sr['bool_expr_drop']:.4f} | "
                     f"{sr['diff']:+.4f} | {sr['z_stat']:.3f} | {sr['p_z_one_sided']:.4f} | "
                     f"{sr['p_fisher']:.4f} | {sig} |\n")

    lines.append("\n")

    # Interpretation
    lines.append("## 解读\n\n")

    # Find best selectivity
    best_alpha = max(stat_results.keys(), key=lambda a: stat_results[a]["diff"])
    best = stat_results[best_alpha]
    lines.append(f"- **最大选择性** 出现在 alpha = {best_alpha:.2f}，"
                 f"selectivity = {best['diff']:+.4f} "
                 f"(navigate drop {best['navigate_drop']:.4f} vs bool_expr drop {best['bool_expr_drop']:.4f})\n")

    # Find alpha where navigate starts dropping significantly
    sig_alphas = [a for a in alphas if stat_results[a]["p_z_one_sided"] < 0.05]
    if sig_alphas:
        lines.append(f"- **统计显著的选择性** (p<0.05): alpha = " +
                     ", ".join(f"{a:.2f}" for a in sig_alphas) + "\n")
    else:
        lines.append("- 没有任何 alpha 达到统计显著的选择性 (p<0.05)\n")

    lines.append("\n![Dose Response](figures/dose_response.png)\n")
    lines.append("\n![Accuracy Drop](figures/accuracy_drop_v3.png)\n")

    report = "".join(lines)
    report_path = os.path.join(RESULTS_DIR_V3, "RESULTS_v3.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to {report_path}")


def main():
    print("Loading v3 results...")
    results = load_v3_results()
    print(f"  Found alpha values: {sorted(results.keys())}")

    if not results:
        print("No v3 results found. Run experiments first.")
        return

    print("Loading v2 baseline...")
    baseline = load_v2_baseline()
    if baseline:
        print(f"  navigate baseline: {baseline['tasks']['navigate']['accuracy']:.3f}")
        print(f"  bool_expr baseline: {baseline['tasks']['boolean_expressions']['accuracy']:.3f}")
    else:
        print("  No v2 baseline found.")

    print("\nGenerating plots...")
    plot_dose_response(results, baseline)
    plot_accuracy_drop(results, baseline)

    print("\nRunning statistical tests...")
    stat_results = run_stat_tests(results, baseline)
    for alpha in sorted(stat_results.keys()):
        sr = stat_results[alpha]
        sig = "**" if sr["p_z_one_sided"] < 0.05 else ""
        print(f"  alpha={alpha:.2f}: nav_drop={sr['navigate_drop']:.4f}, "
              f"bool_drop={sr['bool_expr_drop']:.4f}, "
              f"diff={sr['diff']:+.4f}, z={sr['z_stat']:.3f}, "
              f"p={sr['p_z_one_sided']:.4f} {sig}")

    # Save stats
    with open(os.path.join(RESULTS_DIR_V3, "analysis_stats_v3.json"), "w") as f:
        json.dump({"stat_tests": stat_results}, f, indent=2)

    print("\nGenerating report...")
    generate_report(results, stat_results, baseline)

    print("\nDone!")


if __name__ == "__main__":
    main()

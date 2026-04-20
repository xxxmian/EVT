#!/usr/bin/env python3
"""
Analyze v2 experiment results (per-layer DiffMean axes).
Generates comparison plots, statistical tests, and RESULTS_v2.md.
Also compares with v1 results to show improvement.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR_V2 = "./pilot/emu3/results_v2"
RESULTS_DIR_V1 = "./pilot/emu3/results"
FIG_DIR = os.path.join(RESULTS_DIR_V2, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CONDITIONS = ["baseline", "early", "mid", "late", "final", "all", "single_28", "single_31"]
CONDITION_LABELS = {
    "baseline": "Baseline",
    "early": "Early\n(L0-7)",
    "mid": "Mid\n(L8-15)",
    "late": "Late\n(L16-23)",
    "final": "Final\n(L24-31)",
    "all": "All\n(L0-31)",
    "single_28": "L28\nonly",
    "single_31": "L31\nonly",
}

TASKS = ["navigate", "geometric_shapes", "tracking_shuffled_objects_three_objects",
         "boolean_expressions", "multistep_arithmetic_two"]
TASK_SHORT = {
    "navigate": "navigate",
    "geometric_shapes": "geo_shapes",
    "tracking_shuffled_objects_three_objects": "tracking",
    "boolean_expressions": "bool_expr",
    "multistep_arithmetic_two": "arith",
}
TASK_GROUP = {
    "navigate": "spatial",
    "geometric_shapes": "spatial",
    "tracking_shuffled_objects_three_objects": "grayzone",
    "boolean_expressions": "control",
    "multistep_arithmetic_two": "control",
}
SPATIAL_TASKS = ["navigate", "geometric_shapes"]
CONTROL_TASKS = ["boolean_expressions", "multistep_arithmetic_two"]


def load_summaries(results_dir):
    summaries = {}
    for cond in CONDITIONS:
        path = os.path.join(results_dir, cond, "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                summaries[cond] = json.load(f)
    return summaries


def plot_accuracy_comparison(summaries):
    fig, ax = plt.subplots(figsize=(14, 6))
    conds = [c for c in CONDITIONS if c in summaries]
    n_conds = len(conds)
    n_tasks = len(TASKS)
    x = np.arange(n_tasks)
    width = 0.8 / n_conds
    colors = plt.cm.Set2(np.linspace(0, 1, n_conds))

    for i, cond in enumerate(conds):
        accs = [summaries[cond]["tasks"].get(t, {}).get("accuracy", 0) for t in TASKS]
        offset = (i - n_conds / 2 + 0.5) * width
        ax.bar(x + offset, accs, width, label=CONDITION_LABELS.get(cond, cond),
               color=colors[i], edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy")
    ax.set_title("Emu3-Chat v2 (per-layer DiffMean): Accuracy by Task and Condition")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_SHORT[t] for t in TASKS])
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_comparison_v2.png"), dpi=150)
    plt.close()


def plot_accuracy_drop(summaries):
    if "baseline" not in summaries:
        return
    baseline = summaries["baseline"]
    fig, ax = plt.subplots(figsize=(12, 5))

    conds = [c for c in CONDITIONS if c in summaries and c != "baseline"]
    n_conds = len(conds)
    n_tasks = len(TASKS)
    x = np.arange(n_tasks)
    width = 0.8 / n_conds
    colors = plt.cm.tab10(np.linspace(0, 1, n_conds))

    for i, cond in enumerate(conds):
        drops = []
        for t in TASKS:
            base_acc = baseline["tasks"].get(t, {}).get("accuracy", 0)
            cond_acc = summaries[cond]["tasks"].get(t, {}).get("accuracy", 0)
            drops.append(cond_acc - base_acc)
        offset = (i - n_conds / 2 + 0.5) * width
        ax.bar(x + offset, drops, width, label=CONDITION_LABELS.get(cond, cond),
               color=colors[i], edgecolor="white", linewidth=0.5)

    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy Change (vs Baseline)")
    ax.set_title("Emu3-Chat v2: Accuracy Change by Condition")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_SHORT[t] for t in TASKS])
    ax.legend(fontsize=7, ncol=4, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_drop_v2.png"), dpi=150)
    plt.close()


def plot_group_drop(summaries):
    if "baseline" not in summaries:
        return
    baseline = summaries["baseline"]

    conds = [c for c in CONDITIONS if c in summaries and c != "baseline"]
    spatial_drops = []
    control_drops = []
    labels = []

    for cond in conds:
        s_base_correct = sum(baseline["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)
        s_base_total = sum(baseline["tasks"][t]["n_examples"] for t in SPATIAL_TASKS)
        s_cond_correct = sum(summaries[cond]["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)

        c_base_correct = sum(baseline["tasks"][t]["n_correct"] for t in CONTROL_TASKS)
        c_base_total = sum(baseline["tasks"][t]["n_examples"] for t in CONTROL_TASKS)
        c_cond_correct = sum(summaries[cond]["tasks"][t]["n_correct"] for t in CONTROL_TASKS)

        s_drop = (s_base_correct - s_cond_correct) / s_base_total
        c_drop = (c_base_correct - c_cond_correct) / c_base_total

        spatial_drops.append(s_drop)
        control_drops.append(c_drop)
        labels.append(CONDITION_LABELS.get(cond, cond))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(conds))
    width = 0.35
    ax.bar(x - width/2, spatial_drops, width, label="Spatial", color="#e74c3c", alpha=0.8)
    ax.bar(x + width/2, control_drops, width, label="Control", color="#3498db", alpha=0.8)
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Drop Rate (pooled)")
    ax.set_title("Emu3-Chat v2: Spatial vs Control Group Accuracy Drop Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "group_drop_v2.png"), dpi=150)
    plt.close()


def plot_v1_v2_comparison(summaries_v2, summaries_v1):
    """Compare v1 (embedding axis) vs v2 (per-layer DiffMean) for navigate and bool_expr."""
    if not summaries_v1 or "baseline" not in summaries_v1 or "baseline" not in summaries_v2:
        return

    ordered = ["early", "mid", "late", "final", "all"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, task in enumerate(["navigate", "boolean_expressions"]):
        ax = axes[ax_idx]
        base_v1 = summaries_v1["baseline"]["tasks"][task]["accuracy"]
        base_v2 = summaries_v2["baseline"]["tasks"][task]["accuracy"]

        for version, summaries, base, style in [
            ("v1 (embed axis)", summaries_v1, base_v1, "--"),
            ("v2 (DiffMean)", summaries_v2, base_v2, "-"),
        ]:
            available = [c for c in ordered if c in summaries]
            drops = [base - summaries[c]["tasks"][task]["accuracy"] for c in available]
            color = "#e74c3c" if TASK_GROUP[task] == "spatial" else "#3498db"
            ax.plot(range(len(available)), drops, linestyle=style,
                    marker="o", color=color, label=version, linewidth=2, markersize=8)

        ax.set_xlabel("Layer Range")
        ax.set_ylabel("Accuracy Drop (baseline - condition)")
        ax.set_title(f"{TASK_SHORT[task]} ({TASK_GROUP[task]})")
        ax.set_xticks(range(len(ordered)))
        ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in ordered], fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.axhline(y=0, color="black", linewidth=0.5)

    plt.suptitle("Emu3-Chat: v1 (embedding axis) vs v2 (per-layer DiffMean)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v1_v2_comparison.png"), dpi=150)
    plt.close()


def run_stat_tests(summaries):
    if "baseline" not in summaries:
        return {}
    baseline = summaries["baseline"]
    results = {}

    for cond in CONDITIONS:
        if cond == "baseline" or cond not in summaries:
            continue

        s_n = sum(baseline["tasks"][t]["n_examples"] for t in SPATIAL_TASKS)
        s_base = sum(baseline["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)
        s_cond = sum(summaries[cond]["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)
        s_drop = (s_base - s_cond) / s_n

        c_n = sum(baseline["tasks"][t]["n_examples"] for t in CONTROL_TASKS)
        c_base = sum(baseline["tasks"][t]["n_correct"] for t in CONTROL_TASKS)
        c_cond = sum(summaries[cond]["tasks"][t]["n_correct"] for t in CONTROL_TASKS)
        c_drop = (c_base - c_cond) / c_n

        diff = s_drop - c_drop

        p_pool = ((s_base - s_cond) + (c_base - c_cond)) / (s_n + c_n) if (s_n + c_n) > 0 else 0

        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/s_n + 1/c_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0.0

        p_val = 1 - stats.norm.cdf(z)

        results[cond] = {
            "spatial_drop_rate": round(s_drop, 4),
            "control_drop_rate": round(c_drop, 4),
            "diff": round(diff, 4),
            "z_stat": round(z, 4),
            "p_value_one_sided": round(p_val, 4),
            "spatial_n": s_n,
            "control_n": c_n,
            "spatial_correct_base": s_base,
            "spatial_correct_cond": s_cond,
            "control_correct_base": c_base,
            "control_correct_cond": c_cond,
        }

    return results


def generate_report(summaries_v2, stat_results, summaries_v1=None):
    if "baseline" not in summaries_v2:
        print("No baseline found.")
        return
    baseline = summaries_v2["baseline"]

    lines = []
    lines.append("# Emu3-Chat Hidden State Intervention v2 实验报告\n\n")
    lines.append("## 方法改进\n\n")
    lines.append("v1 使用从 embedding 矩阵计算的全局 centroid-difference axis（对所有层共用同一方向）。\n")
    lines.append("v2 改用 **per-layer DiffMean axes**：通过多模态推理收集每层 hidden states 中 text/visual 位置的均值差，")
    lines.append("为每层计算独立的干预方向。\n\n")

    # Accuracy table
    lines.append("## Accuracy 总表\n\n")
    avail_conds = [c for c in CONDITIONS if c in summaries_v2]
    header = "| Task | Group |"
    for c in avail_conds:
        header += f" {c} |"
    lines.append(header + "\n")
    sep = "|------|-------|"
    for c in avail_conds:
        sep += "------|"
    lines.append(sep + "\n")
    for t in TASKS:
        row = f"| {TASK_SHORT[t]} | {TASK_GROUP[t]} |"
        for c in avail_conds:
            acc = summaries_v2[c]["tasks"].get(t, {}).get("accuracy", 0)
            row += f" {acc:.3f} |"
        lines.append(row + "\n")
    lines.append("\n")

    # Stat tests
    lines.append("## 统计检验\n\n")
    lines.append("| 条件 | Spatial Drop | Control Drop | Diff | z | p (one-sided) |\n")
    lines.append("|------|-------------|-------------|------|---|---------------|\n")
    for cond, sr in stat_results.items():
        sig = " **" if sr["p_value_one_sided"] < 0.05 else ""
        lines.append(f"| {cond} | {sr['spatial_drop_rate']:.4f} | {sr['control_drop_rate']:.4f} | "
                      f"{sr['diff']:+.4f} | {sr['z_stat']:.3f} | {sr['p_value_one_sided']:.4f}{sig} |\n")
    lines.append("\n")

    # v1 vs v2 comparison
    if summaries_v1 and "baseline" in summaries_v1:
        lines.append("## v1 vs v2 对比\n\n")
        lines.append("| 条件 | Task | v1 Accuracy | v2 Accuracy | v1 Δ | v2 Δ |\n")
        lines.append("|------|------|-------------|-------------|------|------|\n")
        for cond in ["early", "all"]:
            if cond in summaries_v1 and cond in summaries_v2:
                for t in ["navigate", "boolean_expressions"]:
                    v1_base = summaries_v1["baseline"]["tasks"][t]["accuracy"]
                    v2_base = baseline["tasks"][t]["accuracy"]
                    v1_acc = summaries_v1[cond]["tasks"][t]["accuracy"]
                    v2_acc = summaries_v2[cond]["tasks"][t]["accuracy"]
                    v1_d = v1_acc - v1_base
                    v2_d = v2_acc - v2_base
                    lines.append(f"| {cond} | {TASK_SHORT[t]} | {v1_acc:.3f} | {v2_acc:.3f} | "
                                  f"{v1_d:+.3f} | {v2_d:+.3f} |\n")
        lines.append("\n")

    report = "".join(lines)
    report_path = os.path.join(RESULTS_DIR_V2, "RESULTS_v2.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")


def main():
    print("Loading v2 summaries...")
    summaries_v2 = load_summaries(RESULTS_DIR_V2)
    print(f"  Found conditions: {list(summaries_v2.keys())}")

    if not summaries_v2:
        print("No v2 results found. Run experiments first.")
        return

    print("Loading v1 summaries for comparison...")
    summaries_v1 = load_summaries(RESULTS_DIR_V1)
    print(f"  Found v1 conditions: {list(summaries_v1.keys())}")

    print("\nGenerating plots...")
    plot_accuracy_comparison(summaries_v2)
    print("  accuracy_comparison_v2.png")
    plot_accuracy_drop(summaries_v2)
    print("  accuracy_drop_v2.png")
    plot_group_drop(summaries_v2)
    print("  group_drop_v2.png")
    plot_v1_v2_comparison(summaries_v2, summaries_v1)
    print("  v1_v2_comparison.png")

    print("\nRunning statistical tests...")
    stat_results = run_stat_tests(summaries_v2)
    for cond, sr in stat_results.items():
        print(f"  {cond}: spatial_drop={sr['spatial_drop_rate']:.4f}, "
              f"control_drop={sr['control_drop_rate']:.4f}, "
              f"z={sr['z_stat']:.3f}, p={sr['p_value_one_sided']:.4f}")

    with open(os.path.join(RESULTS_DIR_V2, "analysis_stats_v2.json"), "w") as f:
        json.dump({"summaries": {k: v["tasks"] for k, v in summaries_v2.items()},
                    "stat_tests": stat_results}, f, indent=2)

    print("\nGenerating report...")
    generate_report(summaries_v2, stat_results, summaries_v1)

    print("\nDone!")


if __name__ == "__main__":
    main()

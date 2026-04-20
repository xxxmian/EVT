#!/usr/bin/env python3
"""
Analyze hidden state intervention results.
Generates comparison plots, statistical tests, and RESULTS.md.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR = "./pilot/hiddenstate_intervene/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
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


def load_summaries():
    summaries = {}
    for cond in CONDITIONS:
        path = os.path.join(RESULTS_DIR, cond, "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                summaries[cond] = json.load(f)
    return summaries


def plot_accuracy_comparison(summaries):
    """Bar chart comparing accuracy across conditions for each task."""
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
        bars = ax.bar(x + offset, accs, width, label=CONDITION_LABELS.get(cond, cond),
                      color=colors[i], edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Task and Intervention Condition")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_SHORT[t] for t in TASKS])
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.set_ylim(0, 0.55)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()


def plot_accuracy_drop(summaries):
    """Bar chart showing accuracy drop relative to baseline."""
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
    ax.set_title("Accuracy Change by Condition (negative = performance drop)")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_SHORT[t] for t in TASKS])
    ax.legend(fontsize=7, ncol=4, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_drop.png"), dpi=150)
    plt.close()


def plot_group_drop(summaries):
    """Compare spatial vs control group drop for each condition."""
    if "baseline" not in summaries:
        return
    baseline = summaries["baseline"]

    conds = [c for c in CONDITIONS if c in summaries and c != "baseline"]
    spatial_drops = []
    control_drops = []
    labels = []

    for cond in conds:
        # Compute group-level drop rates (pooled across tasks)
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
    ax.set_title("Spatial vs Control Group: Accuracy Drop Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "group_drop.png"), dpi=150)
    plt.close()


def plot_layer_profile(summaries):
    """Line plot showing how drop varies by layer range, for navigate and boolean_expressions."""
    if "baseline" not in summaries:
        return
    baseline = summaries["baseline"]

    # Ordered conditions for x-axis
    ordered = ["early", "mid", "late", "final"]
    available = [c for c in ordered if c in summaries]
    if len(available) < 2:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for task in ["navigate", "boolean_expressions"]:
        base_acc = baseline["tasks"][task]["accuracy"]
        drops = []
        for cond in available:
            cond_acc = summaries[cond]["tasks"][task]["accuracy"]
            drops.append(base_acc - cond_acc)
        color = "#e74c3c" if TASK_GROUP[task] == "spatial" else "#3498db"
        marker = "o" if TASK_GROUP[task] == "spatial" else "s"
        ax.plot(range(len(available)), drops, marker=marker, color=color,
                label=f"{TASK_SHORT[task]} ({TASK_GROUP[task]})", linewidth=2, markersize=8)

    ax.set_xlabel("Layer Range")
    ax.set_ylabel("Accuracy Drop (baseline - condition)")
    ax.set_title("Accuracy Drop Profile Across Layer Ranges")
    ax.set_xticks(range(len(available)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in available], fontsize=9)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "layer_profile.png"), dpi=150)
    plt.close()


def run_stat_tests(summaries):
    """Z-test for difference in proportions: spatial drop vs control drop."""
    if "baseline" not in summaries:
        return {}
    baseline = summaries["baseline"]
    results = {}

    for cond in CONDITIONS:
        if cond == "baseline" or cond not in summaries:
            continue

        # Spatial
        s_n = sum(baseline["tasks"][t]["n_examples"] for t in SPATIAL_TASKS)
        s_base = sum(baseline["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)
        s_cond = sum(summaries[cond]["tasks"][t]["n_correct"] for t in SPATIAL_TASKS)
        s_drop = (s_base - s_cond) / s_n

        # Control
        c_n = sum(baseline["tasks"][t]["n_examples"] for t in CONTROL_TASKS)
        c_base = sum(baseline["tasks"][t]["n_correct"] for t in CONTROL_TASKS)
        c_cond = sum(summaries[cond]["tasks"][t]["n_correct"] for t in CONTROL_TASKS)
        c_drop = (c_base - c_cond) / c_n

        diff = s_drop - c_drop

        # Pooled proportion for z-test
        p_s = s_drop
        p_c = c_drop
        p_pool = ((s_base - s_cond) + (c_base - c_cond)) / (s_n + c_n) if (s_n + c_n) > 0 else 0

        if p_pool > 0 and p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/s_n + 1/c_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0.0

        p_val = 1 - stats.norm.cdf(z)  # one-sided: spatial > control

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


def generate_report(summaries, stat_results):
    """Generate RESULTS.md."""
    if "baseline" not in summaries:
        print("No baseline found, cannot generate report.")
        return
    baseline = summaries["baseline"]

    lines = []
    lines.append("# Hidden State Intervention 实验报告\n")

    # 1. Background
    lines.append("## 1. 背景\n")
    lines.append("### 1.1 研究动机\n")
    lines.append("在前序 Pilot 实验中，我们发现 Chameleon-7B 的 hidden states 在 text↔visual axis（文字与图像 embedding 质心连线方向）上的投影存在 task 差异：spatial reasoning task 和 control task 在第 10 层之后开始分化，最后几层（25–32）差异最大。\n")
    lines.append("然而在 Causal Intervention 实验中，embedding 层面的干预（Zero、Shuffle）完全无效（因为 `tie_word_embeddings=false` 使 visual token embedding 成为死代码），Proj 干预虽有效果但不显著（p=0.194）且作用于所有 token，无法区分因果与附带效应。\n")
    lines.append("因此，本实验直接在 **hidden states 层面** 进行干预：在目标 transformer 层注册 forward hook，将 hidden states 沿 text↔visual axis 方向的分量移除，从而测试该方向是否承载了对 spatial reasoning 有选择性因果作用的信息。\n")

    # 2. Setup
    lines.append("## 2. 实验设置\n")
    lines.append("### 2.1 模型与数据\n")
    lines.append("- **模型**：Chameleon-7B（`facebook/chameleon-7b`），bf16 精度\n")
    lines.append("- **数据**：BIG-Bench-Hard 5 个 task，每个 250 examples，共 1250 条\n")
    lines.append("- **推理**：Zero-shot Chain-of-Thought，greedy decoding，max 128 tokens\n\n")

    lines.append("| 组别 | Task | 说明 |\n")
    lines.append("|------|------|------|\n")
    lines.append("| Spatial | `navigate` | 跟踪空间坐标后判断是否回到起点 |\n")
    lines.append("| Spatial | `geometric_shapes` | 识别 SVG path 描述的几何形状 |\n")
    lines.append("| Gray-zone | `tracking_shuffled_objects` | 追踪物体交换位置 |\n")
    lines.append("| Control | `boolean_expressions` | 多步布尔逻辑求值 |\n")
    lines.append("| Control | `multistep_arithmetic_two` | 多步整数运算 |\n\n")

    lines.append("### 2.2 干预方法\n")
    lines.append("**核心操作**：在指定 transformer 层注册 `forward_hook`，对每一步推理的 hidden states 执行投影移除：\n\n")
    lines.append("```python\n")
    lines.append("def remove_axis_component(module, input, output):\n")
    lines.append("    h = output[0]  # [batch, seq_len, 4096]\n")
    lines.append("    projection = (h * axis).sum(dim=-1, keepdim=True)\n")
    lines.append("    h_modified = h - projection * axis\n")
    lines.append("    return (h_modified,) + output[1:]\n")
    lines.append("```\n\n")

    lines.append("其中 `axis` 是从 embedding 矩阵计算的 text↔visual centroid 方向的单位向量。\n\n")

    lines.append("### 2.3 实验条件\n\n")
    lines.append("| 条件 | 干预层 | 设计意图 |\n")
    lines.append("|------|--------|----------|\n")
    lines.append("| baseline | 无 | 基线 |\n")
    lines.append("| early | L0–L7 | 早期层控制组，预期影响小 |\n")
    lines.append("| mid | L8–L15 | 过渡区域 |\n")
    lines.append("| late | L16–L23 | Pilot 中观察到分化开始的区域 |\n")
    lines.append("| final | L24–L31 | Pilot 中差异最大的区域 |\n")
    lines.append("| all | L0–L31 | 全层干预（最大破坏） |\n")
    lines.append("| single_28 | L28 | 单层精确干预 |\n")
    lines.append("| single_31 | L31 | 最后一层干预 |\n\n")
    lines.append("8 个条件在 8 张 GPU 上并行执行。\n\n")

    # 3. Results
    lines.append("## 3. 实验结果\n")
    lines.append("### 3.1 Accuracy 总表\n\n")

    # Build table
    avail_conds = [c for c in CONDITIONS if c in summaries]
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
            acc = summaries[c]["tasks"].get(t, {}).get("accuracy", 0)
            row += f" {acc:.3f} |"
        lines.append(row + "\n")
    lines.append("\n")
    lines.append("![Accuracy Comparison](figures/accuracy_comparison.png)\n\n")

    # Drop table
    lines.append("### 3.2 Accuracy 变化（vs Baseline）\n\n")
    header = "| Task | Group |"
    for c in avail_conds:
        if c == "baseline":
            continue
        header += f" {c} |"
    lines.append(header + "\n")
    sep = "|------|-------|"
    for c in avail_conds:
        if c == "baseline":
            continue
        sep += "------|"
    lines.append(sep + "\n")
    for t in TASKS:
        base_acc = baseline["tasks"].get(t, {}).get("accuracy", 0)
        row = f"| {TASK_SHORT[t]} | {TASK_GROUP[t]} |"
        for c in avail_conds:
            if c == "baseline":
                continue
            cond_acc = summaries[c]["tasks"].get(t, {}).get("accuracy", 0)
            delta = cond_acc - base_acc
            if abs(delta) < 0.0001:
                row += " 0 |"
            else:
                sign = "+" if delta > 0 else ""
                row += f" {sign}{delta:.3f} |"
        lines.append(row + "\n")
    lines.append("\n")
    lines.append("![Accuracy Drop](figures/accuracy_drop.png)\n\n")

    # Statistical tests
    lines.append("### 3.3 统计检验\n\n")
    lines.append("**H₀**: Δ_spatial = Δ_control（干预对两组影响相同）\n")
    lines.append("**H₁**: Δ_spatial > Δ_control（spatial 受损更严重）\n\n")

    lines.append("| 条件 | Spatial Drop | Control Drop | Diff | z | p (one-sided) |\n")
    lines.append("|------|-------------|-------------|------|---|---------------|\n")
    for cond, sr in stat_results.items():
        sig = " **" if sr["p_value_one_sided"] < 0.05 else ""
        lines.append(f"| {cond} | {sr['spatial_drop_rate']:.4f} | {sr['control_drop_rate']:.4f} | {sr['diff']:+.4f} | {sr['z_stat']:.3f} | {sr['p_value_one_sided']:.4f}{sig} |\n")
    lines.append("\n")
    lines.append("![Group Drop](figures/group_drop.png)\n\n")
    lines.append("![Layer Profile](figures/layer_profile.png)\n\n")

    # 4. Discussion — will be filled based on actual results
    lines.append("## 4. 讨论\n\n")

    # Check if any condition shows significant spatial-selective effect
    sig_conds = [c for c, sr in stat_results.items() if sr["p_value_one_sided"] < 0.05]
    any_drop = any(sr["spatial_drop_rate"] > 0.01 for sr in stat_results.values())

    if sig_conds:
        lines.append(f"以下条件显示出显著的 spatial-selective 效应：**{', '.join(sig_conds)}**（p < 0.05）。这为 text↔visual axis 承载 spatial reasoning 特有信息提供了因果证据。\n\n")
    elif any_drop:
        lines.append("虽然多个条件导致了准确率下降，但 spatial 和 control 组的下降幅度无显著差异，说明 text↔visual axis 在 hidden states 层面承载的可能是通用信息而非 spatial-specific 信号。\n\n")
    else:
        lines.append("干预对准确率影响极小，说明 text↔visual axis 方向在 hidden states 中不承载关键推理信息。\n\n")

    # Check layer profile pattern
    layer_conds = ["early", "mid", "late", "final"]
    avail_layer_conds = [c for c in layer_conds if c in stat_results]
    if len(avail_layer_conds) >= 2:
        drops_by_range = [(c, stat_results[c]["spatial_drop_rate"], stat_results[c]["control_drop_rate"]) for c in avail_layer_conds]
        lines.append("### 4.1 层级分布模式\n\n")
        for c, sd, cd in drops_by_range:
            lines.append(f"- **{c}**: spatial drop={sd:.4f}, control drop={cd:.4f}\n")
        lines.append("\n")

    # 5. Conclusion
    lines.append("## 5. 结论\n\n")
    if sig_conds:
        lines.append("本实验发现 hidden states 中 text↔visual axis 方向的分量对 spatial reasoning 具有选择性因果作用。")
    else:
        lines.append("本实验未发现 hidden states 中 text↔visual axis 方向对 spatial reasoning 的选择性因果作用。")
    lines.append("具体发现将根据实验结果补充。\n")

    report = "".join(lines)
    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write(report)
    print(f"Report saved to {os.path.join(RESULTS_DIR, 'RESULTS.md')}")


def main():
    print("Loading summaries...")
    summaries = load_summaries()
    print(f"  Found conditions: {list(summaries.keys())}")

    if not summaries:
        print("No results found. Run experiments first.")
        return

    print("\nGenerating plots...")
    plot_accuracy_comparison(summaries)
    print("  accuracy_comparison.png")

    plot_accuracy_drop(summaries)
    print("  accuracy_drop.png")

    plot_group_drop(summaries)
    print("  group_drop.png")

    plot_layer_profile(summaries)
    print("  layer_profile.png")

    print("\nRunning statistical tests...")
    stat_results = run_stat_tests(summaries)
    for cond, sr in stat_results.items():
        print(f"  {cond}: spatial_drop={sr['spatial_drop_rate']:.4f}, "
              f"control_drop={sr['control_drop_rate']:.4f}, "
              f"z={sr['z_stat']:.3f}, p={sr['p_value_one_sided']:.4f}")

    # Save stats
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump({"summaries": {k: v["tasks"] for k, v in summaries.items()},
                    "stat_tests": stat_results}, f, indent=2)

    print("\nGenerating report...")
    generate_report(summaries, stat_results)

    print("\nDone!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Analyze causal intervention results: compute accuracy drops, statistical tests, plots, RESULTS.md
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats
from itertools import combinations

RESULTS_DIR = "./pilot/causal_intervention/results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TASKS = {
    "spatial": ["navigate", "geometric_shapes"],
    "grayzone": ["tracking_shuffled_objects_three_objects"],
    "control": ["boolean_expressions", "multistep_arithmetic_two"],
}
ALL_TASKS = [t for group in ["spatial", "grayzone", "control"] for t in TASKS[group]]
TASK_GROUP = {}
for group, task_list in TASKS.items():
    for t in task_list:
        TASK_GROUP[t] = group

GROUP_COLORS = {"spatial": "#e74c3c", "grayzone": "#e67e22", "control": "#3498db"}
CONDITION_ORDER = ["original", "zero", "proj"]
# Also include shuffle seeds if present
CONDITION_LABELS = {
    "original": "Original",
    "zero": "Zero Visual Emb",
    "proj": "Remove Axis",
}


def load_all_summaries():
    """Load all condition summaries."""
    summaries = {}
    for cond_dir in sorted(os.listdir(RESULTS_DIR)):
        summary_path = os.path.join(RESULTS_DIR, cond_dir, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summaries[cond_dir] = json.load(f)
    return summaries


def compute_accuracy_per_example(cond_name):
    """Load per-example correctness for bootstrap/permutation tests."""
    cond_dir = os.path.join(RESULTS_DIR, cond_name)
    task_correct = {}
    for task_name in ALL_TASKS:
        path = os.path.join(cond_dir, f"{task_name}_results.json")
        if os.path.isfile(path):
            with open(path) as f:
                results = json.load(f)
            task_correct[task_name] = [r["correct"] for r in results]
    return task_correct


def permutation_test(spatial_drops, control_drops, n_perms=10000):
    """Permutation test for difference in mean accuracy drop."""
    observed_diff = np.mean(spatial_drops) - np.mean(control_drops)
    combined = np.concatenate([spatial_drops, control_drops])
    n_spatial = len(spatial_drops)
    count = 0
    rng = np.random.RandomState(42)
    for _ in range(n_perms):
        perm = rng.permutation(combined)
        perm_diff = np.mean(perm[:n_spatial]) - np.mean(perm[n_spatial:])
        if perm_diff >= observed_diff:
            count += 1
    return observed_diff, count / n_perms


def main():
    print("=" * 60)
    print("Analyzing Causal Intervention Results")
    print("=" * 60)

    summaries = load_all_summaries()
    if not summaries:
        print("No results found!")
        return

    print(f"\nFound conditions: {list(summaries.keys())}")

    # Identify shuffle conditions and average them
    shuffle_conds = [k for k in summaries if k.startswith("shuffle_")]
    non_shuffle_conds = [k for k in summaries if not k.startswith("shuffle_")]

    # Build accuracy table: condition -> task -> accuracy
    acc_table = {}
    for cond, s in summaries.items():
        acc_table[cond] = {task: s["tasks"][task]["accuracy"]
                           for task in ALL_TASKS if task in s["tasks"]}

    # Average shuffle conditions
    if shuffle_conds:
        shuffle_avg = {}
        for task in ALL_TASKS:
            vals = [acc_table[c][task] for c in shuffle_conds if task in acc_table[c]]
            if vals:
                shuffle_avg[task] = np.mean(vals)
        acc_table["shuffle_avg"] = shuffle_avg
        CONDITION_LABELS["shuffle_avg"] = "Shuffle Visual Emb (avg)"

    # Determine which conditions to plot
    plot_conds = []
    for c in ["original", "zero", "shuffle_avg", "proj"]:
        if c in acc_table:
            plot_conds.append(c)
    # Also add individual shuffle if no avg
    if "shuffle_avg" not in plot_conds:
        for c in shuffle_conds:
            plot_conds.append(c)
            CONDITION_LABELS[c] = f"Shuffle ({c})"

    if "original" not in acc_table:
        print("WARNING: 'original' condition not found, cannot compute drops!")
        baseline = plot_conds[0]
    else:
        baseline = "original"

    # ─── Plot 1: Accuracy by condition and task ─────────────────────────
    print("\n  Plotting accuracy comparison...")
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(ALL_TASKS))
    width = 0.8 / len(plot_conds)

    for i, cond in enumerate(plot_conds):
        accs = [acc_table[cond].get(t, 0) for t in ALL_TASKS]
        offset = (i - len(plot_conds) / 2 + 0.5) * width
        bars = ax.bar(x + offset, accs, width, label=CONDITION_LABELS.get(cond, cond),
                       alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", "\n") for t in ALL_TASKS], fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Condition and Task")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    # Add group background
    group_ranges = {"spatial": (0, 1), "grayzone": (2, 2), "control": (3, 4)}
    for group, (start, end) in group_ranges.items():
        ax.axvspan(start - 0.45, end + 0.45, alpha=0.05,
                    color=GROUP_COLORS[group])
        ax.text((start + end) / 2, 0.98, group, ha="center", fontsize=9,
                color=GROUP_COLORS[group], transform=ax.get_xaxis_transform())

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close(fig)

    # ─── Plot 2: Accuracy drop (relative to baseline) ──────────────────
    print("  Plotting accuracy drops...")
    intervention_conds = [c for c in plot_conds if c != baseline]

    if intervention_conds:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(ALL_TASKS))
        width = 0.8 / len(intervention_conds)

        for i, cond in enumerate(intervention_conds):
            drops = []
            for t in ALL_TASKS:
                base_acc = acc_table[baseline].get(t, 0)
                cond_acc = acc_table[cond].get(t, 0)
                if base_acc > 0:
                    drop = (base_acc - cond_acc) / base_acc
                else:
                    drop = 0
                drops.append(drop)

            offset = (i - len(intervention_conds) / 2 + 0.5) * width
            colors = [GROUP_COLORS[TASK_GROUP[t]] for t in ALL_TASKS]
            bars = ax.bar(x + offset, drops, width,
                          label=CONDITION_LABELS.get(cond, cond), alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("_", "\n") for t in ALL_TASKS], fontsize=8)
        ax.set_ylabel("Relative Accuracy Drop (higher = more damaged)")
        ax.set_title("Accuracy Drop by Intervention (relative to baseline)")
        ax.legend(fontsize=8)
        ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")

        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "accuracy_drop.png"), dpi=150)
        plt.close(fig)

    # ─── Plot 3: Grouped bar — spatial vs control drop (pooled absolute) ─
    print("  Plotting group-level drops...")
    if intervention_conds:
        fig, ax = plt.subplots(figsize=(10, 6))
        group_names = ["spatial", "grayzone", "control"]
        x = np.arange(len(group_names))
        width = 0.8 / len(intervention_conds)

        for i, cond in enumerate(intervention_conds):
            group_drops = []
            base_examples = compute_accuracy_per_example(baseline)
            cond_examples = compute_accuracy_per_example(cond)
            for group in group_names:
                task_list = TASKS[group]
                total_correct_base = 0
                total_correct_cond = 0
                total_n = 0
                for t in task_list:
                    if t in base_examples and t in cond_examples:
                        total_correct_base += sum(base_examples[t])
                        total_correct_cond += sum(cond_examples[t])
                        total_n += len(base_examples[t])
                if total_n > 0:
                    group_drops.append(
                        (total_correct_base - total_correct_cond) / total_n)
                else:
                    group_drops.append(0)

            offset = (i - len(intervention_conds) / 2 + 0.5) * width
            bars = ax.bar(x + offset, group_drops, width,
                          color=[GROUP_COLORS[g] for g in group_names],
                          label=CONDITION_LABELS.get(cond, cond), alpha=0.85,
                          edgecolor="black", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(group_names, fontsize=11)
        ax.set_ylabel("Accuracy Drop Rate (pooled)")
        ax.set_title("Spatial vs Control Group: Accuracy Drop Rate")
        ax.legend(fontsize=8)
        ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")

        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "group_drop.png"), dpi=150)
        plt.close(fig)

    # ─── Statistical tests ──────────────────────────────────────────────
    print("\n  Running statistical tests...")
    stat_results = {}

    for cond in intervention_conds:
        spatial_drops = []
        control_drops = []
        for t in ALL_TASKS:
            base_acc = acc_table[baseline].get(t, 0)
            cond_acc = acc_table[cond].get(t, 0)
            drop = base_acc - cond_acc  # absolute drop
            if TASK_GROUP[t] == "spatial":
                spatial_drops.append(drop)
            elif TASK_GROUP[t] == "control":
                control_drops.append(drop)

        # Per-example permutation test using Fisher's exact on pooled correct counts
        spatial_correct_base = 0
        spatial_correct_cond = 0
        spatial_n = 0
        control_correct_base = 0
        control_correct_cond = 0
        control_n = 0

        base_examples = compute_accuracy_per_example(baseline)
        cond_examples = compute_accuracy_per_example(cond)

        for t in ALL_TASKS:
            if t not in base_examples or t not in cond_examples:
                continue
            base_c = sum(base_examples[t])
            cond_c = sum(cond_examples[t])
            n = len(base_examples[t])

            if TASK_GROUP[t] == "spatial":
                spatial_correct_base += base_c
                spatial_correct_cond += cond_c
                spatial_n += n
            elif TASK_GROUP[t] == "control":
                control_correct_base += base_c
                control_correct_cond += cond_c
                control_n += n

        # Compute drop rates
        spatial_drop_rate = (spatial_correct_base - spatial_correct_cond) / max(spatial_n, 1)
        control_drop_rate = (control_correct_base - control_correct_cond) / max(control_n, 1)

        # McNemar-like comparison: difference in drop proportions
        # Use a z-test for difference in proportions
        p1 = spatial_drop_rate
        p2 = control_drop_rate
        n1 = spatial_n
        n2 = control_n
        if n1 > 0 and n2 > 0:
            p_pool = (spatial_correct_base - spatial_correct_cond +
                      control_correct_base - control_correct_cond) / (n1 + n2)
            if p_pool > 0 and p_pool < 1:
                se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
                z = (p1 - p2) / se if se > 0 else 0
                p_val = 1 - sp_stats.norm.cdf(z)  # one-sided: spatial > control
            else:
                z, p_val = 0, 1.0
        else:
            z, p_val = 0, 1.0

        stat_results[cond] = {
            "spatial_drop_rate": float(spatial_drop_rate),
            "control_drop_rate": float(control_drop_rate),
            "diff": float(spatial_drop_rate - control_drop_rate),
            "z_stat": float(z),
            "p_value_one_sided": float(p_val),
        }
        print(f"  {cond}: spatial_drop={spatial_drop_rate:.4f}, "
              f"control_drop={control_drop_rate:.4f}, "
              f"diff={spatial_drop_rate - control_drop_rate:.4f}, "
              f"z={z:.3f}, p={p_val:.4f}")

    # ─── Generate RESULTS.md ────────────────────────────────────────────
    print("\n  Generating RESULTS.md...")
    lines = []
    lines.append("# Causal Intervention Experiment — Results\n")

    lines.append("## Experiment Setup\n")
    lines.append("- **Model**: Chameleon-7B")
    lines.append("- **Visual tokens**: IDs 4–8191 (8188 IMG tokens)")
    lines.append("- **Tasks**: 5 BBH tasks (2 spatial, 1 gray-zone, 2 control), 250 examples each")
    lines.append("- **Inference**: Zero-shot CoT, greedy decoding, max 128 tokens\n")

    lines.append("### Intervention Conditions\n")
    lines.append("| Condition | Description |")
    lines.append("|-----------|-------------|")
    lines.append("| Original | No intervention (baseline) |")
    lines.append("| Zero | Zero out all visual token embeddings |")
    lines.append("| Shuffle | Randomly permute visual token embeddings |")
    lines.append("| Proj | Remove text↔visual axis from ALL embeddings |\n")

    lines.append("## Accuracy Table\n")
    header = "| Task | Group |"
    sep = "|------|-------|"
    for c in plot_conds:
        header += f" {CONDITION_LABELS.get(c, c)} |"
        sep += "------|"
    lines.append(header)
    lines.append(sep)
    for t in ALL_TASKS:
        row = f"| {t} | {TASK_GROUP[t]} |"
        for c in plot_conds:
            acc = acc_table[c].get(t, 0)
            row += f" {acc:.4f} |"
        lines.append(row)
    lines.append("")
    lines.append("![Accuracy](figures/accuracy_comparison.png)\n")

    lines.append("## Accuracy Drop (relative to baseline)\n")
    if intervention_conds:
        header = "| Task | Group |"
        sep = "|------|-------|"
        for c in intervention_conds:
            header += f" {CONDITION_LABELS.get(c, c)} |"
            sep += "------|"
        lines.append(header)
        lines.append(sep)
        for t in ALL_TASKS:
            row = f"| {t} | {TASK_GROUP[t]} |"
            for c in intervention_conds:
                base = acc_table[baseline].get(t, 0)
                cond_acc = acc_table[c].get(t, 0)
                drop = (base - cond_acc) / base if base > 0 else 0
                row += f" {drop:+.4f} |"
            lines.append(row)
        lines.append("")
        lines.append("![Drop](figures/accuracy_drop.png)\n")
        lines.append("![Group](figures/group_drop.png)\n")

    lines.append("## Statistical Tests\n")
    lines.append("H₀: Δ_spatial = Δ_control (intervention affects both groups equally)")
    lines.append("H₁: Δ_spatial > Δ_control (spatial tasks are more damaged)\n")

    if stat_results:
        lines.append("| Condition | Spatial Drop | Control Drop | Diff | z | p (one-sided) |")
        lines.append("|-----------|-------------|-------------|------|---|---------------|")
        for cond, sr in stat_results.items():
            lines.append(f"| {CONDITION_LABELS.get(cond, cond)} | "
                         f"{sr['spatial_drop_rate']:.4f} | "
                         f"{sr['control_drop_rate']:.4f} | "
                         f"{sr['diff']:+.4f} | "
                         f"{sr['z_stat']:.3f} | "
                         f"{sr['p_value_one_sided']:.4f} |")
        lines.append("")

    # Conclusion
    lines.append("## Conclusion\n")

    has_sig = any(sr["p_value_one_sided"] < 0.05 and sr["diff"] > 0
                  for sr in stat_results.values())
    has_reverse = any(sr["diff"] < 0 for sr in stat_results.values())

    if has_sig:
        lines.append("**Evidence supports causal dependence.**\n")
        lines.append("At least one intervention caused significantly greater accuracy loss ")
        lines.append("for spatial tasks than control tasks, suggesting that spatial reasoning ")
        lines.append("in Chameleon-7B causally depends on visual token representations.\n")
    elif has_reverse:
        lines.append("**Reverse pattern observed.**\n")
        lines.append("Control tasks were more affected than spatial tasks by visual embedding ")
        lines.append("interventions. This is unexpected and warrants further investigation. ")
        lines.append("It may indicate that the visual embedding space plays a more general role ")
        lines.append("in the model's computation than hypothesized.\n")
    else:
        lines.append("**No selective causal dependence found.**\n")
        lines.append("Visual embedding interventions affected spatial and control tasks similarly, ")
        lines.append("suggesting that the hidden state projection differences observed in the ")
        lines.append("pilot study are epiphenomenal rather than causally functional.\n")

    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("    Saved RESULTS.md")

    # Save all stats
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump({
            "accuracy_table": {c: acc_table[c] for c in plot_conds},
            "stat_tests": stat_results,
        }, f, indent=2)

    print("\nDone!")


if __name__ == "__main__":
    main()

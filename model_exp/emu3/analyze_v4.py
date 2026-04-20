#!/usr/bin/env python3
"""
Analyze v4: alpha × layer-block sweep (5 conditions × multiple alphas).

Pulls data from three sources for a complete 5×4 matrix:
  - early alphas (v3):      results_v3/alpha_{0.10, 0.30, 0.50}/summary.json
  - mid/late/final/all α<1: results_v4/{cond}_alpha_{0.10, 0.30, 0.50}/summary.json
  - all conditions α=1.00:  results_v2/{cond}/summary.json  (equivalent to full removal)

Outputs: dose-response curves per condition, heatmap of selectivity,
per-condition statistical tests, and RESULTS_v4.md report.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

ROOT = "./pilot/emu3"
RESULTS_V2 = os.path.join(ROOT, "results_v2")
RESULTS_V3 = os.path.join(ROOT, "results_v3")
RESULTS_V4 = os.path.join(ROOT, "results_v4")
FIG_DIR = os.path.join(RESULTS_V4, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CONDITIONS = ["early", "mid", "late", "final", "all"]
ALPHAS = [0.10, 0.30, 0.50, 1.00]

TASKS = ["navigate", "boolean_expressions"]


def load_json(p):
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def load_baseline():
    s = load_json(os.path.join(RESULTS_V2, "baseline", "summary.json"))
    if s is None:
        return None
    return {t: {"accuracy": s["tasks"][t]["accuracy"],
                "n_correct": s["tasks"][t]["n_correct"],
                "n_examples": s["tasks"][t]["n_examples"]} for t in TASKS}


def get_summary(condition, alpha):
    """Retrieve summary for (condition, alpha) from the appropriate source."""
    if alpha == 1.00:
        # Full removal — read from v2
        path = os.path.join(RESULTS_V2, condition, "summary.json")
        return load_json(path)
    if condition == "early":
        # Alpha < 1 for early — read from v3
        path = os.path.join(RESULTS_V3, f"alpha_{alpha:.2f}", "summary.json")
        return load_json(path)
    # Alpha < 1 for mid/late/final/all — read from v4
    path = os.path.join(RESULTS_V4, f"{condition}_alpha_{alpha:.2f}", "summary.json")
    return load_json(path)


def extract_metrics(summary, baseline):
    """Extract navigate/bool_expr accuracy, drops, and DD score."""
    if summary is None:
        return None
    nav_acc = summary["tasks"]["navigate"]["accuracy"]
    bool_acc = summary["tasks"]["boolean_expressions"]["accuracy"]
    nav_n = summary["tasks"]["navigate"]["n_examples"]
    bool_n = summary["tasks"]["boolean_expressions"]["n_examples"]
    nav_c = summary["tasks"]["navigate"]["n_correct"]
    bool_c = summary["tasks"]["boolean_expressions"]["n_correct"]

    nav_drop = baseline["navigate"]["accuracy"] - nav_acc
    bool_drop = baseline["boolean_expressions"]["accuracy"] - bool_acc
    dd = nav_drop - bool_drop

    # Z-test
    nav_base_c = baseline["navigate"]["n_correct"]
    bool_base_c = baseline["boolean_expressions"]["n_correct"]
    total_drop = (nav_base_c - nav_c) + (bool_base_c - bool_c)
    total_n = nav_n + bool_n
    p_pool = total_drop / total_n if total_n > 0 else 0
    if 0 < p_pool < 1:
        se = np.sqrt(p_pool * (1 - p_pool) * (1/nav_n + 1/bool_n))
        z = dd / se if se > 0 else 0
    else:
        z = 0.0
    p_val = 1 - stats.norm.cdf(z)

    return {
        "nav_acc": nav_acc, "bool_acc": bool_acc,
        "nav_drop": nav_drop, "bool_drop": bool_drop, "dd": dd,
        "z": z, "p": p_val,
        "nav_c": nav_c, "bool_c": bool_c, "nav_n": nav_n, "bool_n": bool_n,
    }


def main():
    baseline = load_baseline()
    if not baseline:
        print("No baseline.")
        return

    print(f"Baseline: navigate={baseline['navigate']['accuracy']:.3f}, "
          f"bool_expr={baseline['boolean_expressions']['accuracy']:.3f}")
    nav_base = baseline["navigate"]["accuracy"]
    bool_base = baseline["boolean_expressions"]["accuracy"]

    # Build 5×4 data matrix
    data = {}  # data[(condition, alpha)] = metrics dict
    missing = []
    for cond in CONDITIONS:
        for alpha in ALPHAS:
            s = get_summary(cond, alpha)
            m = extract_metrics(s, baseline) if s else None
            data[(cond, alpha)] = m
            if m is None:
                missing.append((cond, alpha))

    if missing:
        print(f"\nMissing data points: {missing}")
        print("Continuing with available data.")

    # ─── Print table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print(f"5 conditions × 4 alphas matrix (baseline: nav={nav_base:.3f}, bool={bool_base:.3f})")
    print("=" * 90)
    print(f"{'Condition':<8} {'Alpha':>6} {'nav_acc':>9} {'bool_acc':>9} "
          f"{'nav_drop':>9} {'bool_drop':>9} {'DD':>9} {'z':>8} {'p':>10}")
    print("-" * 90)
    for cond in CONDITIONS:
        for alpha in ALPHAS:
            m = data[(cond, alpha)]
            if m is None:
                print(f"{cond:<8} {alpha:>6.2f}  (missing)")
                continue
            sig = ""
            if m["p"] < 0.001:
                sig = " ***"
            elif m["p"] < 0.01:
                sig = " **"
            elif m["p"] < 0.05:
                sig = " *"
            print(f"{cond:<8} {alpha:>6.2f} {m['nav_acc']:>9.3f} {m['bool_acc']:>9.3f} "
                  f"{m['nav_drop']:>+9.3f} {m['bool_drop']:>+9.3f} {m['dd']:>+9.3f} "
                  f"{m['z']:>8.3f} {m['p']:>10.4f}{sig}")
        print()

    # ─── Find best selectivity per condition ──────────────────────────────────
    print("Best alpha per condition (by DD score):")
    best_per_cond = {}
    for cond in CONDITIONS:
        candidates = [(alpha, data[(cond, alpha)]) for alpha in ALPHAS if data[(cond, alpha)]]
        if candidates:
            best_alpha, best_m = max(candidates, key=lambda x: x[1]["dd"])
            best_per_cond[cond] = (best_alpha, best_m)
            print(f"  {cond:<8} alpha={best_alpha:.2f}  DD={best_m['dd']:+.4f}  "
                  f"p={best_m['p']:.4f}")

    # ─── Plot A: 5 dose-response curves (one per condition) ──────────────────
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        alphas_valid = [a for a in ALPHAS if data[(cond, a)] is not None]
        if not alphas_valid:
            ax.set_title(f"{cond} (no data)")
            continue
        nav_accs = [data[(cond, a)]["nav_acc"] for a in alphas_valid]
        bool_accs = [data[(cond, a)]["bool_acc"] for a in alphas_valid]

        # Prepend baseline (alpha=0)
        alphas_plot = [0.0] + alphas_valid
        nav_plot = [nav_base] + nav_accs
        bool_plot = [bool_base] + bool_accs

        ax.plot(alphas_plot, nav_plot, "o-", color="#e74c3c", linewidth=2.5,
                markersize=7, label="navigate (spatial)")
        ax.plot(alphas_plot, bool_plot, "s-", color="#3498db", linewidth=2.5,
                markersize=7, label="bool_expr (control)")
        ax.fill_between(alphas_plot,
                         [min(n, b) for n, b in zip(nav_plot, bool_plot)],
                         [max(n, b) for n, b in zip(nav_plot, bool_plot)],
                         alpha=0.15, color="gray")
        ax.set_title(f"{cond}", fontsize=12)
        ax.set_xlabel("alpha", fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.02, 0.55)
        ax.grid(alpha=0.3)
        if cond == CONDITIONS[0]:
            ax.set_ylabel("accuracy", fontsize=10)
            ax.legend(fontsize=8, loc="upper right")
    plt.suptitle("Emu3-Chat v4: Dose-Response across all layer blocks", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_response_all_blocks.png"), dpi=150)
    plt.close()
    print("\nSaved: dose_response_all_blocks.png")

    # ─── Plot B: Selectivity (DD) heatmap ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    mat = np.full((len(CONDITIONS), len(ALPHAS)), np.nan)
    for i, cond in enumerate(CONDITIONS):
        for j, alpha in enumerate(ALPHAS):
            m = data[(cond, alpha)]
            if m:
                mat[i, j] = m["dd"]
    im = ax.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-0.25, vmax=0.25)
    ax.set_xticks(range(len(ALPHAS)))
    ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS])
    ax.set_yticks(range(len(CONDITIONS)))
    ax.set_yticklabels(CONDITIONS)
    ax.set_xlabel("alpha", fontsize=12)
    ax.set_ylabel("layer block", fontsize=12)
    ax.set_title("Selectivity (DD = Δ_nav − Δ_bool) across conditions", fontsize=13)
    for i in range(len(CONDITIONS)):
        for j in range(len(ALPHAS)):
            if not np.isnan(mat[i, j]):
                color = "white" if abs(mat[i, j]) > 0.12 else "black"
                ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center",
                        color=color, fontsize=10)
    plt.colorbar(im, ax=ax, label="DD score")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_heatmap.png"), dpi=150)
    plt.close()
    print("Saved: dd_heatmap.png")

    # ─── Plot C: navigate drop heatmap ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    mat_nav = np.full((len(CONDITIONS), len(ALPHAS)), np.nan)
    for i, cond in enumerate(CONDITIONS):
        for j, alpha in enumerate(ALPHAS):
            m = data[(cond, alpha)]
            if m:
                mat_nav[i, j] = m["nav_drop"]
    im = ax.imshow(mat_nav, cmap="Reds", aspect="auto", vmin=0, vmax=0.45)
    ax.set_xticks(range(len(ALPHAS)))
    ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS])
    ax.set_yticks(range(len(CONDITIONS)))
    ax.set_yticklabels(CONDITIONS)
    ax.set_xlabel("alpha", fontsize=12)
    ax.set_ylabel("layer block", fontsize=12)
    ax.set_title("Navigate Drop across conditions", fontsize=13)
    for i in range(len(CONDITIONS)):
        for j in range(len(ALPHAS)):
            if not np.isnan(mat_nav[i, j]):
                color = "white" if mat_nav[i, j] > 0.25 else "black"
                ax.text(j, i, f"{mat_nav[i, j]:+.3f}", ha="center", va="center",
                        color=color, fontsize=10)
    plt.colorbar(im, ax=ax, label="navigate drop")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_drop_heatmap.png"), dpi=150)
    plt.close()
    print("Saved: nav_drop_heatmap.png")

    # ─── Save stats JSON ──────────────────────────────────────────────────────
    stats_out = {"baseline": baseline, "matrix": {}}
    for (cond, alpha), m in data.items():
        key = f"{cond}_alpha_{alpha:.2f}"
        if m:
            stats_out["matrix"][key] = {
                "condition": cond, "alpha": alpha,
                "nav_acc": round(m["nav_acc"], 4),
                "bool_acc": round(m["bool_acc"], 4),
                "nav_drop": round(m["nav_drop"], 4),
                "bool_drop": round(m["bool_drop"], 4),
                "dd": round(m["dd"], 4),
                "z": round(m["z"], 3),
                "p_one_sided": round(m["p"], 4),
            }
    stats_out["best_per_condition"] = {
        cond: {"alpha": alpha, "dd": round(m["dd"], 4), "p": round(m["p"], 4)}
        for cond, (alpha, m) in best_per_cond.items()
    }
    with open(os.path.join(RESULTS_V4, "analysis_stats_v4.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print("Saved: analysis_stats_v4.json")

    # ─── Markdown report ──────────────────────────────────────────────────────
    lines = []
    lines.append("# Emu3-Chat v4: Alpha × Layer-Block Sweep 实验报告\n\n")
    lines.append("## 设计\n\n")
    lines.append("扩展 v3（只做 early）到完整的 5 个 layer blocks × 4 个 alphas 矩阵：\n\n")
    lines.append("- **Layer blocks**: early (L0-7), mid (L8-15), late (L16-23), final (L24-31), all (L0-31)\n")
    lines.append("- **Alphas**: 0.10, 0.30, 0.50, 1.00\n")
    lines.append("- **Tasks**: navigate (spatial) + boolean_expressions (control), 250 examples each\n")
    lines.append("- **数据来源**: early 来自 v3，alpha=1.00 来自 v2 (full removal)，其他来自 v4\n\n")
    lines.append(f"**Baseline**: navigate = {nav_base:.3f}, boolean_expressions = {bool_base:.3f}\n\n")

    lines.append("## 完整结果矩阵\n\n")
    lines.append("### Navigate 准确率\n\n")
    lines.append("| Block | α=0.10 | α=0.30 | α=0.50 | α=1.00 |\n")
    lines.append("|-------|--------|--------|--------|--------|\n")
    for cond in CONDITIONS:
        row = f"| {cond} |"
        for alpha in ALPHAS:
            m = data[(cond, alpha)]
            row += f" {m['nav_acc']:.3f} |" if m else " — |"
        lines.append(row + "\n")
    lines.append(f"\n(baseline navigate = {nav_base:.3f})\n\n")

    lines.append("### Boolean_expr 准确率\n\n")
    lines.append("| Block | α=0.10 | α=0.30 | α=0.50 | α=1.00 |\n")
    lines.append("|-------|--------|--------|--------|--------|\n")
    for cond in CONDITIONS:
        row = f"| {cond} |"
        for alpha in ALPHAS:
            m = data[(cond, alpha)]
            row += f" {m['bool_acc']:.3f} |" if m else " — |"
        lines.append(row + "\n")
    lines.append(f"\n(baseline bool_expr = {bool_base:.3f})\n\n")

    lines.append("### Selectivity (DD = Δ_nav − Δ_bool)\n\n")
    lines.append("| Block | α=0.10 | α=0.30 | α=0.50 | α=1.00 |\n")
    lines.append("|-------|--------|--------|--------|--------|\n")
    for cond in CONDITIONS:
        row = f"| {cond} |"
        for alpha in ALPHAS:
            m = data[(cond, alpha)]
            row += f" {m['dd']:+.3f} |" if m else " — |"
        lines.append(row + "\n")
    lines.append("\n")

    lines.append("### 统计显著性 (p 值)\n\n")
    lines.append("| Block | α=0.10 | α=0.30 | α=0.50 | α=1.00 |\n")
    lines.append("|-------|--------|--------|--------|--------|\n")
    for cond in CONDITIONS:
        row = f"| {cond} |"
        for alpha in ALPHAS:
            m = data[(cond, alpha)]
            if m:
                sig = ""
                if m["p"] < 0.001:
                    sig = " ***"
                elif m["p"] < 0.01:
                    sig = " **"
                elif m["p"] < 0.05:
                    sig = " *"
                row += f" {m['p']:.4f}{sig} |"
            else:
                row += " — |"
        lines.append(row + "\n")
    lines.append("\n")

    lines.append("## 每个 block 的最佳 alpha\n\n")
    lines.append("| Block | Best alpha | DD | p |\n")
    lines.append("|-------|------------|-----|-----|\n")
    for cond in CONDITIONS:
        if cond in best_per_cond:
            alpha, m = best_per_cond[cond]
            lines.append(f"| {cond} | {alpha:.2f} | {m['dd']:+.4f} | {m['p']:.4f} |\n")
    lines.append("\n")

    lines.append("![Dose Response All Blocks](figures/dose_response_all_blocks.png)\n\n")
    lines.append("![DD Heatmap](figures/dd_heatmap.png)\n\n")
    lines.append("![Navigate Drop Heatmap](figures/nav_drop_heatmap.png)\n")

    with open(os.path.join(RESULTS_V4, "RESULTS_v4.md"), "w") as f:
        f.write("".join(lines))
    print("Saved: RESULTS_v4.md")


if __name__ == "__main__":
    main()

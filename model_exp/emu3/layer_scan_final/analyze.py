#!/usr/bin/env python3
"""
Analyze Emu3 L24-31 per-layer scan (final block).
Identifies which single layer in the final block carries the most
spatial-selective information (secondary carrier to early L2-L3).
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR = "./pilot/emu3/layer_scan_final/results"
V2_DIR = "./pilot/emu3/results_v2"
V4_DIR = "./pilot/emu3/results_v4"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TASKS = ["navigate", "boolean_expressions"]
LAYERS = list(range(24, 32))


def load_json(p):
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def load_baseline():
    s = load_json(os.path.join(V2_DIR, "baseline", "summary.json"))
    if s is None:
        return None
    return {t: {"accuracy": s["tasks"][t]["accuracy"],
                "n_correct": s["tasks"][t]["n_correct"],
                "n_examples": s["tasks"][t]["n_examples"]} for t in TASKS}


def load_final_block_ref():
    """Load v4 final_alpha_0.50 for reference (full block DD)."""
    s = load_json(os.path.join(V4_DIR, "final_alpha_0.50", "summary.json"))
    if s is None:
        return None
    return {t: {"accuracy": s["tasks"][t]["accuracy"],
                "n_correct": s["tasks"][t]["n_correct"]} for t in TASKS}


def load_layer_summaries():
    data = {}
    for i in LAYERS:
        p = os.path.join(RESULTS_DIR, f"layer_{i}", "summary.json")
        if os.path.exists(p):
            with open(p) as f:
                data[i] = json.load(f)
    return data


def main():
    baseline = load_baseline()
    block_ref = load_final_block_ref()
    summaries = load_layer_summaries()

    if not baseline:
        print("No baseline.")
        return
    if not summaries:
        print("No layer scan results.")
        return

    print(f"Loaded {len(summaries)} layer conditions")
    print(f"Baseline: navigate={baseline['navigate']['accuracy']:.3f}, "
          f"bool_expr={baseline['boolean_expressions']['accuracy']:.3f}")

    layers = sorted(summaries.keys())

    # ─── Per-layer metrics ────────────────────────────────────────────────────
    layer_nav_acc = []
    layer_bool_acc = []
    layer_nav_drop = []
    layer_bool_drop = []
    layer_dd = []

    print("\n" + "=" * 72)
    print(f"{'Layer':<8} {'navigate':>10} {'bool_expr':>10} "
          f"{'nav_drop':>10} {'bool_drop':>10} {'DD':>10}")
    print("-" * 72)
    print(f"{'base':<8} {baseline['navigate']['accuracy']:>10.3f} "
          f"{baseline['boolean_expressions']['accuracy']:>10.3f} "
          f"{'--':>10} {'--':>10} {'--':>10}")

    for i in layers:
        s = summaries[i]
        nav = s["tasks"]["navigate"]["accuracy"]
        boo = s["tasks"]["boolean_expressions"]["accuracy"]
        nav_drop = baseline["navigate"]["accuracy"] - nav
        bool_drop = baseline["boolean_expressions"]["accuracy"] - boo
        dd = nav_drop - bool_drop

        layer_nav_acc.append(nav)
        layer_bool_acc.append(boo)
        layer_nav_drop.append(nav_drop)
        layer_bool_drop.append(bool_drop)
        layer_dd.append(dd)

        print(f"L{i:<7} {nav:>10.3f} {boo:>10.3f} "
              f"{nav_drop:>+10.3f} {bool_drop:>+10.3f} {dd:>+10.3f}")

    if block_ref:
        e_nav = block_ref["navigate"]["accuracy"]
        e_bool = block_ref["boolean_expressions"]["accuracy"]
        e_nav_drop = baseline["navigate"]["accuracy"] - e_nav
        e_bool_drop = baseline["boolean_expressions"]["accuracy"] - e_bool
        e_dd = e_nav_drop - e_bool_drop
        print(f"{'L24-31':<8} {e_nav:>10.3f} {e_bool:>10.3f} "
              f"{e_nav_drop:>+10.3f} {e_bool_drop:>+10.3f} {e_dd:>+10.3f}")
    print("=" * 72)

    # ─── Top layers ───────────────────────────────────────────────────────────
    ranked = sorted(enumerate(layer_dd), key=lambda x: x[1], reverse=True)
    top3 = [(layers[idx], dd) for idx, dd in ranked[:3]]
    nav_ranked = sorted(enumerate(layer_nav_drop), key=lambda x: x[1], reverse=True)
    top3_nav = [(layers[idx], d) for idx, d in nav_ranked[:3]]

    print(f"\nTop 3 layers by DD score:       "
          f"{[(f'L{l}', f'{d:+.3f}') for l, d in top3]}")
    print(f"Top 3 layers by navigate drop:  "
          f"{[(f'L{l}', f'{d:+.3f}') for l, d in top3_nav]}")

    # ─── Per-layer statistical tests ──────────────────────────────────────────
    print("\n" + "=" * 58)
    print("Per-Layer Z-test (navigate drop vs bool_expr drop)")
    print("=" * 58)
    print(f"{'Layer':<8} {'nav_d':>8} {'bool_d':>8} {'diff':>8} {'z':>8} {'p':>10}")
    print("-" * 58)
    stats_out = {"per_layer": {}}
    for j, i in enumerate(layers):
        s = summaries[i]
        nav_n = s["tasks"]["navigate"]["n_examples"]
        bool_n = s["tasks"]["boolean_expressions"]["n_examples"]
        nav_base_c = baseline["navigate"]["n_correct"]
        bool_base_c = baseline["boolean_expressions"]["n_correct"]
        nav_cond_c = s["tasks"]["navigate"]["n_correct"]
        bool_cond_c = s["tasks"]["boolean_expressions"]["n_correct"]

        nav_drop = (nav_base_c - nav_cond_c) / nav_n
        bool_drop = (bool_base_c - bool_cond_c) / bool_n
        diff = nav_drop - bool_drop

        total_drop = (nav_base_c - nav_cond_c) + (bool_base_c - bool_cond_c)
        total_n = nav_n + bool_n
        p_pool = total_drop / total_n if total_n > 0 else 0
        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/nav_n + 1/bool_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0
        p_val = 1 - stats.norm.cdf(z)

        sig = ""
        if p_val < 0.001:
            sig = " ***"
        elif p_val < 0.01:
            sig = " **"
        elif p_val < 0.05:
            sig = " *"

        print(f"L{i:<7} {nav_drop:>+8.4f} {bool_drop:>+8.4f} "
              f"{diff:>+8.4f} {z:>8.3f} {p_val:>10.4f}{sig}")

        stats_out["per_layer"][f"layer_{i}"] = {
            "navigate_acc": s["tasks"]["navigate"]["accuracy"],
            "bool_expr_acc": s["tasks"]["boolean_expressions"]["accuracy"],
            "navigate_drop": round(nav_drop, 4),
            "bool_expr_drop": round(bool_drop, 4),
            "dd": round(diff, 4),
            "z": round(z, 3),
            "p_one_sided": round(p_val, 4),
        }

    stats_out["top_by_dd"] = [(f"L{l}", round(d, 4)) for l, d in top3]
    stats_out["top_by_nav_drop"] = [(f"L{l}", round(d, 4)) for l, d in top3_nav]
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)

    # ─── Plots ────────────────────────────────────────────────────────────────
    x = np.array(layers)

    # Plot A: Accuracy curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, layer_nav_acc, "o-", color="#e74c3c", linewidth=2.5, markersize=10,
            label="navigate (spatial)", zorder=5)
    ax.plot(x, layer_bool_acc, "s-", color="#3498db", linewidth=2.5, markersize=10,
            label="boolean_expr (control)", zorder=5)
    ax.axhline(baseline["navigate"]["accuracy"], color="#e74c3c", linestyle=":",
               alpha=0.5, label=f"navigate baseline ({baseline['navigate']['accuracy']:.3f})")
    ax.axhline(baseline["boolean_expressions"]["accuracy"], color="#3498db", linestyle=":",
               alpha=0.5, label=f"bool_expr baseline ({baseline['boolean_expressions']['accuracy']:.3f})")
    if block_ref:
        ax.axhline(block_ref["navigate"]["accuracy"], color="#e74c3c", linestyle="--",
                   alpha=0.3, label=f"navigate L24-31 block ({block_ref['navigate']['accuracy']:.3f})")
        ax.axhline(block_ref["boolean_expressions"]["accuracy"], color="#3498db", linestyle="--",
                   alpha=0.3, label=f"bool_expr L24-31 block ({block_ref['boolean_expressions']['accuracy']:.3f})")
    ax.set_xlabel("Layer (single-layer intervention)", fontsize=13)
    ax.set_ylabel("Accuracy", fontsize=13)
    ax.set_title(f"Emu3-Chat Final-Block Scan: L24-31 Single-Layer (alpha={0.50})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in x], fontsize=11)
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "layer_accuracy_curve.png"), dpi=150)
    plt.close()
    print("\nSaved: layer_accuracy_curve.png")

    # Plot B: DD per layer
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c" if dd > 0 else "#3498db" for dd in layer_dd]
    ax.bar(x, layer_dd, color=colors, edgecolor="white", linewidth=0.5, width=0.6)
    ax.axhline(0, color="gray", linewidth=0.8)
    if block_ref:
        ax.axhline(e_dd, color="#e74c3c", linestyle="--", alpha=0.4,
                   label=f"L24-31 block DD ({e_dd:.3f})")
    ax.set_xlabel("Layer", fontsize=13)
    ax.set_ylabel("DD Score (Δ_navigate − Δ_bool_expr)", fontsize=12)
    ax.set_title("Emu3: Double Dissociation Score per Layer (L24-31)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in x], fontsize=11)
    if block_ref:
        ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: dd_per_layer.png")

    # Plot C: Nav vs bool drop scatter
    fig, ax = plt.subplots(figsize=(8, 8))
    for j, i in enumerate(layers):
        ax.scatter(layer_nav_drop[j], layer_bool_drop[j], s=160, zorder=5,
                   edgecolors="black", linewidth=0.8, c="#9b59b6")
        ax.annotate(f"L{i}", (layer_nav_drop[j], layer_bool_drop[j]),
                    textcoords="offset points", xytext=(10, 5), fontsize=11)
    if block_ref:
        ax.scatter(e_nav_drop, e_bool_drop, marker="*", s=300, c="#e74c3c",
                   zorder=10, edgecolors="black", label="L24-31 block (alpha=0.5)")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
    lo = min(layer_nav_drop + layer_bool_drop + [0]) - 0.02
    hi_vals = layer_nav_drop + layer_bool_drop + [0]
    if block_ref:
        hi_vals += [e_nav_drop, e_bool_drop]
    hi = max(hi_vals) + 0.02
    ax.plot([lo, hi], [lo, hi], "k:", alpha=0.4, linewidth=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Navigate Drop", fontsize=12)
    ax.set_ylabel("Boolean Expressions Drop", fontsize=12)
    ax.set_title("Emu3: L24-31 Per-Layer Navigate vs Boolean Drop", fontsize=13)
    if block_ref:
        ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nav_vs_bool_per_layer.png"), dpi=150)
    plt.close()
    print("Saved: nav_vs_bool_per_layer.png")

    # ─── Markdown report ──────────────────────────────────────────────────────
    lines = []
    lines.append("# Emu3-Chat L24-31 Per-Layer Scan (Final Block) 实验报告\n\n")
    lines.append("## 设计\n\n")
    lines.append("对 final block (L24-L31) 每一层**单独**施加 per-layer DiffMean 干预，\n")
    lines.append(f"alpha = {0.50}（v4 发现 final block 最佳 alpha），测试每个单层承载的 spatial 信息量。\n\n")
    lines.append("**背景**: v4 发现 final block 是 Emu3 的次要 spatial carrier "
                 "(DD=+0.172, p<0.0001)，与 early block 的 DD=+0.208 构成双 carrier 结构。"
                 "本实验在 final block 内部定位具体的关键层。\n\n")
    lines.append(f"- Baseline: navigate {baseline['navigate']['accuracy']:.3f}, "
                 f"bool_expr {baseline['boolean_expressions']['accuracy']:.3f}\n")
    if block_ref:
        lines.append(f"- L24-31 block reference (v4 α=0.5): navigate {e_nav:.3f}, "
                     f"bool_expr {e_bool:.3f}, DD={e_dd:+.3f}\n")
    lines.append("\n")

    lines.append("## 逐层结果\n\n")
    lines.append("| Layer | navigate | bool_expr | nav drop | bool drop | DD | z | p |\n")
    lines.append("|-------|----------|-----------|----------|-----------|----|----|----|\n")
    for i in layers:
        pl = stats_out["per_layer"][f"layer_{i}"]
        sig = ""
        if pl["p_one_sided"] < 0.001:
            sig = " ***"
        elif pl["p_one_sided"] < 0.01:
            sig = " **"
        elif pl["p_one_sided"] < 0.05:
            sig = " *"
        lines.append(f"| L{i} | {pl['navigate_acc']:.3f} | {pl['bool_expr_acc']:.3f} | "
                     f"{pl['navigate_drop']:+.3f} | {pl['bool_expr_drop']:+.3f} | "
                     f"{pl['dd']:+.3f} | {pl['z']:.2f} | {pl['p_one_sided']:.4f}{sig} |\n")
    if block_ref:
        lines.append(f"| **L24-31 block** | **{e_nav:.3f}** | **{e_bool:.3f}** | "
                     f"**{e_nav_drop:+.3f}** | **{e_bool_drop:+.3f}** | "
                     f"**{e_dd:+.3f}** | — | — |\n")
    lines.append("\n")

    lines.append("## Top 层\n\n")
    lines.append("**按 DD score 排序**:\n")
    for l, d in top3:
        lines.append(f"- L{l}: DD = {d:+.3f}\n")
    lines.append("\n**按 navigate drop 排序**:\n")
    for l, d in top3_nav:
        lines.append(f"- L{l}: nav drop = {d:+.3f}\n")
    lines.append("\n")

    lines.append("![Accuracy Curve](figures/layer_accuracy_curve.png)\n\n")
    lines.append("![DD per Layer](figures/dd_per_layer.png)\n\n")
    lines.append("![Nav vs Bool Scatter](figures/nav_vs_bool_per_layer.png)\n")

    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("".join(lines))
    print("Saved: RESULTS.md")


if __name__ == "__main__":
    main()

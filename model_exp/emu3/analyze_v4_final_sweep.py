#!/usr/bin/env python3
"""
Analyze the fine-grained final-block alpha sweep, and compare with early's v3 sweep.
Produces a side-by-side dose-response plot and identifies peak alpha for each carrier.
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


def load_json(p):
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def get_all_early_alphas():
    """v3 has all 8 alphas for early."""
    data = {}
    # v3 directory structure: alpha_0.XX/summary.json
    if os.path.isdir(RESULTS_V3):
        for d in os.listdir(RESULTS_V3):
            if d.startswith("alpha_"):
                a = float(d.replace("alpha_", ""))
                p = os.path.join(RESULTS_V3, d, "summary.json")
                s = load_json(p)
                if s:
                    data[a] = s
    # alpha=1.00 from v2 (full removal early)
    s = load_json(os.path.join(RESULTS_V2, "early", "summary.json"))
    if s and 1.0 not in data:
        data[1.0] = s
    return data


def get_all_final_alphas():
    """Collect all final-block alphas from v4 (including new fine-grained ones)."""
    data = {}
    if os.path.isdir(RESULTS_V4):
        for d in os.listdir(RESULTS_V4):
            if d.startswith("final_alpha_"):
                a = float(d.replace("final_alpha_", ""))
                p = os.path.join(RESULTS_V4, d, "summary.json")
                s = load_json(p)
                if s:
                    data[a] = s
    # alpha=1.00 from v2 (full removal final)
    s = load_json(os.path.join(RESULTS_V2, "final", "summary.json"))
    if s and 1.0 not in data:
        data[1.0] = s
    return data


def extract(summary, baseline):
    nav_acc = summary["tasks"]["navigate"]["accuracy"]
    bool_acc = summary["tasks"]["boolean_expressions"]["accuracy"]
    nav_n = summary["tasks"]["navigate"]["n_examples"]
    bool_n = summary["tasks"]["boolean_expressions"]["n_examples"]
    nav_c = summary["tasks"]["navigate"]["n_correct"]
    bool_c = summary["tasks"]["boolean_expressions"]["n_correct"]

    nav_drop = baseline["navigate"] - nav_acc
    bool_drop = baseline["boolean_expressions"] - bool_acc
    dd = nav_drop - bool_drop

    # Z-test
    nav_base_c = int(baseline["navigate"] * nav_n)
    bool_base_c = int(baseline["boolean_expressions"] * bool_n)
    total_drop = (nav_base_c - nav_c) + (bool_base_c - bool_c)
    total_n = nav_n + bool_n
    p_pool = total_drop / total_n if total_n > 0 else 0
    if 0 < p_pool < 1:
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / nav_n + 1 / bool_n))
        z = dd / se if se > 0 else 0
    else:
        z = 0.0
    p_val = 1 - stats.norm.cdf(z)

    return {
        "nav_acc": nav_acc, "bool_acc": bool_acc,
        "nav_drop": nav_drop, "bool_drop": bool_drop, "dd": dd,
        "z": z, "p": p_val,
    }


def main():
    baseline_s = load_json(os.path.join(RESULTS_V2, "baseline", "summary.json"))
    baseline = {
        "navigate": baseline_s["tasks"]["navigate"]["accuracy"],
        "boolean_expressions": baseline_s["tasks"]["boolean_expressions"]["accuracy"],
    }
    print(f"Baseline: nav={baseline['navigate']:.3f}, bool={baseline['boolean_expressions']:.3f}")

    early_raw = get_all_early_alphas()
    final_raw = get_all_final_alphas()
    print(f"Early alphas: {sorted(early_raw.keys())}")
    print(f"Final alphas: {sorted(final_raw.keys())}")

    early_data = {a: extract(s, baseline) for a, s in early_raw.items()}
    final_data = {a: extract(s, baseline) for a, s in final_raw.items()}

    # ─── Print tables ─────────────────────────────────────────────────────────
    def print_block(name, data):
        print(f"\n=== {name} ===")
        print(f"{'alpha':>6} {'nav_acc':>9} {'bool_acc':>9} "
              f"{'nav_drop':>9} {'bool_drop':>9} {'DD':>9} {'p':>9}")
        for a in sorted(data.keys()):
            m = data[a]
            sig = ""
            if m["p"] < 0.001:
                sig = " ***"
            elif m["p"] < 0.01:
                sig = " **"
            elif m["p"] < 0.05:
                sig = " *"
            print(f"{a:>6.2f} {m['nav_acc']:>9.3f} {m['bool_acc']:>9.3f} "
                  f"{m['nav_drop']:>+9.3f} {m['bool_drop']:>+9.3f} "
                  f"{m['dd']:>+9.3f} {m['p']:>9.4f}{sig}")

    print_block("early (L0-7)", early_data)
    print_block("final (L24-31)", final_data)

    # Best alpha per block
    best_early = max(early_data.keys(), key=lambda a: early_data[a]["dd"])
    best_final = max(final_data.keys(), key=lambda a: final_data[a]["dd"])
    print(f"\nBest alpha:")
    print(f"  early:  α={best_early:.2f}, DD={early_data[best_early]['dd']:+.4f}")
    print(f"  final:  α={best_final:.2f}, DD={final_data[best_final]['dd']:+.4f}")

    # ─── Plot 1: side-by-side dose-response curves ────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, name, data in [
        (axes[0], "Early (L0-7)", early_data),
        (axes[1], "Final (L24-31)", final_data),
    ]:
        alphas = [0.0] + sorted(data.keys())
        nav = [baseline["navigate"]] + [data[a]["nav_acc"] for a in sorted(data.keys())]
        boo = [baseline["boolean_expressions"]] + [data[a]["bool_acc"] for a in sorted(data.keys())]

        ax.plot(alphas, nav, "o-", color="#e74c3c", linewidth=2.5, markersize=7,
                label="navigate (spatial)")
        ax.plot(alphas, boo, "s-", color="#3498db", linewidth=2.5, markersize=7,
                label="bool_expr (control)")
        ax.fill_between(alphas,
                         [min(n, b) for n, b in zip(nav, boo)],
                         [max(n, b) for n, b in zip(nav, boo)],
                         alpha=0.15, color="gray")
        ax.set_title(name, fontsize=13)
        ax.set_xlabel("alpha", fontsize=12)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.02, 0.55)
        ax.grid(alpha=0.3)
        ax.axhline(baseline["navigate"], color="#e74c3c", linestyle=":", alpha=0.4)
        ax.axhline(baseline["boolean_expressions"], color="#3498db", linestyle=":", alpha=0.4)
        if name.startswith("Early"):
            ax.set_ylabel("accuracy", fontsize=12)
            ax.legend(fontsize=10, loc="upper right")

    plt.suptitle("Emu3-Chat: Dose-Response for Early vs Final Carriers (fine-grained)",
                 fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dose_response_early_vs_final.png"), dpi=150)
    plt.close()
    print("\nSaved: dose_response_early_vs_final.png")

    # ─── Plot 2: DD vs alpha overlay ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    e_alphas = sorted(early_data.keys())
    e_dd = [early_data[a]["dd"] for a in e_alphas]
    f_alphas = sorted(final_data.keys())
    f_dd = [final_data[a]["dd"] for a in f_alphas]

    ax.plot(e_alphas, e_dd, "o-", color="#e74c3c", linewidth=2.5, markersize=9,
            label=f"Early (peak α={best_early:.2f}, DD={early_data[best_early]['dd']:+.3f})")
    ax.plot(f_alphas, f_dd, "s-", color="#9b59b6", linewidth=2.5, markersize=9,
            label=f"Final (peak α={best_final:.2f}, DD={final_data[best_final]['dd']:+.3f})")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("alpha (fraction of axis projection removed)", fontsize=12)
    ax.set_ylabel("DD Score (Δ_nav − Δ_bool)", fontsize=12)
    ax.set_title("Emu3-Chat: Selectivity vs Alpha — Early vs Final Carrier", fontsize=13)
    ax.set_xlim(-0.03, 1.03)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dd_early_vs_final.png"), dpi=150)
    plt.close()
    print("Saved: dd_early_vs_final.png")

    # ─── Markdown report ──────────────────────────────────────────────────────
    lines = []
    lines.append("# Emu3-Chat v4 扩展: Final Block 精细 Alpha Sweep\n\n")
    lines.append("## 设计\n\n")
    lines.append("对 final block (L24-31) 补跑额外的 7 个 alpha 点（0.05, 0.20, 0.40, 0.60, 0.70, 0.80, 0.90），")
    lines.append("合并现有 v4 数据（0.10, 0.30, 0.50, 1.00），得到和 early 一样精细的 dose-response 曲线。\n\n")
    lines.append(f"**Baseline**: navigate = {baseline['navigate']:.3f}, "
                 f"bool_expr = {baseline['boolean_expressions']:.3f}\n\n")

    lines.append("## Final (L24-31) 完整 dose-response\n\n")
    lines.append("| alpha | navigate | bool_expr | nav drop | bool drop | DD | p |\n")
    lines.append("|-------|----------|-----------|----------|-----------|----|----|\n")
    for a in sorted(final_data.keys()):
        m = final_data[a]
        sig = ""
        if m["p"] < 0.001:
            sig = " ***"
        elif m["p"] < 0.01:
            sig = " **"
        elif m["p"] < 0.05:
            sig = " *"
        lines.append(f"| {a:.2f} | {m['nav_acc']:.3f} | {m['bool_acc']:.3f} | "
                     f"{m['nav_drop']:+.3f} | {m['bool_drop']:+.3f} | "
                     f"{m['dd']:+.3f} | {m['p']:.4f}{sig} |\n")
    lines.append("\n")

    lines.append("## Early (L0-7) 对比（v3 数据）\n\n")
    lines.append("| alpha | navigate | bool_expr | nav drop | bool drop | DD | p |\n")
    lines.append("|-------|----------|-----------|----------|-----------|----|----|\n")
    for a in sorted(early_data.keys()):
        m = early_data[a]
        sig = ""
        if m["p"] < 0.001:
            sig = " ***"
        elif m["p"] < 0.01:
            sig = " **"
        elif m["p"] < 0.05:
            sig = " *"
        lines.append(f"| {a:.2f} | {m['nav_acc']:.3f} | {m['bool_acc']:.3f} | "
                     f"{m['nav_drop']:+.3f} | {m['bool_drop']:+.3f} | "
                     f"{m['dd']:+.3f} | {m['p']:.4f}{sig} |\n")
    lines.append("\n")

    lines.append("## 对比总结\n\n")
    lines.append(f"| Carrier | 最佳 alpha | 最佳 DD | 对应 nav acc | 对应 bool acc |\n")
    lines.append(f"|---------|-----------|---------|--------------|---------------|\n")
    em = early_data[best_early]
    fm = final_data[best_final]
    lines.append(f"| Early (L0-7) | {best_early:.2f} | {em['dd']:+.4f} | "
                 f"{em['nav_acc']:.3f} | {em['bool_acc']:.3f} |\n")
    lines.append(f"| Final (L24-31) | {best_final:.2f} | {fm['dd']:+.4f} | "
                 f"{fm['nav_acc']:.3f} | {fm['bool_acc']:.3f} |\n\n")

    lines.append("![Dose Response Early vs Final](figures/dose_response_early_vs_final.png)\n\n")
    lines.append("![DD Early vs Final](figures/dd_early_vs_final.png)\n")

    with open(os.path.join(RESULTS_V4, "RESULTS_v4_final_sweep.md"), "w") as f:
        f.write("".join(lines))
    print("Saved: RESULTS_v4_final_sweep.md")


if __name__ == "__main__":
    main()

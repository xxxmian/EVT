"""
Plot spatial→logic intervention gradient across all 9 configurations.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = './pilot/task_spectrum'

file_map = {
    "cham":     "7b_spectrum_results.json",
    "liq":      "liquid_spectrum_results.json",
    "emu_e":    "emu3_spectrum_results.json",
    "emu_f":    "emu3_spectrum_final_results.json",
    "bagel":    "bagel_spectrum_results.json",
    "janus":    "janus_spectrum_results.json",
    "qwen8":    "qwen3vl_spectrum_results.json",
    "qwen32":   "qwen3vl_32B_spectrum_results.json",
    "qwenmoe":  "qwen3vl_30B-A3B_spectrum_results.json",
}

datasets = {}
for key, fname in file_map.items():
    with open(f'{BASE}/{fname}') as f:
        datasets[key] = json.load(f)

task_order = ["navigate", "relative_position", "reasoning_about_colored_objects",
              "temporal_simple", "date_understanding", "causal_judgement",
              "boolean_expressions"]


def extract(data):
    names, scores, baselines, deltas, interv = [], [], [], [], []
    for t in task_order:
        info = data["tasks"][t]
        names.append(info["short_name"])
        scores.append(info["spatial_score"])
        baselines.append(info["baseline_accuracy"])
        deltas.append(info["delta"])
        interv.append(info["early_accuracy"])
    return names, np.array(scores), np.array(baselines), np.array(deltas), np.array(interv)


extracted = {k: extract(v) for k, v in datasets.items()}


def categorize(baselines, interv):
    return ["low_base" if b < 0.20 else "good" for b, _ in zip(baselines, interv)]


all_cats = {k: categorize(ext[2], ext[4]) for k, ext in extracted.items()}

# Liquid collapsed tasks
for i, t in enumerate(task_order):
    if t in ("reasoning_about_colored_objects", "date_understanding") and extracted["liq"][4][i] < 0.01:
        all_cats["liq"][i] = "collapsed"

# ── Config definitions ────────────────────────────────────────────────────
configs = [
    ("Chameleon-7B",       "cham",    '#2166ac', "L0-7, α=1.0"),
    ("Liquid_V1_7B",       "liq",     '#b2182b', "L21-27, α=1.0"),
    ("Emu3 (Early)",       "emu_e",   '#1b7837', "L0-7, α=0.10"),
    ("Emu3 (Final)",       "emu_f",   '#762a83', "L24-31, α=0.50"),
    ("BAGEL-7B",           "bagel",   '#e6550d', "L21-27, α=0.50"),
    ("Janus-Pro-7B",       "janus",   '#31a354', "L22-28, α=0.70"),
    ("Qwen3-VL-8B",        "qwen8",   '#6a3d9a', "L0-8, α=1.0"),
    ("Qwen3-VL-32B",       "qwen32",  '#d95f02', "L0-15, α=1.0"),
    ("Qwen3-VL-30B MoE",   "qwenmoe", '#e7298a', "L0-11, α=1.0"),
]

n_configs = len(configs)

# ── Multi-panel figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, n_configs, figsize=(4.2 * n_configs, 5.5))

for ax_idx, (model_name, key, color_main, layers_label) in enumerate(configs):
    ax = axes[ax_idx]
    names, scores, baselines, deltas = extracted[key][0], extracted[key][1], extracted[key][2], extracted[key][3]
    cats = all_cats[key]

    good_s, good_d = [], []
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]
        if cat == "good":
            color = '#d62728' if deltas[i] < -0.02 else '#2ca02c' if deltas[i] > 0.02 else '#999999'
            marker, size, alpha, ec = 'o', 100, 1.0, 'black'
            good_s.append(scores[i])
            good_d.append(d_pp)
        elif cat == "low_base":
            color, marker, size, alpha, ec = '#aaaaaa', 'D', 70, 0.6, 'gray'
        else:
            color, marker, size, alpha, ec = '#ff9999', 'X', 90, 0.7, '#d62728'

        ax.scatter(scores[i], d_pp, c=color, s=size, zorder=5,
                   marker=marker, edgecolors=ec, linewidths=0.8, alpha=alpha)
        offset_y = -4.5 if d_pp < 0 else 3
        if cat != "good":
            offset_y = 3
        ax.annotate(names[i], (scores[i], d_pp),
                    textcoords="offset points", xytext=(0, offset_y),
                    ha='center', fontsize=6, style='italic',
                    alpha=0.5 if cat != "good" else 1.0)

    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        ax.plot(x_line, np.polyval(z, x_line), '--', color=color_main, alpha=0.6, linewidth=2,
                label=f'slope={z[0]:.1f}')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=9)
    if ax_idx == 0:
        ax.set_ylabel('Accuracy Change (pp)', fontsize=9)
    ax.set_title(f'{model_name}\n({layers_label})', fontsize=8.5, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-100, 50)
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Text↔Visual Axis Intervention: Spatial→Logic Gradient — All 9 Configurations',
             fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(f'{BASE}/all_spectrum_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/all_spectrum_figure.pdf', bbox_inches='tight')
print("Saved all_spectrum_figure.png/pdf")


# ── Overlay figure ───────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(13, 8))

offsets = np.linspace(-0.24, 0.24, n_configs)
markers_m = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h', '*']
colors_m = [c[2] for c in configs]
labels_m = [f'{c[0]} ({c[3]})' for c in configs]
keys_ordered = [c[1] for c in configs]

for m_idx, key in enumerate(keys_ordered):
    names, scores, baselines, deltas, _ = extracted[key]
    cats = all_cats[key]
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]
        if cat == "good":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=60, zorder=5,
                       marker=markers_m[m_idx], edgecolors='black', linewidths=0.4)
        elif cat == "low_base":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=25, zorder=3,
                       marker='D', edgecolors='gray', linewidths=0.3, alpha=0.3)
        else:
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=35, zorder=3,
                       marker='X', edgecolors='gray', linewidths=0.3, alpha=0.3)

# Trend lines
x_line = np.linspace(-0.5, 5.5, 100)
for m_idx, key in enumerate(keys_ordered):
    scores = extracted[key][1]
    deltas = extracted[key][3]
    cats = all_cats[key]
    good = np.array([c == "good" for c in cats])
    if good.sum() >= 3:
        z = np.polyfit(scores[good], deltas[good]*100, 1)
        ax2.plot(x_line, np.polyval(z, x_line), '--', color=colors_m[m_idx],
                 alpha=0.55, linewidth=1.8,
                 label=f'{labels_m[m_idx]} — slope={z[0]:.1f}')

# Task labels at bottom
c_names = extracted["cham"][0]
c_scores = extracted["cham"][1]
for i, name in enumerate(c_names):
    ax2.annotate(name, (c_scores[i], -97), ha='center', fontsize=8,
                 style='italic', color='#444444')

ax2.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
ax2.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax2.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax2.set_title('Text↔Visual Axis Intervention: Spatial→Logic Gradient\n'
              '9 configurations across 6 multimodal models',
              fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)
ax2.set_ylim(-100, 50)
ax2.legend(fontsize=7.5, loc='upper right', ncol=1)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{BASE}/all_overlay_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/all_overlay_figure.pdf', bbox_inches='tight')
print("Saved all_overlay_figure.png/pdf")

# Summary
print(f"\n=== Summary Across All 9 Configurations ===")
header = f"{'Task':<16} {'Score':>5}"
short_labels = ['Cham', 'Liquid', 'Emu3E', 'Emu3F', 'BAGEL', 'Janus', 'Q-8B', 'Q-32B', 'Q-MoE']
for label in short_labels:
    header += f" {label:>8}"
print(header)
print("-" * (22 + 9 * n_configs))
for i in range(len(c_names)):
    row = f"{c_names[i]:<16} {c_scores[i]:>5.1f}"
    for key in keys_ordered:
        row += f" {extracted[key][3][i]*100:>+6.1f}pp"
    print(row)

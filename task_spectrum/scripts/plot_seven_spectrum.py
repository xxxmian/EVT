"""
Plot spatial→logic intervention gradient across all 7 configurations:
Chameleon-7B, Liquid_V1_7B, Emu3-Chat Early, Emu3-Chat Final,
BAGEL-7B-MoT, Janus-Pro-7B, Qwen3-VL-8B.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = './pilot/task_spectrum'

datasets = {}
for name, fname in [
    ("cham",   "7b_spectrum_results.json"),
    ("liq",    "liquid_spectrum_results.json"),
    ("emu_e",  "emu3_spectrum_results.json"),
    ("emu_f",  "emu3_spectrum_final_results.json"),
    ("bagel",  "bagel_spectrum_results.json"),
    ("janus",  "janus_spectrum_results.json"),
    ("qwen",   "qwen3vl_spectrum_results.json"),
]:
    with open(f'{BASE}/{fname}') as f:
        datasets[name] = json.load(f)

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
    cats = []
    for b, e in zip(baselines, interv):
        if b < 0.20:
            cats.append("low_base")
        else:
            cats.append("good")
    return cats


all_cats = {}
for k, (names, scores, base, delta, interv) in extracted.items():
    all_cats[k] = categorize(base, interv)

# Manually mark Liquid's collapsed tasks
for i, t in enumerate(task_order):
    if t in ("reasoning_about_colored_objects", "date_understanding") and extracted["liq"][4][i] < 0.01:
        all_cats["liq"][i] = "collapsed"


# ── Seven-panel figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 7, figsize=(36, 5.5))

configs = [
    ("Chameleon-7B",      "cham",  '#2166ac', "L0-7 (early, α=1.0)"),
    ("Liquid_V1_7B",      "liq",   '#b2182b', "L21-27 (final, α=1.0)"),
    ("Emu3 (Early)",      "emu_e", '#1b7837', "L0-7 (α=0.10)"),
    ("Emu3 (Final)",      "emu_f", '#762a83', "L24-31 (α=0.50)"),
    ("BAGEL-7B-MoT",      "bagel", '#e6550d', "L21-27 (final, α=0.50)"),
    ("Janus-Pro-7B",      "janus", '#31a354', "L22-28 (final, α=0.70)"),
    ("Qwen3-VL-8B",       "qwen",  '#6a3d9a', "L0-8 (early, α=1.0)"),
]

for ax_idx, (model_name, key, color_main, layers_label) in enumerate(configs):
    ax = axes[ax_idx]
    names, scores, baselines, deltas, cats = extracted[key][0], extracted[key][1], extracted[key][2], extracted[key][3], all_cats[key]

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
                    ha='center', fontsize=6.5, style='italic',
                    alpha=0.5 if cat != "good" else 1.0)

    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        y_line = np.polyval(z, x_line)
        ax.plot(x_line, y_line, '--', color=color_main, alpha=0.6, linewidth=2,
                label=f'slope={z[0]:.1f}pp/unit')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=9)
    if ax_idx == 0:
        ax.set_ylabel('Accuracy Change (pp)', fontsize=9)
    ax.set_title(f'{model_name}\n({layers_label})', fontsize=9, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-100, 20)
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Text↔Visual Axis Intervention: Spatial→Logic Gradient Across 7 Configurations (4 Models)',
             fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(f'{BASE}/seven_spectrum_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/seven_spectrum_figure.pdf', bbox_inches='tight')
print("Saved seven_spectrum_figure.png/pdf")


# ── Overlay figure with all 7 trend lines ────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 7.5))

offsets = [-0.21, -0.14, -0.07, 0.0, 0.07, 0.14, 0.21]
markers_m = ['o', 's', '^', 'D', 'v', 'P', 'X']
colors_m = ['#2166ac', '#b2182b', '#1b7837', '#762a83', '#e6550d', '#31a354', '#6a3d9a']
labels_m = [
    'Chameleon-7B (L0-7, α=1.0)',
    'Liquid_V1_7B (L21-27, α=1.0)',
    'Emu3 Early (L0-7, α=0.10)',
    'Emu3 Final (L24-31, α=0.50)',
    'BAGEL-7B-MoT (L21-27, α=0.50)',
    'Janus-Pro-7B (L22-28, α=0.70)',
    'Qwen3-VL-8B (L0-8, α=1.0)',
]
keys_ordered = ["cham", "liq", "emu_e", "emu_f", "bagel", "janus", "qwen"]

for m_idx, key in enumerate(keys_ordered):
    names, scores, baselines, deltas, _ = extracted[key]
    cats = all_cats[key]
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]
        if cat == "good":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=70, zorder=5,
                       marker=markers_m[m_idx], edgecolors='black', linewidths=0.5)
        elif cat == "low_base":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=30, zorder=3,
                       marker='D', edgecolors='gray', linewidths=0.3, alpha=0.3)
        else:
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=40, zorder=3,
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
                 alpha=0.6, linewidth=2.0,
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
              '7 configurations across 6 multimodal models',
              fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)
ax2.set_ylim(-100, 20)
ax2.legend(fontsize=8, loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{BASE}/seven_overlay_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/seven_overlay_figure.pdf', bbox_inches='tight')
print("Saved seven_overlay_figure.png/pdf")

# Summary
print(f"\n=== Summary Across All 7 Configurations ===")
header = f"{'Task':<16} {'Score':>5}"
for label in ['Cham', 'Liquid', 'Emu3-E', 'Emu3-F', 'BAGEL', 'Janus', 'Qwen']:
    header += f"  {label:>9}"
print(header)
print("-" * 95)
for i in range(len(c_names)):
    row = f"{c_names[i]:<16} {c_scores[i]:>5.1f}"
    for key in keys_ordered:
        row += f"  {extracted[key][3][i]*100:>+7.1f}pp"
    print(row)

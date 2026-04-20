"""
Plot spatial→logic intervention gradient across all 5 configurations:
Chameleon-7B (L0-7), Liquid_V1_7B (L21-27), Emu3-Chat Early (L0-7),
Emu3-Chat Final (L24-31), BAGEL-7B-MoT (L21-27).
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = './pilot/task_spectrum'

with open(f'{BASE}/7b_spectrum_results.json') as f:
    cham = json.load(f)
with open(f'{BASE}/liquid_spectrum_results.json') as f:
    liq = json.load(f)
with open(f'{BASE}/emu3_spectrum_results.json') as f:
    emu_e = json.load(f)
with open(f'{BASE}/emu3_spectrum_final_results.json') as f:
    emu_f = json.load(f)
with open(f'{BASE}/bagel_spectrum_results.json') as f:
    bagel = json.load(f)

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


c_names, c_scores, c_base, c_delta, c_interv = extract(cham)
l_names, l_scores, l_base, l_delta, l_interv = extract(liq)
ee_names, ee_scores, ee_base, ee_delta, ee_interv = extract(emu_e)
ef_names, ef_scores, ef_base, ef_delta, ef_interv = extract(emu_f)
bg_names, bg_scores, bg_base, bg_delta, bg_interv = extract(bagel)


def categorize(baselines, interv):
    cats = []
    for b, e in zip(baselines, interv):
        if b < 0.20:
            cats.append("low_base")
        else:
            cats.append("good")
    return cats


c_cats = categorize(c_base, c_interv)
l_cats = categorize(l_base, l_interv)
ee_cats = categorize(ee_base, ee_interv)
ef_cats = categorize(ef_base, ef_interv)
bg_cats = categorize(bg_base, bg_interv)

# Manually mark Liquid's collapsed tasks
for i, t in enumerate(task_order):
    if t in ("reasoning_about_colored_objects", "date_understanding") and l_interv[i] < 0.01:
        l_cats[i] = "collapsed"


# ── Five-panel figure ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(27, 5.5))

configs = [
    ("Chameleon-7B",      c_names,  c_scores,  c_base,  c_delta,  c_cats,  '#2166ac', "L0-7 (early, α=1.0)"),
    ("Liquid_V1_7B",      l_names,  l_scores,  l_base,  l_delta,  l_cats,  '#b2182b', "L21-27 (final, α=1.0)"),
    ("Emu3-Chat (Early)", ee_names, ee_scores, ee_base, ee_delta, ee_cats, '#1b7837', "L0-7 (α=0.10)"),
    ("Emu3-Chat (Final)", ef_names, ef_scores, ef_base, ef_delta, ef_cats, '#762a83', "L24-31 (α=0.50)"),
    ("BAGEL-7B-MoT",      bg_names, bg_scores, bg_base, bg_delta, bg_cats, '#e6550d', "L21-27 (final, α=0.50)"),
]

for ax_idx, (model_name, names, scores, baselines, deltas, cats, color_main, layers_label) in enumerate(configs):
    ax = axes[ax_idx]

    good_s, good_d = [], []
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]

        if cat == "good":
            color = '#d62728' if deltas[i] < -0.02 else '#2ca02c' if deltas[i] > 0.02 else '#999999'
            marker, size, alpha, ec = 'o', 120, 1.0, 'black'
            good_s.append(scores[i])
            good_d.append(d_pp)
        elif cat == "low_base":
            color, marker, size, alpha, ec = '#aaaaaa', 'D', 90, 0.6, 'gray'
        else:  # collapsed
            color, marker, size, alpha, ec = '#ff9999', 'X', 110, 0.7, '#d62728'

        ax.scatter(scores[i], d_pp, c=color, s=size, zorder=5,
                   marker=marker, edgecolors=ec, linewidths=0.8, alpha=alpha)

        offset_y = -4.5 if d_pp < 0 else 3
        if cat != "good":
            offset_y = 3
        ax.annotate(names[i], (scores[i], d_pp),
                    textcoords="offset points", xytext=(0, offset_y),
                    ha='center', fontsize=7, style='italic',
                    alpha=0.5 if cat != "good" else 1.0)

    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        y_line = np.polyval(z, x_line)
        ax.plot(x_line, y_line, '--', color=color_main, alpha=0.6, linewidth=2,
                label=f'slope={z[0]:.1f}pp/unit')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=10)
    if ax_idx == 0:
        ax.set_ylabel('Accuracy Change (pp)', fontsize=10)
    ax.set_title(f'{model_name}\n({layers_label})', fontsize=10, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-100, 20)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Text↔Visual Axis Intervention: Spatial→Logic Gradient Across 5 Configurations',
             fontsize=14, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(f'{BASE}/five_spectrum_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/five_spectrum_figure.pdf', bbox_inches='tight')
print("Saved five_spectrum_figure.png/pdf")


# ── Overlay figure with all 5 trend lines ────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(11, 7))

offsets = [-0.18, -0.09, 0.0, 0.09, 0.18]
markers_m = ['o', 's', '^', 'D', 'v']
colors_m = ['#2166ac', '#b2182b', '#1b7837', '#762a83', '#e6550d']
labels_m = [
    'Chameleon-7B (L0-7, α=1.0)',
    'Liquid_V1_7B (L21-27, α=1.0)',
    'Emu3-Chat Early (L0-7, α=0.10)',
    'Emu3-Chat Final (L24-31, α=0.50)',
    'BAGEL-7B-MoT (L21-27, α=0.50)',
]

all_data = [
    (c_names,  c_scores,  c_base,  c_delta,  c_cats),
    (l_names,  l_scores,  l_base,  l_delta,  l_cats),
    (ee_names, ee_scores, ee_base, ee_delta, ee_cats),
    (ef_names, ef_scores, ef_base, ef_delta, ef_cats),
    (bg_names, bg_scores, bg_base, bg_delta, bg_cats),
]

for m_idx, (names, scores, baselines, deltas, cats) in enumerate(all_data):
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]
        if cat == "good":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=85, zorder=5,
                       marker=markers_m[m_idx], edgecolors='black', linewidths=0.6)
        elif cat == "low_base":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=40, zorder=3,
                       marker='D', edgecolors='gray', linewidths=0.4, alpha=0.3)
        else:
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=50, zorder=3,
                       marker='X', edgecolors='gray', linewidths=0.4, alpha=0.3)

# Trend lines
x_line = np.linspace(-0.5, 5.5, 100)
for m_idx, (scores, deltas, cats) in enumerate([
    (c_scores, c_delta, c_cats),
    (l_scores, l_delta, l_cats),
    (ee_scores, ee_delta, ee_cats),
    (ef_scores, ef_delta, ef_cats),
    (bg_scores, bg_delta, bg_cats),
]):
    good = np.array([c == "good" for c in cats])
    if good.sum() >= 3:
        z = np.polyfit(scores[good], deltas[good]*100, 1)
        ax2.plot(x_line, np.polyval(z, x_line), '--', color=colors_m[m_idx],
                 alpha=0.6, linewidth=2.2,
                 label=f'{labels_m[m_idx]} — slope={z[0]:.1f}')

# Task labels at bottom
for i, name in enumerate(c_names):
    ax2.annotate(name, (c_scores[i], -97), ha='center', fontsize=8.5,
                 style='italic', color='#444444')

ax2.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
ax2.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax2.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax2.set_title('Text↔Visual Axis Intervention: Spatial→Logic Gradient\n'
              '5 configurations across 4 multimodal models',
              fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)
ax2.set_ylim(-100, 20)
ax2.legend(fontsize=8.5, loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{BASE}/five_overlay_figure.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{BASE}/five_overlay_figure.pdf', bbox_inches='tight')
print("Saved five_overlay_figure.png/pdf")

# Summary
print(f"\n=== Summary Across All 5 Configurations ===")
print(f"{'Task':<16} {'Score':>5}  {'Cham':>9} {'Liquid':>9} {'Emu3-E':>9} {'Emu3-F':>9} {'BAGEL':>9}")
print("-" * 75)
for i in range(len(c_names)):
    print(f"{c_names[i]:<16} {c_scores[i]:>5.1f}  "
          f"{c_delta[i]*100:>+7.1f}pp "
          f"{l_delta[i]*100:>+7.1f}pp "
          f"{ee_delta[i]*100:>+7.1f}pp "
          f"{ef_delta[i]*100:>+7.1f}pp "
          f"{bg_delta[i]*100:>+7.1f}pp")

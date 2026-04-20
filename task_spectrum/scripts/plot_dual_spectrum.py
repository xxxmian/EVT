"""
Plot spatial→logic intervention gradient for both Chameleon-7B and Liquid_V1_7B.
All data points shown; generation collapse and low-baseline marked differently.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load results
with open('./pilot/task_spectrum/7b_spectrum_results.json') as f:
    cham = json.load(f)
with open('./pilot/task_spectrum/liquid_spectrum_results.json') as f:
    liq = json.load(f)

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

# Categorize points:
# "good" = baseline >= 15% AND intervention didn't collapse
# "low_base" = baseline < 15%
# "collapsed" = intervention accuracy == 0 (generation collapse)
def categorize(baselines, interv, deltas):
    cats = []
    for b, e, d in zip(baselines, interv, deltas):
        if e < 0.01 and b > 0.10:  # collapsed to 0%
            cats.append("collapsed")
        elif b < 0.15:
            cats.append("low_base")
        else:
            cats.append("good")
    return cats

c_cats = categorize(c_base, c_interv, c_delta)
l_cats = categorize(l_base, l_interv, l_delta)

# ── Dual panel figure ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for ax_idx, (model_name, names, scores, baselines, deltas, cats, color_main, layers_label) in enumerate([
    ("Chameleon-7B", c_names, c_scores, c_base, c_delta, c_cats, '#2166ac', "L0-7 (early 25%)"),
    ("Liquid_V1_7B", l_names, l_scores, l_base, l_delta, l_cats, '#b2182b', "L21-27 (final 25%)"),
]):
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

        # Label
        offset_y = -4.5 if d_pp < 0 else 3
        if cat == "collapsed":
            offset_y = 3
        ax.annotate(names[i], (scores[i], d_pp),
                    textcoords="offset points", xytext=(0, offset_y),
                    ha='center', fontsize=8.5, style='italic',
                    alpha=0.5 if cat != "good" else 1.0)

    # Trend line on good points only
    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        y_line = np.polyval(z, x_line)
        ax.plot(x_line, y_line, '--', color=color_main, alpha=0.5, linewidth=2,
                label=f'trend (slope={z[0]:.1f}pp/unit)')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=11)
    ax.set_ylabel('Accuracy Change (pp)', fontsize=11)
    ax.set_title(f'{model_name}\n(intervene {layers_label})', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)

    # Legend
    ax.plot([], [], 'o', color='gray', markersize=7, markeredgecolor='black', label='viable task')
    ax.plot([], [], 'D', color='#aaaaaa', markersize=6, markeredgecolor='gray', label='low baseline (<15%)')
    ax.plot([], [], 'X', color='#ff9999', markersize=7, markeredgecolor='#d62728', label='generation collapse')
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Text↔Visual Axis Intervention: Spatial→Logic Gradient',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('./pilot/task_spectrum/dual_spectrum_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/dual_spectrum_figure.pdf',
            bbox_inches='tight')
print("Saved dual_spectrum_figure.png/pdf")

# ── Combined overlay figure ─────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 6))

# Plot all points
for i in range(len(c_names)):
    cat = c_cats[i]
    d_pp = c_delta[i] * 100
    if cat == "good":
        ax2.scatter(c_scores[i] - 0.08, d_pp, c='#2166ac', s=100, zorder=5,
                   marker='o', edgecolors='black', linewidths=0.8)
    elif cat == "low_base":
        ax2.scatter(c_scores[i] - 0.08, d_pp, c='#a0c4e8', s=70, zorder=4,
                   marker='D', edgecolors='gray', linewidths=0.8, alpha=0.6)
    else:
        ax2.scatter(c_scores[i] - 0.08, d_pp, c='#a0c4e8', s=80, zorder=4,
                   marker='X', edgecolors='#2166ac', linewidths=0.8, alpha=0.6)

for i in range(len(l_names)):
    cat = l_cats[i]
    d_pp = l_delta[i] * 100
    if cat == "good":
        ax2.scatter(l_scores[i] + 0.08, d_pp, c='#b2182b', s=100, zorder=5,
                   marker='s', edgecolors='black', linewidths=0.8)
    elif cat == "low_base":
        ax2.scatter(l_scores[i] + 0.08, d_pp, c='#e8a0a0', s=70, zorder=4,
                   marker='D', edgecolors='gray', linewidths=0.8, alpha=0.6)
    else:
        ax2.scatter(l_scores[i] + 0.08, d_pp, c='#e8a0a0', s=80, zorder=4,
                   marker='X', edgecolors='#b2182b', linewidths=0.8, alpha=0.6)

# Trend lines (on good points only)
c_good = np.array([c_cats[i] == "good" for i in range(len(c_cats))])
l_good = np.array([l_cats[i] == "good" for i in range(len(l_cats))])
x_line = np.linspace(-0.5, 5.5, 100)

if c_good.sum() >= 3:
    z_c = np.polyfit(c_scores[c_good], c_delta[c_good]*100, 1)
    ax2.plot(x_line, np.polyval(z_c, x_line), '--', color='#2166ac', alpha=0.6, linewidth=2,
             label=f'Chameleon-7B (slope={z_c[0]:.1f}pp/unit)')

if l_good.sum() >= 3:
    z_l = np.polyfit(l_scores[l_good], l_delta[l_good]*100, 1)
    ax2.plot(x_line, np.polyval(z_l, x_line), '--', color='#b2182b', alpha=0.6, linewidth=2,
             label=f'Liquid_V1_7B (slope={z_l[0]:.1f}pp/unit)')

# Task labels
for i in range(len(c_names)):
    d_both = [c_delta[i]*100]
    if l_cats[i] == "good":
        d_both.append(l_delta[i]*100)
    y_label = min(d_both) - 3.5
    ax2.annotate(c_names[i], (c_scores[i], y_label),
                ha='center', fontsize=8.5, style='italic', color='#444444')

ax2.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
ax2.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax2.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax2.set_title('Text↔Visual Axis Intervention Effect\nAcross Spatial→Logic Task Spectrum', fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)

# Legend with markers
ax2.plot([], [], 'o', color='#2166ac', markersize=7, markeredgecolor='black', label='_')
ax2.plot([], [], 's', color='#b2182b', markersize=7, markeredgecolor='black', label='_')
ax2.plot([], [], 'D', color='#cccccc', markersize=5, markeredgecolor='gray', label='low baseline')
ax2.plot([], [], 'X', color='#ddaaaa', markersize=7, markeredgecolor='gray', label='gen. collapse')
ax2.legend(fontsize=9, loc='lower left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./pilot/task_spectrum/combined_spectrum_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/combined_spectrum_figure.pdf',
            bbox_inches='tight')
print("Saved combined_spectrum_figure.png/pdf")

# Summary table
print("\n=== Summary ===")
print(f"{'Task':<16} {'Score':>5}  {'C7B base':>8} {'C7B Δ':>8}  {'Liq base':>8} {'Liq Δ':>8}")
print("-" * 68)
for i in range(len(c_names)):
    c_note = " *" if c_cats[i] != "good" else ""
    l_note = " ×" if l_cats[i] == "collapsed" else (" *" if l_cats[i] != "good" else "")
    print(f"{c_names[i]:<16} {c_scores[i]:>5.1f}  {c_base[i]:>7.1%} {c_delta[i]*100:>+7.1f}{c_note:2s}"
          f"  {l_base[i]:>7.1%} {l_delta[i]*100:>+7.1f}{l_note:2s}")
print("\n* = low baseline (<15%)  × = generation collapse")

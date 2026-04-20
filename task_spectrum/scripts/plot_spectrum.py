"""
Plot the spatial→logic intervention gradient figure for Chameleon-7B.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# Load results
with open('./pilot/task_spectrum/7b_spectrum_results.json') as f:
    data = json.load(f)

tasks = data["tasks"]

# Extract data
names = []
scores = []
baselines = []
earlies = []
deltas = []
delta_pcts = []

for t_name, t_info in tasks.items():
    names.append(t_info["short_name"])
    scores.append(t_info["spatial_score"])
    baselines.append(t_info["baseline_accuracy"])
    earlies.append(t_info["early_accuracy"])
    deltas.append(t_info["delta"])

scores = np.array(scores)
baselines = np.array(baselines)
earlies = np.array(earlies)
deltas = np.array(deltas)

# ── Figure 1: Δ accuracy vs spatial score ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.2, 1]})

# --- Panel A: Intervention effect gradient ---
ax = axes[0]

# Color by sign: red for drop, blue for increase
colors = ['#d62728' if d < -0.02 else '#2ca02c' if d > 0.02 else '#999999' for d in deltas]
# Mark low-baseline tasks
markers = ['o' if b > 0.20 else 'D' for b in baselines]

for i in range(len(names)):
    marker = markers[i]
    ax.scatter(scores[i], deltas[i]*100, c=colors[i], s=120, zorder=5,
               marker=marker, edgecolors='black', linewidths=0.8)
    # Label
    offset_y = -3.5 if deltas[i] < 0 else 2.5
    if names[i] == 'navigate':
        offset_y = 3
    ax.annotate(names[i], (scores[i], deltas[i]*100),
                textcoords="offset points", xytext=(0, offset_y),
                ha='center', fontsize=9, style='italic')

# Fit line on tasks with baseline > 20%
mask = baselines > 0.20
if mask.sum() >= 3:
    z = np.polyfit(scores[mask], deltas[mask]*100, 1)
    x_line = np.linspace(-0.5, 5.5, 100)
    y_line = np.polyval(z, x_line)
    ax.plot(x_line, y_line, '--', color='#555555', alpha=0.5, linewidth=1.5,
            label=f'trend (viable tasks)')

ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.5)
ax.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax.set_title('A. Text↔Visual Axis Intervention Effect\n(Chameleon-7B, L0-7, n=250)', fontsize=12)
ax.set_xlim(-0.5, 5.5)
ax.legend(fontsize=9, loc='lower left')

# Add annotation for low-baseline tasks
ax.plot([], [], 'D', color='gray', markersize=8, markeredgecolor='black',
        label='baseline < 20%')
ax.legend(fontsize=9, loc='lower left')

ax.grid(True, alpha=0.3)

# --- Panel B: Baseline vs Early accuracy (grouped bar) ---
ax2 = axes[1]

# Sort by spatial score descending
order = np.argsort(-scores)
x_pos = np.arange(len(names))
width = 0.35

bars1 = ax2.bar(x_pos - width/2, baselines[order]*100, width,
                label='Baseline', color='#4c72b0', edgecolor='black', linewidth=0.5)
bars2 = ax2.bar(x_pos + width/2, earlies[order]*100, width,
                label='Early (L0-7 intervened)', color='#dd8452', edgecolor='black', linewidth=0.5)

ax2.set_xticks(x_pos)
ax2.set_xticklabels([names[i] for i in order], rotation=30, ha='right', fontsize=9)
ax2.set_ylabel('Accuracy (%)', fontsize=11)
ax2.set_title('B. Accuracy: Baseline vs Intervention\n(Chameleon-7B, 0-shot CoT)', fontsize=12)
ax2.legend(fontsize=9)
ax2.set_ylim(0, 65)
ax2.grid(True, alpha=0.3, axis='y')

# Add delta labels on top
for i, idx in enumerate(order):
    d = deltas[idx] * 100
    y_max = max(baselines[idx], earlies[idx]) * 100
    sign = '+' if d >= 0 else ''
    color = '#d62728' if d < -2 else '#2ca02c' if d > 2 else '#666666'
    ax2.text(i, y_max + 2, f'{sign}{d:.1f}pp', ha='center', fontsize=8,
             fontweight='bold', color=color)

plt.tight_layout()
plt.savefig('./pilot/task_spectrum/spectrum_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/spectrum_figure.pdf',
            bbox_inches='tight')
print("Saved spectrum_figure.png and spectrum_figure.pdf")

# Print summary for the paper
print("\n=== Summary for Paper ===")
print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {'Early':>10} {'Δ (pp)':>10}")
print("-" * 58)
for i in order:
    print(f"{names[i]:<18} {scores[i]:>6} {baselines[i]:>9.1%} {earlies[i]:>9.1%} "
          f"{deltas[i]*100:>+9.1f}pp")

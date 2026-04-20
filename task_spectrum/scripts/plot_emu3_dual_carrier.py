"""
Emu3-Chat: Early (L0-7, α=0.10) vs Final (L24-31, α=0.50) double carrier comparison.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('./pilot/task_spectrum/emu3_spectrum_results.json') as f:
    early_data = json.load(f)
with open('./pilot/task_spectrum/emu3_spectrum_final_results.json') as f:
    final_data = json.load(f)

task_order = ["navigate", "relative_position", "reasoning_about_colored_objects",
              "temporal_simple", "date_understanding", "causal_judgement",
              "boolean_expressions"]


def extract(data):
    names, scores, baselines, deltas = [], [], [], []
    for t in task_order:
        info = data["tasks"][t]
        names.append(info["short_name"])
        scores.append(info["spatial_score"])
        baselines.append(info["baseline_accuracy"])
        deltas.append(info["delta"])
    return names, np.array(scores), np.array(baselines), np.array(deltas)


names, scores, e_base, e_delta = extract(early_data)
_, _, f_base, f_delta = extract(final_data)

viable = (e_base > 0.15) & (f_base > 0.15)

# ── Dual panel: Early vs Final ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

configs = [
    ("Early Carrier (L0-7, α=0.10)", e_delta, '#1b7837'),
    ("Final Carrier (L24-31, α=0.50)", f_delta, '#762a83'),
]

for ax_idx, (label, deltas, col) in enumerate(configs):
    ax = axes[ax_idx]

    good_s, good_d = [], []
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        if viable[i]:
            color = '#d62728' if deltas[i] < -0.02 else '#2ca02c' if deltas[i] > 0.02 else '#999999'
            marker, size, alpha, ec = 'o', 120, 1.0, 'black'
            good_s.append(scores[i])
            good_d.append(d_pp)
        else:
            color, marker, size, alpha, ec = '#aaaaaa', 'D', 80, 0.5, 'gray'

        ax.scatter(scores[i], d_pp, c=color, s=size, zorder=5,
                   marker=marker, edgecolors=ec, linewidths=0.8, alpha=alpha)
        offset_y = -4 if d_pp < 0 else 3
        ax.annotate(names[i], (scores[i], d_pp),
                    textcoords="offset points", xytext=(0, offset_y),
                    ha='center', fontsize=8.5, style='italic',
                    alpha=0.5 if not viable[i] else 1.0)

    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        ax.plot(x_line, np.polyval(z, x_line), '--', color=col, alpha=0.6, linewidth=2,
                label=f'trend (slope={z[0]:.1f}pp/unit)')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=11)
    if ax_idx == 0:
        ax.set_ylabel('Accuracy Change (pp)', fontsize=11)
    ax.set_title(f'{label}', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-50, 20)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Emu3-Chat: Double Carrier Structure\n'
             'Spatial information is encoded in BOTH early (L0-7) AND final (L24-31) blocks',
             fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('./pilot/task_spectrum/emu3_dual_carrier_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/emu3_dual_carrier_figure.pdf',
            bbox_inches='tight')
print("Saved emu3_dual_carrier_figure.png/pdf")

# ── Overlay panel ──────────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(9, 6))

for i in range(len(names)):
    e_pp = e_delta[i] * 100
    f_pp = f_delta[i] * 100
    if viable[i]:
        ax2.scatter(scores[i] - 0.08, e_pp, c='#1b7837', s=110, zorder=5,
                   marker='o', edgecolors='black', linewidths=0.8)
        ax2.scatter(scores[i] + 0.08, f_pp, c='#762a83', s=110, zorder=5,
                   marker='s', edgecolors='black', linewidths=0.8)
    else:
        ax2.scatter(scores[i] - 0.08, e_pp, c='#aac8aa', s=60, zorder=3,
                   marker='D', edgecolors='gray', linewidths=0.5, alpha=0.5)
        ax2.scatter(scores[i] + 0.08, f_pp, c='#c8aac8', s=60, zorder=3,
                   marker='D', edgecolors='gray', linewidths=0.5, alpha=0.5)

# Trend lines
x_line = np.linspace(-0.5, 5.5, 100)
for label, deltas, col, marker in [
    ('Early (L0-7, α=0.10)', e_delta, '#1b7837', 'o'),
    ('Final (L24-31, α=0.50)', f_delta, '#762a83', 's'),
]:
    if viable.sum() >= 3:
        z = np.polyfit(scores[viable], deltas[viable]*100, 1)
        ax2.plot(x_line, np.polyval(z, x_line), '--', color=col, alpha=0.6, linewidth=2.2,
                 label=f'{label} — slope={z[0]:.1f}pp/unit')

# Task labels
for i, name in enumerate(names):
    y_pos = min(e_delta[i], f_delta[i]) * 100 - 4
    ax2.annotate(name, (scores[i], y_pos), ha='center', fontsize=8.5,
                 style='italic', color='#444444')

ax2.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
ax2.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax2.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax2.set_title('Emu3-Chat Double Carrier: Early vs Final Block\n'
              'Two spatially-selective carriers, remarkably parallel effects',
              fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)
ax2.set_ylim(-50, 20)
ax2.legend(fontsize=10, loc='lower left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./pilot/task_spectrum/emu3_dual_carrier_overlay.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/emu3_dual_carrier_overlay.pdf',
            bbox_inches='tight')
print("Saved emu3_dual_carrier_overlay.png/pdf")

# Summary
print("\n=== Emu3 Double Carrier Summary ===")
print(f"{'Task':<16} {'Score':>5}  {'Baseline':>10} {'Early Δ':>10} {'Final Δ':>10}")
print("-" * 55)
for i in range(len(names)):
    v = "✓" if viable[i] else "†"
    print(f"{v} {names[i]:<14} {scores[i]:>5.1f}  {e_base[i]:>9.1%} "
          f"{e_delta[i]*100:>+8.1f}pp {f_delta[i]*100:>+8.1f}pp")

# Correlation
good_e = e_delta[viable]
good_f = f_delta[viable]
corr = np.corrcoef(good_e, good_f)[0, 1]
print(f"\nCorrelation between Early and Final effects (viable tasks): r={corr:.3f}")

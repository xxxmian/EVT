"""
Plot spatial→logic intervention gradient across three multimodal models:
Chameleon-7B, Liquid_V1_7B, Emu3-Chat.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load all three results
with open('./pilot/task_spectrum/7b_spectrum_results.json') as f:
    cham = json.load(f)
with open('./pilot/task_spectrum/liquid_spectrum_results.json') as f:
    liq = json.load(f)
with open('./pilot/task_spectrum/emu3_spectrum_results.json') as f:
    emu = json.load(f)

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
e_names, e_scores, e_base, e_delta, e_interv = extract(emu)


def categorize(baselines, interv):
    """Categorize each task as viable / low_base / collapsed.
    Only marks low_base automatically; 'collapsed' must be set manually
    (requires manual verification of gibberish output).
    """
    cats = []
    for b, e in zip(baselines, interv):
        if b < 0.20:  # Low baseline = unreliable
            cats.append("low_base")
        else:
            cats.append("good")
    return cats


c_cats = categorize(c_base, c_interv)
l_cats = categorize(l_base, l_interv)
e_cats = categorize(e_base, e_interv)

# Manually mark Liquid's colored_obj and date as "collapsed"
# (verified: intervention produces "miniatur miniatur..." gibberish)
for i, t in enumerate(task_order):
    if t in ("reasoning_about_colored_objects", "date_understanding") and l_interv[i] < 0.01:
        l_cats[i] = "collapsed"

# ── Triple panel figure ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

models = [
    ("Chameleon-7B", c_names, c_scores, c_base, c_delta, c_cats, '#2166ac', "L0-7, α=1.0"),
    ("Liquid_V1_7B", l_names, l_scores, l_base, l_delta, l_cats, '#b2182b', "L21-27, α=1.0"),
    ("Emu3-Chat",    e_names, e_scores, e_base, e_delta, e_cats, '#1b7837', "L0-7, α=0.10"),
]

for ax_idx, (model_name, names, scores, baselines, deltas, cats, color_main, layers_label) in enumerate(models):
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
                    ha='center', fontsize=8.5, style='italic',
                    alpha=0.5 if cat != "good" else 1.0)

    good_s, good_d = np.array(good_s), np.array(good_d)
    if len(good_s) >= 3:
        z = np.polyfit(good_s, good_d, 1)
        x_line = np.linspace(-0.5, 5.5, 100)
        y_line = np.polyval(z, x_line)
        ax.plot(x_line, y_line, '--', color=color_main, alpha=0.6, linewidth=2,
                label=f'trend (slope={z[0]:.1f})')

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Spatial Score', fontsize=11)
    if ax_idx == 0:
        ax.set_ylabel('Accuracy Change (pp)', fontsize=11)
    ax.set_title(f'{model_name}\n(intervene {layers_label})', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-50, 20)
    ax.legend(fontsize=8.5, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Text↔Visual Axis Intervention Across 3 Multimodal Models: Spatial→Logic Gradient',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('./pilot/task_spectrum/triple_spectrum_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/triple_spectrum_figure.pdf',
            bbox_inches='tight')
print("Saved triple_spectrum_figure.png/pdf")

# ── Overlay figure ──────────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(9, 6))

offsets = [-0.12, 0, 0.12]
markers_m = ['o', 's', '^']
colors_m = ['#2166ac', '#b2182b', '#1b7837']
labels_m = ['Chameleon-7B', 'Liquid_V1_7B', 'Emu3-Chat']

for m_idx, (names, scores, baselines, deltas, cats) in enumerate([
    (c_names, c_scores, c_base, c_delta, c_cats),
    (l_names, l_scores, l_base, l_delta, l_cats),
    (e_names, e_scores, e_base, e_delta, e_cats),
]):
    for i in range(len(names)):
        d_pp = deltas[i] * 100
        cat = cats[i]
        if cat == "good":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=100, zorder=5,
                       marker=markers_m[m_idx], edgecolors='black', linewidths=0.8)
        elif cat == "low_base":
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=60, zorder=3,
                       marker='D', edgecolors='gray', linewidths=0.5, alpha=0.35)
        else:  # collapsed
            ax2.scatter(scores[i] + offsets[m_idx], d_pp, c=colors_m[m_idx], s=70, zorder=3,
                       marker='X', edgecolors='gray', linewidths=0.5, alpha=0.35)

# Trend lines
x_line = np.linspace(-0.5, 5.5, 100)
for m_idx, (scores, deltas, cats, name) in enumerate([
    (c_scores, c_delta, c_cats, 'Chameleon-7B'),
    (l_scores, l_delta, l_cats, 'Liquid_V1_7B'),
    (e_scores, e_delta, e_cats, 'Emu3-Chat'),
]):
    good = np.array([c == "good" for c in cats])
    if good.sum() >= 3:
        z = np.polyfit(scores[good], deltas[good]*100, 1)
        ax2.plot(x_line, np.polyval(z, x_line), '--', color=colors_m[m_idx],
                 alpha=0.55, linewidth=2.2,
                 label=f'{name} (slope={z[0]:.1f}pp/unit)')

# Task labels (at top, staggered)
task_positions = {
    0: -32, 1: -32, 2: -32, 3: -32, 4: -32, 5: -32,
}
# Simpler: just label tasks along x-axis
for i, name in enumerate(c_names):
    y_pos = -33
    ax2.annotate(name, (c_scores[i], y_pos), ha='center', fontsize=8.5,
                style='italic', color='#444444')

ax2.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
ax2.set_xlabel('Spatial Score (5=pure spatial, 0=pure logic)', fontsize=11)
ax2.set_ylabel('Accuracy Change (pp) after Intervention', fontsize=11)
ax2.set_title('Text↔Visual Axis Intervention Effect\nConsistent Gradient Across 3 Multimodal Architectures',
              fontsize=13, fontweight='bold')
ax2.set_xlim(-0.5, 5.5)
ax2.set_ylim(-50, 20)
ax2.legend(fontsize=10, loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./pilot/task_spectrum/triple_overlay_figure.png',
            dpi=150, bbox_inches='tight')
plt.savefig('./pilot/task_spectrum/triple_overlay_figure.pdf',
            bbox_inches='tight')
print("Saved triple_overlay_figure.png/pdf")

# Summary
print("\n=== Summary Across All 3 Models ===")
print(f"{'Task':<16} {'Score':>5}  {'C7B':>10} {'Liquid':>10} {'Emu3':>10}")
print("-" * 58)
for i in range(len(c_names)):
    c_note = c_cats[i] if c_cats[i] != "good" else ""
    l_note = l_cats[i] if l_cats[i] != "good" else ""
    e_note = e_cats[i] if e_cats[i] != "good" else ""
    print(f"{c_names[i]:<16} {c_scores[i]:>5.1f}  "
          f"{c_delta[i]*100:>+7.1f}pp{'':3s} "
          f"{l_delta[i]*100:>+7.1f}pp{'':3s} "
          f"{e_delta[i]*100:>+7.1f}pp{'':3s}")

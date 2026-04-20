#!/usr/bin/env python3
"""Generate all analysis plots: spectrum, layer scan, alpha sweep, random control."""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["2B", "4B", "8B", "32B"]

TASK_ORDER = ["navigate", "relative_position", "reasoning_about_colored_objects",
              "temporal_simple", "date_understanding", "causal_judgement", "boolean_expressions"]
SHORT = {"navigate":"navigate", "relative_position":"relative_pos",
         "reasoning_about_colored_objects":"colored_obj", "temporal_simple":"temporal",
         "date_understanding":"date", "causal_judgement":"causal", "boolean_expressions":"boolean"}
SCORES = {"navigate":5, "relative_position":4, "reasoning_about_colored_objects":3,
           "temporal_simple":2, "date_understanding":1.5, "causal_judgement":1, "boolean_expressions":0}


def plot_spectrum():
    """4-panel spectrum plot like quad_spectrum_figure."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
    colors = ['#2166ac', '#e08214', '#1b7837', '#762a83']

    for ax_idx, (model, color) in enumerate(zip(MODELS, colors)):
        ax = axes[ax_idx]
        pattern = os.path.join(BASE, "results", model, f"spectrum_early_*.json")
        files = sorted(glob.glob(pattern))
        if not files:
            ax.set_title(f"Qwen3-VL {model}\n(no data)")
            continue
        with open(files[-1]) as f:
            data = json.load(f)

        scores, deltas, names = [], [], []
        for t in TASK_ORDER:
            if t not in data["tasks"]:
                continue
            info = data["tasks"][t]
            s = info["spatial_score"]
            d = info["delta"] * 100
            scores.append(s)
            deltas.append(d)
            names.append(info["short_name"])

            c = '#d62728' if d < -2 else '#2ca02c' if d > 2 else '#999999'
            ax.scatter(s, d, c=c, s=120, zorder=5, edgecolors='black', linewidths=0.8)
            offset_y = -4.5 if d < 0 else 3
            ax.annotate(info["short_name"], (s, d), textcoords="offset points",
                       xytext=(0, offset_y), ha='center', fontsize=8, style='italic')

        scores, deltas = np.array(scores), np.array(deltas)
        if len(scores) >= 3:
            z = np.polyfit(scores, deltas, 1)
            xx = np.linspace(-0.5, 5.5, 100)
            ax.plot(xx, np.polyval(z, xx), '--', color=color, alpha=0.6, linewidth=2,
                   label=f'slope={z[0]:.1f}pp/unit')

        layers = data.get("intervention_layers", [])
        block = data.get("block", "early")
        ax.axhline(0, color='black', linewidth=0.8, alpha=0.4)
        ax.set_xlabel('Spatial Score', fontsize=11)
        if ax_idx == 0:
            ax.set_ylabel('Accuracy Change (pp)', fontsize=11)
        ax.set_title(f'Qwen3-VL {model}\n({block}, α=1.0)', fontsize=11, fontweight='bold')
        ax.set_xlim(-0.5, 5.5)
        ax.legend(fontsize=8.5, loc='lower left')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Qwen3-VL Dense: Text↔Visual Axis Intervention — Spatial→Logic Gradient',
                fontsize=14, fontweight='bold', y=1.03)
    plt.tight_layout()
    out = os.path.join(BASE, "results", "spectrum_figure.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")


def plot_layer_scan():
    """Layer scan heatmap for available models."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    scan_tasks = ['navigate','boolean_expressions','reasoning_about_colored_objects','web_of_lies']
    task_short = ['navigate','boolean','colored_obj','web_lies']

    for ax_idx, model in enumerate(['2B','4B','8B']):
        ax = axes[ax_idx]
        pattern = os.path.join(BASE, "results", model, "layer_scan", "scan_*.json")
        files = sorted(glob.glob(pattern))
        if not files:
            ax.set_title(f"{model} — no data"); continue
        with open(files[-1]) as f:
            d = json.load(f)
        layers_data = d['layers']
        layer_ids = [e['layer'] for e in layers_data]
        mat = []
        for t in scan_tasks:
            row = []
            for e in layers_data:
                row.append(e['tasks'].get(t, {}).get('delta', 0) * 100)
            mat.append(row)
        mat = np.array(mat)
        im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-80, vmax=20,
                       interpolation='nearest')
        ax.set_yticks(range(len(task_short)))
        ax.set_yticklabels(task_short, fontsize=9)
        ax.set_xticks(range(0, len(layer_ids), max(1, len(layer_ids)//8)))
        ax.set_xticklabels([str(layer_ids[i]) for i in range(0, len(layer_ids), max(1, len(layer_ids)//8))], fontsize=8)
        ax.set_xlabel('Layer')
        ax.set_title(f'Qwen3-VL {model}', fontweight='bold')
        plt.colorbar(im, ax=ax, label='Δ accuracy (pp)')

    plt.suptitle('Single-Layer Intervention Scan (α=1.0)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(BASE, "results", "layer_scan_figure.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")


def plot_alpha_sweep():
    """Alpha dose-response curve for 8B."""
    path = os.path.join(BASE, "results", "8B", "alpha_sweep", "alpha_early_n150.json")
    if not os.path.exists(path):
        print("No 8B alpha sweep data"); return
    with open(path) as f:
        d = json.load(f)
    fig, ax = plt.subplots(figsize=(8, 5))
    tasks = list(d['sweeps'][0]['tasks'].keys())
    alphas = [s['alpha'] for s in d['sweeps']]
    task_colors = {'navigate':'#1f77b4', 'boolean_expressions':'#ff7f0e',
                   'reasoning_about_colored_objects':'#d62728', 'web_of_lies':'#2ca02c',
                   'temporal_sequences':'#9467bd', 'geometric_shapes':'#8c564b'}
    for t in tasks:
        accs = [s['tasks'][t]['accuracy'] * 100 for s in d['sweeps']]
        ax.plot(alphas, accs, 'o-', label=t[:20], color=task_colors.get(t, None), linewidth=2)
    ax.set_xlabel('α (intervention strength)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Qwen3-VL 8B — Alpha Sweep (early block)', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(BASE, "results", "alpha_sweep_figure.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")


def plot_random_control():
    """Bar chart comparing real axis vs random for all models."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax_idx, model in enumerate(MODELS):
        ax = axes[ax_idx]
        pattern = os.path.join(BASE, "results", model, "random_control", "random_*.json")
        files = sorted(glob.glob(pattern))
        if not files:
            ax.set_title(f"{model} — no data"); continue
        with open(files[-1]) as f:
            d = json.load(f)
        tasks = list(d['baseline'].keys())
        x = np.arange(len(tasks))
        real_d = [d['real_axis'][t]['delta'] * 100 for t in tasks]
        rand_d = [np.mean([r['tasks'][t]['delta'] for r in d['random_runs']]) * 100 for t in tasks]
        rand_s = [np.std([r['tasks'][t]['delta'] for r in d['random_runs']]) * 100 for t in tasks]
        ax.bar(x - 0.15, real_d, 0.3, label='Real axis', color='#d62728', edgecolor='black')
        ax.bar(x + 0.15, rand_d, 0.3, yerr=rand_s, label='Random (mean±σ)',
               color='#aaaaaa', edgecolor='black', capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([t[:12] for t in tasks], rotation=30, ha='right', fontsize=8)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_title(f'Qwen3-VL {model}', fontweight='bold')
        if ax_idx == 0:
            ax.set_ylabel('Δ accuracy (pp)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2, axis='y')
    plt.suptitle('Random Direction Control: Real Axis vs Random Projections', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(BASE, "results", "random_control_figure.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_spectrum()
    plot_layer_scan()
    plot_alpha_sweep()
    plot_random_control()

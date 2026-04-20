#!/usr/bin/env python3
"""Summary plot: spatial score × accuracy change, one panel per Qwen3-VL dense model.

Reads sweep_*.json from results/<MODEL>/diffmean/ for each model, aligns tasks against
a spatial-load ranking, and draws a 4-panel scatter of spatial_score × Δ_accuracy
at the best-effect layer block.
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ORDER = ["2B", "4B", "8B", "32B"]

# Spatial-load ranking — low = symbolic/textual, high = spatial-reasoning-heavy.
# Extend with additional BBH tasks automatically picked up by screening.
SPATIAL_SCORE = {
    "navigate": 5,
    "geometric_shapes": 5,
    "reasoning_about_colored_objects": 4,
    "tracking_shuffled_objects_three_objects": 3,
    "tracking_shuffled_objects_five_objects": 3,
    "logical_deduction_three_objects": 2,
    "temporal_sequences": 2,
    "web_of_lies": 1,
    "causal_judgement": 1,
    "sports_understanding": 1,
    "formal_fallacies": 0,
    "boolean_expressions": 0,
    "date_understanding": 1,
    "multistep_arithmetic_two": 0,
    "snarks": 1,
    "disambiguation_qa": 1,
    "hyperbaton": 1,
    "movie_recommendation": 1,
    "object_counting": 2,
    "penguins_in_a_table": 2,
    "word_sorting": 0,
    "dyck_languages": 0,
    "salient_translation_error_detection": 1,
    "ruin_names": 1,
    "logical_deduction_five_objects": 2,
    "logical_deduction_seven_objects": 2,
    "tracking_shuffled_objects_seven_objects": 3,
}


def load_model_results(model):
    """Return (baseline_dict, list of intervention entries) from the full-sweep JSON."""
    pattern = os.path.join(BASE_DIR, "results", model, "diffmean", "sweep_early-mid-late-final-all_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        # fall back to any sweep file
        files = sorted(glob.glob(os.path.join(BASE_DIR, "results", model, "diffmean", "sweep_*.json")))
    if not files:
        return None
    with open(files[-1]) as f:
        data = json.load(f)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", default="early",
                        help="Which intervention block to visualize (early|mid|late|final|all)")
    parser.add_argument("--out", default=os.path.join(BASE_DIR, "results", "summary_spatial_vs_delta.png"))
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

    for ax, model in zip(axes, MODEL_ORDER):
        data = load_model_results(model)
        if data is None:
            ax.set_title(f"{model} — no data")
            continue
        baseline = data.get("baseline", {})
        entry = None
        for e in data.get("interventions", []):
            if e["block"] == args.block:
                entry = e
                break
        if entry is None:
            ax.set_title(f"{model} — no {args.block} block")
            continue

        xs, ys, names = [], [], []
        for task, info in entry["tasks"].items():
            s = SPATIAL_SCORE.get(task)
            if s is None:
                continue
            delta = info["accuracy"] - baseline[task]["accuracy"]
            xs.append(s)
            ys.append(delta * 100)  # in pp
            names.append(task)

        xs = np.array(xs); ys = np.array(ys)
        ax.scatter(xs, ys, s=80, c="steelblue", edgecolor="k")
        for x, y, n in zip(xs, ys, names):
            ax.annotate(n[:18], (x, y), fontsize=7, xytext=(4, 2), textcoords="offset points")
        ax.axhline(0, color="grey", linewidth=0.6)
        # linear trend
        if len(xs) >= 3:
            coef = np.polyfit(xs, ys, 1)
            xx = np.linspace(min(xs) - 0.3, max(xs) + 0.3, 20)
            ax.plot(xx, np.polyval(coef, xx), color="red", linewidth=1.0, alpha=0.7)
        ax.set_title(f"Qwen3-VL {model}  [{args.block}]")
        ax.set_xlabel("spatial score (0 = text, 5 = spatial)")

    axes[0].set_ylabel("accuracy change after intervention (pp)")
    fig.suptitle("Qwen3-VL dense: text↔visual axis intervention — spatial load vs Δ accuracy")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()

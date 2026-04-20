#!/usr/bin/env python3
"""P1: BAGEL Random Direction Control.

Compare the real Gen-path DiffMean axis intervention against N random unit
vectors to establish direction specificity. This fills the gap in the
MASTER_REPORT where BAGEL's random control column is "—".

Uses the same configuration as the best result:
  - Gen path DiffMean axis (real COCO images)
  - Final layers L21-27
  - α=0.5
  - 5 core tasks (navigate, reasoning_about_colored_objects,
    boolean_expressions, logical_deduction_three_objects, hyperbaton)

Usage:
    CUDA_VISIBLE_DEVICES=0 python run_random_control.py --n_random 22 --n_samples 250
    CUDA_VISIBLE_DEVICES=0 python run_random_control.py --n_random 5 --n_samples 150  # fast
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

# Reuse everything from the existing intervention pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bagel_intervention import (
    load_bagel_model, register_hooks, remove_hooks,
    run_inference, extract_answer, check_answer,
    double_dissociation_test, TASK_META,
)

MODEL_PATH = "./LLMs/BAGEL-7B-MoT"
REAL_AXIS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "bagel_diffmean_gen_real_axis.pt")
DATA_DIR = "./BIG-Bench-Hard/bbh"

EVAL_TASKS = [
    "navigate",
    "reasoning_about_colored_objects",
    "boolean_expressions",
    "logical_deduction_three_objects",
    "hyperbaton",
]

INTERVENTION_LAYERS = list(range(21, 28))  # L21-27
ALPHA = 0.5
HOOK_POSITION = "layer"
HIDDEN_DIM = 3584


def load_task_data(task_name, n_samples):
    path = os.path.join(DATA_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:n_samples]


def eval_all_tasks(model, tokenizer, new_token_ids, n_samples, label):
    """Evaluate all core tasks, return per-task accuracy dict."""
    results = {}
    for task_name in EVAL_TASKS:
        examples = load_task_data(task_name, n_samples)
        meta = TASK_META[task_name]
        correct, _ = run_inference(
            model, tokenizer, new_token_ids, examples,
            meta["answer_type"], desc=f"  {task_name} ({label})")
        n = len(examples)
        acc = correct / max(1, n)
        results[task_name] = {"accuracy": acc, "correct": correct, "n": n}
        print(f"    {task_name}: {acc:.1%} ({correct}/{n})")
    return results


def generate_random_axes(n_layers, hidden_dim, rng):
    """Generate random unit vectors for each layer."""
    axes = {}
    for li in range(n_layers):
        v = torch.tensor(rng.standard_normal(hidden_dim), dtype=torch.float32)
        axes[li] = v / v.norm()
    return axes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_random", type=int, default=22)
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 70)
    print(f"BAGEL Random Direction Control")
    print(f"  layers: L{INTERVENTION_LAYERS[0]}-{INTERVENTION_LAYERS[-1]}")
    print(f"  alpha: {ALPHA}")
    print(f"  n_random: {args.n_random}")
    print(f"  n_samples: {args.n_samples}")
    print("=" * 70)

    # ── Load model ────────────────────────────────────────────────────────
    print("\nLoading BAGEL model ...")
    model, tokenizer, new_token_ids = load_bagel_model(MODEL_PATH)
    n_layers = len(model.language_model.model.layers)
    print(f"  {n_layers} layers, hidden_dim={HIDDEN_DIM}")

    # ── Load real axis ────────────────────────────────────────────────────
    print(f"\nLoading real axis from {REAL_AXIS_PATH} ...")
    real_axis_data = torch.load(REAL_AXIS_PATH, map_location="cpu")
    real_axes = real_axis_data["axes"]

    # ── Baseline ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE (no intervention)")
    print("=" * 70)
    baseline = eval_all_tasks(model, tokenizer, new_token_ids,
                              args.n_samples, "baseline")

    # ── Real axis intervention ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"REAL AXIS (Gen DiffMean, α={ALPHA})")
    print("=" * 70)
    handles = register_hooks(model, real_axes, INTERVENTION_LAYERS,
                             HOOK_POSITION, ALPHA)
    try:
        real_results = eval_all_tasks(model, tokenizer, new_token_ids,
                                      args.n_samples, "real_axis")
    finally:
        remove_hooks(handles)

    # ── Random direction runs ─────────────────────────────────────────────
    rng = np.random.default_rng(args.seed)
    random_runs = []

    for r in range(args.n_random):
        print(f"\n{'='*70}")
        print(f"RANDOM DIRECTION {r+1}/{args.n_random}")
        print("=" * 70)
        rand_axes = generate_random_axes(n_layers, HIDDEN_DIM, rng)
        handles = register_hooks(model, rand_axes, INTERVENTION_LAYERS,
                                 HOOK_POSITION, ALPHA)
        try:
            rr = eval_all_tasks(model, tokenizer, new_token_ids,
                                args.n_samples, f"random_{r}")
        finally:
            remove_hooks(handles)
        random_runs.append(rr)

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"SUMMARY: Real axis vs {args.n_random} random directions")
    print(f"{'='*80}")
    print(f"{'Task':<40} {'Base':>7} {'Real Δ':>8} {'Rand μΔ':>8} {'Rand σΔ':>8} {'z':>8}")
    print("-" * 80)

    spatial_real_deltas = []
    control_real_deltas = []
    spatial_rand_deltas_all = []
    control_rand_deltas_all = []

    for t in EVAL_TASKS:
        b = baseline[t]["accuracy"]
        real_d = real_results[t]["accuracy"] - b
        rand_deltas = [rr[t]["accuracy"] - b for rr in random_runs]
        mu = np.mean(rand_deltas)
        sigma = np.std(rand_deltas) if len(rand_deltas) > 1 else 0.01
        z = (real_d - mu) / max(sigma, 0.001)
        group = TASK_META[t]["group"]
        tag = "[S]" if group == "spatial" else "[C]"
        print(f"{t:<40} {b:>6.1%} {real_d:>+7.1%} {mu:>+7.1%} {sigma:>7.1%} {z:>+7.1f}  {tag}")

        if group == "spatial":
            spatial_real_deltas.append(real_d)
            spatial_rand_deltas_all.append(rand_deltas)
        elif group == "control":
            control_real_deltas.append(real_d)
            control_rand_deltas_all.append(rand_deltas)

    # DD comparison
    real_dd = np.mean(spatial_real_deltas) - np.mean(control_real_deltas)
    rand_dds = []
    for i in range(args.n_random):
        s = np.mean([spatial_rand_deltas_all[j][i] for j in range(len(spatial_real_deltas))])
        c = np.mean([control_rand_deltas_all[j][i] for j in range(len(control_real_deltas))])
        rand_dds.append(s - c)
    rand_dd_mu = np.mean(rand_dds)
    rand_dd_sigma = np.std(rand_dds) if len(rand_dds) > 1 else 0.01
    dd_z = (real_dd - rand_dd_mu) / max(rand_dd_sigma, 0.001)

    print(f"\n  DD (spatial - control):")
    print(f"    Real axis DD:    {real_dd:+.1%}")
    print(f"    Random mean DD:  {rand_dd_mu:+.1%} ± {rand_dd_sigma:.1%}")
    print(f"    DD z-score:      {dd_z:+.2f}")
    n_exceed = sum(1 for d in rand_dds if d >= real_dd)
    print(f"    Empirical p:     {n_exceed}/{args.n_random} = {n_exceed/args.n_random:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────
    output = {
        "experiment": "bagel_random_control",
        "config": {
            "intervention_layers": INTERVENTION_LAYERS,
            "alpha": ALPHA,
            "n_samples": args.n_samples,
            "n_random": args.n_random,
            "seed": args.seed,
            "real_axis_path": REAL_AXIS_PATH,
        },
        "baseline": baseline,
        "real_axis": real_results,
        "random_runs": random_runs,
        "summary": {
            "real_dd": real_dd,
            "rand_dd_mean": rand_dd_mu,
            "rand_dd_std": rand_dd_sigma,
            "dd_z": dd_z,
            "n_exceed": n_exceed,
            "empirical_p": n_exceed / args.n_random,
        },
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"bagel_random_control_n{args.n_samples}_r{args.n_random}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

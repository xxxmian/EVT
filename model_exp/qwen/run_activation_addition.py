#!/usr/bin/env python3
"""P0 Experiment: Activation Addition — reverse intervention on Qwen3-VL.

Instead of REMOVING the text↔visual axis (h - α·proj·axis), we ADD along it
(h + β·axis) to test whether amplifying the axis ENHANCES spatial reasoning.

If spatial tasks improve while control tasks remain stable → bidirectional
causal evidence that the axis encodes spatial information.

Design:
  - Model: Qwen3-VL-8B-Instruct (clear positive case from prior experiments)
  - Block: early (L0-8), the block with strongest spatial selectivity
  - Betas: 0.1, 0.3, 0.5, 1.0 (addition strength)
  - Tasks: navigate, reasoning_about_colored_objects (spatial)
           web_of_lies, boolean_expressions (control)

Two addition modes:
  Mode 1 — Projection amplification: h + β·(h·axis)·axis
            (amplify existing signal along axis)
  Mode 2 — Constant shift: h + β·axis
            (shift all hidden states toward text-side of axis)

Usage:
    python run_activation_addition.py --model 8B --gpu 0
    python run_activation_addition.py --model 8B --gpu 0 --mode shift
    python run_activation_addition.py --model 8B --gpu 0 --betas 0.1,0.3,0.5,1.0
"""
import argparse
import json
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks  # noqa: E402
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16

EVAL_TASKS = [
    "navigate",
    "reasoning_about_colored_objects",
    "web_of_lies",
    "boolean_expressions",
]

SPATIAL_TASKS = {"navigate", "reasoning_about_colored_objects"}
CONTROL_TASKS = {"web_of_lies", "boolean_expressions"}


def make_hook_amplify(axis, beta):
    """Mode 1: Amplify projection — h_new = h + β·(h·axis)·axis."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        h32 = h.to(torch.float32)
        proj = (h32 * ax).sum(-1, keepdim=True)
        h_mod = (h32 + beta * proj * ax).to(h.dtype)     # + instead of -
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def make_hook_shift(axis, beta):
    """Mode 2: Constant shift — h_new = h + β·axis (no projection)."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        h32 = h.to(torch.float32)
        h_mod = (h32 + beta * ax).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def make_hook_remove(axis, alpha):
    """Standard removal for comparison: h_new = h - α·(h·axis)·axis."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        h32 = h.to(torch.float32)
        proj = (h32 * ax).sum(-1, keepdim=True)
        h_mod = (h32 - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def eval_task(model, tokenizer, task_name, n_samples):
    demos, exs = get_demos(task_name, n_samples=n_samples)
    exs = exs[:n_samples]
    device = next(model.parameters()).device
    correct = 0
    for ex in tqdm(exs, desc=f"  {task_name}", leave=False):
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if is_correct(pred, ex["target"], task_name):
            correct += 1
    return correct / max(1, len(exs)), len(exs)


def eval_all(model, tokenizer, n_samples, label):
    print(f"\n  [{label}]")
    results = {}
    for t in EVAL_TASKS:
        acc, n = eval_task(model, tokenizer, t, n_samples)
        results[t] = {"accuracy": acc, "n": n}
        print(f"    {t:<40} {acc:.1%}  (n={n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="8B", choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--betas", default="0.1,0.3,0.5,1.0",
                        help="Comma-separated addition strengths.")
    parser.add_argument("--mode", default="amplify",
                        choices=["amplify", "shift"],
                        help="amplify: h+β(h·ax)ax; shift: h+β·ax")
    parser.add_argument("--block", default="early",
                        choices=["early", "mid"])
    parser.add_argument("--also_remove", action="store_true",
                        help="Also run standard removal (α=1.0) for comparison")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    hf_id = MODELS[args.model]["hf_id"]
    betas = [float(b) for b in args.betas.split(",")]

    print("=" * 70)
    print(f"Activation Addition: {hf_id}")
    print(f"  mode   = {args.mode}")
    print(f"  block  = {args.block}")
    print(f"  betas  = {betas}")
    print(f"  n      = {args.n_samples}")
    print("=" * 70)

    # Load model
    print("\nLoading model…")
    processor = AutoProcessor.from_pretrained(hf_id)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        hf_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    target_layers = blocks[args.block]
    print(f"  layers={num_layers}, target block={args.block} "
          f"(L{target_layers[0]}–{target_layers[-1]})")

    # Load axes
    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean",
                             "layer_axes.pt")
    all_axes = torch.load(axes_path, map_location="cpu")["axes"]
    print(f"  axes loaded: {all_axes.shape}")

    # ── Baseline ───────────────────────────────────���─────────────────────
    print("\n" + "=" * 70)
    print("BASELINE")
    print("=" * 70)
    baseline = eval_all(model, tokenizer, args.n_samples, "baseline")

    results = {
        "experiment": "activation_addition",
        "model": args.model,
        "hf_id": hf_id,
        "mode": args.mode,
        "block": args.block,
        "target_layers": [target_layers[0], target_layers[-1]],
        "n_samples": args.n_samples,
        "baseline": baseline,
        "additions": [],
    }

    # ── Standard removal for comparison ──────────────────────────────────
    if args.also_remove:
        print("\n" + "=" * 70)
        print("REMOVAL (α=1.0) — reference")
        print("=" * 70)
        hooks = []
        for li in target_layers:
            hooks.append(layers[li].register_forward_hook(
                make_hook_remove(all_axes[li], alpha=1.0)))
        try:
            removed = eval_all(model, tokenizer, args.n_samples, "remove α=1.0")
        finally:
            for h in hooks:
                h.remove()
        results["removal_a1"] = removed

    # ── Activation Addition sweeps ────────────────────────────────────────
    hook_factory = make_hook_amplify if args.mode == "amplify" else make_hook_shift

    for beta in betas:
        print(f"\n{'='*70}")
        print(f"ADDITION (��={beta}, mode={args.mode})")
        print("=" * 70)
        hooks = []
        for li in target_layers:
            hooks.append(layers[li].register_forward_hook(
                hook_factory(all_axes[li], beta)))
        try:
            added = eval_all(model, tokenizer, args.n_samples,
                             f"add β={beta}")
        finally:
            for h in hooks:
                h.remove()

        entry = {"beta": beta, "tasks": added}
        results["additions"].append(entry)

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"SUMMARY — Activation Addition ({args.mode}, {args.block} block)")
    print(f"{'='*80}")
    header = f"{'Task':<35} {'Base':>7}"
    if args.also_remove:
        header += f" {'Rem':>7}"
    for b in betas:
        header += f" {'β='+str(b):>7}"
    print(header)
    print("-" * (35 + 8 + (8 if args.also_remove else 0) + 8 * len(betas)))

    for t in EVAL_TASKS:
        b_acc = baseline[t]["accuracy"]
        row = f"{t:<35} {b_acc:>6.1%}"
        if args.also_remove:
            r_acc = removed[t]["accuracy"]
            row += f" {r_acc - b_acc:>+6.1%}"
        for entry in results["additions"]:
            a_acc = entry["tasks"][t]["accuracy"]
            row += f" {a_acc - b_acc:>+6.1%}"
        group = "S" if t in SPATIAL_TASKS else "C"
        row += f"  [{group}]"
        print(row)

    # Spatial vs Control summary
    print("\n  Group averages (Δ from baseline):")
    if args.also_remove:
        s_rem = sum(removed[t]["accuracy"] - baseline[t]["accuracy"]
                    for t in SPATIAL_TASKS) / len(SPATIAL_TASKS)
        c_rem = sum(removed[t]["accuracy"] - baseline[t]["accuracy"]
                    for t in CONTROL_TASKS) / len(CONTROL_TASKS)
        print(f"    Removal α=1.0:  spatial={s_rem:+.1%}, control={c_rem:+.1%}, "
              f"DD={s_rem - c_rem:+.1%}")
    for entry in results["additions"]:
        beta = entry["beta"]
        s_add = sum(entry["tasks"][t]["accuracy"] - baseline[t]["accuracy"]
                    for t in SPATIAL_TASKS) / len(SPATIAL_TASKS)
        c_add = sum(entry["tasks"][t]["accuracy"] - baseline[t]["accuracy"]
                    for t in CONTROL_TASKS) / len(CONTROL_TASKS)
        print(f"    Addition β={beta}:  spatial={s_add:+.1%}, control={c_add:+.1%}, "
              f"DD={s_add - c_add:+.1%}")

    # ���─ Save ──────────────────────────────────────��──────────────────────
    out_dir = os.path.join(BASE_DIR, "results", args.model, "activation_addition")
    os.makedirs(out_dir, exist_ok=True)
    beta_str = "-".join(str(b) for b in betas)
    suffix = f"{args.mode}_{args.block}_b{beta_str}_n{args.n_samples}"
    out_path = os.path.join(out_dir, f"{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

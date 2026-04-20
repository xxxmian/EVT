#!/usr/bin/env python3
"""P1: Visual vs Spatial task selectivity on Qwen3-VL-8B.

Tests whether the text↔visual axis selectively encodes SPATIAL reasoning
or broader VISUAL/PERCEPTUAL reasoning. Uses a wider task set:

  Spatial:     navigate, reasoning_about_colored_objects,
               tracking_shuffled_objects_three_objects
  Visual-nonspatial: object_counting, penguins_in_a_table, geometric_shapes
  Pure-logic:  boolean_expressions, web_of_lies, hyperbaton

If visual-nonspatial tasks are also affected → axis encodes "visual" not "spatial"
If only spatial tasks drop → axis is truly spatial-specific

Usage:
    CUDA_VISIBLE_DEVICES=0 python run_visual_vs_spatial.py --gpu 0 --n_samples 100
"""
import argparse
import json
import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16

# Broader task set with group annotations
TASK_GROUPS = {
    # Spatial tasks
    "navigate": "spatial",
    "reasoning_about_colored_objects": "spatial",
    "tracking_shuffled_objects_three_objects": "spatial",
    # Visual-nonspatial tasks (involve visual/perceptual concepts but not position tracking)
    "object_counting": "visual_nonspatial",
    "penguins_in_a_table": "visual_nonspatial",
    "geometric_shapes": "visual_nonspatial",
    # Pure logic controls
    "boolean_expressions": "logic",
    "web_of_lies": "logic",
    "hyperbaton": "logic",
}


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


def make_hook(axis, alpha):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="8B", choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--block", default="early")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    hf_id = MODELS[args.model]["hf_id"]
    print("=" * 70)
    print(f"Visual vs Spatial selectivity: {hf_id}")
    print(f"  block={args.block}, α={args.alpha}, n={args.n_samples}")
    print("=" * 70)

    processor = AutoProcessor.from_pretrained(hf_id)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        hf_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    target_layers = blocks[args.block]

    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")
    all_axes = torch.load(axes_path, map_location="cpu")["axes"]

    task_names = list(TASK_GROUPS.keys())

    # ── Baseline ──────────────────────────────────────────────────────────
    print("\nBASELINE:")
    baseline = {}
    for t in task_names:
        acc, n = eval_task(model, tokenizer, t, args.n_samples)
        baseline[t] = {"accuracy": acc, "n": n}
        print(f"  {t:<45} {acc:.1%} (n={n})")

    # ── Intervention ──────────────────────────────────────────────────────
    print(f"\nINTERVENTION ({args.block} block, α={args.alpha}):")
    hooks = []
    for li in target_layers:
        hooks.append(layers[li].register_forward_hook(make_hook(all_axes[li], args.alpha)))
    try:
        intervened = {}
        for t in task_names:
            acc, n = eval_task(model, tokenizer, t, args.n_samples)
            intervened[t] = {"accuracy": acc, "n": n}
            d = acc - baseline[t]["accuracy"]
            print(f"  {t:<45} {acc:.1%} (Δ={d:+.1%})")
    finally:
        for h in hooks:
            h.remove()

    # ── Summary by group ──────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY BY GROUP")
    print(f"{'='*80}")
    print(f"{'Task':<45} {'Group':<20} {'Base':>7} {'Δ':>8}")
    print("-" * 85)

    group_deltas = {"spatial": [], "visual_nonspatial": [], "logic": []}
    for t in task_names:
        b = baseline[t]["accuracy"]
        iv = intervened[t]["accuracy"]
        d = iv - b
        group = TASK_GROUPS[t]
        group_deltas[group].append(d)
        print(f"{t:<45} {group:<20} {b:>6.1%} {d:>+7.1%}")

    print(f"\n  Group averages:")
    for g in ["spatial", "visual_nonspatial", "logic"]:
        avg = sum(group_deltas[g]) / max(1, len(group_deltas[g]))
        print(f"    {g:<20} avg Δ = {avg:+.1%}")

    spatial_avg = sum(group_deltas["spatial"]) / max(1, len(group_deltas["spatial"]))
    visual_avg = sum(group_deltas["visual_nonspatial"]) / max(1, len(group_deltas["visual_nonspatial"]))
    logic_avg = sum(group_deltas["logic"]) / max(1, len(group_deltas["logic"]))

    print(f"\n  Selectivity tests:")
    print(f"    spatial vs logic:          {spatial_avg - logic_avg:+.1%}")
    print(f"    visual_nonspatial vs logic: {visual_avg - logic_avg:+.1%}")
    print(f"    spatial vs visual_nonspatial: {spatial_avg - visual_avg:+.1%}")

    # ── Save ──────────────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", args.model, "visual_vs_spatial")
    os.makedirs(out_dir, exist_ok=True)
    output = {
        "experiment": "visual_vs_spatial",
        "model": args.model, "block": args.block, "alpha": args.alpha,
        "n_samples": args.n_samples,
        "task_groups": TASK_GROUPS,
        "baseline": baseline, "intervened": intervened,
        "group_avg_deltas": {g: sum(d)/max(1,len(d)) for g, d in group_deltas.items()},
    }
    out_path = os.path.join(out_dir, f"{args.block}_a{args.alpha}_n{args.n_samples}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

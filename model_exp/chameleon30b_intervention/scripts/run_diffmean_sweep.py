#!/usr/bin/env python3
"""
DiffMean Per-Layer Intervention + Alpha Sweep for Chameleon-30B
===============================================================
Use per-layer DiffMean axes (from compute_diffmean_axes.py) for intervention.
Each layer gets its OWN axis computed from actual hidden states.

Sweep alpha values to find sweet spot where navigate drops but boolean stays.

Prerequisites:
    results/diffmean/layer_axes.pt (from compute_diffmean_axes.py)

Usage:
    # Single alpha, one block
    python run_diffmean_sweep.py --alpha 0.5 --block early --gpu 0,1

    # Alpha sweep on early block
    python run_diffmean_sweep.py --alpha 0.1,0.2,0.3,0.5,0.7,1.0 --block early --gpu 0,1

    # All blocks at one alpha
    python run_diffmean_sweep.py --alpha 0.3 --block all_blocks --gpu 0,1
"""

import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AXES_PATH = os.path.join(BASE_DIR, "results", "diffmean", "layer_axes.pt")

MAX_NEW_TOKENS = 10

# Layer blocks (30B has 48 layers)
BLOCKS = {
    "early": list(range(0, 8)),       # L0-7
    "early12": list(range(0, 12)),    # L0-11
    "mid": list(range(12, 24)),       # L12-23
    "late": list(range(24, 36)),      # L24-35
    "final": list(range(36, 48)),     # L36-47
    "all": list(range(0, 48)),        # L0-47
}

TASKS = ["navigate", "boolean_expressions"]

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

SKIP_INDICES = {"boolean_expressions": {0, 1, 2}}

FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    with open(path) as f:
        data = json.load(f)
    examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    shots = FEWSHOT[task_name]
    parts = [f"Q: {q}\nA: {a}" for q, a in shots]
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    text_lower = text.lower().strip()
    if task_name == "navigate":
        match = re.search(r'\b(yes|no)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    else:
        match = re.search(r'\b(true|false)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    match = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if match:
        return {"yes": "Yes", "no": "No", "true": "True", "false": "False"}[match.group(1)]
    return "no_match"


def make_hook_fn(axis_for_layer, alpha):
    """Each layer gets its own axis. Remove alpha fraction of projection."""
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_for_layer.to(dev).to(h.dtype)
        ax = _cache[dev]
        proj = (h.float() * ax.float()).sum(dim=-1, keepdim=True)
        h_mod = h.float() - alpha * proj * ax.float()
        return (h_mod.to(h.dtype),) + output[1:]

    return hook


def eval_task(model, tokenizer, task_name, n_samples):
    examples = load_task_data(task_name, n_samples)
    device = next(model.parameters()).device
    correct = 0
    no_match = 0
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if pred.lower() == ex["target"].lower():
            correct += 1
        if pred == "no_match":
            no_match += 1
    return correct / len(examples), no_match / len(examples), len(examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--alpha", type=str, required=True,
                        help="Comma-separated alpha values, e.g., '0.1,0.3,0.5,1.0'")
    parser.add_argument("--block", type=str, required=True,
                        choices=list(BLOCKS.keys()) + ["all_blocks"],
                        help="Layer block to intervene on")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    alphas = [float(x) for x in args.alpha.split(",")]

    # Determine blocks to test
    if args.block == "all_blocks":
        blocks_to_test = ["early", "mid", "late", "final"]
    else:
        blocks_to_test = [args.block]

    print("=" * 70)
    print("DiffMean Per-Layer Intervention (Chameleon-30B)")
    print(f"  Blocks: {blocks_to_test}")
    print(f"  Alphas: {alphas}")
    print(f"  N samples: {args.n_samples}")
    print("=" * 70)

    # Load axes
    print(f"\nLoading per-layer axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu")
    all_axes = axes_data["axes"]  # [48, 8192]
    print(f"  Loaded {all_axes.shape[0]} axes, dim={all_axes.shape[1]}")

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Baseline
    print(f"\n{'='*70}")
    print("Baseline (no intervention)")
    nav_base, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
    bool_base, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)
    print(f"  navigate:  {nav_base:.1%} ({int(nav_base*nav_n)}/{nav_n}), nm={nav_nm:.1%}")
    print(f"  boolean:   {bool_base:.1%} ({int(bool_base*bool_n)}/{bool_n}), nm={bool_nm:.1%}")

    all_results = [{"block": "baseline", "alpha": 0,
                    "navigate": nav_base, "boolean": bool_base,
                    "nav_nm": nav_nm, "bool_nm": bool_nm}]

    # Sweep
    for block_name in blocks_to_test:
        target_layers = BLOCKS[block_name]
        for alpha in alphas:
            print(f"\n{'='*70}")
            print(f"Block={block_name} (L{target_layers[0]}-{target_layers[-1]}), α={alpha}")

            # Register hooks — each layer gets its own axis
            hooks = []
            for layer_idx in target_layers:
                axis = all_axes[layer_idx]
                hook_fn = make_hook_fn(axis, alpha)
                h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
                hooks.append(h)

            nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
            bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)

            for h in hooks:
                h.remove()

            d_nav = nav_acc - nav_base
            d_bool = bool_acc - bool_base
            dd = d_nav - d_bool
            print(f"  navigate:  {nav_acc:.1%} (Δ={d_nav:+.1%}), nm={nav_nm:.1%}")
            print(f"  boolean:   {bool_acc:.1%} (Δ={d_bool:+.1%}), nm={bool_nm:.1%}")
            print(f"  DD: {dd:+.1%}")

            all_results.append({
                "block": block_name, "alpha": alpha,
                "layers": target_layers,
                "navigate": nav_acc, "boolean": bool_acc,
                "nav_nm": nav_nm, "bool_nm": bool_nm,
            })

    # Summary
    print(f"\n{'='*70}")
    print("DIFFMEAN INTERVENTION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Block':<10} {'α':>5} {'navigate':>10} {'boolean':>10} "
          f"{'Δ_nav':>8} {'Δ_bool':>8} {'DD':>8} {'nav_nm':>8} {'bool_nm':>9}")
    print("-" * 80)
    for r in all_results:
        d_nav = r["navigate"] - nav_base
        d_bool = r["boolean"] - bool_base
        dd = d_nav - d_bool
        print(f"{r['block']:<10} {r['alpha']:>5.2f} {r['navigate']:>9.1%} {r['boolean']:>9.1%} "
              f"{d_nav:>+7.1%} {d_bool:>+7.1%} {dd:>+7.1%} "
              f"{r['nav_nm']:>7.1%} {r['bool_nm']:>8.1%}")

    # Save
    out_dir = os.path.join(BASE_DIR, "results", "diffmean")
    os.makedirs(out_dir, exist_ok=True)
    blocks_str = "-".join(blocks_to_test)
    alphas_str = "-".join(f"{a:.2f}" for a in alphas)
    out_path = os.path.join(out_dir, f"sweep_{blocks_str}_a{alphas_str}_n{args.n_samples}.json")
    with open(out_path, "w") as f:
        json.dump({"n_samples": args.n_samples, "results": all_results}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

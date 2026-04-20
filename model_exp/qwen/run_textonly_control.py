#!/usr/bin/env python3
"""P0 Experiment: Text-only baseline control.

Apply Qwen3-VL's DiffMean axis to a text-only Qwen3 model (same architecture
family, no ViT/visual training). If the text-only model shows NO spatial
selectivity under the same intervention, this proves the effect originates
from multimodal training.

Design:
  Condition A — Qwen3-VL-8B + VL axis   (replication of known positive result)
  Condition B — Qwen3-8B   + VL axis     (text-only model, VL-derived axis)
  Condition C — Qwen3-8B   + random axis (sanity check)

If B shows no spatial selectivity while A does → causal attribution to
multimodal training is established.

Usage:
    # Run text-only control (Qwen3-8B with VL axis)
    python run_textonly_control.py --condition textonly --gpu 0

    # Replication on VL model
    python run_textonly_control.py --condition vl --gpu 0

    # Random axis control on text-only model
    python run_textonly_control.py --condition random --gpu 0 --n_random 5
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16

# ── Model configs ──��──────────────────────────────────────────────────────
VL_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
TEXT_MODEL_ID = "./LLMs/Qwen3-8B"  # Base model (same arch: 36L, d=4096)

# Both 8B models have 36 layers, hidden_dim=4096
EXPECTED_NUM_LAYERS = 36
EXPECTED_HIDDEN_DIM = 4096

# Core evaluation tasks: spatial + control
EVAL_TASKS = [
    "navigate",
    "reasoning_about_colored_objects",
    "web_of_lies",
    "boolean_expressions",
]


def load_vl_axes(model_size="8B"):
    """Load pre-computed per-layer DiffMean axes from Qwen3-VL experiments."""
    axes_path = os.path.join(BASE_DIR, "results", model_size, "diffmean", "layer_axes.pt")
    data = torch.load(axes_path, map_location="cpu")
    return data["axes"]  # [num_layers, hidden_dim]


def make_hook(axis, alpha=1.0):
    """Projection removal hook (same as run_intervention.py)."""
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
    """Evaluate one BBH task, return (accuracy, n)."""
    demos, exs = get_demos(task_name, n_samples=n_samples)
    exs = exs[:n_samples]
    device = next(model.parameters()).device
    correct = 0
    for ex in tqdm(exs, desc=f"  {task_name}", leave=False):
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if is_correct(pred, ex["target"], task_name):
            correct += 1
    return correct / max(1, len(exs)), len(exs)


def eval_all(model, tokenizer, n_samples, label):
    """Evaluate all core tasks, return dict of results."""
    print(f"\n  [{label}]")
    results = {}
    for t in EVAL_TASKS:
        acc, n = eval_task(model, tokenizer, t, n_samples)
        results[t] = {"accuracy": acc, "n": n}
        print(f"    {t:<40} {acc:.1%}  (n={n})")
    return results


def run_with_hooks(model, tokenizer, layers, axes, target_layer_ids, alpha,
                   n_samples, label):
    """Register hooks, evaluate, remove hooks."""
    hooks = []
    for li in target_layer_ids:
        hooks.append(layers[li].register_forward_hook(make_hook(axes[li], alpha)))
    try:
        return eval_all(model, tokenizer, n_samples, label)
    finally:
        for h in hooks:
            h.remove()


def get_early_layers(num_layers):
    """First quarter of layers (matches Qwen3-VL intervention protocol)."""
    q = num_layers // 4
    return list(range(0, q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True,
                        choices=["vl", "textonly", "random"],
                        help="vl: Qwen3-VL + VL axis; "
                             "textonly: Qwen3 (text) + VL axis; "
                             "random: Qwen3 (text) + random axes")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--n_random", type=int, default=5,
                        help="Number of random direction runs (condition=random)")
    parser.add_argument("--block", default="early",
                        choices=["early", "mid"],
                        help="Layer block to intervene on")
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoTokenizer, AutoModelForCausalLM

    # ── Load VL axes (always needed for conditions vl and textonly) ────────
    vl_axes = load_vl_axes("8B")
    print(f"VL axes loaded: shape {vl_axes.shape}")
    assert vl_axes.shape[0] == EXPECTED_NUM_LAYERS
    assert vl_axes.shape[1] == EXPECTED_HIDDEN_DIM

    # ── Load model ──────���─────────────────────────────────────────────────
    if args.condition == "vl":
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        hf_id = VL_MODEL_ID
        print(f"\nLoading VL model: {hf_id}")
        processor = AutoProcessor.from_pretrained(hf_id)
        tokenizer = processor.tokenizer
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            hf_id, dtype=torch.bfloat16, device_map="auto")
        model.eval()
        layers = model.model.language_model.layers
    else:
        hf_id = TEXT_MODEL_ID
        print(f"\nLoading text-only model: {hf_id}")
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, dtype=torch.bfloat16, device_map="auto")
        model.eval()
        layers = model.model.layers

    num_layers = len(layers)
    if hasattr(model.config, "text_config"):
        hidden_dim = model.config.text_config.hidden_size
    else:
        hidden_dim = model.config.hidden_size
    print(f"  num_layers={num_layers}, hidden_dim={hidden_dim}")

    assert num_layers == EXPECTED_NUM_LAYERS, \
        f"Layer mismatch: {num_layers} != {EXPECTED_NUM_LAYERS}"
    assert hidden_dim == EXPECTED_HIDDEN_DIM, \
        f"Hidden dim mismatch: {hidden_dim} != {EXPECTED_HIDDEN_DIM}"

    # ── Determine target layers ───────────────────────────────────────────
    q = num_layers // 4
    block_map = {
        "early": list(range(0, q)),
        "mid": list(range(q, 2 * q)),
    }
    target_layers = block_map[args.block]
    print(f"  target block: {args.block} → layers {target_layers[0]}–{target_layers[-1]}")

    # ── Baseline ────────���─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE (no intervention)")
    print("=" * 70)
    baseline = eval_all(model, tokenizer, args.n_samples, "baseline")

    # ── Intervention ───────────────��──────────────────────────────────────
    results = {
        "experiment": "textonly_control",
        "condition": args.condition,
        "model_id": hf_id,
        "block": args.block,
        "target_layers": [target_layers[0], target_layers[-1]],
        "alpha": args.alpha,
        "n_samples": args.n_samples,
        "baseline": baseline,
    }

    if args.condition in ("vl", "textonly"):
        print("\n" + "=" * 70)
        print(f"INTERVENTION: {args.condition} model + VL axis "
              f"(α={args.alpha}, {args.block} block)")
        print("=" * 70)
        intervened = run_with_hooks(model, tokenizer, layers, vl_axes,
                                   target_layers, args.alpha, args.n_samples,
                                   f"{args.condition}+VL_axis")
        results["vl_axis"] = intervened

        # Print delta summary
        print(f"\n{'Task':<40} {'Baseline':>10} {'Intervened':>10} {'��':>10}")
        print("-" * 75)
        for t in EVAL_TASKS:
            b = baseline[t]["accuracy"]
            iv = intervened[t]["accuracy"]
            d = iv - b
            print(f"{t:<40} {b:>9.1%} {iv:>9.1%} {d:>+9.1%}")

    elif args.condition == "random":
        print("\n" + "=" * 70)
        print(f"RANDOM DIRECTION CONTROL ({args.n_random} runs, "
              f"α={args.alpha}, {args.block} block)")
        print("=" * 70)

        # Also run with VL axis for direct comparison
        print("\n--- Real VL axis ---")
        intervened = run_with_hooks(model, tokenizer, layers, vl_axes,
                                   target_layers, args.alpha, args.n_samples,
                                   "textonly+VL_axis")
        results["vl_axis"] = intervened

        # Random runs
        rng = np.random.default_rng(42)
        random_runs = []
        for r in range(args.n_random):
            print(f"\n--- Random direction {r+1}/{args.n_random} ---")
            rand_axes = torch.zeros_like(vl_axes)
            for li in range(num_layers):
                v = torch.tensor(rng.standard_normal(hidden_dim),
                                 dtype=torch.float32)
                rand_axes[li] = v / v.norm()
            run_result = run_with_hooks(
                model, tokenizer, layers, rand_axes, target_layers,
                args.alpha, args.n_samples, f"random_{r}")
            random_runs.append(run_result)

        results["random_runs"] = random_runs

        # Summary table
        print(f"\n{'='*80}")
        print(f"SUMMARY: VL axis vs {args.n_random} random directions on TEXT-ONLY model")
        print(f"{'='*80}")
        print(f"{'Task':<35} {'VL Δ':>8} {'Rand μΔ':>8} {'Rand σΔ':>8} {'z':>8}")
        print("-" * 75)
        for t in EVAL_TASKS:
            b = baseline[t]["accuracy"]
            vl_d = intervened[t]["accuracy"] - b
            rand_deltas = [rr[t]["accuracy"] - b for rr in random_runs]
            mu = np.mean(rand_deltas)
            sigma = np.std(rand_deltas) if len(rand_deltas) > 1 else 0.01
            z = (vl_d - mu) / max(sigma, 0.001)
            print(f"{t:<35} {vl_d:>+7.1%} {mu:>+7.1%} {sigma:>7.1%} {z:>+7.1f}")

    # ��─ Save ──────────────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", "textonly_control")
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"{args.condition}_{args.block}_a{args.alpha}_n{args.n_samples}"
    out_path = os.path.join(out_dir, f"{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

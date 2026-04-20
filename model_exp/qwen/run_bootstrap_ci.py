#!/usr/bin/env python3
"""P2: Bootstrap confidence intervals for key intervention conditions.

Runs 5 bootstrap resamples (with replacement from n=150 samples) on
the most important conditions to estimate DD score variance.

Models/conditions:
  - Qwen3-VL-8B early block α=1.0 (known DD between colored_obj and web_of_lies)
  - Chameleon-7B L0-7 α=1.0 (known DD between navigate and boolean)

Usage:
    CUDA_VISIBLE_DEVICES=0 python run_bootstrap_ci.py --model 8B --gpu 0 --n_boot 5
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16

EVAL_TASKS = ["navigate", "reasoning_about_colored_objects",
              "web_of_lies", "boolean_expressions"]
SPATIAL = {"navigate", "reasoning_about_colored_objects"}
CONTROL = {"web_of_lies", "boolean_expressions"}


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


def eval_single(model, tokenizer, task_name, examples):
    """Evaluate on given examples, return per-example correctness list."""
    device = next(model.parameters()).device
    demos, _ = get_demos(task_name, n_samples=0)
    results = []
    for ex in examples:
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        results.append(1 if is_correct(pred, ex["target"], task_name) else 0)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="8B", choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--n_boot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    hf_id = MODELS[args.model]["hf_id"]
    print("=" * 70)
    print(f"Bootstrap CI: {hf_id}, n_boot={args.n_boot}")
    print("=" * 70)

    processor = AutoProcessor.from_pretrained(hf_id)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        hf_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    target_layers = blocks["early"]

    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")
    all_axes = torch.load(axes_path, map_location="cpu")["axes"]

    # Load all examples once
    from bbh_tasks import get_demos as gd
    all_examples = {}
    for t in EVAL_TASKS:
        _, exs = gd(t, n_samples=args.n_samples)
        all_examples[t] = exs[:args.n_samples]

    # ── Run baseline + intervention on full dataset ──────────────────────
    print("\nFull dataset evaluation:")
    baseline_correct = {}
    for t in EVAL_TASKS:
        print(f"  Baseline {t}...")
        baseline_correct[t] = eval_single(model, tokenizer, t, all_examples[t])
        acc = sum(baseline_correct[t]) / len(baseline_correct[t])
        print(f"    acc={acc:.1%}")

    # Register hooks
    hooks = []
    for li in target_layers:
        hooks.append(layers[li].register_forward_hook(make_hook(all_axes[li], 1.0)))

    interv_correct = {}
    for t in EVAL_TASKS:
        print(f"  Intervention {t}...")
        interv_correct[t] = eval_single(model, tokenizer, t, all_examples[t])
        acc = sum(interv_correct[t]) / len(interv_correct[t])
        print(f"    acc={acc:.1%}")

    for h in hooks:
        h.remove()

    # ── Bootstrap resampling ─────────────────────────────────────────────
    rng = np.random.default_rng(args.seed)
    n = args.n_samples
    dd_scores = []

    for b in range(args.n_boot):
        idx = rng.choice(n, size=n, replace=True)
        spatial_deltas = []
        control_deltas = []
        for t in EVAL_TASKS:
            b_acc = np.mean([baseline_correct[t][i] for i in idx])
            i_acc = np.mean([interv_correct[t][i] for i in idx])
            delta = i_acc - b_acc
            if t in SPATIAL:
                spatial_deltas.append(delta)
            else:
                control_deltas.append(delta)
        dd = np.mean(spatial_deltas) - np.mean(control_deltas)
        dd_scores.append(dd)

    dd_mean = np.mean(dd_scores)
    dd_std = np.std(dd_scores)
    dd_ci_lo = np.percentile(dd_scores, 2.5)
    dd_ci_hi = np.percentile(dd_scores, 97.5)

    # ── Point estimate ───────────────────────────────────────────────────
    point_spatial = np.mean([np.mean(interv_correct[t]) - np.mean(baseline_correct[t])
                            for t in SPATIAL])
    point_control = np.mean([np.mean(interv_correct[t]) - np.mean(baseline_correct[t])
                            for t in CONTROL])
    point_dd = point_spatial - point_control

    print(f"\n{'='*70}")
    print(f"BOOTSTRAP RESULTS (n_boot={args.n_boot})")
    print(f"{'='*70}")
    for t in EVAL_TASKS:
        b_acc = np.mean(baseline_correct[t])
        i_acc = np.mean(interv_correct[t])
        print(f"  {t:<40} base={b_acc:.1%}  interv={i_acc:.1%}  Δ={i_acc-b_acc:+.1%}")
    print(f"\n  Point DD:      {point_dd:+.1%}")
    print(f"  Bootstrap DD:  {dd_mean:+.1%} ± {dd_std:.1%}")
    print(f"  95% CI:        [{dd_ci_lo:+.1%}, {dd_ci_hi:+.1%}]")
    print(f"  All {args.n_boot} resamples negative: {all(d < 0 for d in dd_scores)}")

    # ── Save ─────────────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", args.model, "bootstrap")
    os.makedirs(out_dir, exist_ok=True)
    output = {
        "model": args.model, "n_samples": n, "n_boot": args.n_boot,
        "point_dd": point_dd, "bootstrap_dd_mean": dd_mean,
        "bootstrap_dd_std": dd_std, "ci_95": [dd_ci_lo, dd_ci_hi],
        "dd_scores": dd_scores,
        "per_task": {t: {"baseline_acc": np.mean(baseline_correct[t]),
                         "interv_acc": np.mean(interv_correct[t])}
                     for t in EVAL_TASKS},
    }
    out_path = os.path.join(out_dir, f"boot_n{n}_b{args.n_boot}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

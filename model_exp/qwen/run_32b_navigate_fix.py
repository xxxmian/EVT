#!/usr/bin/env python3
"""Rerun 32B navigate with fixed prompt format (explicit 'Answer Yes or No only').

Also reruns navigate for intervention blocks to get corrected Δ values.
"""
import argparse, json, os, re, sys, torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks, load_model_and_processor
from bbh_tasks import load_task

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEWSHOT = [
    ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
    ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
    ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
]


def build_prompt_fixed(test_input):
    parts = [f"Q: {q}\nA: {a}" for q, a in FEWSHOT]
    parts.append(f"Q: {test_input}\nAnswer with Yes or No only.\nA:")
    return "\n\n".join(parts)


def make_hook(axis, alpha=1.0):
    cache = {}
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        proj = (h.float() * ax).sum(-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod
    return hook


def eval_navigate(model, tokenizer, n_samples):
    exs = load_task("navigate", n_samples=n_samples, skip_first=3)[:n_samples]
    device = next(model.parameters()).device
    correct = 0
    for ex in tqdm(exs, desc="  navigate", leave=False):
        prompt = build_prompt_fixed(ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=16, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).lower()
        m = re.search(r'\b(yes|no)\b', gen)
        if m and m.group(1).capitalize() == ex["target"]:
            correct += 1
    return correct / max(1, len(exs)), len(exs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=150)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    model, processor = load_model_and_processor("32B")
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)

    axes_path = os.path.join(BASE_DIR, "results", "32B", "diffmean", "layer_axes.pt")
    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]

    results = {"task": "navigate", "prompt_fix": "Answer with Yes or No only",
               "n_samples": args.n_samples, "baseline": {}, "interventions": []}

    # Baseline
    print("Baseline (fixed prompt):")
    acc, n = eval_navigate(model, tokenizer, args.n_samples)
    results["baseline"] = {"accuracy": acc, "n": n}
    print(f"  navigate: {acc:.1%} (n={n})")
    baseline_acc = acc

    # Intervention on each block
    for block_name in ["early", "mid", "late", "final"]:
        target = blocks[block_name]
        print(f"\n[{block_name} L{target[0]}-{target[-1]} α=1.0]")
        hooks = []
        for li in target:
            hooks.append(layers[li].register_forward_hook(make_hook(all_axes[li], 1.0)))
        acc, n = eval_navigate(model, tokenizer, args.n_samples)
        delta = acc - baseline_acc
        print(f"  navigate: {acc:.1%} (Δ={delta:+.1%})")
        results["interventions"].append({
            "block": block_name, "layers": [target[0], target[-1]],
            "accuracy": acc, "delta": delta
        })
        for h in hooks:
            h.remove()

    # Also test random control (1 random direction)
    import numpy as np
    rng = np.random.default_rng(42)
    hidden_dim = model.config.text_config.hidden_size
    print("\nRandom direction control:")
    target = blocks["early"]
    random_axes = [torch.tensor(rng.standard_normal(hidden_dim), dtype=torch.float32) for _ in range(num_layers)]
    random_axes = [v / v.norm() for v in random_axes]
    hooks = []
    for li in target:
        hooks.append(layers[li].register_forward_hook(make_hook(random_axes[li], 1.0)))
    acc, n = eval_navigate(model, tokenizer, args.n_samples)
    delta = acc - baseline_acc
    print(f"  navigate (random early): {acc:.1%} (Δ={delta:+.1%})")
    results["random_early"] = {"accuracy": acc, "delta": delta}
    for h in hooks:
        h.remove()

    # Summary
    print(f"\n{'='*60}")
    print(f"32B NAVIGATE — FIXED PROMPT RESULTS (n={args.n_samples})")
    print(f"{'='*60}")
    print(f"{'Condition':<25} {'Accuracy':>10} {'Δ':>10}")
    print(f"{'Baseline':<25} {results['baseline']['accuracy']:>9.1%}")
    for e in results["interventions"]:
        print(f"{e['block']:<25} {e['accuracy']:>9.1%} {e['delta']:>+9.1%}")
    print(f"{'random (early)':<25} {results['random_early']['accuracy']:>9.1%} {results['random_early']['delta']:>+9.1%}")

    out_path = os.path.join(BASE_DIR, "results", "32B", "navigate_fixed_prompt.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

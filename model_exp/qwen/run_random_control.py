#!/usr/bin/env python3
"""Random direction control: project out N random unit vectors (same norm/block)
and compare accuracy change to the real text↔visual axis.

Usage:
    python run_random_control.py --model 8B --gpu 0 --block early --n_random 5
"""
import argparse, json, os, sys, torch, numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks, load_model_and_processor
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16
CORE_TASKS = ["navigate", "boolean_expressions", "reasoning_about_colored_objects",
              "web_of_lies"]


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


def eval_task(model, tokenizer, task_name, n_samples):
    demos, exs = get_demos(task_name, n_samples=n_samples)
    exs = exs[:n_samples]
    device = next(model.parameters()).device
    correct = 0
    for ex in tqdm(exs, desc=f"  {task_name[:20]}", leave=False):
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if is_correct(pred, ex["target"], task_name):
            correct += 1
    return correct / max(1, len(exs)), len(exs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--block", default="early")
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--n_random", type=int, default=5)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model, "random_control")
    os.makedirs(out_dir, exist_ok=True)
    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")

    tasks = CORE_TASKS
    screen_path = os.path.join(BASE_DIR, "results", args.model, "screening.json")
    if os.path.exists(screen_path):
        with open(screen_path) as f:
            viable = set(json.load(f)["selected_for_intervention"])
        tasks = [t for t in tasks if t in viable]

    print(f"Random control: {hf_id}, block={args.block}, n_random={args.n_random}")
    model, processor = load_model_and_processor(args.model)
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    target = blocks[args.block]
    hidden_dim = model.config.text_config.hidden_size

    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]

    results = {"model": args.model, "block": args.block, "n_samples": args.n_samples,
               "n_random": args.n_random, "baseline": {}, "real_axis": {}, "random_runs": []}

    # Baseline
    print("\nBaseline:")
    for t in tasks:
        acc, n = eval_task(model, tokenizer, t, args.n_samples)
        results["baseline"][t] = {"accuracy": acc, "n": n}
        print(f"    {t:<35} {acc:.1%}")

    # Real axis
    print("\nReal text↔visual axis:")
    hooks = []
    for li in target:
        hooks.append(layers[li].register_forward_hook(make_hook(all_axes[li])))
    for t in tasks:
        acc, n = eval_task(model, tokenizer, t, args.n_samples)
        results["real_axis"][t] = {"accuracy": acc, "n": n,
                                    "delta": acc - results["baseline"][t]["accuracy"]}
        print(f"    {t:<35} {acc:.1%}  Δ={acc - results['baseline'][t]['accuracy']:+.1%}")
    for h in hooks:
        h.remove()

    # Random directions
    rng = np.random.default_rng(42)
    for r in range(args.n_random):
        print(f"\nRandom direction #{r+1}:")
        # Generate random unit vectors per layer
        random_axes = []
        for li in range(num_layers):
            v = torch.tensor(rng.standard_normal(hidden_dim), dtype=torch.float32)
            v = v / v.norm()
            random_axes.append(v)

        hooks = []
        for li in target:
            hooks.append(layers[li].register_forward_hook(make_hook(random_axes[li])))
        run_result = {"seed": r, "tasks": {}}
        for t in tasks:
            acc, n = eval_task(model, tokenizer, t, args.n_samples)
            run_result["tasks"][t] = {"accuracy": acc, "n": n,
                                      "delta": acc - results["baseline"][t]["accuracy"]}
            print(f"    {t:<35} {acc:.1%}  Δ={acc - results['baseline'][t]['accuracy']:+.1%}")
        for h in hooks:
            h.remove()
        results["random_runs"].append(run_result)

    # Summary
    print(f"\n{'='*70}")
    print(f"RANDOM CONTROL SUMMARY — {args.model} {args.block}")
    print(f"{'='*70}")
    print(f"{'Task':<35} {'Real Δ':>8} {'Random mean Δ':>14} {'Random std':>12}")
    for t in tasks:
        real_d = results["real_axis"][t]["delta"]
        rand_ds = [r["tasks"][t]["delta"] for r in results["random_runs"]]
        print(f"{t:<35} {real_d:>+7.1%} {np.mean(rand_ds):>+13.1%} {np.std(rand_ds):>11.1%}")

    out_path = os.path.join(out_dir, f"random_{args.block}_n{args.n_samples}_r{args.n_random}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

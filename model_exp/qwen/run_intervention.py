#!/usr/bin/env python3
"""Per-layer DiffMean intervention + BBH eval for Qwen3-VL dense models.

Pipeline:
  1. load per-layer axes from results/<model>/diffmean/layer_axes.pt
  2. run baseline on a set of BBH tasks (text-only few-shot)
  3. for each layer block × alpha, hook the matching text LM layers to project out
     `alpha * (h · axis) * axis` from their output
  4. save all results to results/<model>/diffmean/sweep_<suffix>.json
"""
import argparse
import json
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks, load_model_and_processor  # noqa: E402
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16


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


def eval_task(model, tokenizer, task_name, n_samples):
    demos, exs = get_demos(task_name, n_samples=n_samples)
    exs = exs[:n_samples]
    device = next(model.parameters()).device
    correct = 0
    for ex in tqdm(exs, desc=f"  {task_name}", leave=False):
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
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--alphas", default="1.0",
                        help="Comma-separated alpha values (strength of axis removal).")
    parser.add_argument("--blocks", default="early,mid,late,final,all")
    parser.add_argument("--tasks", required=True,
                        help="Comma-separated BBH task names to evaluate.")
    parser.add_argument("--baseline_only", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model, "diffmean")
    os.makedirs(out_dir, exist_ok=True)
    axes_path = os.path.join(out_dir, "layer_axes.pt")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    alphas = [float(a) for a in args.alphas.split(",")]
    blocks_req = [b.strip() for b in args.blocks.split(",") if b.strip()]

    print("=" * 70)
    print(f"Intervention run: {hf_id}")
    print(f"  tasks = {tasks}")
    print(f"  blocks = {blocks_req}")
    print(f"  alphas = {alphas}")
    print(f"  n_samples = {args.n_samples}")
    print("=" * 70)

    print("\nLoading model…")
    model, processor = load_model_and_processor(args.model)
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    print(f"  num_layers = {num_layers}")

    results = {"model": args.model, "hf_id": hf_id, "n_samples": args.n_samples,
               "num_layers": num_layers, "baseline": {}, "interventions": []}

    # Baseline
    print("\nBaseline:")
    baseline_acc = {}
    for t in tasks:
        acc, n = eval_task(model, tokenizer, t, args.n_samples)
        baseline_acc[t] = acc
        results["baseline"][t] = {"accuracy": acc, "n": n}
        print(f"  {t:<35} {acc:.1%}  (n={n})")

    if args.baseline_only:
        pass
    else:
        print(f"\nLoading axes from {axes_path}…")
        axes_data = torch.load(axes_path, map_location="cpu")
        all_axes = axes_data["axes"]
        assert all_axes.shape[0] == num_layers, \
            f"axes layer count {all_axes.shape[0]} != model {num_layers}"

        for block_name in blocks_req:
            if block_name not in blocks:
                print(f"  skipping unknown block {block_name}")
                continue
            target_layers = blocks[block_name]
            for alpha in alphas:
                print(f"\n[{block_name} L{target_layers[0]}-{target_layers[-1]} α={alpha}]")
                hooks = []
                for li in target_layers:
                    hooks.append(layers[li].register_forward_hook(
                        make_hook(all_axes[li], alpha)))
                try:
                    entry = {"block": block_name, "alpha": alpha,
                             "layers": [target_layers[0], target_layers[-1]], "tasks": {}}
                    for t in tasks:
                        acc, n = eval_task(model, tokenizer, t, args.n_samples)
                        d = acc - baseline_acc[t]
                        entry["tasks"][t] = {"accuracy": acc, "delta": d}
                        print(f"    {t:<35} {acc:.1%}  (Δ={d:+.1%})")
                    results["interventions"].append(entry)
                finally:
                    for h in hooks:
                        h.remove()

    suffix = "baseline" if args.baseline_only else f"{'-'.join(blocks_req)}_a{'-'.join(str(a) for a in alphas)}_n{args.n_samples}"
    out_path = os.path.join(out_dir, f"sweep_{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

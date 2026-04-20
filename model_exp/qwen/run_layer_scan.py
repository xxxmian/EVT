#!/usr/bin/env python3
"""Layer scan: single-layer intervention on each layer, measuring Δ accuracy.

Usage:
    python run_layer_scan.py --model 8B --gpu 0 --n_samples 100
"""
import argparse, json, os, sys, torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, load_model_and_processor
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16
CORE_TASKS = ["navigate", "boolean_expressions", "reasoning_about_colored_objects", "web_of_lies"]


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
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--step", type=int, default=1, help="Scan every N-th layer")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model, "layer_scan")
    os.makedirs(out_dir, exist_ok=True)
    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")

    tasks = CORE_TASKS
    screen_path = os.path.join(BASE_DIR, "results", args.model, "screening.json")
    if os.path.exists(screen_path):
        with open(screen_path) as f:
            viable = set(json.load(f)["selected_for_intervention"])
        tasks = [t for t in tasks if t in viable]

    print(f"Layer scan: {hf_id}, tasks={tasks}")
    model, processor = load_model_and_processor(args.model)
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)

    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]

    results = {"model": args.model, "n_samples": args.n_samples,
               "num_layers": num_layers, "step": args.step,
               "baseline": {}, "layers": []}

    # Baseline
    print("Baseline:")
    for t in tasks:
        acc, n = eval_task(model, tokenizer, t, args.n_samples)
        results["baseline"][t] = {"accuracy": acc, "n": n}
        print(f"    {t:<35} {acc:.1%}")

    # Per-layer scan
    scan_layers = list(range(0, num_layers, args.step))
    for li in scan_layers:
        print(f"\n[Layer {li}/{num_layers}]")
        hook = layers[li].register_forward_hook(make_hook(all_axes[li]))
        entry = {"layer": li, "tasks": {}}
        for t in tasks:
            acc, n = eval_task(model, tokenizer, t, args.n_samples)
            delta = acc - results["baseline"][t]["accuracy"]
            entry["tasks"][t] = {"accuracy": acc, "delta": delta}
            print(f"    {t:<35} {acc:.1%}  Δ={delta:+.1%}")
        hook.remove()
        results["layers"].append(entry)

    out_path = os.path.join(out_dir, f"scan_n{args.n_samples}_s{args.step}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Alpha sweep: vary intervention strength on best block for one model.

Usage:
    python run_alpha_sweep.py --model 8B --gpu 0 --block mid --n_samples 150
"""
import argparse, json, os, sys, torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks, load_model_and_processor
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_NEW_TOKENS = 16
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
CORE_TASKS = ["navigate", "boolean_expressions", "reasoning_about_colored_objects",
              "web_of_lies", "temporal_sequences", "geometric_shapes"]


def make_hook(axis, alpha):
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
    parser.add_argument("--tasks", default=None, help="Comma-separated tasks; default=CORE_TASKS")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model, "alpha_sweep")
    os.makedirs(out_dir, exist_ok=True)
    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")

    tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else CORE_TASKS
    screen_path = os.path.join(BASE_DIR, "results", args.model, "screening.json")
    if os.path.exists(screen_path):
        with open(screen_path) as f:
            viable = set(json.load(f)["selected_for_intervention"])
        tasks = [t for t in tasks if t in viable]

    print(f"Alpha sweep: {hf_id}, block={args.block}, tasks={tasks}")
    model, processor = load_model_and_processor(args.model)
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)
    blocks = layer_blocks(num_layers)
    target = blocks[args.block]

    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]

    results = {"model": args.model, "block": args.block, "layers": [target[0], target[-1]],
               "n_samples": args.n_samples, "sweeps": []}

    for alpha in ALPHAS:
        print(f"\n[α={alpha}]")
        hooks = []
        if alpha > 0:
            for li in target:
                hooks.append(layers[li].register_forward_hook(make_hook(all_axes[li], alpha)))
        entry = {"alpha": alpha, "tasks": {}}
        for t in tasks:
            acc, n = eval_task(model, tokenizer, t, args.n_samples)
            entry["tasks"][t] = {"accuracy": acc, "n": n}
            print(f"    {t:<35} {acc:.1%}")
        for h in hooks:
            h.remove()
        results["sweeps"].append(entry)

    out_path = os.path.join(out_dir, f"alpha_{args.block}_n{args.n_samples}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

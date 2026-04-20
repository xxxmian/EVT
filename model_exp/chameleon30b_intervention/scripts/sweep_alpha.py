"""
Sweep intervention strength α on navigate + boolean_expressions.
h_modified = h - α * (h·axis) * axis

Quick pilot: n=50, L0-11, α ∈ {1, 5, 10, 20, 50, 100}
Goal: find α where navigate drops but boolean_expressions stays.
"""
import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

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

SKIP_INDICES = {"boolean_expressions": {0, 1, 2}}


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


def compute_axis(model):
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt = embed[RESERVED_END:]
    axis = txt.mean(0) - vis.mean(0)
    return axis / axis.norm()


def make_hook_fn(axis_cpu, alpha):
    _cache = {}
    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev).to(h.dtype)
        ax = _cache[dev]
        proj = (h * ax).sum(dim=-1, keepdim=True)
        h_mod = h - alpha * proj * ax
        return (h_mod,) + output[1:]
    return hook


def eval_task(model, tokenizer, task_name, n_samples):
    examples = load_task_data(task_name, n_samples)
    device = next(model.parameters()).device
    correct = 0
    for ex in examples:
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
        gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if pred.lower() == ex["target"].lower():
            correct += 1
    return correct / len(examples), len(examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--layers", type=str, default="0-12",
                        help="Layer range, e.g., '0-12' or '0-48'")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Parse layer range
    start, end = map(int, args.layers.split("-"))
    target_layers = list(range(start, end))

    alphas = [1, 5, 10, 20, 50, 100]

    print(f"Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    axis = compute_axis(model)
    print(f"Axis computed, layers {target_layers[0]}-{target_layers[-1]}, "
          f"n={args.n_samples}")

    # Baseline (no hooks)
    print(f"\n{'='*70}")
    print(f"α=0 (baseline)")
    nav_acc, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
    bool_acc, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)
    print(f"  navigate: {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n})")
    print(f"  boolean:  {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n})")

    results = [{"alpha": 0, "navigate": nav_acc, "boolean": bool_acc}]

    for alpha in alphas:
        print(f"\n{'='*70}")
        print(f"α={alpha}, layers {target_layers[0]}-{target_layers[-1]}")

        # Register hooks
        hooks = []
        hook_fn = make_hook_fn(axis, alpha)
        for idx in target_layers:
            h = model.model.layers[idx].register_forward_hook(hook_fn)
            hooks.append(h)

        nav_acc, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
        bool_acc, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)

        for h in hooks:
            h.remove()

        print(f"  navigate: {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n})")
        print(f"  boolean:  {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n})")
        results.append({"alpha": alpha, "navigate": nav_acc, "boolean": bool_acc})

    # Summary
    print(f"\n{'='*70}")
    print(f"ALPHA SWEEP SUMMARY (layers {target_layers[0]}-{target_layers[-1]}, n={args.n_samples})")
    print(f"{'='*70}")
    print(f"{'α':>6} {'navigate':>10} {'boolean':>10} {'Δ_nav':>10} {'Δ_bool':>10} {'DD':>10}")
    print("-" * 60)
    base_nav = results[0]["navigate"]
    base_bool = results[0]["boolean"]
    for r in results:
        d_nav = r["navigate"] - base_nav
        d_bool = r["boolean"] - base_bool
        dd = d_nav - d_bool
        print(f"{r['alpha']:>6} {r['navigate']:>9.1%} {r['boolean']:>9.1%} "
              f"{d_nav:>+9.1%} {d_bool:>+9.1%} {dd:>+9.1%}")

    # Save
    out_path = os.path.join(BASE_DIR, "results",
                            f"alpha_sweep_L{target_layers[0]}-{target_layers[-1]}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"layers": target_layers, "n_samples": args.n_samples,
                    "results": results}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

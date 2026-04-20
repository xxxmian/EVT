#!/usr/bin/env python3
"""
Probe-Guided Intervention for Chameleon-30B
============================================
1. Collect hidden states from navigate (spatial) and boolean_expressions (non-spatial)
2. Train a linear probe at each layer to distinguish spatial vs non-spatial
3. Use the probe's weight direction to intervene
4. Evaluate whether intervention selectively hurts spatial tasks

Key: probe training examples and evaluation examples are disjoint.

Usage:
    python run_probe_intervention.py --gpu 0,1 --n_probe 80 --n_eval 150
"""

import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 10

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

ALL_TASKS = ["navigate", "boolean_expressions"]


def load_task_data(task_name, n_samples=None):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    with open(path) as f:
        data = json.load(f)
    examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    if n_samples:
        examples = examples[:n_samples]
    return examples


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


# ─── Phase 1: Collect hidden states ─────────────────────────────────────────
def collect_hidden_states(model, tokenizer, task_name, examples, target_layers):
    """Run forward pass and collect hidden states at the last token position."""
    device = next(model.parameters()).device
    layer_states = {l: [] for l in target_layers}
    captured = {}

    def make_capture_hook(layer_idx):
        def hook(module, input, output):
            # output[0] shape: (batch, seq_len, hidden_dim)
            h = output[0][:, -1, :].detach().cpu().float()  # last token
            captured[layer_idx] = h
        return hook

    # Register capture hooks
    hooks = []
    for l in target_layers:
        h = model.model.layers[l].register_forward_hook(make_capture_hook(l))
        hooks.append(h)

    for ex in tqdm(examples, desc=f"  Collecting {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        captured.clear()
        with torch.no_grad():
            model(input_ids)  # forward only, no generation needed
        for l in target_layers:
            layer_states[l].append(captured[l].squeeze(0))

    for h in hooks:
        h.remove()

    # Stack into tensors
    for l in target_layers:
        layer_states[l] = torch.stack(layer_states[l])  # (n_examples, hidden_dim)

    return layer_states


# ─── Phase 2: Train probes ──────────────────────────────────────────────────
def train_probes(nav_states, bool_states, target_layers):
    """Train logistic regression probe at each layer.

    Label: 1 = navigate (spatial), 0 = boolean (non-spatial)
    Returns: dict of {layer: (probe, accuracy, direction)}
    """
    probes = {}
    for l in target_layers:
        X_nav = nav_states[l].numpy()
        X_bool = bool_states[l].numpy()
        X = np.concatenate([X_nav, X_bool], axis=0)
        y = np.concatenate([np.ones(len(X_nav)), np.zeros(len(X_bool))])

        # L2 logistic regression
        clf = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')

        # Cross-val accuracy
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
        cv_acc = cv_scores.mean()

        # Fit on all data to get direction
        clf.fit(X, y)
        direction = clf.coef_[0]  # (hidden_dim,)
        direction = direction / np.linalg.norm(direction)

        probes[l] = {
            "probe": clf,
            "cv_accuracy": cv_acc,
            "cv_std": cv_scores.std(),
            "direction": torch.from_numpy(direction.astype(np.float32)),
        }

    return probes


# ─── Phase 3: Intervene using probe direction ───────────────────────────────
def make_probe_hook_fn(direction_cpu, alpha=1.0):
    """Remove projection onto probe direction from hidden states."""
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        device = h.device
        if device not in _cache:
            _cache[device] = direction_cpu.to(device).to(h.dtype)
        d = _cache[device]
        proj = (h * d).sum(dim=-1, keepdim=True)
        h_modified = h - alpha * proj * d
        return (h_modified,) + output[1:]

    return hook


def eval_task(model, tokenizer, task_name, examples):
    device = next(model.parameters()).device
    correct = 0
    no_match = 0
    for ex in tqdm(examples, desc=f"  Eval {task_name}"):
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
    parser.add_argument("--n_probe", type=int, default=80,
                        help="Examples per task for probe training")
    parser.add_argument("--n_eval", type=int, default=150,
                        help="Examples per task for intervention evaluation")
    parser.add_argument("--alphas", type=str, default="1,2,3",
                        help="Intervention strengths to try")
    parser.add_argument("--probe_layers", type=str, default="all",
                        help="Layers to probe: 'all', 'every4', or '0,4,8,...'")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    alphas = [float(x) for x in args.alphas.split(",")]

    # Determine probe layers
    n_layers = 48  # 30B
    if args.probe_layers == "all":
        probe_layers = list(range(n_layers))
    elif args.probe_layers == "every4":
        probe_layers = list(range(0, n_layers, 4))
    else:
        probe_layers = [int(x) for x in args.probe_layers.split(",")]

    print("=" * 70)
    print("Probe-Guided Intervention (Chameleon-30B)")
    print(f"  Probe training: {args.n_probe} examples/task")
    print(f"  Evaluation:     {args.n_eval} examples/task")
    print(f"  Probe layers:   {len(probe_layers)} layers")
    print(f"  Alphas:         {alphas}")
    print("=" * 70)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Load data — split into probe and eval sets (disjoint)
    total_needed = args.n_probe + args.n_eval
    nav_all = load_task_data("navigate", total_needed)
    bool_all = load_task_data("boolean_expressions", total_needed)

    nav_probe = nav_all[:args.n_probe]
    nav_eval = nav_all[args.n_probe:args.n_probe + args.n_eval]
    bool_probe = bool_all[:args.n_probe]
    bool_eval = bool_all[args.n_probe:args.n_probe + args.n_eval]

    print(f"\nData split:")
    print(f"  Probe: {len(nav_probe)} navigate + {len(bool_probe)} boolean = {len(nav_probe)+len(bool_probe)}")
    print(f"  Eval:  {len(nav_eval)} navigate + {len(bool_eval)} boolean = {len(nav_eval)+len(bool_eval)}")

    # ─── Phase 1: Collect hidden states ──────────────────────────
    print(f"\n{'='*70}")
    print("Phase 1: Collecting hidden states for probe training")
    print(f"{'='*70}")

    nav_states = collect_hidden_states(model, tokenizer, "navigate", nav_probe, probe_layers)
    bool_states = collect_hidden_states(model, tokenizer, "boolean_expressions", bool_probe, probe_layers)

    # ─── Phase 2: Train probes ───────────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 2: Training linear probes")
    print(f"{'='*70}")

    probes = train_probes(nav_states, bool_states, probe_layers)

    print(f"\n{'Layer':>6} {'CV Acc':>8} {'±std':>6}")
    print("-" * 24)
    best_layer = None
    best_acc = 0
    for l in probe_layers:
        p = probes[l]
        print(f"  L{l:<4} {p['cv_accuracy']:>7.1%} ±{p['cv_std']:.3f}")
        if p['cv_accuracy'] > best_acc:
            best_acc = p['cv_accuracy']
            best_layer = l

    print(f"\nBest probe: L{best_layer} ({best_acc:.1%})")

    # Decide which layers to use for intervention
    # Use layers where probe accuracy > 60% (above chance)
    good_layers = [l for l in probe_layers if probes[l]['cv_accuracy'] > 0.60]
    print(f"Layers with probe acc > 60%: {good_layers}")

    # ─── Phase 3: Intervention ───────────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 3: Probe-guided intervention")
    print(f"{'='*70}")

    # Baseline (no hooks)
    print(f"\nBaseline (no intervention):")
    nav_base, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", nav_eval)
    bool_base, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", bool_eval)
    print(f"  navigate:  {nav_base:.1%} ({int(nav_base*nav_n)}/{nav_n})")
    print(f"  boolean:   {bool_base:.1%} ({int(bool_base*bool_n)}/{bool_n})")

    results = [{"condition": "baseline", "alpha": 0, "layers": [],
                "navigate": nav_base, "boolean": bool_base,
                "nav_nomatch": nav_nm, "bool_nomatch": bool_nm}]

    # Strategy 1: Intervene at best single layer
    for alpha in alphas:
        print(f"\n--- Best layer L{best_layer}, α={alpha} ---")
        direction = probes[best_layer]["direction"]
        hook_fn = make_probe_hook_fn(direction, alpha)
        h = model.model.layers[best_layer].register_forward_hook(hook_fn)

        nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", nav_eval)
        bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", bool_eval)
        h.remove()

        print(f"  navigate:  {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n})")
        print(f"  boolean:   {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n})")
        results.append({"condition": f"best_L{best_layer}", "alpha": alpha,
                        "layers": [best_layer],
                        "navigate": nav_acc, "boolean": bool_acc,
                        "nav_nomatch": nav_nm, "bool_nomatch": bool_nm})

    # Strategy 2: Intervene at all good layers (each with its own probe direction)
    if len(good_layers) > 1:
        for alpha in alphas:
            print(f"\n--- All good layers ({len(good_layers)} layers), α={alpha} ---")
            hooks = []
            for l in good_layers:
                direction = probes[l]["direction"]
                hook_fn = make_probe_hook_fn(direction, alpha)
                h = model.model.layers[l].register_forward_hook(hook_fn)
                hooks.append(h)

            nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", nav_eval)
            bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", bool_eval)

            for h in hooks:
                h.remove()

            print(f"  navigate:  {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n})")
            print(f"  boolean:   {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n})")
            results.append({"condition": f"good_layers_{len(good_layers)}",
                            "alpha": alpha, "layers": good_layers,
                            "navigate": nav_acc, "boolean": bool_acc,
                            "nav_nomatch": nav_nm, "bool_nomatch": bool_nm})

    # ─── Summary ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("PROBE-GUIDED INTERVENTION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Condition':<30} {'α':>4} {'navigate':>10} {'boolean':>10} "
          f"{'Δ_nav':>8} {'Δ_bool':>8} {'DD':>8}")
    print("-" * 82)
    for r in results:
        d_nav = r["navigate"] - nav_base
        d_bool = r["boolean"] - bool_base
        dd = d_nav - d_bool
        print(f"{r['condition']:<30} {r['alpha']:>4.0f} {r['navigate']:>9.1%} {r['boolean']:>9.1%} "
              f"{d_nav:>+7.1%} {d_bool:>+7.1%} {dd:>+7.1%}")

    # ─── Save ────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", "probe_intervention")
    os.makedirs(out_dir, exist_ok=True)

    # Save probe info
    probe_info = {}
    for l in probe_layers:
        p = probes[l]
        probe_info[f"L{l}"] = {
            "cv_accuracy": float(p["cv_accuracy"]),
            "cv_std": float(p["cv_std"]),
        }

    save_data = {
        "method": "probe_guided_intervention",
        "n_probe": args.n_probe,
        "n_eval": args.n_eval,
        "best_layer": best_layer,
        "best_probe_acc": float(best_acc),
        "good_layers": good_layers,
        "probe_accuracies": probe_info,
        "results": results,
    }

    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Save probe directions for reuse
    directions_path = os.path.join(out_dir, "probe_directions.pt")
    directions = {l: probes[l]["direction"] for l in probe_layers}
    torch.save(directions, directions_path)
    print(f"Probe directions saved to {directions_path}")


if __name__ == "__main__":
    main()

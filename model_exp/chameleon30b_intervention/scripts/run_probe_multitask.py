#!/usr/bin/env python3
"""
Multi-Task Probe-Guided Intervention for Chameleon-30B
=======================================================
Fix the confound: train probe on MULTIPLE tasks per class so it must learn
"spatial reasoning" rather than "task identity".

Probe training:
  Spatial (label=1):     navigate + relative_position
  Non-spatial (label=0): boolean_expressions + causal_judgement

Evaluation (held-out examples from same tasks):
  Check if removing the probe direction selectively hurts spatial tasks.

Key improvements over single-task probe:
  - 4 tasks → probe can't rely on any single task's prompt format
  - Leave-one-task-out cross-val to verify generalization

Usage:
    python run_probe_multitask.py --gpu 0,1 --n_probe 40 --n_eval 100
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

# ─── Task groups ─────────────────────────────────────────────────────────────
SPATIAL_TASKS = ["navigate", "relative_position"]
NONSPATIAL_TASKS = ["boolean_expressions", "causal_judgement"]
ALL_TASKS = SPATIAL_TASKS + NONSPATIAL_TASKS

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "relative_position": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/relative_position.jsonl"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
    "causal_judgement": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/causal_judgement.json"),
}

SKIP_INDICES = {"boolean_expressions": {0, 1, 2}}

FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "relative_position": [
        ("A is to the left of B. Is A to the right of B?", "False"),
        ("A is above B. Is A above B?", "True"),
        ("A is to the right of B. Is A to the left of B?", "False"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
    "causal_judgement": [
        ("How would a typical person answer each of the following questions about causation?\n"
         "Billy and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. "
         "If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. "
         "Did Suzy cause the bottle to shatter?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "A bear and a hunter are in the woods. The hunter shoots at the bear. The bullet misses. "
         "The sound of the gunshot startles the bear, causing it to run away. "
         "Did the hunter cause the bear to run away?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "An intern is taking care of a patient in a hospital. The intern notices that the patient is "
         "doing fine. The intern checks the patient's chart and sees that a doctor prescribed a "
         "particular medication for the patient. The intern cannot figure out the reason for the "
         "prescription but decides not to administer the medication. "
         "Did the intern cause the patient to be fine?\nOptions:\n- Yes\n- No", "No"),
    ],
}

ANSWER_TYPE = {
    "navigate": "yes_no",
    "relative_position": "true_false",
    "boolean_expressions": "true_false",
    "causal_judgement": "yes_no",
}


def load_task_data(task_name, n_samples=None):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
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
    atype = ANSWER_TYPE[task_name]
    if atype == "yes_no":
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
    device = next(model.parameters()).device
    layer_states = {l: [] for l in target_layers}
    captured = {}

    def make_capture_hook(layer_idx):
        def hook(module, input, output):
            h = output[0][:, -1, :].detach().cpu().float()
            captured[layer_idx] = h
        return hook

    hooks = []
    for l in target_layers:
        h = model.model.layers[l].register_forward_hook(make_capture_hook(l))
        hooks.append(h)

    for ex in tqdm(examples, desc=f"  Collecting {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        captured.clear()
        with torch.no_grad():
            model(input_ids)
        for l in target_layers:
            layer_states[l].append(captured[l].squeeze(0))

    for h in hooks:
        h.remove()

    for l in target_layers:
        layer_states[l] = torch.stack(layer_states[l])

    return layer_states


# ─── Phase 2: Train probes ──────────────────────────────────────────────────
def train_probes(all_states, task_labels, target_layers):
    """Train probe to distinguish spatial vs non-spatial across multiple tasks.

    all_states: {layer: (n_total, hidden_dim)}
    task_labels: (n_total,) — 1=spatial, 0=non-spatial
    """
    probes = {}
    for l in target_layers:
        X = all_states[l].numpy()
        y = task_labels

        clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
        cv_acc = cv_scores.mean()

        clf.fit(X, y)
        direction = clf.coef_[0]
        direction = direction / np.linalg.norm(direction)

        probes[l] = {
            "cv_accuracy": cv_acc,
            "cv_std": cv_scores.std(),
            "direction": torch.from_numpy(direction.astype(np.float32)),
        }

    return probes


def leave_one_task_out_cv(all_states, task_ids, spatial_label, target_layers):
    """Train on 3 tasks, test on held-out task. Reports per-layer accuracy."""
    unique_tasks = sorted(set(task_ids))
    results = {l: {} for l in target_layers}

    for held_out in unique_tasks:
        train_mask = np.array([t != held_out for t in task_ids])
        test_mask = ~train_mask

        for l in target_layers:
            X = all_states[l].numpy()
            y = spatial_label

            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]

            clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
            clf.fit(X_train, y_train)
            acc = clf.score(X_test, y_test)
            results[l][held_out] = acc

    return results


# ─── Phase 3: Intervention ──────────────────────────────────────────────────
def make_probe_hook_fn(direction_cpu, alpha=1.0):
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
    parser.add_argument("--n_probe", type=int, default=40,
                        help="Examples PER TASK for probe training")
    parser.add_argument("--n_eval", type=int, default=100,
                        help="Examples PER TASK for intervention evaluation")
    parser.add_argument("--alphas", type=str, default="1,2,3",
                        help="Intervention strengths")
    parser.add_argument("--probe_layers", type=str, default="every4",
                        help="'all', 'every4', or comma-separated")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    alphas = [float(x) for x in args.alphas.split(",")]

    n_layers = 48
    if args.probe_layers == "all":
        probe_layers = list(range(n_layers))
    elif args.probe_layers == "every4":
        probe_layers = list(range(0, n_layers, 4))
    else:
        probe_layers = [int(x) for x in args.probe_layers.split(",")]

    print("=" * 70)
    print("Multi-Task Probe-Guided Intervention (Chameleon-30B)")
    print(f"  Spatial tasks:     {SPATIAL_TASKS}")
    print(f"  Non-spatial tasks: {NONSPATIAL_TASKS}")
    print(f"  Probe training:    {args.n_probe} examples/task")
    print(f"  Evaluation:        {args.n_eval} examples/task")
    print(f"  Probe layers:      {probe_layers}")
    print(f"  Alphas:            {alphas}")
    print("=" * 70)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Load data — split probe/eval
    total_per_task = args.n_probe + args.n_eval
    task_data = {}
    for t in ALL_TASKS:
        all_ex = load_task_data(t, total_per_task)
        task_data[t] = {
            "probe": all_ex[:args.n_probe],
            "eval": all_ex[args.n_probe:args.n_probe + args.n_eval],
        }
        print(f"  {t}: {len(task_data[t]['probe'])} probe + {len(task_data[t]['eval'])} eval")

    # ─── Phase 1: Collect hidden states ──────────────────────────
    print(f"\n{'='*70}")
    print("Phase 1: Collecting hidden states")
    print(f"{'='*70}")

    all_layer_states = {l: [] for l in probe_layers}
    task_ids = []
    spatial_labels = []

    for task_name in ALL_TASKS:
        is_spatial = 1 if task_name in SPATIAL_TASKS else 0
        examples = task_data[task_name]["probe"]

        states = collect_hidden_states(model, tokenizer, task_name, examples, probe_layers)
        for l in probe_layers:
            all_layer_states[l].append(states[l])
        task_ids.extend([task_name] * len(examples))
        spatial_labels.extend([is_spatial] * len(examples))

    # Stack
    for l in probe_layers:
        all_layer_states[l] = torch.cat(all_layer_states[l], dim=0)
    task_ids = np.array(task_ids)
    spatial_labels = np.array(spatial_labels)

    print(f"\nTotal probe samples: {len(spatial_labels)} "
          f"({(spatial_labels==1).sum()} spatial, {(spatial_labels==0).sum()} non-spatial)")

    # ─── Phase 2: Train probes ───────────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 2: Training multi-task probes")
    print(f"{'='*70}")

    probes = train_probes(all_layer_states, spatial_labels, probe_layers)

    # Standard 5-fold CV
    print(f"\n{'Layer':>6} {'5-fold CV':>10} {'±std':>6}")
    print("-" * 26)
    best_layer = None
    best_acc = 0
    for l in probe_layers:
        p = probes[l]
        marker = ""
        if p['cv_accuracy'] > best_acc:
            best_acc = p['cv_accuracy']
            best_layer = l
        print(f"  L{l:<4} {p['cv_accuracy']:>9.1%} ±{p['cv_std']:.3f}")

    print(f"\nBest probe: L{best_layer} ({best_acc:.1%})")

    # Leave-one-task-out CV (critical test!)
    print(f"\n{'='*70}")
    print("Leave-One-Task-Out Cross-Validation")
    print(f"{'='*70}")
    loto_results = leave_one_task_out_cv(all_layer_states, task_ids, spatial_labels, probe_layers)

    print(f"\n{'Layer':>6}", end="")
    for t in ALL_TASKS:
        print(f" {t[:10]:>12}", end="")
    print(f" {'mean':>8}")
    print("-" * (6 + 12 * len(ALL_TASKS) + 8))

    best_loto_layer = None
    best_loto_mean = 0
    for l in probe_layers:
        print(f"  L{l:<4}", end="")
        accs = []
        for t in ALL_TASKS:
            acc = loto_results[l][t]
            accs.append(acc)
            print(f" {acc:>11.1%}", end="")
        mean_acc = np.mean(accs)
        print(f" {mean_acc:>7.1%}")
        if mean_acc > best_loto_mean:
            best_loto_mean = mean_acc
            best_loto_layer = l

    print(f"\nBest LOTO layer: L{best_loto_layer} (mean {best_loto_mean:.1%})")

    # Decide intervention layers based on LOTO performance
    # Use layers where LOTO mean > 60%
    good_layers = [l for l in probe_layers
                   if np.mean([loto_results[l][t] for t in ALL_TASKS]) > 0.60]
    print(f"Layers with LOTO mean > 60%: {good_layers if good_layers else 'NONE'}")

    # ─── Phase 3: Intervention ───────────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 3: Multi-task probe-guided intervention")
    print(f"{'='*70}")

    # Baseline
    print(f"\nBaseline (no intervention):")
    baseline_results = {}
    for task_name in ALL_TASKS:
        acc, nm, n = eval_task(model, tokenizer, task_name, task_data[task_name]["eval"])
        baseline_results[task_name] = {"acc": acc, "nm": nm, "n": n}
        print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")

    results = [{"condition": "baseline", "alpha": 0, "layers": [],
                **{t: baseline_results[t]["acc"] for t in ALL_TASKS}}]

    # Intervention strategies
    # Strategy A: best layer (prefer LOTO, fallback to CV)
    intervention_layer = best_loto_layer if best_loto_layer is not None else best_layer
    for alpha in alphas:
        cond_name = f"best_LOTO_L{intervention_layer}"
        print(f"\n--- {cond_name}, α={alpha} ---")
        direction = probes[intervention_layer]["direction"]
        hook_fn = make_probe_hook_fn(direction, alpha)
        h = model.model.layers[intervention_layer].register_forward_hook(hook_fn)

        row = {"condition": cond_name, "alpha": alpha, "layers": [intervention_layer]}
        for task_name in ALL_TASKS:
            acc, nm, n = eval_task(model, tokenizer, task_name, task_data[task_name]["eval"])
            row[task_name] = acc
            print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")
        h.remove()
        results.append(row)

    # Strategy B: good layers (if any, each with own direction)
    if good_layers and len(good_layers) > 1:
        for alpha in alphas:
            cond_name = f"good_{len(good_layers)}layers"
            print(f"\n--- {cond_name}, α={alpha} ---")
            hooks = []
            for l in good_layers:
                direction = probes[l]["direction"]
                hook_fn = make_probe_hook_fn(direction, alpha)
                h = model.model.layers[l].register_forward_hook(hook_fn)
                hooks.append(h)

            row = {"condition": cond_name, "alpha": alpha, "layers": good_layers}
            for task_name in ALL_TASKS:
                acc, nm, n = eval_task(model, tokenizer, task_name, task_data[task_name]["eval"])
                row[task_name] = acc
                print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")
            for h in hooks:
                h.remove()
            results.append(row)

    # ─── Summary ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("MULTI-TASK PROBE INTERVENTION SUMMARY")
    print(f"{'='*70}")

    header = f"{'Condition':<25} {'α':>3}"
    for t in ALL_TASKS:
        header += f" {t[:8]:>10}"
    header += f" {'DD':>8}"
    print(header)
    print("-" * len(header))

    for r in results:
        line = f"{r['condition']:<25} {r['alpha']:>3.0f}"
        spatial_mean = np.mean([r[t] for t in SPATIAL_TASKS])
        nonspatial_mean = np.mean([r[t] for t in NONSPATIAL_TASKS])
        for t in ALL_TASKS:
            base = baseline_results[t]["acc"]
            delta = r[t] - base
            line += f" {r[t]:>9.1%}"
        dd = (spatial_mean - np.mean([baseline_results[t]["acc"] for t in SPATIAL_TASKS])) - \
             (nonspatial_mean - np.mean([baseline_results[t]["acc"] for t in NONSPATIAL_TASKS]))
        line += f" {dd:>+7.1%}"
        print(line)

    # ─── Save ────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", "probe_multitask")
    os.makedirs(out_dir, exist_ok=True)

    probe_info = {}
    for l in probe_layers:
        p = probes[l]
        loto = {t: float(loto_results[l][t]) for t in ALL_TASKS}
        probe_info[f"L{l}"] = {
            "cv_accuracy": float(p["cv_accuracy"]),
            "cv_std": float(p["cv_std"]),
            "loto": loto,
            "loto_mean": float(np.mean(list(loto.values()))),
        }

    save_data = {
        "method": "multitask_probe_intervention",
        "spatial_tasks": SPATIAL_TASKS,
        "nonspatial_tasks": NONSPATIAL_TASKS,
        "n_probe": args.n_probe,
        "n_eval": args.n_eval,
        "best_cv_layer": best_layer,
        "best_loto_layer": best_loto_layer,
        "best_loto_mean": float(best_loto_mean),
        "good_layers": good_layers,
        "probe_accuracies": probe_info,
        "results": results,
    }

    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Save directions
    torch.save({l: probes[l]["direction"] for l in probe_layers},
               os.path.join(out_dir, "probe_directions.pt"))


if __name__ == "__main__":
    main()

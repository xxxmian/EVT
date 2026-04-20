#!/usr/bin/env python3
"""
Random Direction Control for Chameleon-30B
==========================================
Test whether the spatial-selective effect is specific to the text↔visual axis
or generalizes to ANY direction removal in L0-7.

Only runs navigate + boolean_expressions (saves time).
20 random directions + 2 matched controls.

Usage:
    python run_random_control.py --directions 0,1,2,3,4 --gpu 0,1
"""

import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "random_control", "results")

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 10
MAX_EXAMPLES = 250
TARGET_LAYERS = list(range(0, 8))  # L0-L7

N_RANDOM = 20
N_MATCHED = 2

# Only run navigate + boolean_expressions
TASKS = ["navigate", "boolean_expressions"]

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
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


def generate_all_directions(model, seed=42):
    """Generate 20 random + 2 matched-control directions."""
    hidden_dim = model.config.hidden_size
    directions = []

    # 20 random unit vectors
    rng = np.random.RandomState(seed)
    for i in range(N_RANDOM):
        v = rng.randn(hidden_dim).astype(np.float32)
        v = v / np.linalg.norm(v)
        directions.append((f"random_{i:02d}", torch.from_numpy(v)))

    # 2 matched controls
    embed = model.model.embed_tokens.weight.data.float().cpu()
    txt_embed = embed[RESERVED_END:]
    n_text = txt_embed.shape[0]

    for i in range(N_MATCHED):
        perm = torch.randperm(n_text,
                              generator=torch.Generator().manual_seed(seed + 100 + i))
        half = n_text // 2
        group_a = txt_embed[perm[:half]]
        group_b = txt_embed[perm[half:half * 2]]
        axis = group_a.mean(dim=0) - group_b.mean(dim=0)
        axis = axis / axis.norm()
        directions.append((f"matched_{i:02d}", axis))

    return directions


def make_hook_fn(axis_cpu):
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_cpu.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = h.float() - projection * ax
        h_modified = h_modified.to(h.dtype)
        return (h_modified,) + output[1:]
    return remove_axis_component


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    with open(path) as f:
        data = json.load(f)
    examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    shots = FEWSHOT[task_name]
    parts = []
    for q, a in shots:
        parts.append(f"Q: {q}\nA: {a}")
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
        word = match.group(1)
        normalize = {"yes": "Yes", "no": "No", "true": "True", "false": "False"}
        return normalize[word]
    return "no_match"


def run_task(model, tokenizer, task_name, n_samples):
    examples = load_task_data(task_name, n_samples)
    correct = 0
    results = []
    for ex in tqdm(examples, desc=f"    {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        with torch.no_grad():
            outputs = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False)
        gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:],
                                    skip_special_tokens=True)
        predicted = extract_answer(gen_text, task_name)
        is_correct = predicted.lower() == ex["target"].lower()
        if is_correct:
            correct += 1
        results.append({
            "input": ex["input"][:200],
            "target": ex["target"],
            "predicted": predicted,
            "correct": is_correct,
            "gen_text": gen_text[:200],
        })
    return correct / len(examples), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directions", required=True,
                        help="Comma-separated direction indices (0-21)")
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    dir_indices = [int(x) for x in args.directions.split(",")]

    print("=" * 60)
    print(f"Random Direction Control (30B)")
    print(f"Directions: {dir_indices}")
    print(f"Tasks: {TASKS}")
    print("=" * 60)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto",
    )
    model.eval()

    # Generate directions
    print("Generating directions...")
    all_directions = generate_all_directions(model)

    for idx in dir_indices:
        if idx >= len(all_directions):
            print(f"Skipping invalid index {idx}")
            continue

        dir_name, axis = all_directions[idx]
        print(f"\n  === Direction: {dir_name} ===")

        # Register hooks
        hook_fn = make_hook_fn(axis)
        hooks = []
        for layer_idx in TARGET_LAYERS:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)

        # Run tasks
        summary = {"direction": dir_name, "tasks": {}}
        for task_name in TASKS:
            accuracy, results = run_task(model, tokenizer, task_name, args.n_samples)
            n_correct = sum(1 for r in results if r["correct"])
            print(f"    {task_name}: {accuracy:.3f} ({n_correct}/{len(results)})")
            summary["tasks"][task_name] = {
                "accuracy": accuracy,
                "n": len(results),
                "correct": n_correct,
            }
            # Save per-task results
            out_dir = os.path.join(OUTPUT_DIR, dir_name)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        # Remove hooks
        for h in hooks:
            h.remove()

        # Save summary
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("All directions complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

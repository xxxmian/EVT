#!/usr/bin/env python3
"""
Random Direction Control Experiment — Liquid_V1_7B
====================================================
Test whether the spatial-selective effect observed with the text↔visual axis
is specific to that direction, or whether ANY direction removal in L21-27
produces similar results.

Directions:
  - dir_00 .. dir_19:  random unit vectors in R^3072
  - dir_20, dir_21:    matched controls (split text embeddings in half,
                       compute centroid difference, normalize)

Each direction is applied as a forward_hook on L21-27 (final layers),
identical to the "final" condition in the main experiment.

Usage:
  python run_direction.py --directions 0,1,2 --gpu 0
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/liquid/random_control/results"

TASKS = {
    "spatial": ["navigate"],
    "control": ["boolean_expressions"],
}
ALL_TASKS = [t for group in ["spatial", "control"] for t in TASKS[group]]
TASK_GROUP = {}
for group, task_list in TASKS.items():
    for t in task_list:
        TASK_GROUP[t] = group

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 64

# Liquid token ranges
VISUAL_TOKEN_START = 256000
# VISUAL_TOKEN_END will be set from actual vocab size

# L21-27, same as "final" condition (where Liquid shows the effect)
TARGET_LAYERS = list(range(21, 28))

# Few-shot prompts (same as main experiment)
NAVIGATE_PROMPT_TEMPLATE = (
    "If you follow these instructions, do you return to the starting point? "
    "Answer Yes or No.\n\n"
    "Example 1:\nTake 1 step. Take 1 step. Turn around. Take 2 steps.\n"
    "Answer: Yes\n\n"
    "Example 2:\nTake 3 steps. Take 1 step. Turn around. Take 2 steps.\n"
    "Answer: No\n\n"
    "Question:\n{question}\n"
    "Answer:"
)

BOOLEAN_PROMPT_TEMPLATE = (
    "Evaluate the boolean expression and answer with True or False.\n\n"
    "not ( True ) and ( True ) = False\n"
    "True and not not ( not False ) = True\n"
    "not True and ( True ) = False\n\n"
    "{question} ="
)

TASK_PROMPT = {
    "navigate": NAVIGATE_PROMPT_TEMPLATE,
    "boolean_expressions": BOOLEAN_PROMPT_TEMPLATE,
}

N_RANDOM = 20
N_MATCHED = 2
N_TOTAL = N_RANDOM + N_MATCHED


def generate_all_directions(model, seed=42):
    """Generate 20 random + 2 matched-control directions. Returns list of (name, axis)."""
    hidden_dim = model.config.hidden_size  # 3072
    directions = []

    # 20 random unit vectors
    rng = np.random.RandomState(seed)
    for i in range(N_RANDOM):
        v = rng.randn(hidden_dim).astype(np.float32)
        v = v / np.linalg.norm(v)
        directions.append((f"random_{i:02d}", torch.from_numpy(v)))

    # 2 matched controls: split text token embeddings randomly in half,
    # compute centroid difference, normalize
    embed = model.model.embed_tokens.weight.data.float().cpu()
    txt_embed = embed[:VISUAL_TOKEN_START]  # Liquid: text tokens are 0 - 255999
    n_text = txt_embed.shape[0]

    for i in range(N_MATCHED):
        perm = torch.randperm(n_text, generator=torch.Generator().manual_seed(seed + 100 + i))
        half = n_text // 2
        group_a = txt_embed[perm[:half]]
        group_b = txt_embed[perm[half:half * 2]]
        centroid_a = group_a.mean(dim=0)
        centroid_b = group_b.mean(dim=0)
        axis = centroid_a - centroid_b
        axis = axis / axis.norm()
        directions.append((f"matched_{i:02d}", axis))

    return directions


def make_hook_fn(axis_cpu):
    """Create hook that removes axis component from hidden states."""
    def remove_axis_component(module, input, output):
        if isinstance(output, torch.Tensor):
            h = output
        elif isinstance(output, tuple):
            h = output[0]
        else:
            h = output[0]

        ax = axis_cpu.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = (h.float() - projection * ax).to(h.dtype)

        if isinstance(output, torch.Tensor):
            return h_modified
        elif isinstance(output, tuple):
            return (h_modified,) + tuple(output[1:])
        else:
            return h_modified
    return remove_axis_component


def load_task_data(task_name):
    path = os.path.join(DATA_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    """Extract the final answer from generated text."""
    text = text.strip()
    first_word = text.split()[0].strip(".,!;:\"'") if text.split() else text
    if task_name == "navigate":
        if first_word.lower() in ("yes", "no"):
            return first_word
    if task_name == "boolean_expressions":
        if first_word.lower() in ("true", "false"):
            return first_word
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        return lines[0].rstrip(".")
    return text


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")
    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True
    if task_name == "boolean_expressions":
        pred_bool = None
        if "true" in pred:
            pred_bool = "true"
        elif "false" in pred:
            pred_bool = "false"
        if pred_bool and pred_bool == tgt:
            return True
    if task_name == "navigate":
        pred_yn = None
        if "yes" in pred:
            pred_yn = "yes"
        elif "no" in pred:
            pred_yn = "no"
        if pred_yn and pred_yn == tgt:
            return True
    return False


def run_task(model, tokenizer, task_name, device):
    examples = load_task_data(task_name)
    results = []
    correct = 0
    template = TASK_PROMPT[task_name]
    for ex in tqdm(examples, desc=f"    {task_name}"):
        prompt = template.format(question=ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:], skip_special_tokens=True)
        predicted = extract_answer(gen_text, task_name)
        is_correct = check_answer(predicted, ex["target"], task_name)
        if is_correct:
            correct += 1
        results.append({
            "input": ex["input"][:200],
            "target": ex["target"],
            "predicted": predicted,
            "correct": is_correct,
            "gen_text": gen_text[:500],
        })
    accuracy = correct / len(examples)
    return accuracy, results


def run_single_direction(model, tokenizer, device, dir_name, axis):
    """Register hooks for one direction on L21-27, run all tasks, remove hooks."""
    print(f"\n  === Direction: {dir_name} ===")

    # Register hooks
    hook_fn = make_hook_fn(axis)
    hooks = []
    for layer_idx in TARGET_LAYERS:
        h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        hooks.append(h)

    # Run all tasks
    summary = {"direction": dir_name, "target_layers": list(TARGET_LAYERS), "tasks": {}}
    for task_name in ALL_TASKS:
        group = TASK_GROUP[task_name]
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"    {task_name}: {accuracy:.4f} ({n_correct}/{len(results)})")
        summary["tasks"][task_name] = {
            "group": group,
            "accuracy": accuracy,
            "n_examples": len(results),
            "n_correct": n_correct,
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
    out_dir = os.path.join(OUTPUT_DIR, dir_name)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directions", required=True,
                        help="Comma-separated direction indices, e.g. '0,1,2'")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    dir_indices = [int(x) for x in args.directions.split(",")]

    print("=" * 60)
    print(f"Random Direction Control — Liquid_V1_7B")
    print(f"GPU: {args.gpu}, Directions: {dir_indices}")
    print(f"Target layers: L21-27 (final)")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    # Generate all directions (deterministic)
    print("\nGenerating directions...")
    all_directions = generate_all_directions(model)
    print(f"  Generated {len(all_directions)} directions (hidden_dim={model.config.hidden_size})")

    # Run selected directions
    for idx in dir_indices:
        if idx >= len(all_directions):
            print(f"  Skipping invalid index {idx}")
            continue
        dir_name, axis = all_directions[idx]
        run_single_direction(model, tokenizer, device, dir_name, axis)

    print("\n" + "=" * 60)
    print("All directions complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Emu3-Chat Hidden State Intervention Experiment v2
===================================================
Same as v1 but uses **per-layer DiffMean axes** computed from multimodal
hidden states (compute_axes.py) instead of the global embedding centroid axis.

Each layer gets its own intervention direction, which should be far more
effective than a single embedding-space axis shared across all layers.

Prerequisites:
  Run compute_axes.py first to generate results/layer_axes.pt

Conditions:
  - baseline:   no intervention
  - early:      layers 0-7
  - mid:        layers 8-15
  - late:       layers 16-23
  - final:      layers 24-31
  - all:        layers 0-31
  - single_28:  layer 28 only
  - single_31:  layer 31 only

Usage:
  python run_experiment_v2.py --condition baseline --gpu 0
  python run_experiment_v2.py --condition early --gpu 1
"""

import os
import json
import argparse

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/Emu3-Chat"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/emu3/results_v2"
AXES_PATH = "./pilot/emu3/results/layer_axes.pt"

TASKS = {
    "spatial": ["navigate", "geometric_shapes"],
    "grayzone": ["tracking_shuffled_objects_three_objects"],
    "control": ["boolean_expressions", "multistep_arithmetic_two"],
}
ALL_TASKS = [t for group in ["spatial", "grayzone", "control"] for t in TASKS[group]]
TASK_GROUP = {}
for group, task_list in TASKS.items():
    for t in task_list:
        TASK_GROUP[t] = group

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128

CONDITION_LAYERS = {
    "baseline": [],
    "early": list(range(0, 8)),
    "mid": list(range(8, 16)),
    "late": list(range(16, 24)),
    "final": list(range(24, 32)),
    "all": list(range(0, 32)),
    "single_28": [28],
    "single_31": [31],
}

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)


def make_hook_fn(axis_for_layer):
    """Create a hook that removes this layer's specific axis component."""
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_for_layer.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = h.float() - projection * ax
        h_modified = h_modified.to(h.dtype)
        return (h_modified,) + output[1:]
    return remove_axis_component


def load_task_data(task_name):
    path = os.path.join(DATA_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    """Extract the final answer from generated text."""
    text = text.strip()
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
        return lines[-1].rstrip(".")
    return text


def check_answer(predicted, target, task_name):
    """Check if predicted answer matches target."""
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
    """Run inference on a task and return accuracy + details."""
    examples = load_task_data(task_name)
    results = []
    correct = 0

    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = COT_PROMPT_TEMPLATE.format(question=ex["input"])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True,
                        choices=list(CONDITION_LAYERS.keys()))
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    condition = args.condition
    target_layers = CONDITION_LAYERS[condition]

    out_dir = os.path.join(OUTPUT_DIR, condition)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Emu3-Chat Hidden State Intervention v2: {condition}")
    print(f"  Method: per-layer DiffMean axes (from multimodal hidden states)")
    print(f"  Target layers: {target_layers if target_layers else 'none (baseline)'}")
    print("=" * 60)

    # Load model
    print("\nLoading Emu3-Chat model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    # Load per-layer axes and register hooks
    hooks = []
    if target_layers:
        print(f"\nLoading per-layer axes from {AXES_PATH}...")
        axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
        all_axes = axes_data["axes"]  # [32, 4096]
        print(f"  Loaded {all_axes.shape[0]} layer axes, dim={all_axes.shape[1]}")

        print(f"\nRegistering layer-specific hooks on {len(target_layers)} layers...")
        for layer_idx in target_layers:
            axis_for_layer = all_axes[layer_idx]  # [4096]
            hook_fn = make_hook_fn(axis_for_layer)
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
            print(f"  Layer {layer_idx}: hook registered (axis norm={axis_for_layer.norm().item():.4f})")

    # Run all tasks
    print("\nRunning inference...")
    summary = {
        "condition": condition,
        "model": "Emu3-Chat",
        "method": "per-layer DiffMean axes (v2)",
        "axes_source": AXES_PATH,
        "target_layers": target_layers,
        "description": (
            f"Remove per-layer text↔visual DiffMean axis from hidden states at layers {target_layers}"
            if target_layers else "No intervention (baseline)"
        ),
        "tasks": {},
    }

    for task_name in ALL_TASKS:
        group = TASK_GROUP[task_name]
        print(f"\n--- {task_name} ({group}) ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")

        summary["tasks"][task_name] = {
            "group": group,
            "accuracy": accuracy,
            "n_examples": len(results),
            "n_correct": n_correct,
        }

        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Save summary
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Results summary (v2 — per-layer DiffMean axes):")
    for task_name, info in summary["tasks"].items():
        print(f"  {task_name:45s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

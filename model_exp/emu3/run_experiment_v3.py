#!/usr/bin/env python3
"""
Emu3-Chat Hidden State Intervention v3 — Dose-Response (Alpha Sweep)
=====================================================================
Instead of fully removing the per-layer DiffMean axis component (alpha=1.0),
scale the removal by a fraction alpha ∈ (0, 1]:

    h_modified = h - alpha * projection * axis

If spatial reasoning is genuinely more dependent on the axis direction than
control tasks, there should exist an alpha range where spatial accuracy drops
significantly while control accuracy remains relatively stable.

Focus: "early" condition (L0-7), which showed the best spatial selectivity
in v2 (p=0.018). Only evaluate navigate + boolean_expressions (the two tasks
with ~40% baseline accuracy and maximal information).

Prerequisites:
  results/layer_axes.pt must exist (from compute_axes.py)

Usage:
  python run_experiment_v3.py --alpha 0.3 --gpu 0
  python run_experiment_v3.py --alpha 0.5 --gpu 1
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
OUTPUT_DIR = "./pilot/emu3/results_v3"
AXES_PATH = "./pilot/emu3/results/layer_axes.pt"

# Only the two informative tasks
TASKS = {
    "spatial": ["navigate"],
    "control": ["boolean_expressions"],
}
ALL_TASKS = ["navigate", "boolean_expressions"]
TASK_GROUP = {"navigate": "spatial", "boolean_expressions": "control"}

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128

# Early layers only (best selectivity in v2)
TARGET_LAYERS = list(range(0, 8))

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)


def make_hook_fn(axis_for_layer, alpha):
    """Create a hook that removes alpha fraction of this layer's axis component."""
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_for_layer.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = h.float() - alpha * projection * ax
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
    parser.add_argument("--alpha", type=float, required=True,
                        help="Fraction of axis projection to remove (0=baseline, 1=full removal)")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    alpha = args.alpha

    # Use alpha value as directory name (e.g., "alpha_0.30")
    alpha_str = f"alpha_{alpha:.2f}"
    out_dir = os.path.join(OUTPUT_DIR, alpha_str)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Emu3-Chat Hidden State Intervention v3: Dose-Response")
    print(f"  Alpha = {alpha:.2f} (fraction of axis projection removed)")
    print(f"  Condition: early (L0-7)")
    print(f"  Tasks: navigate (spatial), boolean_expressions (control)")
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
    if alpha > 0:
        print(f"\nLoading per-layer axes from {AXES_PATH}...")
        axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
        all_axes = axes_data["axes"]  # [32, 4096]

        print(f"\nRegistering hooks on early layers (L0-7) with alpha={alpha:.2f}...")
        for layer_idx in TARGET_LAYERS:
            axis_for_layer = all_axes[layer_idx]  # [4096]
            hook_fn = make_hook_fn(axis_for_layer, alpha)
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
            print(f"  Layer {layer_idx}: hook registered (alpha={alpha:.2f})")

    # Run tasks
    print("\nRunning inference...")
    summary = {
        "alpha": alpha,
        "condition": "early",
        "target_layers": TARGET_LAYERS,
        "model": "Emu3-Chat",
        "method": "per-layer DiffMean axes, partial removal (v3)",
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
    print(f"Results summary (v3 — alpha={alpha:.2f}, early L0-7):")
    for task_name, info in summary["tasks"].items():
        print(f"  {task_name:30s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

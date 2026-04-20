#!/usr/bin/env python3
"""
Navigate Variants + web_of_lies: Baseline & Early Intervention
===============================================================
Run baseline and early (L0-7 axis removal) conditions on navigate variants
and web_of_lies to test generalization of the spatial-selective effect.

Usage:
  python run_experiment.py --task variant_A --condition baseline --gpu 0
  python run_experiment.py --task variant_A --condition early --gpu 1
  python run_experiment.py --task web_of_lies --condition early --gpu 2
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-7b"
BBH_DIR = "./BIG-Bench-Hard/bbh"
VARIANT_DIR = "./pilot/spatialtask/navigate_variants/data"
OUTPUT_DIR = "./pilot/spatialtask/navigate_variants/results"

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
TARGET_LAYERS = list(range(0, 8))  # L0-L7

ALL_TASKS = ["variant_A", "variant_B", "variant_C", "web_of_lies"]
TASK_GROUP = {
    "variant_A": "spatial",
    "variant_B": "spatial",
    "variant_C": "spatial",
    "web_of_lies": "control",
}

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)

VARIANT_B_DIRECTIONS = ["north", "south", "east", "west"]


def load_task_data(task_name):
    if task_name.startswith("variant_"):
        path = os.path.join(VARIANT_DIR, f"{task_name}.json")
        with open(path) as f:
            data = json.load(f)
        return data["examples"][:MAX_EXAMPLES]
    else:
        path = os.path.join(BBH_DIR, f"{task_name}.json")
        with open(path) as f:
            data = json.load(f)
        return data["examples"][:MAX_EXAMPLES]


def compute_text_visual_axis(model):
    embed = model.model.embed_tokens.weight.data.float()
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt_embed = embed[RESERVED_END:]
    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)
    axis = txt_centroid - vis_centroid
    axis = axis / axis.norm()
    return axis


def make_hook_fn(axis_cpu):
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_cpu.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = h.float() - projection * ax
        h_modified = h_modified.to(h.dtype)
        return (h_modified,) + output[1:]
    return remove_axis_component


def extract_answer(text, task_name):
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
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True

    # Yes/No tasks: variant_A, variant_C, web_of_lies
    if task_name in ["variant_A", "variant_C", "web_of_lies"]:
        pred_yn = None
        if "yes" in pred.split():
            pred_yn = "yes"
        elif "no" in pred.split():
            pred_yn = "no"
        if pred_yn and pred_yn == tgt:
            return True

    # Variant B: direction words
    if task_name == "variant_B":
        for d in VARIANT_B_DIRECTIONS:
            if d in pred and d == tgt:
                return True

    return False


def run_task(model, tokenizer, task_name, device):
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
            "input": ex["input"][:300],
            "target": ex["target"],
            "predicted": predicted,
            "correct": is_correct,
            "gen_text": gen_text[:500],
        })
    accuracy = correct / len(examples)
    return accuracy, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True,
                        help="Comma-separated task names")
    parser.add_argument("--condition", required=True, choices=["baseline", "early"])
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    tasks = args.tasks.split(",")
    condition = args.condition

    print("=" * 60)
    print(f"Navigate Variants Experiment")
    print(f"Condition: {condition}, Tasks: {tasks}, GPU: {args.gpu}")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = next(model.parameters()).device

    # Register hooks if early
    hooks = []
    if condition == "early":
        print("\nComputing text↔visual axis and registering hooks on L0-7...")
        axis = compute_text_visual_axis(model)
        hook_fn = make_hook_fn(axis)
        for layer_idx in TARGET_LAYERS:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
        print(f"  {len(hooks)} hooks registered")

    # Run all tasks
    for task_name in tasks:
        group = TASK_GROUP.get(task_name, "unknown")
        out_dir = os.path.join(OUTPUT_DIR, condition, task_name)
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n--- {task_name} ({group}) [{condition}] ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")

        summary = {
            "task": task_name,
            "group": group,
            "condition": condition,
            "accuracy": accuracy,
            "n_examples": len(results),
            "n_correct": n_correct,
        }
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Cleanup hooks
    for h in hooks:
        h.remove()

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

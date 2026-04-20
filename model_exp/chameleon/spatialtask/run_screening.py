#!/usr/bin/env python3
"""
Task Screening Experiment
==========================
Screen candidate spatial and control tasks for Chameleon-7B baseline accuracy.
Tasks with accuracy >= 15% are considered usable for hidden state intervention.

Tasks:
  Spatial:
    - stepgame_k1: StepGame k=1 (direction words: left/right/above/below/...)
    - stepgame_k2: StepGame k=2
    - reasoning_about_colored_objects: BBH (spatial arrangement, multiple choice)
  Control:
    - web_of_lies: BBH (truth-telling chains, Yes/No)
    - logical_deduction_three_objects: BBH (ordering, multiple choice)

Usage:
  python run_screening.py --task stepgame_k1 --gpu 0
  python run_screening.py --task web_of_lies --gpu 1
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-7b"
BBH_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/spatialtask/results"

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)

# StepGame direction labels
STEPGAME_LABELS = [
    "left", "right", "above", "below",
    "upper-left", "upper-right", "lower-left", "lower-right",
    "overlap",
]

ALL_TASKS = [
    "stepgame_k1", "stepgame_k2",
    "reasoning_about_colored_objects",
    "web_of_lies", "logical_deduction_three_objects",
]

TASK_META = {
    "stepgame_k1": {"group": "spatial", "desc": "StepGame k=1 (direction reasoning)"},
    "stepgame_k2": {"group": "spatial", "desc": "StepGame k=2 (2-hop direction reasoning)"},
    "reasoning_about_colored_objects": {"group": "spatial", "desc": "BBH spatial arrangement (MC)"},
    "web_of_lies": {"group": "control", "desc": "BBH truth-telling chains (Yes/No)"},
    "logical_deduction_three_objects": {"group": "control", "desc": "BBH ordering (MC)"},
}


def load_stepgame(k):
    """Load StepGame test set filtered by k_hop."""
    from datasets import load_dataset
    ds = load_dataset("michaelszx/StepGame", split="test")
    examples = []
    for d in ds:
        if d["k_hop"] == k:
            story = " ".join(d["story"])
            question = f"{story} {d['question']}"
            examples.append({"input": question, "target": d["label"]})
        if len(examples) >= MAX_EXAMPLES:
            break
    return examples


def load_bbh_task(task_name):
    """Load BBH task data."""
    path = os.path.join(BBH_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:MAX_EXAMPLES]


def load_task_data(task_name):
    if task_name == "stepgame_k1":
        return load_stepgame(k=1)
    elif task_name == "stepgame_k2":
        return load_stepgame(k=2)
    else:
        return load_bbh_task(task_name)


def extract_answer(text, task_name):
    """Extract the final answer from generated text."""
    text = text.strip()

    # Try "the answer is ..." pattern
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")

    # Fallback: last line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        return lines[-1].rstrip(".")
    return text


def check_answer(predicted, target, task_name):
    """Check if predicted answer matches target."""
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    # Direct match
    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True

    # StepGame: match direction words
    if task_name.startswith("stepgame"):
        # Normalize
        for label in STEPGAME_LABELS:
            if label in pred and label == tgt:
                return True
        # Handle "upper left" vs "upper-left"
        tgt_nohyphen = tgt.replace("-", " ")
        pred_nohyphen = pred.replace("-", " ")
        if tgt_nohyphen in pred_nohyphen:
            return True

    # Web of lies: Yes/No
    if task_name == "web_of_lies":
        pred_yn = None
        if "yes" in pred.split():
            pred_yn = "yes"
        elif "no" in pred.split():
            pred_yn = "no"
        if pred_yn and pred_yn == tgt:
            return True

    # Multiple choice: (A), (B), (C), etc.
    if task_name in ["reasoning_about_colored_objects", "logical_deduction_three_objects"]:
        # Extract letter from prediction
        import re
        pred_match = re.findall(r'\(([A-Z])\)', pred)
        tgt_match = re.findall(r'\(([A-Z])\)', tgt)
        if pred_match and tgt_match and pred_match[-1] == tgt_match[-1]:
            return True
        # Also try bare letter
        if tgt_match:
            tgt_letter = tgt_match[0].lower()
            if pred.strip().lower() == tgt_letter:
                return True

    return False


def run_task(model, tokenizer, task_name, device):
    """Run inference on a task."""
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
    parser.add_argument("--task", required=True, choices=ALL_TASKS)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    task_name = args.task

    out_dir = os.path.join(OUTPUT_DIR, task_name)
    os.makedirs(out_dir, exist_ok=True)

    meta = TASK_META[task_name]
    print("=" * 60)
    print(f"Task Screening: {task_name}")
    print(f"Group: {meta['group']}, Desc: {meta['desc']}")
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

    # Run
    print(f"\nRunning {task_name}...")
    accuracy, results = run_task(model, tokenizer, task_name, device)
    n_correct = sum(1 for r in results if r["correct"])

    print(f"\n  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")
    print(f"  Usable (>=15%): {'YES' if accuracy >= 0.15 else 'NO'}")

    # Save
    summary = {
        "task": task_name,
        "group": meta["group"],
        "description": meta["desc"],
        "accuracy": accuracy,
        "n_examples": len(results),
        "n_correct": n_correct,
        "usable": accuracy >= 0.15,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  Saved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

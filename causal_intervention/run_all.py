#!/usr/bin/env python3
"""
Causal Intervention Experiment
===============================
Test whether spatial reasoning causally depends on visual token embeddings
by applying 4 interventions and measuring accuracy drop per task.

Conditions:
  - original:  no intervention (baseline)
  - zero:      zero out visual token embeddings (IDs 4-8191)
  - shuffle:   randomly permute visual token embeddings (5 seeds)
  - proj:      remove text↔visual axis from ALL embeddings

Usage:
  python run_all.py --condition original --gpus 0
  python run_all.py --condition zero --gpus 1
  python run_all.py --condition shuffle --gpus 2 --seed 0
  python run_all.py --condition proj --gpus 3
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-7b"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/causal_intervention/results"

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
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)


def load_task_data(task_name):
    path = os.path.join(DATA_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:MAX_EXAMPLES]


def apply_intervention(model, condition, seed=0):
    """Apply embedding intervention. Returns description string."""
    embed = model.model.embed_tokens.weight.data  # [vocab_size, hidden_dim]

    if condition == "original":
        return "No intervention"

    elif condition == "zero":
        embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END] = 0
        return f"Zeroed visual token embeddings [{VISUAL_TOKEN_START}:{VISUAL_TOKEN_END}]"

    elif condition == "shuffle":
        torch.manual_seed(seed)
        vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END].clone()
        perm = torch.randperm(vis_embed.shape[0])
        embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END] = vis_embed[perm]
        return f"Shuffled visual token embeddings (seed={seed})"

    elif condition == "proj":
        # Compute text↔visual axis and remove from ALL embeddings
        vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END].float()
        txt_embed = embed[RESERVED_END:].float()
        vis_centroid = vis_embed.mean(dim=0)
        txt_centroid = txt_embed.mean(dim=0)
        axis = txt_centroid - vis_centroid
        axis = axis / axis.norm()

        # Remove axis component from all embeddings
        all_embed = embed.float()
        projections = (all_embed @ axis).unsqueeze(1) * axis.unsqueeze(0)
        embed.copy_((all_embed - projections).to(embed.dtype))
        return "Removed text↔visual axis from all embeddings"

    else:
        raise ValueError(f"Unknown condition: {condition}")


def extract_answer(text, task_name):
    """Extract the final answer from generated text."""
    text = text.strip()
    # Look for common answer patterns
    # "The answer is X", "So the answer is X"
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            # Take first line/sentence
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

    # Check if target is contained in prediction
    if tgt in pred:
        return True

    # Check if prediction ends with target
    if pred.endswith(tgt):
        return True

    # For boolean expressions: True/False
    if task_name == "boolean_expressions":
        pred_bool = None
        if "true" in pred:
            pred_bool = "true"
        elif "false" in pred:
            pred_bool = "false"
        if pred_bool and pred_bool == tgt:
            return True

    # For navigate: Yes/No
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
                        choices=["original", "zero", "shuffle", "proj"])
    parser.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    cond_name = args.condition
    if cond_name == "shuffle":
        cond_name = f"shuffle_s{args.seed}"

    out_dir = os.path.join(OUTPUT_DIR, cond_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Causal Intervention: {cond_name}")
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

    # Apply intervention
    print(f"\nApplying intervention: {args.condition}")
    desc = apply_intervention(model, args.condition, seed=args.seed)
    print(f"  {desc}")

    # Run all tasks
    print("\nRunning inference...")
    summary = {"condition": cond_name, "description": desc, "tasks": {}}

    for task_name in ALL_TASKS:
        group = TASK_GROUP[task_name]
        print(f"\n--- {task_name} ({group}) ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        print(f"  Accuracy: {accuracy:.4f} ({int(accuracy * len(results))}/{len(results)})")

        summary["tasks"][task_name] = {
            "group": group,
            "accuracy": accuracy,
            "n_examples": len(results),
            "n_correct": int(accuracy * len(results)),
        }

        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Save summary
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Results summary:")
    for task_name, info in summary["tasks"].items():
        print(f"  {task_name:45s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Emu3-Chat Baseline Evaluation
==============================
Run baseline (no intervention) inference on navigate and boolean_expressions
to confirm the model has usable accuracy before running intervention experiments.

Usage:
  python run_baseline.py --gpu 0
  python run_baseline.py --gpu 0 --tasks navigate boolean_expressions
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
OUTPUT_DIR = "./pilot/emu3/results/baseline"

# Emu3 vocabulary layout:
#   Text tokens:   0 – 151642  (tiktoken BPE, 151643 tokens)
#   Special:       151643 – 151853  (endoftext, im_start/end, extras, img markers)
#   Visual tokens: 151854 – 184621  (32768 VQ codebook tokens)
TEXT_TOKEN_END = 151643       # exclusive: text tokens are [0, TEXT_TOKEN_END)
VISUAL_TOKEN_START = 151854   # inclusive
VISUAL_TOKEN_END = 184622     # exclusive: visual tokens are [VISUAL_TOKEN_START, VISUAL_TOKEN_END)

DEFAULT_TASKS = ["navigate", "boolean_expressions"]
MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)


def compute_text_visual_axis(model):
    """Compute the text-visual axis from Emu3's embedding matrix.

    Extract centroids of text-token embeddings and visual-token embeddings,
    return the unit direction vector from visual to text centroid.
    """
    embed = model.model.embed_tokens.weight.data.float()
    txt_embed = embed[:TEXT_TOKEN_END]                              # [0, 151643)
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]         # [151854, 184622)

    txt_centroid = txt_embed.mean(dim=0)
    vis_centroid = vis_embed.mean(dim=0)

    axis = txt_centroid - vis_centroid
    axis = axis / axis.norm()
    return axis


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
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS,
                        help="Tasks to evaluate")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Emu3-Chat Baseline Evaluation")
    print(f"Tasks: {args.tasks}")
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

    # Report axis info
    print("\nComputing text-visual axis (for info)...")
    axis = compute_text_visual_axis(model)
    print(f"  Axis norm (should be 1.0): {axis.norm().item():.6f}")
    embed = model.model.embed_tokens.weight.data.float()
    txt_embed = embed[:TEXT_TOKEN_END]
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    print(f"  Text tokens: {txt_embed.shape[0]}, Visual tokens: {vis_embed.shape[0]}")
    print(f"  Text centroid norm: {txt_embed.mean(dim=0).norm().item():.4f}")
    print(f"  Visual centroid norm: {vis_embed.mean(dim=0).norm().item():.4f}")
    cos_sim = torch.nn.functional.cosine_similarity(
        txt_embed.mean(dim=0).unsqueeze(0), vis_embed.mean(dim=0).unsqueeze(0)
    ).item()
    print(f"  Cosine similarity between centroids: {cos_sim:.4f}")

    # Run tasks
    print("\nRunning baseline inference...")
    summary = {
        "condition": "baseline",
        "model": "Emu3-Chat",
        "target_layers": [],
        "description": "No intervention (baseline)",
        "axis_info": {
            "text_token_range": f"[0, {TEXT_TOKEN_END})",
            "visual_token_range": f"[{VISUAL_TOKEN_START}, {VISUAL_TOKEN_END})",
            "centroid_cosine_sim": cos_sim,
        },
        "tasks": {},
    }

    for task_name in args.tasks:
        print(f"\n--- {task_name} ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")

        summary["tasks"][task_name] = {
            "accuracy": accuracy,
            "n_examples": len(results),
            "n_correct": n_correct,
        }

        with open(os.path.join(OUTPUT_DIR, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Save summary
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Baseline results summary:")
    for task_name, info in summary["tasks"].items():
        print(f"  {task_name:30s}: {info['accuracy']:.4f} ({info['n_correct']}/{info['n_examples']})")
    print(f"\nSaved to {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

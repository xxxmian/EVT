#!/usr/bin/env python3
"""
Emu3-Chat Hidden State Intervention Experiment
================================================
Remove the text↔visual axis component from hidden states at specific
transformer layers via forward hooks. Measure accuracy impact per task
to test whether this direction causally supports spatial reasoning.

Model: BAAI/Emu3-Chat (trust_remote_code=True)

Emu3 vocabulary layout:
  Text tokens:   0 – 151642  (tiktoken BPE, 151643 tokens)
  Special:       151643 – 151853  (endoftext, im_start/end, extras, img markers)
  Visual tokens: 151854 – 184621  (32768 VQ codebook tokens)

Conditions (layer ranges are 0-indexed, Emu3 has 32 layers):
  - baseline:   no intervention
  - early:      layers 0-7   (control)
  - mid:        layers 8-15  (transition)
  - late:       layers 16-23 (divergence zone)
  - final:      layers 24-31 (last layers)
  - all:        layers 0-31  (maximum intervention)
  - single_28:  layer 28 only
  - single_31:  layer 31 only

Usage:
  python run_experiment.py --condition baseline --gpu 0
  python run_experiment.py --condition final --gpu 1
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
OUTPUT_DIR = "./pilot/emu3/results"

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

# Emu3 vocabulary boundaries
TEXT_TOKEN_END = 151643       # exclusive: text tokens are [0, TEXT_TOKEN_END)
VISUAL_TOKEN_START = 151854   # inclusive
VISUAL_TOKEN_END = 184622     # exclusive: visual tokens are [VISUAL_TOKEN_START, VISUAL_TOKEN_END)

# Layer ranges for each condition (0-indexed, Emu3 has 32 layers)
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


def compute_text_visual_axis(model):
    """Compute the text↔visual axis from Emu3's embedding matrix.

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


def make_hook_fn(axis_device):
    """Create a hook function that removes the axis component from hidden states."""
    def remove_axis_component(module, input, output):
        h = output[0]  # hidden state, shape [batch, seq_len, hidden_dim]
        ax = axis_device.to(h.device)
        # Compute projection of h onto axis
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        # Remove the axis component
        h_modified = h.float() - projection * ax
        h_modified = h_modified.to(h.dtype)
        # Return modified output (preserve other outputs like attention weights)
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
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    condition = args.condition
    target_layers = CONDITION_LAYERS[condition]

    out_dir = os.path.join(OUTPUT_DIR, condition)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Emu3-Chat Hidden State Intervention: {condition}")
    print(f"Target layers: {target_layers if target_layers else 'none (baseline)'}")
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

    # Compute axis and register hooks
    hooks = []
    if target_layers:
        print("\nComputing text↔visual axis...")
        axis = compute_text_visual_axis(model)
        print(f"  Axis norm (should be 1.0): {axis.norm().item():.6f}")

        # Report axis diagnostics
        embed = model.model.embed_tokens.weight.data.float()
        txt_embed = embed[:TEXT_TOKEN_END]
        vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
        print(f"  Text tokens: {txt_embed.shape[0]}, Visual tokens: {vis_embed.shape[0]}")
        cos_sim = torch.nn.functional.cosine_similarity(
            txt_embed.mean(dim=0).unsqueeze(0), vis_embed.mean(dim=0).unsqueeze(0)
        ).item()
        print(f"  Centroid cosine similarity: {cos_sim:.4f}")

        print(f"\nRegistering hooks on {len(target_layers)} layers...")
        hook_fn = make_hook_fn(axis)
        for layer_idx in target_layers:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
            print(f"  Layer {layer_idx}: hook registered")

    # Run all tasks
    print("\nRunning inference...")
    summary = {
        "condition": condition,
        "model": "Emu3-Chat",
        "target_layers": target_layers,
        "description": f"Remove text↔visual axis from hidden states at layers {target_layers}" if target_layers else "No intervention (baseline)",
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
    print("Results summary:")
    for task_name, info in summary["tasks"].items():
        print(f"  {task_name:45s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Emu3-Chat Random Direction Control Experiment
==============================================
Test whether the spatial-selective effect observed with per-layer text↔visual
DiffMean axes (v3, alpha=0.50, early L0-7) is specific to that particular
direction, or whether ANY direction removal produces similar results.

Target (from v3): navigate → 0.000, bool_expr → 0.188, DD ≈ +0.208
Baseline (from v2): navigate 0.416, bool_expr 0.396

Directions (22 total):
  - random_00 .. random_19: each is 8 independent per-layer random unit vectors
                            (matches per-layer structure of DiffMean target)
  - matched_00, matched_01: split text embeddings randomly in half,
                            centroid diff, normalize, broadcast to all 8 layers

All apply alpha=0.50 partial removal at L0-7, same as v3 target.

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
MODEL_PATH = "./LLMs/Emu3-Chat"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/emu3/random_control/results"

# Only navigate + bool_expr (match v3 for direct comparison)
ALL_TASKS = ["navigate", "boolean_expressions"]
TASK_GROUP = {"navigate": "spatial", "boolean_expressions": "control"}

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128

# Emu3 text token range (for matched controls)
TEXT_TOKEN_END = 151643

TARGET_LAYERS = list(range(0, 8))  # L0-L7, same as v3 early
ALPHA = 0.50                        # v3 best sweet spot (selectivity +0.208)
HIDDEN_DIM = 4096

N_RANDOM = 20
N_MATCHED = 2
N_TOTAL = N_RANDOM + N_MATCHED

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)


def generate_all_directions(model, seed=42):
    """Generate 20 random + 2 matched-control direction SETS.

    Each direction "set" is a dict {layer_idx: unit_vector} covering L0-7.

    Random (20): each layer gets an independent random unit vector
                 (matches per-layer structure of DiffMean target).
    Matched (2): split text embeddings randomly in half, centroid difference,
                 normalize, then broadcast same vector to all 8 target layers.

    Returns: list of (name, dict[layer_idx → tensor[4096]])
    """
    directions = []

    # ── 20 per-layer random direction sets ──
    rng = np.random.RandomState(seed)
    for i in range(N_RANDOM):
        layer_axes = {}
        for layer_idx in TARGET_LAYERS:
            v = rng.randn(HIDDEN_DIM).astype(np.float32)
            v = v / np.linalg.norm(v)
            layer_axes[layer_idx] = torch.from_numpy(v)
        directions.append((f"random_{i:02d}", layer_axes))

    # ── 2 matched controls: split text embeddings ──
    embed = model.model.embed_tokens.weight.data.float().cpu()
    txt_embed = embed[:TEXT_TOKEN_END]  # [151643, 4096]
    n_text = txt_embed.shape[0]

    for i in range(N_MATCHED):
        gen = torch.Generator().manual_seed(seed + 100 + i)
        perm = torch.randperm(n_text, generator=gen)
        half = n_text // 2
        group_a = txt_embed[perm[:half]]
        group_b = txt_embed[perm[half:half * 2]]
        centroid_a = group_a.mean(dim=0)
        centroid_b = group_b.mean(dim=0)
        axis = centroid_a - centroid_b
        axis = axis / axis.norm()
        # Broadcast same vector to all target layers
        layer_axes = {layer_idx: axis.clone() for layer_idx in TARGET_LAYERS}
        directions.append((f"matched_{i:02d}", layer_axes))

    return directions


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
    for ex in tqdm(examples, desc=f"    {task_name}"):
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


def run_single_direction(model, tokenizer, device, dir_name, layer_axes):
    """Register per-layer hooks for one direction set, run tasks, remove hooks."""
    print(f"\n  === Direction: {dir_name} ===")

    # Register per-layer hooks
    hooks = []
    for layer_idx in TARGET_LAYERS:
        axis_for_layer = layer_axes[layer_idx]
        hook_fn = make_hook_fn(axis_for_layer, ALPHA)
        h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        hooks.append(h)

    # Run tasks
    summary = {
        "direction": dir_name,
        "alpha": ALPHA,
        "target_layers": TARGET_LAYERS,
        "tasks": {},
    }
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
    print(f"Emu3-Chat Random Direction Control (alpha={ALPHA})")
    print(f"GPU: {args.gpu}, Directions: {dir_indices}")
    print(f"Target layers: {TARGET_LAYERS}")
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

    # Generate all 22 directions (deterministic via seed)
    print("\nGenerating 22 control directions (20 random + 2 matched)...")
    all_directions = generate_all_directions(model)
    print(f"  Total directions: {len(all_directions)}")

    # Run selected
    for idx in dir_indices:
        if idx >= len(all_directions):
            print(f"  Skipping invalid index {idx}")
            continue
        dir_name, layer_axes = all_directions[idx]
        run_single_direction(model, tokenizer, device, dir_name, layer_axes)

    print("\n" + "=" * 60)
    print("All directions complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

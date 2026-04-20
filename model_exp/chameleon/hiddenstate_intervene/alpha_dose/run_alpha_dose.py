#!/usr/bin/env python3
"""
Alpha Dose-Response Curve at Hub Layers
========================================
Robustness check: instead of only testing complete axis removal (α=1.0),
sweep α across [0.0, 0.1, ..., 1.0] at the hub-layer range (L24-31) and
plot the full dose-response curve.

The intervention at each hooked layer is:
    h' = h - α · (h · axis) · axis

α=0.0 is a no-op and should reproduce baseline performance.
α=1.0 matches the existing "final" condition in run_experiment.py.

Usage:
  python run_alpha_dose.py --alpha 0.0 --gpu 0
  python run_alpha_dose.py --alpha 0.5 --gpu 1
  # or sweep all alphas on one GPU (slower):
  python run_alpha_dose.py --alpha all --gpu 0
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "./LLMs/chameleon-7b"
DATA_DIR    = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR  = "./pilot/hiddenstate_intervene/alpha_dose/results"

TASKS = {
    "spatial":  ["navigate", "geometric_shapes"],
    "grayzone": ["tracking_shuffled_objects_three_objects"],
    "control":  ["boolean_expressions", "multistep_arithmetic_two"],
}
ALL_TASKS  = [t for g in ["spatial", "grayzone", "control"] for t in TASKS[g]]
TASK_GROUP = {t: g for g, ts in TASKS.items() for t in ts}

MAX_EXAMPLES   = 250
MAX_NEW_TOKENS = 128
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END   = 8192
RESERVED_END       = 16384

HUB_LAYERS  = list(range(0, 8))              # "early" range — where the spatial-selective effect peaks
ALPHA_GRID  = [round(a * 0.1, 1) for a in range(11)]   # 0.0, 0.1, …, 1.0

COT_PROMPT_TEMPLATE = "Q: {question}\nLet's think step by step.\nA:"


# ─── Helpers ──────────────────────────────────────────────────────────────────

def compute_centroid_axis(model):
    embed = model.model.embed_tokens.weight.data.float()
    vis_centroid = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END].mean(dim=0)
    txt_centroid = embed[RESERVED_END:].mean(dim=0)
    axis = txt_centroid - vis_centroid
    return (axis / axis.norm()).cpu()


def make_hook_fn(axis_cpu, alpha):
    """Hook that removes α * projection from hidden states."""
    def hook(module, input, output):
        if alpha == 0.0:
            return output
        h  = output[0]
        ax = axis_cpu.to(h.device)
        proj  = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + output[1:]
    return hook


def load_task_data(task_name):
    with open(os.path.join(DATA_DIR, f"{task_name}.json")) as f:
        return json.load(f)["examples"][:MAX_EXAMPLES]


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
    return lines[-1].rstrip(".") if lines else text


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt  = target.strip().lower().rstrip(".")
    if pred == tgt or tgt in pred or pred.endswith(tgt):
        return True
    if task_name == "boolean_expressions":
        for val in ["true", "false"]:
            if val in pred and val == tgt:
                return True
    if task_name == "navigate":
        for val in ["yes", "no"]:
            if val in pred and val == tgt:
                return True
    return False


def run_task(model, tokenizer, task_name, device):
    examples = load_task_data(task_name)
    correct, results = 0, []
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt    = COT_PROMPT_TEMPLATE.format(question=ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            outputs = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen_text  = tokenizer.decode(outputs[0, input_ids.shape[1]:], skip_special_tokens=True)
        predicted = extract_answer(gen_text, task_name)
        is_correct = check_answer(predicted, ex["target"], task_name)
        if is_correct:
            correct += 1
        results.append({
            "input": ex["input"][:200], "target": ex["target"],
            "predicted": predicted, "correct": is_correct,
            "gen_text": gen_text[:500],
        })
    return correct / len(examples), results


def run_one_alpha(model, tokenizer, device, axis, alpha):
    """Register hooks for this alpha, run all tasks, remove hooks, return summary."""
    alpha_str = f"alpha_{alpha:.1f}".replace(".", "p")
    out_dir   = os.path.join(OUTPUT_DIR, alpha_str)
    os.makedirs(out_dir, exist_ok=True)

    # Check if already done
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.isfile(summary_path):
        print(f"  [skip] α={alpha:.1f} — results already exist")
        with open(summary_path) as f:
            return json.load(f)

    print(f"\n{'='*60}")
    print(f"  α = {alpha:.1f}  (layers L{HUB_LAYERS[0]}–L{HUB_LAYERS[-1]})")
    print(f"{'='*60}")

    hook_fn = make_hook_fn(axis, alpha)
    hooks   = [model.model.layers[l].register_forward_hook(hook_fn) for l in HUB_LAYERS]

    summary = {"alpha": alpha, "hub_layers": HUB_LAYERS, "tasks": {}}
    for task_name in ALL_TASKS:
        group = TASK_GROUP[task_name]
        print(f"\n--- {task_name} ({group}) ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")
        summary["tasks"][task_name] = {
            "group": group, "accuracy": accuracy,
            "n_examples": len(results), "n_correct": n_correct,
        }
        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    for h in hooks:
        h.remove()

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", required=True,
                        help="Alpha value 0.0–1.0, or 'all' to sweep sequentially")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    if args.alpha == "all":
        alphas = ALPHA_GRID
    else:
        a = float(args.alpha)
        if a not in ALPHA_GRID:
            raise ValueError(f"--alpha must be one of {ALPHA_GRID} or 'all'")
        alphas = [a]

    print("=" * 60)
    print(f"Alpha Dose-Response Experiment")
    print(f"Hub layers: L{HUB_LAYERS[0]}–L{HUB_LAYERS[-1]}")
    print(f"Alpha values to run: {alphas}")
    print("=" * 60)

    print("\nLoading model…")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device

    print("\nComputing embedding-centroid axis…")
    axis = compute_centroid_axis(model)
    print(f"  Axis norm = {axis.norm().item():.6f}")

    for alpha in alphas:
        run_one_alpha(model, tokenizer, device, axis, alpha)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

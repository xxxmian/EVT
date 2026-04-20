#!/usr/bin/env python3
"""
Emu3-Chat L24-31 Per-Layer Scan (final block)
===============================================
Apply the per-layer text↔visual DiffMean intervention at ONE layer at a time,
within the final block (L24-31), to identify which single layer carries
the most spatial-selective information in this "secondary carrier" region.

Background: v4 discovered that final block (L24-31) also shows significant
spatial selectivity (DD=+0.172, p<0.0001, α=0.50), distinct from the primary
early-block carrier. This scan localizes it.

All conditions use α=0.50 (same as v4's best for final, matches layer_scan/).

8 conditions (L24..L31) on 8 GPUs.

Usage:
  python run_single_layer.py --layer 24 --gpu 0
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "./LLMs/Emu3-Chat"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/emu3/layer_scan_final/results"
AXES_PATH = "./pilot/emu3/results/layer_axes.pt"

ALL_TASKS = ["navigate", "boolean_expressions"]
TASK_GROUP = {"navigate": "spatial", "boolean_expressions": "control"}

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128
ALPHA = 0.50

COT_PROMPT_TEMPLATE = "Q: {question}\nLet's think step by step.\nA:"


def make_hook_fn(axis_for_layer, alpha):
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_for_layer.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + output[1:]
    return remove_axis_component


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
    tgt = target.strip().lower().rstrip(".")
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
    correct = 0
    results = []
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = COT_PROMPT_TEMPLATE.format(question=ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            outputs = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:], skip_special_tokens=True)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True, help="Layer index 24-31")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    layer = args.layer
    if layer < 24 or layer > 31:
        raise ValueError(f"Layer must be in [24, 31], got {layer}")
    cond_name = f"layer_{layer}"
    out_dir = os.path.join(OUTPUT_DIR, cond_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Emu3-Chat Final-Block Layer Scan: L{layer} (alpha={ALPHA})")
    print("=" * 60)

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

    print(f"Loading per-layer axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
    all_axes = axes_data["axes"]
    axis_for_layer = all_axes[layer]
    print(f"  Layer {layer}: axis norm={axis_for_layer.norm().item():.4f}")

    hook = model.model.layers[layer].register_forward_hook(
        make_hook_fn(axis_for_layer, ALPHA))

    summary = {
        "condition": cond_name, "layer": layer, "alpha": ALPHA, "tasks": {},
    }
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

    hook.remove()
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Results for L{layer} (alpha={ALPHA}):")
    for t, info in summary["tasks"].items():
        print(f"  {t:30s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()

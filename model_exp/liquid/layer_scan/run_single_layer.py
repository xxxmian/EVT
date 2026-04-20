#!/usr/bin/env python3
"""
L21-27 Per-Layer Scan — Liquid_V1_7B
=====================================
Remove text↔visual axis component from hidden states at ONE layer at a time.
7 conditions (L21..L27) to identify which layers are causally critical.

Usage:
  python run_single_layer.py --layer 21 --gpu 0
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/liquid/layer_scan/results"

TASKS = {
    "spatial": ["navigate"],
    "control": ["boolean_expressions"],
}
ALL_TASKS = [t for group in ["spatial", "control"] for t in TASKS[group]]
TASK_GROUP = {}
for group, task_list in TASKS.items():
    for t in task_list:
        TASK_GROUP[t] = group

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 64

# Liquid token ranges
VISUAL_TOKEN_START = 256000

# Few-shot prompts (same as main experiment)
NAVIGATE_PROMPT_TEMPLATE = (
    "If you follow these instructions, do you return to the starting point? "
    "Answer Yes or No.\n\n"
    "Example 1:\nTake 1 step. Take 1 step. Turn around. Take 2 steps.\n"
    "Answer: Yes\n\n"
    "Example 2:\nTake 3 steps. Take 1 step. Turn around. Take 2 steps.\n"
    "Answer: No\n\n"
    "Question:\n{question}\n"
    "Answer:"
)

BOOLEAN_PROMPT_TEMPLATE = (
    "Evaluate the boolean expression and answer with True or False.\n\n"
    "not ( True ) and ( True ) = False\n"
    "True and not not ( not False ) = True\n"
    "not True and ( True ) = False\n\n"
    "{question} ="
)

TASK_PROMPT = {
    "navigate": NAVIGATE_PROMPT_TEMPLATE,
    "boolean_expressions": BOOLEAN_PROMPT_TEMPLATE,
}


def compute_text_visual_axis(model):
    embed = model.model.embed_tokens.weight.data.float()
    total_vocab = embed.shape[0]
    vis_centroid = embed[VISUAL_TOKEN_START:total_vocab].mean(dim=0)
    txt_centroid = embed[:VISUAL_TOKEN_START].mean(dim=0)
    axis = txt_centroid - vis_centroid
    return axis / axis.norm()


def make_hook_fn(axis_cpu):
    def remove_axis_component(module, input, output):
        if isinstance(output, torch.Tensor):
            h = output
        elif isinstance(output, tuple):
            h = output[0]
        else:
            h = output[0]

        ax = axis_cpu.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - proj * ax).to(h.dtype)

        if isinstance(output, torch.Tensor):
            return h_mod
        elif isinstance(output, tuple):
            return (h_mod,) + tuple(output[1:])
        else:
            return h_mod
    return remove_axis_component


def load_task_data(task_name):
    with open(os.path.join(DATA_DIR, f"{task_name}.json")) as f:
        return json.load(f)["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    text = text.strip()
    first_word = text.split()[0].strip(".,!;:\"'") if text.split() else text
    if task_name == "navigate":
        if first_word.lower() in ("yes", "no"):
            return first_word
    if task_name == "boolean_expressions":
        if first_word.lower() in ("true", "false"):
            return first_word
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
        return lines[0].rstrip(".")
    return text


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
    template = TASK_PROMPT[task_name]
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = template.format(question=ex["input"])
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
    parser.add_argument("--layer", type=int, required=True, help="Layer index 21-27")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    layer = args.layer
    cond_name = f"layer_{layer}"
    out_dir = os.path.join(OUTPUT_DIR, cond_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Liquid_V1_7B Layer Scan: single layer L{layer}")
    print("=" * 60)

    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    device = next(model.parameters()).device

    print("Computing axis & registering hook...")
    axis = compute_text_visual_axis(model)
    hook = model.model.layers[layer].register_forward_hook(make_hook_fn(axis))

    summary = {"condition": cond_name, "layer": layer, "model": MODEL_ID, "tasks": {}}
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
    for t, info in summary["tasks"].items():
        print(f"  {t:30s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()

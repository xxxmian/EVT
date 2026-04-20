#!/usr/bin/env python3
"""
Liquid_V1_7B v4 — Alpha × Block Matrix
========================================
5 blocks × 4 alphas (reuses v3 data where block=final).

Usage: python run_experiment_v4.py --condition mid --alpha 0.30 --gpu 0
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/liquid/results_v4"
AXES_PATH = "./pilot/liquid/results/layer_axes.pt"

ALL_TASKS = ["navigate", "boolean_expressions"]
TASK_GROUP = {"navigate": "spatial", "boolean_expressions": "control"}
MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 64

CONDITION_LAYERS = {
    "early": list(range(0, 7)),
    "mid":   list(range(7, 14)),
    "late":  list(range(14, 21)),
    "final": list(range(21, 28)),
    "all":   list(range(0, 28)),
}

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
TASK_PROMPT = {"navigate": NAVIGATE_PROMPT_TEMPLATE,
               "boolean_expressions": BOOLEAN_PROMPT_TEMPLATE}


def make_hook_fn(axis, alpha):
    def hook(module, inp, output):
        if isinstance(output, torch.Tensor):
            h = output
        else:
            h = output[0]
        ax = axis.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        if isinstance(output, torch.Tensor):
            return h_mod
        return (h_mod,) + tuple(output[1:])
    return hook


def load_task_data(t):
    with open(os.path.join(DATA_DIR, f"{t}.json")) as f:
        return json.load(f)["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    text = text.strip()
    first_word = text.split()[0].strip(".,!;:\"'") if text.split() else text
    if task_name == "navigate" and first_word.lower() in ("yes", "no"):
        return first_word
    if task_name == "boolean_expressions" and first_word.lower() in ("true", "false"):
        return first_word
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            ans = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in ans:
                    ans = ans[:ans.index(sep)]
            return ans.strip().rstrip(".")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[0].rstrip(".") if lines else text


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")
    if pred == tgt or tgt in pred or pred.endswith(tgt):
        return True
    if task_name == "boolean_expressions":
        for v in ("true", "false"):
            if v in pred and v == tgt:
                return True
    if task_name == "navigate":
        for v in ("yes", "no"):
            if v in pred and v == tgt:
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
    parser.add_argument("--condition", required=True, choices=list(CONDITION_LAYERS.keys()))
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cond = args.condition
    alpha = args.alpha
    target_layers = CONDITION_LAYERS[cond]

    out_dir = os.path.join(OUTPUT_DIR, f"{cond}_alpha_{alpha:.2f}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Liquid v4: {cond} × alpha={alpha:.2f}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    device = next(model.parameters()).device

    axes = torch.load(AXES_PATH, map_location="cpu", weights_only=True)["axes"]
    hooks = []
    for layer_idx in target_layers:
        h = model.model.layers[layer_idx].register_forward_hook(
            make_hook_fn(axes[layer_idx], alpha))
        hooks.append(h)

    summary = {"condition": cond, "alpha": alpha,
               "target_layers": target_layers, "tasks": {}}
    for task_name in ALL_TASKS:
        print(f"--- {task_name} ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  {task_name}: {accuracy:.4f}")
        summary["tasks"][task_name] = {
            "group": TASK_GROUP[task_name], "accuracy": accuracy,
            "n_examples": len(results), "n_correct": n_correct,
        }
        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    for h in hooks:
        h.remove()
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Hidden State Intervention Experiment — Liquid_V1_7B
====================================================
Replication of the Chameleon text↔visual axis intervention on Liquid.

Liquid_V1_7B: GemmaForCausalLM, 28 layers, hidden_size=3072, vocab=264192
  - Text tokens:   0 - 255999  (original Gemma vocabulary)
  - Visual tokens: 256000 - 264191  (8192 VQGAN codebook entries)

Conditions (Liquid has 28 layers):
  - baseline:   no intervention
  - early:      layers 0-6
  - mid:        layers 7-13
  - late:       layers 14-20
  - final:      layers 21-27
  - all:        layers 0-27

Usage:
  python run_experiment.py --condition baseline --gpu 0
  python run_experiment.py --condition early --gpu 0
  # Run all conditions:
  python run_experiment.py --run-all --gpu 0
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = "./pilot/liquid/results"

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
# VISUAL_TOKEN_END will be set from actual vocab size

# Layer ranges for each condition (Liquid has 28 layers)
CONDITION_LAYERS = {
    "baseline": [],
    "early": list(range(0, 7)),
    "mid": list(range(7, 14)),
    "late": list(range(14, 21)),
    "final": list(range(21, 28)),
    "all": list(range(0, 28)),
}

# Few-shot prompts — Liquid (Gemma base) needs in-context examples to follow format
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
    """Compute the text↔visual axis from Liquid's embedding matrix."""
    embed = model.model.embed_tokens.weight.data.float()
    total_vocab = embed.shape[0]

    vis_start = VISUAL_TOKEN_START
    vis_end = total_vocab
    num_visual = vis_end - vis_start

    print(f"  Text tokens: 0 - {vis_start - 1} ({vis_start} tokens)")
    print(f"  Visual tokens: {vis_start} - {vis_end - 1} ({num_visual} tokens)")

    vis_embed = embed[vis_start:vis_end]
    txt_embed = embed[:vis_start]

    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)

    axis = txt_centroid - vis_centroid
    axis = axis / axis.norm()

    # Diagnostic: cosine similarity between centroids
    cos_sim = torch.nn.functional.cosine_similarity(
        txt_centroid.unsqueeze(0), vis_centroid.unsqueeze(0)
    ).item()
    print(f"  Cosine(txt_centroid, vis_centroid): {cos_sim:.4f}")
    print(f"  Axis norm (pre-normalization): {(txt_centroid - vis_centroid).norm().item():.4f}")

    return axis


def make_hook_fn(axis_device):
    """Create a hook function that removes the axis component from hidden states.

    GemmaDecoderLayer output may be a plain Tensor or a tuple depending on
    whether output_attentions / use_cache is enabled. During generate() with
    KV-cache, the output is typically a tuple whose elements may themselves
    be tensors. We need to handle all cases.
    """
    def remove_axis_component(module, input, output):
        import torch
        # Extract hidden state depending on output type
        if isinstance(output, torch.Tensor):
            h = output
        elif isinstance(output, tuple):
            h = output[0]
        else:
            h = output[0]

        ax = axis_device.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = (h.float() - projection * ax).to(h.dtype)

        # Return in same format
        if isinstance(output, torch.Tensor):
            return h_modified
        elif isinstance(output, tuple):
            return (h_modified,) + tuple(output[1:])
        else:
            return h_modified
    return remove_axis_component


def load_task_data(task_name):
    path = os.path.join(DATA_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    """Extract the final answer from generated text.

    With few-shot prompts, the model typically outputs the answer
    as the very first token(s), e.g. " True" or " No".
    """
    text = text.strip()
    # First token/word is usually the answer with few-shot prompts
    first_word = text.split()[0].strip(".,!;:\"'") if text.split() else text
    # For navigate: Yes/No
    if task_name == "navigate":
        if first_word.lower() in ("yes", "no"):
            return first_word
    # For boolean: True/False
    if task_name == "boolean_expressions":
        if first_word.lower() in ("true", "false"):
            return first_word
    # Fallback: try standard markers
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")
    # Fallback: first line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        return lines[0].rstrip(".")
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

    template = TASK_PROMPT[task_name]
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = template.format(question=ex["input"])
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


def run_condition(model, tokenizer, condition, device):
    """Run a single experimental condition."""
    target_layers = CONDITION_LAYERS[condition]
    out_dir = os.path.join(OUTPUT_DIR, condition)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Condition: {condition}")
    print(f"Target layers: {target_layers if target_layers else 'none (baseline)'}")
    print(f"{'=' * 60}")

    # Register hooks
    hooks = []
    if target_layers:
        print("Computing text↔visual axis...")
        axis = compute_text_visual_axis(model)
        print(f"  Axis unit norm: {axis.norm().item():.6f}")

        print(f"Registering hooks on {len(target_layers)} layers...")
        hook_fn = make_hook_fn(axis)
        for layer_idx in target_layers:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)

    # Run tasks
    summary = {
        "condition": condition,
        "target_layers": target_layers,
        "model": MODEL_ID,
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

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default=None,
                        choices=list(CONDITION_LAYERS.keys()))
    parser.add_argument("--run-all", action="store_true",
                        help="Run all conditions sequentially")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    if not args.run_all and args.condition is None:
        parser.error("Specify --condition or --run-all")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Load model once
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"Model loaded: {type(model).__name__}, {model.config.num_hidden_layers} layers")

    conditions = list(CONDITION_LAYERS.keys()) if args.run_all else [args.condition]
    all_summaries = {}

    for cond in conditions:
        summary = run_condition(model, tokenizer, cond, device)
        all_summaries[cond] = summary

    # Print final comparison
    if len(all_summaries) > 1:
        print("\n" + "=" * 70)
        print("FINAL COMPARISON")
        print("=" * 70)
        header = f"{'Condition':12s}"
        for t in ALL_TASKS:
            header += f"  {t:>20s}"
        print(header)
        print("-" * 70)
        for cond in conditions:
            row = f"{cond:12s}"
            for t in ALL_TASKS:
                acc = all_summaries[cond]["tasks"][t]["accuracy"]
                row += f"  {acc:>20.4f}"
            print(row)

        # Save combined results
        combined_path = os.path.join(OUTPUT_DIR, "all_results.json")
        with open(combined_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\nCombined results saved to {combined_path}")


if __name__ == "__main__":
    main()

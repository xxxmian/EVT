#!/usr/bin/env python3
"""
Chameleon-30B Hidden State Intervention Experiment
===================================================
Remove the text↔visual axis component from hidden states at L0-7 via forward
hooks, using 3-shot prompts. Measure accuracy impact across 7 tasks spanning
a spatial→logic gradient.

Tasks (ordered by spatial level):
  navigate (★★★★★), relative_position (★★★★),
  colored_objects (★★★), temporal_simple (★★),
  date_understanding (★½), causal_judgement (★), boolean_expressions (☆)

Usage:
    # Pilot (n=50)
    python run_experiment.py --condition baseline --gpu 0,1 --n_samples 50
    python run_experiment.py --condition early --gpu 2,3 --n_samples 50

    # Full run (n=250)
    python run_experiment.py --condition baseline --gpu 0,1 --n_samples 250
    python run_experiment.py --condition early --gpu 2,3 --n_samples 250
"""

import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from scipy.stats import binomtest, spearmanr
from math import sqrt
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "results")

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 10

# ─── Tasks (spatial→logic gradient) ───────────────────────────────────────────
TASK_ORDER = ["navigate", "relative_position",
              "reasoning_about_colored_objects", "temporal_simple",
              "date_understanding", "causal_judgement", "boolean_expressions"]

SPATIAL_SCORES = {
    "navigate": 5,
    "relative_position": 4,
    "reasoning_about_colored_objects": 3,
    "temporal_simple": 2,
    "date_understanding": 1.5,
    "causal_judgement": 1,
    "boolean_expressions": 0,
}

SPATIAL_LABELS = {
    "navigate": "navigate ★★★★★",
    "relative_position": "relative_pos ★★★★",
    "reasoning_about_colored_objects": "colored_obj ★★★",
    "temporal_simple": "temporal ★★",
    "date_understanding": "date ★½",
    "causal_judgement": "causal ★",
    "boolean_expressions": "boolean ☆",
}

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "relative_position": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/relative_position.jsonl"),
    "reasoning_about_colored_objects": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/reasoning_about_colored_objects.json"),
    "temporal_simple": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/temporal_simple.jsonl"),
    "date_understanding": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/date_understanding.json"),
    "causal_judgement": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/causal_judgement.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

# Indices used as few-shot examples (skip during evaluation)
SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
    "reasoning_about_colored_objects": {3, 5, 24},
    "date_understanding": {0, 2, 13},
}

CHANCE = {
    "navigate": 0.5,
    "relative_position": 0.5,
    "reasoning_about_colored_objects": None,  # computed per-example
    "temporal_simple": 0.5,
    "date_understanding": None,  # computed per-example
    "causal_judgement": 0.5,
    "boolean_expressions": 0.5,
}

# ─── 3-shot examples ─────────────────────────────────────────────────────────
FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "relative_position": [
        ("A is to the left of B. Is A to the right of B?", "False"),
        ("A is above B. Is A above B?", "True"),
        ("A is to the right of B. Is A to the left of B?", "False"),
    ],
    "reasoning_about_colored_objects": [
        ("On the table, you see several items arranged in a row: a fuchsia teddy bear, a red jug, "
         "a gold puzzle, a burgundy bracelet, and a green notebook. How many non-magenta items do "
         "you see to the right of the red item?\n"
         "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(D)"),
        ("On the floor, you see a green bracelet, a purple cat toy, a brown pair of sunglasses, "
         "a black fidget spinner, a red dog leash, and an orange pen. How many objects are neither "
         "black nor blue?\n"
         "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(F)"),
        ("On the table, you see several objects arranged in a row: a yellow cat toy, a pink stress "
         "ball, a silver teddy bear, and a brown booklet. How many non-teal objects do you see to "
         "the left of the yellow object?\n"
         "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(A)"),
    ],
    "temporal_simple": [
        ("Alice ate breakfast before going to school. Did Alice go to school before eating breakfast?", "False"),
        ("Alice did her homework after eating dinner. Did Alice eat dinner before doing her homework?", "True"),
        ("Alice brushed her teeth before taking a shower. Did Alice brush her teeth before taking a shower?", "True"),
    ],
    "date_understanding": [
        ("Today is Christmas Eve of 1937. What is the date tomorrow in MM/DD/YYYY?\n"
         "Options:\n(A) 12/11/1937\n(B) 12/25/1937\n(C) 01/04/1938\n(D) 12/04/1937\n(E) 12/25/2006\n(F) 07/25/1937", "(B)"),
        ("Jane and John married on Jan 2, 1958. It is their 5-year anniversary today. "
         "What is the date one week from today in MM/DD/YYYY?\n"
         "Options:\n(A) 01/16/1961\n(B) 01/09/1963\n(C) 01/09/1996\n(D) 01/09/2063\n(E) 01/09/1960\n(F) 08/09/1963", "(B)"),
        ("Today is the palindrome day of 2020, because the MMDDYYYY format of the date is "
         "the same backwards as forwards. What is the date a month ago in MM/DD/YYYY?\n"
         "Options:\n(A) 01/01/2020\n(B) 01/02/2020\n(C) 10/02/2019\n(D) 11/05/2019\n(E) 01/02/1931\n(F) 01/03/2020", "(B)"),
    ],
    "causal_judgement": [
        ("How would a typical person answer each of the following questions about causation?\n"
         "Billy and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. "
         "If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. "
         "Did Suzy cause the bottle to shatter?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "A bear and a hunter are in the woods. The hunter shoots at the bear. The bullet misses. "
         "The sound of the gunshot startles the bear, causing it to run away. "
         "Did the hunter cause the bear to run away?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "An intern is taking care of a patient in a hospital. The intern notices that the patient is "
         "doing fine. The intern checks the patient's chart and sees that a doctor prescribed a "
         "particular medication for the patient. The intern cannot figure out the reason for the "
         "prescription but decides not to administer the medication. "
         "Did the intern cause the patient to be fine?\nOptions:\n- Yes\n- No", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}

# Layer ranges (30B has 48 layers)
CONDITION_LAYERS = {
    "baseline": [],
    "early": list(range(0, 8)),       # L0-L7 (same indices as 7B)
    "early12": list(range(0, 12)),    # L0-L11 (proportional to 7B's L0-7: 25%)
    "mid": list(range(12, 24)),       # L12-L23
    "late": list(range(24, 36)),      # L24-L35
    "final": list(range(36, 48)),     # L36-L47
    "all": list(range(0, 48)),        # All 48 layers
}


# ─── Axis computation ────────────────────────────────────────────────────────
def compute_text_visual_axis(model):
    """Compute the text↔visual axis from embedding matrix (on CPU to save GPU mem)."""
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt_embed = embed[RESERVED_END:]
    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)
    axis = txt_centroid - vis_centroid
    axis = axis / axis.norm()
    return axis


def make_hook_fn(axis_cpu):
    """Create a hook that removes the axis component from hidden states.

    Uses a per-device cache for the axis tensor to avoid repeated transfers,
    and operates in the model's native dtype (bf16) to minimize memory overhead.
    """
    _axis_cache = {}

    def remove_axis_component(module, input, output):
        h = output[0]  # [batch, seq_len, hidden_dim]
        device = h.device
        if device not in _axis_cache:
            _axis_cache[device] = axis_cpu.to(device).to(h.dtype)
        ax = _axis_cache[device]
        projection = (h * ax).sum(dim=-1, keepdim=True)
        h_modified = h - projection * ax
        return (h_modified,) + output[1:]
    return remove_axis_component


# ─── Data loading ─────────────────────────────────────────────────────────────
def load_task_data(task_name, n_samples):
    """Load evaluation data, skipping few-shot examples if from dataset."""
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())

    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    else:  # jsonl
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]

    return examples[:n_samples]


# ─── Prompt & extraction ─────────────────────────────────────────────────────
def build_prompt(task_name, test_input):
    """Build 3-shot prompt."""
    shots = FEWSHOT[task_name]
    parts = []
    for q, a in shots:
        parts.append(f"Q: {q}\nA: {a}")
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    """Extract answer from generated text."""
    text_stripped = text.strip()
    text_lower = text_stripped.lower()

    # Multi-choice tasks: look for (A), (B), etc.
    if task_name in ("reasoning_about_colored_objects", "date_understanding"):
        match = re.search(r'\(([A-Z])\)', text_stripped)
        if match:
            return f"({match.group(1)})"
        match = re.match(r'^\s*([A-Z])\b', text_stripped)
        if match:
            return f"({match.group(1)})"
        return "no_match"

    # Yes/No tasks
    if task_name in ("navigate", "causal_judgement"):
        match = re.search(r'\b(yes|no)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    # True/False tasks
    else:
        match = re.search(r'\b(true|false)\b', text_lower)
        if match:
            return match.group(1).capitalize()

    # Fallback
    match = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if match:
        word = match.group(1)
        normalize = {"yes": "Yes", "no": "No", "true": "True", "false": "False"}
        return normalize[word]

    return "no_match"


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True,
                        choices=list(CONDITION_LAYERS.keys()))
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    condition = args.condition
    target_layers = CONDITION_LAYERS[condition]

    out_dir = os.path.join(args.output_dir or OUTPUT_DIR, condition)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"Chameleon-30B Intervention: {condition} (n={args.n_samples})")
    print(f"Target layers: {target_layers if target_layers else 'none (baseline)'}")
    print(f"GPU: {args.gpu}")
    print("=" * 70)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, "
          f"hidden_size: {model.config.hidden_size}")

    # Compute axis and register hooks
    hooks = []
    if target_layers:
        print("\nComputing text↔visual axis...")
        axis = compute_text_visual_axis(model)
        print(f"  Axis norm: {axis.norm().item():.6f}")
        print(f"  Axis dim:  {axis.shape[0]}")

        print(f"\nRegistering hooks on {len(target_layers)} layers...")
        hook_fn = make_hook_fn(axis)
        for layer_idx in target_layers:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
        print(f"  Hooks registered on layers {target_layers}")

    # Run evaluation
    all_results = {}

    for task_name in TASK_ORDER:
        print(f"\n{'='*60}")
        print(f"Task: {SPATIAL_LABELS[task_name]}")
        print(f"{'='*60}")

        examples = load_task_data(task_name, args.n_samples)
        print(f"  Loaded {len(examples)} examples")

        correct = 0
        no_match = 0
        details = []

        for ex in tqdm(examples, desc=f"  {task_name}"):
            prompt = build_prompt(task_name, ex["input"])
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids

            device = next(model.parameters()).device
            input_ids = input_ids.to(device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

            gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:],
                                        skip_special_tokens=True)
            predicted = extract_answer(gen_text, task_name)
            is_correct = predicted.lower() == ex["target"].lower()
            if is_correct:
                correct += 1
            if predicted == "no_match":
                no_match += 1

            details.append({
                "input": ex["input"][:200],
                "target": ex["target"],
                "predicted": predicted,
                "correct": is_correct,
                "gen_text": gen_text[:200],
            })

        n = len(examples)
        accuracy = correct / n
        no_match_rate = no_match / n

        all_results[task_name] = {
            "n": n,
            "correct": correct,
            "accuracy": accuracy,
            "no_match": no_match,
            "no_match_rate": no_match_rate,
            "details": details,
        }

        print(f"  Accuracy:  {accuracy:.1%} ({correct}/{n})")
        print(f"  No-match:  {no_match_rate:.1%} ({no_match}/{n})")

    # Remove hooks
    for h in hooks:
        h.remove()

    # Save results
    summary = {
        "condition": condition,
        "target_layers": target_layers,
        "n_samples": args.n_samples,
        "model": "chameleon-30b",
        "prompt": "3-shot",
        "tasks": {},
    }
    for task_name in TASK_ORDER:
        r = all_results[task_name]
        summary["tasks"][task_name] = {
            "spatial_level": SPATIAL_SCORES[task_name],
            "accuracy": r["accuracy"],
            "n": r["n"],
            "correct": r["correct"],
            "no_match": r["no_match"],
        }
        # Save per-task details
        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(r["details"], f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ─── Summary table ────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"CHAMELEON-30B {condition.upper()} (n={args.n_samples})")
    print(f"{'='*70}")
    print(f"{'Task':<40} {'Score':>6} {'N':>4} {'Accuracy':>10} {'No-match':>10}")
    print(f"{'-'*40} {'-'*6} {'-'*4} {'-'*10} {'-'*10}")
    for task_name in TASK_ORDER:
        r = all_results[task_name]
        print(f"{SPATIAL_LABELS[task_name]:<40} {SPATIAL_SCORES[task_name]:>6} {r['n']:>4} "
              f"{r['accuracy']:>9.1%} {r['no_match_rate']:>9.1%}")

    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()

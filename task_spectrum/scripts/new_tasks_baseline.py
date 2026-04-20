"""
Chameleon-30B 3-shot baseline for 3 new candidate tasks:
  - reasoning_about_colored_objects (multi-choice, ~18 options)
  - date_understanding (multi-choice, 6 options)
  - causal_judgement (binary Yes/No)

Usage:
    python new_tasks_baseline.py \
        --model_path /path/to/chameleon-30b \
        --gpu 2,3 \
        --n_samples 50
"""

import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from scipy.stats import binomtest
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = "."

TASK_SOURCES = {
    "reasoning_about_colored_objects": os.path.join(
        DATA_ROOT, "BIG-Bench-Hard/bbh/reasoning_about_colored_objects.json"),
    "date_understanding": os.path.join(
        DATA_ROOT, "BIG-Bench-Hard/bbh/date_understanding.json"),
    "causal_judgement": os.path.join(
        DATA_ROOT, "BIG-Bench-Hard/bbh/causal_judgement.json"),
}

# ── 3-shot examples (hand-picked from dataset, indices recorded) ──────────

# reasoning_about_colored_objects: pick 3 short examples with fewer options
# We'll use indices 3, 5, 6 (shorter inputs)
FEWSHOT = {
    "reasoning_about_colored_objects": [
        # index 3
        (
            "On the table, you see several items arranged in a row: a fuchsia teddy bear, a red jug, "
            "a gold puzzle, a burgundy bracelet, and a green notebook. How many non-magenta items do "
            "you see to the right of the red item?\n"
            "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six",
            "(D)"
        ),
        # index 5
        (
            "On the floor, you see a green bracelet, a purple cat toy, a brown pair of sunglasses, "
            "a black fidget spinner, a red dog leash, and an orange pen. How many objects are neither "
            "black nor blue?\n"
            "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six",
            "(F)"
        ),
        # index 24
        (
            "On the table, you see several objects arranged in a row: a yellow cat toy, a pink stress "
            "ball, a silver teddy bear, and a brown booklet. How many non-teal objects do you see to "
            "the left of the yellow object?\n"
            "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six",
            "(A)"
        ),
    ],
    "date_understanding": [
        (
            "Today is Christmas Eve of 1937. What is the date tomorrow in MM/DD/YYYY?\n"
            "Options:\n(A) 12/11/1937\n(B) 12/25/1937\n(C) 01/04/1938\n(D) 12/04/1937\n(E) 12/25/2006\n(F) 07/25/1937",
            "(B)"
        ),
        (
            "Jane and John married on Jan 2, 1958. It is their 5-year anniversary today. "
            "What is the date one week from today in MM/DD/YYYY?\n"
            "Options:\n(A) 01/16/1961\n(B) 01/09/1963\n(C) 01/09/1996\n(D) 01/09/2063\n(E) 01/09/1960\n(F) 08/09/1963",
            "(B)"
        ),
        (
            "Today is the palindrome day of 2020, because the MMDDYYYY format of the date is "
            "the same backwards as forwards. What is the date a month ago in MM/DD/YYYY?\n"
            "Options:\n(A) 01/01/2020\n(B) 01/02/2020\n(C) 10/02/2019\n(D) 11/05/2019\n(E) 01/02/1931\n(F) 01/03/2020",
            "(B)"
        ),
    ],
    "causal_judgement": [
        (
            "How would a typical person answer each of the following questions about causation?\n"
            "Billy and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. "
            "If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. "
            "Did Suzy cause the bottle to shatter?\nOptions:\n- Yes\n- No",
            "Yes"
        ),
        (
            "How would a typical person answer each of the following questions about causation?\n"
            "A bear and a hunter are in the woods. The hunter shoots at the bear. The bullet misses. "
            "The sound of the gunshot startles the bear, causing it to run away. "
            "Did the hunter cause the bear to run away?\nOptions:\n- Yes\n- No",
            "Yes"
        ),
        (
            "How would a typical person answer each of the following questions about causation?\n"
            "An intern is taking care of a patient in a hospital. The intern notices that the patient is "
            "doing fine. The intern checks the patient's chart and sees that a doctor prescribed a "
            "particular medication for the patient. The intern cannot figure out the reason for the "
            "prescription but decides not to administer the medication. "
            "Did the intern cause the patient to be fine?\nOptions:\n- Yes\n- No",
            "No"
        ),
    ],
}

# Indices to skip (used as few-shot)
SKIP_INDICES = {
    "reasoning_about_colored_objects": {3, 5, 24},
    "date_understanding": {0, 2, 13},  # used as few-shot examples
    "causal_judgement": set(),  # few-shot examples are custom, not from dataset
}


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    with open(path) as f:
        data = json.load(f)
    examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    return examples[:n_samples]


def compute_chance(task_name, examples):
    """Compute chance level from option counts."""
    if task_name == "causal_judgement":
        return 0.5
    # Count options per example, take average
    n_opts = []
    for ex in examples:
        opts = re.findall(r'\([A-Z]\)', ex["input"])
        if opts:
            n_opts.append(len(opts))
    if n_opts:
        avg_opts = sum(n_opts) / len(n_opts)
        return 1.0 / avg_opts
    return 0.5


def build_prompt(task_name, test_input):
    shots = FEWSHOT[task_name]
    parts = []
    for q, a in shots:
        parts.append(f"Q: {q}\nA: {a}")
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    text = text.strip()
    if task_name == "causal_judgement":
        match = re.search(r'\b(yes|no)\b', text.lower())
        if match:
            return match.group(1).capitalize()
        return "no_match"
    else:
        # Multi-choice: find (A), (B), etc.
        match = re.search(r'\(([A-Z])\)', text)
        if match:
            return f"({match.group(1)})"
        # Try just a single capital letter at start
        match = re.match(r'^\s*([A-Z])\b', text)
        if match:
            return f"({match.group(1)})"
        return "no_match"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output_path", type=str, default="new_tasks_pilot_results.json")
    parser.add_argument("--n_samples", type=int, default=50)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    task_order = ["reasoning_about_colored_objects", "date_understanding", "causal_judgement"]

    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = ChameleonForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded, device_map: {model.hf_device_map.get('model.layers.0', 'unknown')}")

    all_results = {}

    for task_name in task_order:
        print(f"\n{'='*60}")
        print(f"Task: {task_name}")
        print(f"{'='*60}")

        examples = load_task_data(task_name, args.n_samples)
        chance = compute_chance(task_name, examples)
        print(f"  Loaded {len(examples)} examples, chance={chance:.2%}")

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
                    max_new_tokens=10,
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
        btest = binomtest(correct, n, chance, alternative="greater")
        p_value = btest.pvalue
        significant = p_value < 0.05
        no_match_rate = no_match / n

        all_results[task_name] = {
            "n": n,
            "correct": correct,
            "accuracy": accuracy,
            "chance": chance,
            "p_value": float(p_value),
            "significant": bool(significant),
            "no_match": no_match,
            "no_match_rate": no_match_rate,
            "details": details,
        }

        print(f"  Accuracy:  {accuracy:.1%} ({correct}/{n})")
        print(f"  Chance:    {chance:.2%}")
        print(f"  p-value:   {p_value:.4f} {'✓' if significant else '✗'}")
        print(f"  No-match:  {no_match_rate:.1%} ({no_match}/{n})")

    # Save results
    out_path = os.path.join(BASE, args.output_path)
    save_data = {}
    for task_name, res in all_results.items():
        save_data[task_name] = {k: v for k, v in res.items() if k != "details"}
        save_data[task_name]["details"] = res["details"]
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: {out_path}")

    # Summary
    print(f"\n{'='*90}")
    print(f"NEW TASKS PILOT BASELINE (n={args.n_samples})")
    print(f"{'='*90}")
    print(f"{'Task':<40} {'N':>4} {'Accuracy':>10} {'Chance':>8} {'p-value':>10} {'Viable':>8} {'No-match':>10}")
    print(f"{'-'*40} {'-'*4} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*10}")
    for task_name in task_order:
        r = all_results[task_name]
        mark = "✓ Yes" if r["significant"] else "✗ No"
        print(f"{task_name:<40} {r['n']:>4} {r['accuracy']:>9.1%} {r['chance']:>7.2%} "
              f"{r['p_value']:>10.4f} {mark:>8} {r['no_match_rate']:>9.1%}")


if __name__ == "__main__":
    main()

"""
Chameleon-30B 3-shot baseline evaluation on all candidate tasks.

Usage:
    python chameleon30b_full_baseline.py \
        --model_path /path/to/chameleon-30b \
        --gpu 2,3 \
        --n_samples 50   # pilot first, then 250 for full run
"""

import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from scipy.stats import binomtest
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ── Data paths ───────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = "."

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
    "web_of_lies": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/web_of_lies.json"),
    "variant_A": os.path.join(DATA_ROOT, "pilot/spatialtask/navigate_variants/data/variant_A.json"),
    "variant_C": os.path.join(DATA_ROOT, "pilot/spatialtask/navigate_variants/data/variant_C.json"),
    "relative_position": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/relative_position.jsonl"),
    "temporal_simple": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/temporal_simple.jsonl"),
}

# ── 3-shot examples (hardcoded, verified correct) ───────────
FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "variant_A": [
        ("Move 3 units up. Move 3 units down. Did you return to the starting point?", "Yes"),
        ("Move 2 units left. Move 5 units right. Did you return to the starting point?", "No"),
        ("Move 1 unit up. Move 2 units right. Move 1 unit down. Move 2 units left. Did you return to the starting point?", "Yes"),
    ],
    "variant_C": [
        ("You are at (0, 0). Move to (3, 0). Then move to (0, 0). Did you return to the starting point?", "Yes"),
        ("You are at (0, 0). Move to (2, 3). Then move to (1, -1). Did you return to the starting point?", "No"),
        ("You are at (0, 0). Move to (1, 2). Then move to (-1, -2). Did you return to the starting point?", "Yes"),
    ],
    "relative_position": [
        ("A is to the left of B. Is A to the right of B?", "False"),
        ("A is above B. Is A above B?", "True"),
        ("A is to the right of B. Is A to the left of B?", "False"),
    ],
    "temporal_simple": [
        ("Alice ate breakfast before going to school. Did Alice go to school before eating breakfast?", "False"),
        ("Alice did her homework after eating dinner. Did Alice eat dinner before doing her homework?", "True"),
        ("Alice brushed her teeth before taking a shower. Did Alice brush her teeth before taking a shower?", "True"),
    ],
    # web_of_lies: indices 0, 1, 4 from dataset (2 No + 1 Yes)
    "web_of_lies": [
        ("Sherrie tells the truth. Vernell says Sherrie tells the truth. Alexis says Vernell lies. Michaela says Alexis tells the truth. Elanor says Michaela tells the truth. Does Elanor tell the truth?", "No"),
        ("Kristian lies. Sherrie says Kristian lies. Delbert says Sherrie lies. Jerry says Delbert tells the truth. Shalonda says Jerry tells the truth. Does Shalonda tell the truth?", "No"),
        ("Tamika lies. Raymond says Tamika tells the truth. Willian says Raymond tells the truth. Shaunda says Willian lies. Elanor says Shaunda tells the truth. Does Elanor tell the truth?", "Yes"),
    ],
    # boolean_expressions: indices 0, 1, 2 from dataset
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}

# Indices to skip in evaluation (used as few-shot examples from the dataset)
SKIP_INDICES = {
    "web_of_lies": {0, 1, 4},
    "boolean_expressions": {0, 1, 2},
}

# Chameleon-7B reference baselines (from prior experiments)
REF_7B = {
    "navigate": 0.420,
    "boolean_expressions": 0.432,
    "web_of_lies": 0.244,
    "variant_A": 0.276,
    "variant_C": 0.176,
    "relative_position": None,
    "temporal_simple": None,
}

CHANCE = {
    "navigate": 0.5,
    "boolean_expressions": 0.5,
    "web_of_lies": 0.5,
    "variant_A": 0.5,
    "variant_C": 0.5,
    "relative_position": 0.5,
    "temporal_simple": 0.5,
}


def load_task_data(task_name, n_samples):
    """Load evaluation data, skipping few-shot examples if they came from the dataset."""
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


def build_prompt(task_name, test_input):
    """Build 3-shot prompt."""
    shots = FEWSHOT[task_name]
    parts = []
    for q, a in shots:
        parts.append(f"Q: {q}\nA: {a}")
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    """Extract first True/False/Yes/No from generated text."""
    text_lower = text.lower().strip()

    if task_name in ("navigate", "web_of_lies"):
        # Yes/No tasks
        match = re.search(r'\b(yes|no)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    else:
        # True/False tasks
        match = re.search(r'\b(true|false)\b', text_lower)
        if match:
            return match.group(1).capitalize()

    # Fallback: try any of the four
    match = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if match:
        word = match.group(1)
        normalize = {"yes": "Yes", "no": "No", "true": "True", "false": "False"}
        return normalize[word]

    return "no_match"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output_path", type=str, default="chameleon30b_baseline_results.json")
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    task_order = ["navigate", "variant_A", "variant_C",
                  "relative_position", "temporal_simple",
                  "web_of_lies", "boolean_expressions"]

    # Load model
    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = ChameleonForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded, device_map: {model.hf_device_map.get('model.layers.0', 'unknown')}")

    # Run evaluation
    all_results = {}

    for task_name in task_order:
        print(f"\n{'='*60}")
        print(f"Task: {task_name}")
        print(f"{'='*60}")

        examples = load_task_data(task_name, args.n_samples)
        print(f"  Loaded {len(examples)} examples")

        correct = 0
        no_match = 0
        details = []

        for ex in tqdm(examples, desc=f"  {task_name}"):
            prompt = build_prompt(task_name, ex["input"])
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids

            # Move to first device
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
        chance = CHANCE[task_name]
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
        print(f"  Chance:    {chance:.1%}")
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

    # ── Summary table ────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"CHAMELEON-30B 3-SHOT BASELINE (n={args.n_samples})")
    print(f"{'='*90}")
    print(f"{'Task':<22} {'N':>4} {'Accuracy':>10} {'Chance':>8} {'p-value':>10} {'Viable':>8} {'No-match':>10}")
    print(f"{'-'*22} {'-'*4} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*10}")
    for task_name in task_order:
        r = all_results[task_name]
        mark = "✓ Yes" if r["significant"] else "✗ No"
        print(f"{task_name:<22} {r['n']:>4} {r['accuracy']:>9.1%} {r['chance']:>7.1%} "
              f"{r['p_value']:>10.4f} {mark:>8} {r['no_match_rate']:>9.1%}")

    # ── Comparison with 7B ───────────────────────────────────
    print(f"\n{'='*70}")
    print("COMPARISON: Chameleon-7B (0-shot) vs 30B (3-shot)")
    print(f"{'='*70}")
    print(f"{'Task':<22} {'7B baseline':>12} {'30B 3-shot':>12} {'Δ':>10}")
    print(f"{'-'*22} {'-'*12} {'-'*12} {'-'*10}")
    for task_name in task_order:
        r = all_results[task_name]
        ref = REF_7B.get(task_name)
        if ref is not None:
            delta = r["accuracy"] - ref
            print(f"{task_name:<22} {ref:>11.1%} {r['accuracy']:>11.1%} {delta:>+9.1%}")
        else:
            print(f"{task_name:<22} {'N/A':>12} {r['accuracy']:>11.1%} {'':>10}")

    # ── Recommendations ──────────────────────────────────────
    viable = [t for t in task_order if all_results[t]["significant"]]
    not_viable = [t for t in task_order if not all_results[t]["significant"]]

    print(f"\n{'='*70}")
    print("RECOMMENDATIONS")
    print(f"{'='*70}")
    if viable:
        print("\n✓ VIABLE (p<0.05):")
        for t in viable:
            r = all_results[t]
            print(f"  {t}: {r['accuracy']:.1%}")
    if not_viable:
        print("\n✗ NOT VIABLE:")
        for t in not_viable:
            r = all_results[t]
            print(f"  {t}: {r['accuracy']:.1%}")


if __name__ == "__main__":
    main()

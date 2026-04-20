"""
Pilot evaluation of Chameleon on gradient tasks.
Runs 50 samples per task to estimate baseline accuracy.

Usage:
    python pilot_eval.py --model_path /path/to/chameleon [--gpu 0] [--fewshot]
"""

import argparse
import json
import os
import random
import re
import glob
import torch
from tqdm import tqdm
from scipy.stats import binomtest
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

DATA_DIR = os.path.join(os.path.dirname(__file__),
                        "..", "collect_data", "data", "gradient_tasks")
MAX_NEW_TOKENS = 50
N_SAMPLES = 50
SEED = 42

COT_PROMPT_TEMPLATE = (
    "Q: {question}\n"
    "Let's think step by step.\n"
    "A:"
)

# Few-shot examples for binary True/False tasks
FEWSHOT_BINARY = (
    "Q: The cat is on the table. The dog is under the table. Is the cat under the table?\n"
    "Answer with only True or False.\n"
    "A: False\n\n"
    "Q: Alice woke up before eating breakfast. Did Alice wake up before eating breakfast?\n"
    "Answer with only True or False.\n"
    "A: True\n\n"
    "Q: The ball is in box A. The cup is in box B. Is the cup in box B?\n"
    "Answer with only True or False.\n"
    "A: True\n\n"
)

FEWSHOT_BINARY_TEMPLATE = (
    "{fewshot}"
    "Q: {question}\n"
    "Answer with only True or False.\n"
    "A:"
)


def load_samples(jsonl_path, n=N_SAMPLES):
    """Load jsonl and randomly sample n items."""
    with open(jsonl_path) as f:
        data = [json.loads(line) for line in f if line.strip()]
    random.seed(SEED)
    if len(data) > n:
        data = random.sample(data, n)
    return data


def is_binary_tf(example):
    """Check if the task is a binary True/False task (no choices, target is True/False)."""
    return example.get("choices") is None and example["target"] in ("True", "False")


def build_prompt(example, fewshot=False):
    """Build prompt based on task type."""
    inp = example["input"]
    choices = example.get("choices")

    if is_binary_tf(example) and fewshot:
        return FEWSHOT_BINARY_TEMPLATE.format(fewshot=FEWSHOT_BINARY, question=inp)
    elif choices is not None and len(choices) > 2:
        choices_str = ", ".join(choices)
        question = f"{inp}\nChoices: {choices_str}\nAnswer:"
    elif is_binary_tf(example):
        question = f"{inp}\nAnswer with True or False.\nAnswer:"
    else:
        question = f"{inp}\nAnswer:"

    return COT_PROMPT_TEMPLATE.format(question=question)


def extract_answer_binary(text):
    """Extract the last True/False/Yes/No from generated text."""
    text_lower = text.lower()
    # Find all occurrences of true/false/yes/no as whole words
    matches = list(re.finditer(r'\b(true|false|yes|no)\b', text_lower))
    if matches:
        last = matches[-1].group(1)
        # Normalize yes->true, no->false
        normalize = {"yes": "True", "no": "False", "true": "True", "false": "False"}
        return normalize.get(last, last)
    return None


def extract_answer(text, choices, is_binary=False):
    """Extract answer from generated text."""
    text_raw = text.strip()

    # For binary tasks: scan full text for last True/False/Yes/No
    if is_binary:
        result = extract_answer_binary(text_raw)
        if result:
            return result

    # Try to find "the answer is X" pattern
    text = text_raw
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            text = answer.strip().rstrip(".")
            break

    if choices is not None:
        text_lower = text.lower()
        for c in choices:
            if c.lower() in text_lower:
                return c
        return text.split("\n")[0].strip() if text else ""

    # Generative: first non-empty line
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[0].rstrip(".") if lines else text


def check_answer(predicted, target, choices):
    """Check if predicted answer matches target."""
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True

    # Binary task matching (explicit choices or True/False targets)
    if tgt in ("true", "false", "yes", "no", "valid", "invalid"):
        binary_map = {
            "true": "true", "false": "false",
            "yes": "yes", "no": "no",
            "valid": "valid", "invalid": "invalid",
        }
        for keyword, val in binary_map.items():
            if keyword in pred and val == tgt:
                return True
        cross_map = {"yes": "true", "no": "false", "true": "yes", "false": "no"}
        for keyword, mapped in cross_map.items():
            if keyword in pred and mapped == tgt:
                return True

    return False


def compute_chance(examples):
    """Compute chance-level accuracy from first example."""
    choices = examples[0].get("choices")
    if choices is not None:
        return 1.0 / len(choices)
    if is_binary_tf(examples[0]):
        return 0.5
    return 0.0  # generative


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output", type=str, default="pilot_results.json")
    parser.add_argument("--tasks", type=str, default=None,
                        help="Comma-separated task names to run (default: all)")
    parser.add_argument("--fewshot", action="store_true",
                        help="Use 3-shot examples for binary True/False tasks")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Find all jsonl files
    jsonl_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.jsonl")))
    if args.tasks:
        task_filter = set(args.tasks.split(","))
        jsonl_files = [f for f in jsonl_files
                       if os.path.basename(f).replace(".jsonl", "") in task_filter]
    if not jsonl_files:
        print(f"No matching jsonl files found in {DATA_DIR}")
        return

    print(f"Found {len(jsonl_files)} task files in {DATA_DIR}")
    for f in jsonl_files:
        print(f"  {os.path.basename(f)}")
    if args.fewshot:
        print("  [3-shot mode enabled for binary tasks]")

    # Load model
    print(f"\nLoading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = ChameleonForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"Model loaded on {device}")

    # Run evaluation
    all_results = {}

    for jsonl_path in jsonl_files:
        task_name = os.path.basename(jsonl_path).replace(".jsonl", "")
        print(f"\n{'='*60}")
        print(f"Task: {task_name}")
        print(f"{'='*60}")

        examples = load_samples(jsonl_path)
        chance = compute_chance(examples)
        task_is_binary = is_binary_tf(examples[0])

        correct = 0
        details = []

        for ex in tqdm(examples, desc=f"  {task_name}"):
            prompt = build_prompt(ex, fewshot=args.fewshot)
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

            gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:],
                                        skip_special_tokens=True)
            predicted = extract_answer(gen_text, ex.get("choices"),
                                       is_binary=task_is_binary)
            is_correct = check_answer(predicted, ex["target"], ex.get("choices"))
            if is_correct:
                correct += 1

            details.append({
                "input": ex["input"][:200],
                "target": ex["target"],
                "predicted": predicted,
                "correct": is_correct,
                "gen_text": gen_text[:300],
            })

        accuracy = correct / len(examples)

        # Binomial test: is accuracy significantly above chance?
        if chance > 0:
            btest = binomtest(correct, len(examples), chance, alternative="greater")
            p_value = btest.pvalue
        else:
            p_value = binomtest(correct, len(examples), 1e-6,
                                alternative="greater").pvalue if correct > 0 else 1.0

        significant = p_value < 0.05

        all_results[task_name] = {
            "n": len(examples),
            "correct": correct,
            "accuracy": accuracy,
            "chance": chance,
            "p_value": p_value,
            "significant": significant,
            "details": details,
        }

        print(f"  Accuracy: {accuracy:.1%} ({correct}/{len(examples)})")
        print(f"  Chance:   {chance:.1%}")
        print(f"  p-value:  {p_value:.4f} {'✓ significant' if significant else '✗ not significant'}")

    # Save detailed results
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    def make_serializable(obj):
        if isinstance(obj, (bool,)):
            return obj
        if hasattr(obj, 'item'):  # numpy types
            return obj.item()
        return obj

    save_results = {k: {kk: make_serializable(vv) for kk, vv in v.items()
                         if kk != "details"}
                    for k, v in all_results.items()}
    with open(out_path, "w") as f:
        json.dump(save_results, f, indent=2)

    # Save detailed per-task results
    detail_dir = os.path.join(os.path.dirname(__file__), "pilot_details")
    os.makedirs(detail_dir, exist_ok=True)
    for task_name, res in all_results.items():
        with open(os.path.join(detail_dir, f"{task_name}.json"), "w") as f:
            json.dump(res["details"], f, indent=2, ensure_ascii=False)

    # Print summary table
    mode_label = "few-shot" if args.fewshot else "zero-shot"
    print(f"\n{'='*80}")
    print(f"PILOT EVALUATION SUMMARY ({mode_label})")
    print(f"{'='*80}")
    print(f"{'Task':<25} {'N':>4} {'Accuracy':>10} {'Chance':>8} {'p-value':>10} {'Usable':>8}")
    print(f"{'-'*25} {'-'*4} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")

    usable = []
    unusable = []

    for task_name in sorted(all_results.keys()):
        r = all_results[task_name]
        mark = "✓ Yes" if r["significant"] else "✗ No"
        print(f"{task_name:<25} {r['n']:>4} {r['accuracy']:>9.1%} {r['chance']:>7.1%} "
              f"{r['p_value']:>10.4f} {mark:>8}")
        if r["significant"]:
            usable.append(task_name)
        else:
            unusable.append(task_name)

    print(f"\n{'='*80}")
    print("RECOMMENDATIONS")
    print(f"{'='*80}")
    if usable:
        print(f"\n✓ KEEP (baseline significantly above chance, p<0.05):")
        for t in usable:
            r = all_results[t]
            print(f"  - {t}: {r['accuracy']:.1%} (chance {r['chance']:.1%})")
    if unusable:
        print(f"\n✗ DROP (not significantly above chance):")
        for t in unusable:
            r = all_results[t]
            print(f"  - {t}: {r['accuracy']:.1%} (chance {r['chance']:.1%})")

    print(f"\nDetailed results saved to: {out_path}")
    print(f"Per-task details saved to: {detail_dir}/")


if __name__ == "__main__":
    main()

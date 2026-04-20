#!/usr/bin/env python3
"""
Re-score existing intervention result JSONs with the fixed check_answer
(empty prediction is never correct). This avoids re-running experiments.
"""

import json
import re
import sys
import glob
from scipy import stats


# Task answer types (copy from bagel_intervention.py)
ANSWER_TYPE = {
    "navigate": "yesno", "web_of_lies": "yesno", "sports_understanding": "yesno",
    "boolean_expressions": "truefalse",
    "causal_judgement": "yesno",
    "geometric_shapes": "multichoice",
    "date_understanding": "multichoice",
    "disambiguation_qa": "multichoice",
    "hyperbaton": "multichoice",
    "logical_deduction_three_objects": "multichoice",
    "logical_deduction_five_objects": "multichoice",
    "logical_deduction_seven_objects": "multichoice",
    "movie_recommendation": "multichoice",
    "ruin_names": "multichoice",
    "salient_translation_error_detection": "multichoice",
    "snarks": "multichoice",
    "temporal_sequences": "multichoice",
    "reasoning_about_colored_objects": "multichoice",
    "penguins_in_a_table": "multichoice",
    "tracking_shuffled_objects_three_objects": "multichoice",
    "tracking_shuffled_objects_five_objects": "multichoice",
    "tracking_shuffled_objects_seven_objects": "multichoice",
    "multistep_arithmetic_two": "numeric",
    "object_counting": "numeric",
    "dyck_languages": "freeform",
    "word_sorting": "freeform",
    "formal_fallacies": "freeform",
}


def extract_answer(text, answer_type):
    text = text.strip()
    if not text:
        return ""
    text_lower = text.lower()
    for marker in ["the answer is ", "answer is ", "answer: ", "therefore, ", "so, ", "thus, "]:
        idx = text_lower.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in tail:
                    tail = tail[:tail.index(sep)]
            tail = tail.strip().rstrip(".")
            if tail:
                return _extract_typed(tail, answer_type)
    return _extract_typed(text, answer_type)


def _extract_typed(text, answer_type):
    text = text.strip()
    if not text:
        return ""
    if answer_type == "yesno":
        text_lower = text.lower()
        yes_pos = text_lower.rfind("yes")
        no_pos = text_lower.rfind("no")
        if yes_pos == -1 and no_pos == -1:
            return text.split("\n")[0].strip()
        if yes_pos == -1:
            return "No"
        if no_pos == -1:
            return "Yes"
        return "Yes" if yes_pos > no_pos else "No"
    if answer_type == "truefalse":
        text_lower = text.lower()
        true_pos = text_lower.rfind("true")
        false_pos = text_lower.rfind("false")
        if true_pos == -1 and false_pos == -1:
            return text.split("\n")[0].strip()
        if true_pos == -1:
            return "False"
        if false_pos == -1:
            return "True"
        return "True" if true_pos > false_pos else "False"
    if answer_type == "multichoice":
        matches = list(re.finditer(r'\(([A-K])\)', text))
        if matches:
            return f"({matches[-1].group(1)})"
        matches = list(re.finditer(r'\b([A-K])\b', text))
        if matches:
            return f"({matches[-1].group(1)})"
        return text.split("\n")[0].strip()
    if answer_type == "numeric":
        matches = list(re.finditer(r'-?\d+', text))
        if matches:
            return matches[-1].group(0)
        return text.split("\n")[0].strip()
    return text.split("\n")[0].strip().rstrip(".")


def check_answer(predicted, target, answer_type):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")
    if not pred or not tgt:
        return False
    if pred == tgt:
        return True
    if answer_type in ("yesno", "truefalse"):
        return pred == tgt
    if answer_type == "multichoice":
        pred_letter = re.search(r'[a-k]', pred)
        tgt_letter = re.search(r'[a-k]', tgt)
        if pred_letter and tgt_letter:
            return pred_letter.group(0) == tgt_letter.group(0)
        return False
    if answer_type == "numeric":
        pred_num = re.search(r'-?\d+', pred)
        tgt_num = re.search(r'-?\d+', tgt)
        if pred_num and tgt_num:
            return pred_num.group(0) == tgt_num.group(0)
        return False
    if tgt in pred or pred in tgt:
        return True
    return False


def mcnemar(b_results, i_results):
    b = sum(1 for br, ir in zip(b_results, i_results) if br and not ir)
    c = sum(1 for br, ir in zip(b_results, i_results) if not br and ir)
    if b + c == 0:
        return 1.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - stats.chi2.cdf(chi2, df=1)
    return p, b, c


def rescore_file(path):
    with open(path) as f:
        data = json.load(f)

    print(f"\n{'=' * 90}")
    print(f"  {path}")
    print(f"{'=' * 90}")
    print(f"  {'Task':<42} {'Base%':>7} {'Intv%':>7}  {'OLD':>14}  {'FIXED':>14}")
    print(f"  {'':42} {'':>7} {'':>7}  {'base→intv':>14}  {'base→intv':>14}")
    print(f"  {'-' * 88}")

    for task_name in sorted(data["per_example"].keys()):
        pe = data["per_example"][task_name]
        baseline_ex = pe["baseline"]
        interv_ex = pe["intervention"]
        n = len(baseline_ex)
        ans_type = ANSWER_TYPE.get(task_name, "freeform")

        # Old scores (from file)
        old_b_correct = sum(1 for e in baseline_ex if e["correct"])
        old_i_correct = sum(1 for e in interv_ex if e["correct"])

        # Rescore with fixed check_answer
        new_b_results = []
        new_i_results = []
        for e in baseline_ex:
            pred = extract_answer(e["raw_output"], ans_type)
            correct = check_answer(pred, e["target"], ans_type)
            new_b_results.append(correct)
        for e in interv_ex:
            pred = extract_answer(e["raw_output"], ans_type)
            correct = check_answer(pred, e["target"], ans_type)
            new_i_results.append(correct)
        new_b_correct = sum(new_b_results)
        new_i_correct = sum(new_i_results)

        p_new, b_, c_ = mcnemar(new_b_results, new_i_results)

        old_b = old_b_correct / n * 100
        old_i = old_i_correct / n * 100
        new_b = new_b_correct / n * 100
        new_i = new_i_correct / n * 100

        print(
            f"  {task_name:<42} {old_b:>6.1f}% {old_i:>6.1f}%  "
            f"{old_b:>5.1f}→{old_i:<5.1f}  "
            f"{new_b:>5.1f}→{new_i:<5.1f}  "
            f"p={p_new:.4f}"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        files = sorted(glob.glob("bagel_intervention_*.json"))

    for f in files:
        try:
            rescore_file(f)
        except Exception as e:
            print(f"Error on {f}: {e}")

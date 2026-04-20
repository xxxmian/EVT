"""BBH task loading + few-shot prompt building (shared by screening + intervention)."""
import json
import os
import re

DATA_ROOT = "."
BBH_DIR = os.path.join(DATA_ROOT, "BIG-Bench-Hard", "bbh")

# Canonical required pair
REQUIRED_TASKS = ["navigate", "boolean_expressions"]

# All BBH tasks with simple answer extraction patterns.
# Each entry: format pattern for regex answer extraction, canonicalizer (optional).
YES_NO_TASKS = {"navigate", "web_of_lies", "sports_understanding", "causal_judgement"}
TRUE_FALSE_TASKS = {"boolean_expressions", "formal_fallacies"}


def load_task(task_name, n_samples=250, skip_first=0):
    path = os.path.join(BBH_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    exs = data["examples"][skip_first:skip_first + n_samples]
    return exs


# Three fixed demonstrations per task (held out from eval via skip_first=3).
# For tasks we don't have curated demos for, we fall back to taking the first 3 examples
# dynamically (build_prompt_generic).
FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}


def get_demos(task_name, n_samples=250):
    """Return (demos, eval_examples). Demos are either from FEWSHOT or first 3 of data."""
    if task_name in FEWSHOT:
        demos = FEWSHOT[task_name]
        eval_exs = load_task(task_name, n_samples=n_samples, skip_first=3)
    else:
        raw = load_task(task_name, n_samples=n_samples + 3, skip_first=0)
        demos = [(ex["input"], ex["target"]) for ex in raw[:3]]
        eval_exs = raw[3:3 + n_samples]
    return demos, eval_exs


def build_prompt(demos, test_input):
    parts = [f"Q: {q}\nA: {a}" for q, a in demos]
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    t = text.lower().strip()
    if task_name in YES_NO_TASKS:
        m = re.search(r"\b(yes|no)\b", t)
        if m:
            return m.group(1).capitalize()
    if task_name in TRUE_FALSE_TASKS:
        m = re.search(r"\b(true|false)\b", t)
        if m:
            return m.group(1).capitalize()
    # Generic: pull first (A)/(B)/... option, number, or quoted word
    m = re.search(r"\(([A-Z])\)", text)
    if m:
        return f"({m.group(1)})"
    m = re.search(r"\b([A-Z])\b", text)
    if m:
        return f"({m.group(1)})"
    # fall back to first non-whitespace line
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return "no_match"


def is_correct(pred, target, task_name):
    if pred == "no_match":
        return False
    return pred.lower().strip() == target.lower().strip()

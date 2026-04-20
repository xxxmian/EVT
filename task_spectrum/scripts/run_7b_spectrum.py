"""
Chameleon-7B: baseline + early intervention on 7-task spatial→logic spectrum.
0-shot direct prompts (no CoT, no few-shot) — minimal anchoring so intervention
can have maximal effect.

Usage:
    python run_7b_spectrum.py --gpu 0 --n_samples 250
"""
import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from scipy.stats import binomtest
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-7b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 128  # CoT reasoning chain — intervention accumulates across tokens

# ─── Tasks (spatial→logic gradient) ──────────────────────────────────────────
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

SHORT_NAMES = {
    "navigate": "navigate",
    "relative_position": "relative_pos",
    "reasoning_about_colored_objects": "colored_obj",
    "temporal_simple": "temporal",
    "date_understanding": "date",
    "causal_judgement": "causal",
    "boolean_expressions": "boolean",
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

SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
    "reasoning_about_colored_objects": {3, 5, 24},
    "date_understanding": {0, 2, 13},
}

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

# Layer range for intervention (7B has 32 layers)
EARLY_LAYERS = list(range(0, 8))  # L0-L7


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    """0-shot CoT prompt — lets the model reason step-by-step, so intervention
    can accumulate across the reasoning chain."""
    if task_name in ("relative_position", "temporal_simple"):
        return f"Q: {test_input}\nAnswer with True or False. Let's think step by step.\nA:"
    return f"Q: {test_input}\nLet's think step by step.\nA:"


def extract_answer_raw(text):
    """Extract raw answer string from CoT output (same as original 7B experiment).
    1. Try 'the answer is X' pattern
    2. Else take the last non-empty line
    """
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
    if lines:
        return lines[-1].rstrip(".")
    return text


def check_answer(predicted, target, task_name):
    """Check if predicted matches target (same permissive logic as original 7B).
    Handles substring matching and keyword detection.
    """
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True

    # Multi-choice: check for letter match
    if task_name in ("reasoning_about_colored_objects", "date_understanding"):
        # Target is like "(B)", check if pred contains the letter
        m = re.search(r'\(([A-Z])\)', target)
        if m:
            letter = m.group(1).lower()
            if f"({letter})" in pred or pred.startswith(letter):
                return True
        return False

    # Binary keyword matching
    if task_name in ("navigate", "causal_judgement"):
        pred_kw = None
        if "yes" in pred:
            pred_kw = "yes"
        elif "no" in pred:
            pred_kw = "no"
        if pred_kw and pred_kw == tgt:
            return True
    else:
        # True/False tasks
        pred_kw = None
        if "true" in pred:
            pred_kw = "true"
        elif "false" in pred:
            pred_kw = "false"
        if pred_kw and pred_kw == tgt:
            return True

    return False


def compute_axis(model):
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt = embed[RESERVED_END:]
    axis = txt.mean(0) - vis.mean(0)
    return axis / axis.norm()


def make_hook_fn(axis_cpu):
    _cache = {}
    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = h.float() - proj * ax
        return (h_mod.to(h.dtype),) + output[1:]
    return hook


def eval_all_tasks(model, tokenizer, n_samples, condition_name):
    device = next(model.parameters()).device
    results = {}
    for task_name in TASK_ORDER:
        examples = load_task_data(task_name, n_samples)
        correct = 0
        for ex in tqdm(examples, desc=f"  {SHORT_NAMES[task_name]} ({condition_name})"):
            prompt = build_prompt(task_name, ex["input"])
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
            pred = extract_answer_raw(gen)
            if check_answer(pred, ex["target"], task_name):
                correct += 1
        n = len(examples)
        results[task_name] = {
            "accuracy": correct / n,
            "correct": correct,
            "n": n,
        }
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print(f"Loading Chameleon-7B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, "
          f"hidden: {model.config.hidden_size}")

    axis = compute_axis(model)
    print(f"Axis computed (norm before normalization: "
          f"{(model.model.embed_tokens.weight.data.cpu().float()[RESERVED_END:].mean(0) - model.model.embed_tokens.weight.data.cpu().float()[VISUAL_TOKEN_START:VISUAL_TOKEN_END].mean(0)).norm().item():.4f})")

    # ── Baseline ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"BASELINE (no intervention)")
    print(f"{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    # ── Early intervention (L0-7) ─────────────────────────────
    print(f"\n{'='*70}")
    print(f"EARLY INTERVENTION (L0-7, remove axis)")
    print(f"{'='*70}")
    hooks = []
    hook_fn = make_hook_fn(axis)
    for idx in EARLY_LAYERS:
        h = model.model.layers[idx].register_forward_hook(hook_fn)
        hooks.append(h)
    print(f"Hooks registered on layers {EARLY_LAYERS}")

    early = eval_all_tasks(model, tokenizer, args.n_samples, "early")

    for h in hooks:
        h.remove()

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"CHAMELEON-7B SPECTRUM RESULTS (n={args.n_samples})")
    print(f"{'='*90}")
    print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {'Early':>10} {'Δ':>10} {'Δ%':>10}")
    print("-" * 70)
    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        e = early[t]["accuracy"]
        delta = e - b
        delta_pct = (delta / b * 100) if b > 0 else 0
        print(f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>9.1%} {e:>9.1%} "
              f"{delta:>+9.1%} {delta_pct:>+9.1f}%")

    # ── Save ──────────────────────────────────────────────────
    out = {
        "model": "chameleon-7b",
        "n_samples": args.n_samples,
        "intervention_layers": EARLY_LAYERS,
        "tasks": {}
    }
    for t in TASK_ORDER:
        out["tasks"][t] = {
            "spatial_score": SPATIAL_SCORES[t],
            "short_name": SHORT_NAMES[t],
            "baseline_accuracy": baseline[t]["accuracy"],
            "baseline_n": baseline[t]["n"],
            "early_accuracy": early[t]["accuracy"],
            "early_n": early[t]["n"],
            "delta": early[t]["accuracy"] - baseline[t]["accuracy"],
        }

    out_path = os.path.join(BASE_DIR, "7b_spectrum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()

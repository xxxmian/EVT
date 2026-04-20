"""
Qwen3-VL-8B: baseline + early intervention on 7-task spatial→logic spectrum.
Uses per-layer DiffMean axes with alpha=1.0, early block (L0-8).
3-shot direct answer format (matching core intervention experiments).

Usage:
    python run_qwen3vl_spectrum.py --n_samples 250
"""
import argparse
import json
import os
import re
import sys
import torch
from tqdm import tqdm

# Import from qwen experiment directory
QWEN_DIR = "./pilot/qwen"
sys.path.insert(0, QWEN_DIR)
from models import MODELS, get_text_layers, layer_blocks

DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALPHA = 1.0
BLOCK = "early"
MAX_NEW_TOKENS = 16  # Direct answer, no CoT

# ─── Tasks ──────────────────────────────────────────────────────────────────
TASK_ORDER = [
    "navigate", "relative_position", "reasoning_about_colored_objects",
    "temporal_simple", "date_understanding", "causal_judgement",
    "boolean_expressions",
]

SPATIAL_SCORES = {
    "navigate": 5, "relative_position": 4,
    "reasoning_about_colored_objects": 3, "temporal_simple": 2,
    "date_understanding": 1.5, "causal_judgement": 1, "boolean_expressions": 0,
}

SHORT_NAMES = {
    "navigate": "navigate", "relative_position": "relative_pos",
    "reasoning_about_colored_objects": "colored_obj", "temporal_simple": "temporal",
    "date_understanding": "date", "causal_judgement": "causal",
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

# 3-shot demos for each task (matching core experiment format)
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
    "reasoning_about_colored_objects": None,  # use first 3 from data
    "temporal_simple": [
        ("Alice ate breakfast before going to school. Did Alice go to school before eating breakfast?", "False"),
        ("Alice did her homework after eating dinner. Did Alice eat dinner before doing her homework?", "True"),
        ("Alice brushed her teeth before taking a shower. Did Alice brush her teeth before taking a shower?", "True"),
    ],
    "date_understanding": None,  # use first 3 from data
    "causal_judgement": None,  # use first 3 from data
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}

# Answer types
YES_NO_TASKS = {"navigate", "causal_judgement"}
TRUE_FALSE_TASKS = {"boolean_expressions", "relative_position", "temporal_simple"}
MULTICHOICE_TASKS = {"reasoning_about_colored_objects", "date_understanding"}


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        all_examples = data["examples"]
    else:
        with open(path) as f:
            all_examples = [json.loads(line) for line in f if line.strip()]

    # Get demos and eval examples
    if FEWSHOT.get(task_name) is not None:
        demos = FEWSHOT[task_name]
        # Skip first 3 for BBH tasks (demos come from there)
        if path.endswith(".json") and task_name in ("navigate", "boolean_expressions"):
            eval_examples = all_examples[3:3 + n_samples]
        else:
            eval_examples = all_examples[:n_samples]
    else:
        # Use first 3 as demos
        demos = [(ex["input"], ex["target"]) for ex in all_examples[:3]]
        eval_examples = all_examples[3:3 + n_samples]

    return demos, eval_examples


def build_prompt(demos, test_input):
    """3-shot direct answer prompt (no CoT)."""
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
        # Also accept Yes/No for True/False tasks
        m = re.search(r"\b(yes|no)\b", t)
        if m:
            return "True" if m.group(1) == "yes" else "False"
    if task_name in MULTICHOICE_TASKS:
        m = re.search(r"\(([A-Z])\)", text)
        if m:
            return f"({m.group(1)})"
        m = re.search(r"\b([A-Z])\b", text)
        if m:
            return f"({m.group(1)})"
    # Fallback: first non-empty line
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return "no_match"


def check_answer(pred, target, task_name):
    if pred == "no_match":
        return False
    return pred.lower().strip() == target.lower().strip()


# ─── Hook ──────────────────────────────────────────────────────────────────

def make_hook(axis, alpha):
    cache = {}
    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        proj = (h.float() * ax).sum(-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


# ─── Evaluation ────────────────────────────────────────────────────────────

def eval_all_tasks(model, tokenizer, n_samples, condition_name):
    device = next(model.parameters()).device
    results = {}
    for task_name in TASK_ORDER:
        demos, examples = load_task_data(task_name, n_samples)
        correct = 0
        for ex in tqdm(examples, desc=f"  {SHORT_NAMES[task_name]} ({condition_name})"):
            prompt = build_prompt(demos, ex["input"])
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False, pad_token_id=tokenizer.eos_token_id)
            gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            pred = extract_answer(gen, task_name)
            if check_answer(pred, ex["target"], task_name):
                correct += 1
        n = len(examples)
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="8B", choices=list(MODELS.keys()))
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--block", default=None, help="Override block (default: early)")
    args = parser.parse_args()

    MODEL_KEY = args.model
    block = args.block or BLOCK

    info = MODELS[MODEL_KEY]
    hf_id = info["hf_id"]
    axes_path = os.path.join(QWEN_DIR, "results", MODEL_KEY, "diffmean", "layer_axes.pt")

    print(f"Loading {hf_id} (block={block})...")
    from models import load_model_and_processor
    model, processor = load_model_and_processor(MODEL_KEY)
    tokenizer = processor.tokenizer

    text_layers = get_text_layers(model)
    num_layers = len(text_layers)
    blocks = layer_blocks(num_layers)
    target = blocks[block]
    print(f"  {num_layers} layers, intervention: {BLOCK} L{target[0]}-{target[-1]}, alpha={ALPHA}")

    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]
    print(f"  Axes shape: {all_axes.shape}")

    # ── Baseline ──
    print(f"\n{'='*70}\nBASELINE (no intervention)\n{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    # ── Intervention ──
    print(f"\n{'='*70}")
    print(f"INTERVENTION ({block} L{target[0]}-{target[-1]}, alpha={ALPHA})")
    print(f"{'='*70}")
    hooks = []
    for li in target:
        hooks.append(text_layers[li].register_forward_hook(make_hook(all_axes[li], ALPHA)))
    print(f"  Hooks on {len(hooks)} layers")

    intervened = eval_all_tasks(model, tokenizer, args.n_samples, "intervened")

    for h in hooks:
        h.remove()

    # ── Summary ──
    print(f"\n{'='*90}")
    print(f"QWEN3-VL-{MODEL_KEY} SPECTRUM RESULTS (n={args.n_samples}, {block} L{target[0]}-{target[-1]}, alpha={ALPHA})")
    print(f"{'='*90}")
    print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {'Intervened':>10} {'Δ':>10}")
    print("-" * 60)
    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        e = intervened[t]["accuracy"]
        delta = e - b
        print(f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>9.1%} {e:>9.1%} {delta:>+9.1%}")

    # ── Save ──
    out = {
        "model": f"Qwen3-VL-{MODEL_KEY}",
        "n_samples": args.n_samples,
        "intervention_layers": list(target),
        "block": block,
        "alpha": ALPHA,
        "axis_method": "Per-layer DiffMean",
        "tasks": {},
    }
    for t in TASK_ORDER:
        out["tasks"][t] = {
            "spatial_score": SPATIAL_SCORES[t],
            "short_name": SHORT_NAMES[t],
            "baseline_accuracy": baseline[t]["accuracy"],
            "baseline_n": baseline[t]["n"],
            "early_accuracy": intervened[t]["accuracy"],
            "early_n": intervened[t]["n"],
            "delta": intervened[t]["accuracy"] - baseline[t]["accuracy"],
        }
    out_path = os.path.join(BASE_DIR, f"qwen3vl_{MODEL_KEY}_spectrum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()

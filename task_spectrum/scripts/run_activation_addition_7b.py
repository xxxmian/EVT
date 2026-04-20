#!/usr/bin/env python3
"""P0 Experiment: Activation Addition on Chameleon-7B.

Instead of REMOVING the text↔visual axis, we ADD along it to test whether
amplifying the axis enhances spatial reasoning.

This complements run_7b_spectrum.py (removal) with the reverse direction.

Design:
  - Removal (α=1.0, L0-7):  known to produce DD=+0.320 (navigate -27pp, boolean +8.5pp)
  - Addition (β sweep, L0-7): does navigate IMPROVE? does boolean DECREASE?
  - If yes → bidirectional causal evidence

Usage:
    python run_activation_addition_7b.py --gpu 0 --n_samples 250
    python run_activation_addition_7b.py --gpu 0 --n_samples 250 --mode shift
"""
import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-7b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 128

# Core 4 tasks for fast turnaround (add spectrum later if needed)
TASK_ORDER = ["navigate", "reasoning_about_colored_objects",
              "boolean_expressions", "causal_judgement"]

SPATIAL_SCORES = {
    "navigate": 5, "relative_position": 4,
    "reasoning_about_colored_objects": 3, "temporal_simple": 2,
    "date_understanding": 1.5, "causal_judgement": 1,
    "boolean_expressions": 0,
}

SHORT_NAMES = {
    "navigate": "navigate", "relative_position": "relative_pos",
    "reasoning_about_colored_objects": "colored_obj",
    "temporal_simple": "temporal", "date_understanding": "date",
    "causal_judgement": "causal", "boolean_expressions": "boolean",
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

EARLY_LAYERS = list(range(0, 8))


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
    if task_name in ("relative_position", "temporal_simple"):
        return f"Q: {test_input}\nAnswer with True or False. Let's think step by step.\nA:"
    return f"Q: {test_input}\nLet's think step by step.\nA:"


def extract_answer_raw(text):
    t = text.lower().strip()
    m = re.search(r"the answer is[:\s]+(.+?)[\.\n]", t)
    if m:
        return m.group(1).strip()
    m = re.search(r"\(([A-G])\)", text)
    if m:
        return f"({m.group(1)})"
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line:
            return line.lower()
    return ""


def check_answer(pred, target, task_name):
    pred = pred.lower().strip()
    tgt = target.lower().strip()
    if pred == tgt:
        return True
    if task_name in ("navigate", "causal_judgement"):
        pred_kw = None
        if "yes" in pred:
            pred_kw = "yes"
        elif "no" in pred:
            pred_kw = "no"
        if pred_kw and pred_kw == tgt:
            return True
    else:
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


def make_hook_remove(axis_cpu, alpha=1.0):
    """Standard removal: h - α·(h·axis)·axis."""
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = h.float() - alpha * proj * ax
        return (h_mod.to(h.dtype),) + output[1:]
    return hook


def make_hook_amplify(axis_cpu, beta):
    """Projection amplification: h + β·(h·axis)·axis."""
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = h.float() + beta * proj * ax
        return (h_mod.to(h.dtype),) + output[1:]
    return hook


def make_hook_shift(axis_cpu, beta):
    """Constant shift: h + β·axis."""
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        h_mod = h.float() + beta * ax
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
                out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False)
            gen = tokenizer.decode(out[0, input_ids.shape[1]:],
                                   skip_special_tokens=True)
            pred = extract_answer_raw(gen)
            if check_answer(pred, ex["target"], task_name):
                correct += 1
        n = len(examples)
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--betas", default="0.3,0.5,1.0",
                        help="Comma-separated addition strengths")
    parser.add_argument("--mode", default="amplify",
                        choices=["amplify", "shift"])
    parser.add_argument("--also_remove", action="store_true",
                        help="Also run standard removal for comparison")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    betas = [float(b) for b in args.betas.split(",")]

    print(f"Loading Chameleon-7B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"Layers: {model.config.num_hidden_layers}, "
          f"hidden: {model.config.hidden_size}")

    axis = compute_axis(model)
    print(f"Axis computed.")

    # ── Baseline ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("BASELINE (no intervention)")
    print(f"{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    all_results = {
        "model": "chameleon-7b",
        "mode": args.mode,
        "n_samples": args.n_samples,
        "intervention_layers": EARLY_LAYERS,
        "baseline": {},
        "conditions": [],
    }
    for t in TASK_ORDER:
        all_results["baseline"][t] = baseline[t]

    # ── Standard removal (for comparison) ─────────────────────────────────
    if args.also_remove:
        print(f"\n{'='*70}")
        print("REMOVAL (α=1.0, L0-7) — reference")
        print(f"{'='*70}")
        hooks = []
        hook_fn = make_hook_remove(axis, alpha=1.0)
        for idx in EARLY_LAYERS:
            hooks.append(model.model.layers[idx].register_forward_hook(hook_fn))
        removed = eval_all_tasks(model, tokenizer, args.n_samples, "remove")
        for h in hooks:
            h.remove()
        entry = {"type": "removal", "alpha": 1.0, "tasks": {}}
        for t in TASK_ORDER:
            entry["tasks"][t] = removed[t]
        all_results["conditions"].append(entry)

    # ── Addition sweeps ──────────────────────────────────────────────────
    hook_factory = make_hook_amplify if args.mode == "amplify" else make_hook_shift

    for beta in betas:
        print(f"\n{'='*70}")
        print(f"ADDITION (β={beta}, mode={args.mode}, L0-7)")
        print(f"{'='*70}")
        hooks = []
        hook_fn = hook_factory(axis, beta)
        for idx in EARLY_LAYERS:
            hooks.append(model.model.layers[idx].register_forward_hook(hook_fn))
        added = eval_all_tasks(model, tokenizer, args.n_samples, f"add β={beta}")
        for h in hooks:
            h.remove()
        entry = {"type": "addition", "beta": beta, "mode": args.mode, "tasks": {}}
        for t in TASK_ORDER:
            entry["tasks"][t] = added[t]
        all_results["conditions"].append(entry)

    # ── Summary table ────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"CHAMELEON-7B ACTIVATION ADDITION SUMMARY (mode={args.mode}, n={args.n_samples})")
    print(f"{'='*90}")
    header = f"{'Task':<18} {'Score':>6} {'Base':>8}"
    for cond in all_results["conditions"]:
        if cond["type"] == "removal":
            header += f" {'Rem':>8}"
        else:
            header += f" {'β='+str(cond['beta']):>8}"
    print(header)
    print("-" * len(header))

    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        row = f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>7.1%}"
        for cond in all_results["conditions"]:
            a = cond["tasks"][t]["accuracy"]
            d = a - b
            row += f" {d:>+7.1%}"
        print(row)

    # Spatial vs control averages
    spatial_tasks = ["navigate", "reasoning_about_colored_objects"]
    control_tasks = ["boolean_expressions", "causal_judgement"]
    print(f"\n  Spatial avg (nav + relpos + color) vs Control avg (bool + causal):")
    for cond in all_results["conditions"]:
        s_avg = np.mean([cond["tasks"][t]["accuracy"] - baseline[t]["accuracy"]
                         for t in spatial_tasks])
        c_avg = np.mean([cond["tasks"][t]["accuracy"] - baseline[t]["accuracy"]
                         for t in control_tasks])
        label = f"Remove α={cond['alpha']}" if cond["type"] == "removal" \
            else f"Add β={cond['beta']}"
        print(f"    {label:<20}  S={s_avg:+.1%}, C={c_avg:+.1%}, DD={s_avg-c_avg:+.1%}")

    # ── Save ─────────────────────────────────────────────────────────────
    out_path = os.path.join(BASE_DIR,
                            f"7b_activation_addition_{args.mode}_n{args.n_samples}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

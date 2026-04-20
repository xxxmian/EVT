#!/usr/bin/env python3
"""Text-only control: LLaMA-7B with Chameleon's text↔visual axis.

LLaMA-7B (huggyllama/llama-7b) is a confirmed text-only model with NO
multimodal training. It has the same architecture as Chameleon-7B
(32 layers, hidden_dim=4096).

We apply Chameleon-7B's embedding-level text↔visual axis to LLaMA-7B's
hidden states at L0-7 (the known critical window in Chameleon).

Expected: If the spatial selectivity effect is caused by multimodal training,
LLaMA should show NO spatial-selective drop. If it does show selectivity,
the effect is a property of the axis direction intersecting with general
spatial representations in any LLM with this architecture.

Usage:
    CUDA_VISIBLE_DEVICES=0 python run_llama_control.py --gpu 0 --n_samples 150
"""
import argparse
import json
import os
import re
import sys
import torch
import numpy as np
from tqdm import tqdm

MODEL_PATH = "./LLMs/chameleon-7b"
LLAMA_MODEL_ID = "huggyllama/llama-7b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
EARLY_LAYERS = list(range(0, 8))

# Same 4 core tasks as Qwen text-only control for direct comparison
EVAL_TASKS = ["navigate", "reasoning_about_colored_objects",
              "web_of_lies", "boolean_expressions"]

# BBH data paths
BBH_DIR = os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh")

# Few-shot demos (same as Qwen pipeline for consistency)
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

YES_NO_TASKS = {"navigate", "web_of_lies"}
TRUE_FALSE_TASKS = {"boolean_expressions"}


def load_task(task_name, n_samples, skip_first=0):
    path = os.path.join(BBH_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][skip_first:skip_first + n_samples]


def get_demos(task_name, n_samples):
    if task_name in FEWSHOT:
        demos = FEWSHOT[task_name]
        exs = load_task(task_name, n_samples, skip_first=3)
    else:
        raw = load_task(task_name, n_samples + 3)
        demos = [(ex["input"], ex["target"]) for ex in raw[:3]]
        exs = raw[3:3 + n_samples]
    return demos, exs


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
    m = re.search(r"\(([A-Z])\)", text)
    if m:
        return f"({m.group(1)})"
    m = re.search(r"\b([A-Z])\b", text)
    if m:
        return f"({m.group(1)})"
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return "no_match"


def is_correct(pred, target, task_name):
    if pred == "no_match":
        return False
    return pred.lower().strip() == target.lower().strip()


def compute_chameleon_axis():
    """Compute text↔visual axis from Chameleon-7B's embedding table."""
    from transformers import ChameleonForConditionalGeneration
    print("  Loading Chameleon-7B for axis computation...")
    cham = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cpu")
    embed = cham.model.embed_tokens.weight.data.cpu().float()
    vis = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt = embed[RESERVED_END:]
    axis = txt.mean(0) - vis.mean(0)
    axis = axis / axis.norm()
    norm_before = (txt.mean(0) - vis.mean(0)).norm().item()
    print(f"  Axis computed (norm before normalization: {norm_before:.4f})")
    del cham
    torch.cuda.empty_cache()
    return axis


def make_hook(axis_cpu):
    _cache = {}
    def hook(module, input, output):
        was_tuple = isinstance(output, tuple)
        h = output[0] if was_tuple else output
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev).to(torch.float32)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - proj * ax).to(h.dtype)
        if was_tuple:
            return (h_mod,) + output[1:]
        return h_mod
    return hook


def eval_all(model, tokenizer, n_samples, label):
    device = next(model.parameters()).device
    results = {}
    for task_name in EVAL_TASKS:
        demos, exs = get_demos(task_name, n_samples)
        exs = exs[:n_samples]
        correct = 0
        for ex in tqdm(exs, desc=f"  {task_name} ({label})"):
            prompt = build_prompt(demos, ex["input"])
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=16, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
            gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            pred = extract_answer(gen, task_name)
            if is_correct(pred, ex["target"], task_name):
                correct += 1
        n = len(exs)
        acc = correct / max(1, n)
        results[task_name] = {"accuracy": acc, "correct": correct, "n": n}
        print(f"    {task_name}: {acc:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--n_random", type=int, default=5,
                        help="Number of random direction controls")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoTokenizer, AutoModelForCausalLM

    print("=" * 70)
    print("TEXT-ONLY CONTROL: LLaMA-7B + Chameleon axis")
    print(f"  LLaMA: {LLAMA_MODEL_ID} (32L, d=4096, NO multimodal training)")
    print(f"  Axis:  Chameleon-7B embedding text↔visual centroid-diff")
    print(f"  Block: L0-7, α=1.0")
    print(f"  n_samples: {args.n_samples}")
    print("=" * 70)

    # ── Compute Chameleon axis ────────────────────────────────────────────
    axis = compute_chameleon_axis()

    # ── Load LLaMA-7B ─────────────────────────────────────────────────────
    print(f"\nLoading LLaMA-7B: {LLAMA_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    hidden_dim = model.config.hidden_size
    print(f"  layers={num_layers}, hidden_dim={hidden_dim}")
    assert num_layers == 32 and hidden_dim == 4096, \
        f"Architecture mismatch: {num_layers}L/{hidden_dim}d"

    # ── Baseline ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("BASELINE (no intervention)")
    print(f"{'='*70}")
    baseline = eval_all(model, tokenizer, args.n_samples, "baseline")

    # ── Chameleon axis intervention ───────────────────────────────────────
    print(f"\n{'='*70}")
    print("INTERVENTION: LLaMA-7B + Chameleon axis (L0-7, α=1.0)")
    print(f"{'='*70}")
    hooks = []
    hook_fn = make_hook(axis)
    for idx in EARLY_LAYERS:
        hooks.append(layers[idx].register_forward_hook(hook_fn))
    intervened = eval_all(model, tokenizer, args.n_samples, "chameleon_axis")
    for h in hooks:
        h.remove()

    # ── Random direction controls ─────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"RANDOM DIRECTIONS ({args.n_random} runs)")
    print(f"{'='*70}")
    rng = np.random.default_rng(42)
    random_runs = []
    for r in range(args.n_random):
        print(f"\n  --- Random {r+1}/{args.n_random} ---")
        rand_axis = torch.tensor(rng.standard_normal(4096), dtype=torch.float32)
        rand_axis = rand_axis / rand_axis.norm()
        hooks = []
        hook_fn = make_hook(rand_axis)
        for idx in EARLY_LAYERS:
            hooks.append(layers[idx].register_forward_hook(hook_fn))
        rr = eval_all(model, tokenizer, args.n_samples, f"random_{r}")
        for h in hooks:
            h.remove()
        random_runs.append(rr)

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY: LLaMA-7B text-only control")
    print(f"{'='*80}")
    print(f"{'Task':<40} {'Base':>7} {'Cham Δ':>8} {'Rand μΔ':>8} {'Rand σΔ':>8}")
    print("-" * 70)
    for t in EVAL_TASKS:
        b = baseline[t]["accuracy"]
        cham_d = intervened[t]["accuracy"] - b
        rand_deltas = [rr[t]["accuracy"] - b for rr in random_runs]
        mu = np.mean(rand_deltas)
        sigma = np.std(rand_deltas) if len(rand_deltas) > 1 else 0.01
        tag = "[S]" if t in ("navigate", "reasoning_about_colored_objects") else "[C]"
        print(f"{t:<40} {b:>6.1%} {cham_d:>+7.1%} {mu:>+7.1%} {sigma:>7.1%}  {tag}")

    # Comparison with Chameleon-7B known results
    print(f"\n  For reference — Chameleon-7B L0-7 on same tasks:")
    print(f"    navigate: baseline 42.0% → 14.8% (Δ=-27.2pp)")
    print(f"    boolean:  baseline 43.2% → 48.0% (Δ=+4.8pp)")

    # ── Save ─────────────────────────────────────────────────────────────
    output = {
        "experiment": "llama_textonly_control",
        "llama_model": LLAMA_MODEL_ID,
        "axis_source": "chameleon-7b_embedding_centroid_diff",
        "intervention_layers": EARLY_LAYERS,
        "alpha": 1.0,
        "n_samples": args.n_samples,
        "n_random": args.n_random,
        "baseline": baseline,
        "chameleon_axis": intervened,
        "random_runs": random_runs,
    }
    out_path = os.path.join(BASE_DIR, "llama_textonly_control_n{}.json".format(args.n_samples))
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

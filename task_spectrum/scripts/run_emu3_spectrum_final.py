"""
Emu3-Chat: baseline + FINAL-block intervention on 7-task spatial→logic spectrum.
Tests the second spatial carrier discovered in v4 (Final block L24-31).
Uses per-layer DiffMean axes with alpha=0.50 — the optimal selectivity found
in v4 alpha×block sweep for the final block.

This complements run_emu3_spectrum.py (early L0-7 at alpha=0.10).

Usage:
    python run_emu3_spectrum_final.py --gpu 0 --n_samples 250
"""
import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "./LLMs/Emu3-Chat"
AXES_PATH = "./pilot/emu3/results/layer_axes.pt"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Intervention: FINAL layers with alpha=0.50 (best DD for final block, from v4)
TARGET_LAYERS = list(range(24, 32))
ALPHA = 0.50

MAX_NEW_TOKENS = 128

# ─── Tasks ───────────────────────────────────────────────────────────────────
TASK_ORDER = ["navigate", "relative_position",
              "reasoning_about_colored_objects", "temporal_simple",
              "date_understanding", "causal_judgement", "boolean_expressions"]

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

# Use 0-shot CoT prompt (matching Emu3 v3 setup)
COT_PROMPT = "Q: {input}\nLet's think step by step.\nA:"

# For True/False tasks without explicit options, add format hint
COT_PROMPT_TF = "Q: {input}\nAnswer with True or False. Let's think step by step.\nA:"


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = data["examples"]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    if task_name in ("relative_position", "temporal_simple"):
        return COT_PROMPT_TF.format(input=test_input)
    return COT_PROMPT.format(input=test_input)


def extract_answer_raw(text):
    """Same as Emu3 original: 'the answer is X' pattern, then last line."""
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
    """Permissive matching — same as Chameleon spectrum."""
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if pred == tgt:
        return True
    if tgt in pred:
        return True
    if pred.endswith(tgt):
        return True

    # Multi-choice: check letter
    if task_name in ("reasoning_about_colored_objects", "date_understanding"):
        m = re.search(r'\(([A-Z])\)', target)
        if m:
            letter = m.group(1).lower()
            if f"({letter})" in pred or pred.startswith(letter):
                return True
        return False

    # Yes/No
    if task_name in ("navigate", "causal_judgement"):
        if "yes" in pred and tgt == "yes":
            return True
        if "no" in pred and tgt == "no":
            return True
    # True/False (Emu3 often outputs Yes/No for these — accept as equivalent)
    else:
        if "true" in pred and tgt == "true":
            return True
        if "false" in pred and tgt == "false":
            return True
        # Yes→True, No→False equivalence
        if "yes" in pred and tgt == "true":
            return True
        if "no" in pred and tgt == "false":
            return True

    return False


def make_hook_fn(axis_for_layer, alpha):
    """Per-layer hook with scaled axis removal (v3 method)."""
    def remove_axis_component(module, input, output):
        h = output[0]
        ax = axis_for_layer.to(h.device)
        projection = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_modified = h.float() - alpha * projection * ax
        h_modified = h_modified.to(h.dtype)
        return (h_modified,) + output[1:]
    return remove_axis_component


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
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print(f"Loading Emu3-Chat...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, "
          f"hidden: {model.config.hidden_size}")

    # Load per-layer DiffMean axes
    print(f"\nLoading per-layer axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
    all_axes = axes_data["axes"]  # [32, 4096]
    print(f"Axes shape: {all_axes.shape}")

    # ── Baseline ──
    print(f"\n{'='*70}\nBASELINE (no intervention)\n{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    # ── Early intervention (L0-7, alpha=0.10) ──
    print(f"\n{'='*70}")
    print(f"FINAL INTERVENTION (L24-31, alpha={ALPHA})")
    print(f"{'='*70}")
    hooks = []
    for layer_idx in TARGET_LAYERS:
        axis_for_layer = all_axes[layer_idx]
        hook_fn = make_hook_fn(axis_for_layer, ALPHA)
        h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        hooks.append(h)
    print(f"Hooks registered on layers {TARGET_LAYERS}")

    early = eval_all_tasks(model, tokenizer, args.n_samples, "early")

    for h in hooks:
        h.remove()

    # Summary
    print(f"\n{'='*90}")
    print(f"EMU3-CHAT SPECTRUM RESULTS (n={args.n_samples}, alpha={ALPHA})")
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

    # Save
    out = {
        "model": "Emu3-Chat",
        "n_samples": args.n_samples,
        "intervention_layers": TARGET_LAYERS,
        "alpha": ALPHA,
        "axis_method": "per-layer DiffMean (from hidden states)",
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
    out_path = os.path.join(BASE_DIR, "emu3_spectrum_final_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
